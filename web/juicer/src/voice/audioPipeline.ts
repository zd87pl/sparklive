// SPDX-License-Identifier: Apache-2.0
// Shared WebAudio playback, output AnalyserNode RMS monitoring, 16 kHz PCM synthesis/resampling,
// mic capture & energy VAD. Feeds exact 16 kHz PCM timestamps into Wav2ArkitLipSync.

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";

export const LIPSYNC_SAMPLE_RATE = 16000;
export const BARGE_IN_SILENCE_RMS = 0.003;
export const AUDIBLE_ONSET_RMS = 0.002;

export interface LatencyMeasurement {
  latencyMs: number | null;
  method: "analyser-rms" | "audio-context-inactive" | "timeout" | "cancelled";
}

export interface BargeInMeasurement {
  bargeInMs: number | null;
  method: "analyser-rms" | "audio-context-inactive" | "timeout";
}

export class AudioPipeline {
  private audioCtx: AudioContext | null = null;
  private outputGain: GainNode | null = null;
  private outputAnalyser: AnalyserNode | null = null;
  private analyserBuf: Float32Array<ArrayBuffer> = new Float32Array(256);

  private activeSources = new Set<AudioBufferSourceNode>();
  private nextStartTimeSec = 0;
  private playbackGeneration = 0;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly fallbackStartMs = performance.now();

  // Mic / VAD state
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micProcessor: ScriptProcessorNode | null = null;
  private micActive = false;
  private vadEnergyAboveCount = 0;

  constructor(lipSync: Wav2ArkitLipSync) {
    this.lipSync = lipSync;
  }

  public ensureContext(): AudioContext | null {
    if (this.audioCtx) {
      if (this.audioCtx.state === "suspended") {
        void this.audioCtx.resume().catch(() => {});
      }
      this.ensureOutputGraph(this.audioCtx);
      return this.audioCtx;
    }
    const Ctx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) return null;
    try {
      this.audioCtx = new Ctx({ latencyHint: "interactive" });
      this.ensureOutputGraph(this.audioCtx);
      if (this.audioCtx.state === "suspended") {
        void this.audioCtx.resume().catch(() => {});
      }
    } catch {
      return null;
    }
    return this.audioCtx;
  }

  private ensureOutputGraph(ctx: AudioContext): void {
    if (this.outputGain && this.outputAnalyser) return;
    const gain = ctx.createGain();
    gain.gain.value = 1.0;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0;
    gain.connect(analyser);
    analyser.connect(ctx.destination);
    this.outputGain = gain;
    this.outputAnalyser = analyser;
    this.analyserBuf = new Float32Array(analyser.fftSize);
  }

  public isOutputContextRunning(): boolean {
    return Boolean(this.audioCtx && this.audioCtx.state === "running" && this.outputAnalyser);
  }

  /**
   * Read real output AnalyserNode RMS right before destination.
   * Returns 0 when AudioContext is not running (caller should inspect isOutputContextRunning()).
   */
  public getOutputRms(): number {
    if (!this.outputAnalyser || !this.audioCtx || this.audioCtx.state !== "running") {
      return 0;
    }
    this.outputAnalyser.getFloatTimeDomainData(this.analyserBuf);
    let sumSq = 0;
    for (let i = 0; i < this.analyserBuf.length; i++) {
      const s = this.analyserBuf[i];
      sumSq += s * s;
    }
    return Math.sqrt(sumSq / this.analyserBuf.length);
  }

  /**
   * Returns current monotonic playback clock in seconds.
   * Uses AudioContext.currentTime whenever running; gracefully falls back to
   * performance.now() if WebAudio is suspended by autoplay policy.
   */
  public getClockSec(): number {
    if (this.audioCtx && this.audioCtx.state === "running") {
      return this.audioCtx.currentTime;
    }
    return (performance.now() - this.fallbackStartMs) / 1000;
  }

  public isPlaying(): boolean {
    return this.activeSources.size > 0 || this.nextStartTimeSec > this.getClockSec() + 0.02;
  }

  /**
   * Schedule a 16 kHz mono Float32 PCM chunk through WebAudio outputGain -> outputAnalyser -> destination
   * and into Wav2ArkitLipSync. Returns exact scheduled start timestamp in seconds.
   */
  public enqueuePcm16k(pcm16k: Float32Array): number {
    const ctx = this.ensureContext();
    const nowSec = this.getClockSec();
    const lookaheadSec = 0.015;
    const startSec = Math.max(this.nextStartTimeSec, nowSec + lookaheadSec);
    const durationSec = pcm16k.length / LIPSYNC_SAMPLE_RATE;

    // Feed exact 16 kHz PCM and start timestamp straight into Wav2ArkitLipSync.
    this.lipSync.schedulePcm(pcm16k, startSec);

    if (ctx && ctx.state === "running" && this.outputGain) {
      const buffer = ctx.createBuffer(1, pcm16k.length, LIPSYNC_SAMPLE_RATE);
      const channelCopy = new Float32Array(pcm16k.length);
      channelCopy.set(pcm16k);
      buffer.copyToChannel(channelCopy, 0);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(this.outputGain);
      source.onended = () => {
        this.activeSources.delete(source);
      };
      this.activeSources.add(source);
      try {
        source.start(startSec);
      } catch {
        this.activeSources.delete(source);
      }
    }

    this.nextStartTimeSec = startSec + durationSec;
    return startSec;
  }

  /**
   * Measure honest response latency: from `turnStartMs` (end of user speech) to
   * the first audible output frame rendered by the WebAudio AnalyserNode (RMS >= 0.002).
   */
  public waitForFirstAudibleFrame(
    scheduledStartSec: number,
    turnStartMs: number,
    options: { threshold?: number; timeoutMs?: number } = {}
  ): Promise<LatencyMeasurement> {
    const ctx = this.audioCtx;
    if (!ctx || ctx.state !== "running" || !this.outputAnalyser) {
      return Promise.resolve({ latencyMs: null, method: "audio-context-inactive" });
    }

    const gen = this.playbackGeneration;
    const threshold = options.threshold ?? AUDIBLE_ONSET_RMS;
    const timeoutMs = options.timeoutMs ?? 4000;
    const pollStartMs = performance.now();

    return new Promise((resolve) => {
      const check = () => {
        if (this.playbackGeneration !== gen) {
          resolve({ latencyMs: null, method: "cancelled" });
          return;
        }
        const nowMs = performance.now();
        if (ctx.currentTime >= scheduledStartSec && this.getOutputRms() >= threshold) {
          resolve({
            latencyMs: Number((nowMs - turnStartMs).toFixed(2)),
            method: "analyser-rms",
          });
          return;
        }
        if (nowMs - pollStartMs >= timeoutMs) {
          resolve({ latencyMs: null, method: "timeout" });
          return;
        }
        window.setTimeout(check, 4);
      };
      window.setTimeout(check, 2);
    });
  }

  /**
   * Immediately stop all WebAudio playback sources and clear scheduled lip-sync frames.
   * Returns JS teardown time only (NOT honest barge-in latency).
   */
  public stopAll(): number {
    const t0 = performance.now();
    this.playbackGeneration++;
    for (const source of this.activeSources) {
      try {
        source.onended = null;
        source.stop(0);
        source.disconnect();
      } catch {
        // Source may already be stopped.
      }
    }
    this.activeSources.clear();
    this.nextStartTimeSec = 0;
    this.lipSync.clear();
    return Number((performance.now() - t0).toFixed(2));
  }

  /**
   * Measure honest barge-in latency: from real user speech onset (`onsetMs`) until
   * the output AnalyserNode RMS actually drops below `0.003` after stopping output sources.
   */
  public measureOutputSilenceMs(
    onsetMs: number,
    options: { threshold?: number; timeoutMs?: number } = {}
  ): Promise<BargeInMeasurement> {
    if (!this.isOutputContextRunning()) {
      return Promise.resolve({ bargeInMs: null, method: "audio-context-inactive" });
    }

    const threshold = options.threshold ?? BARGE_IN_SILENCE_RMS;
    const timeoutMs = options.timeoutMs ?? 600;
    const pollStartMs = performance.now();

    return new Promise((resolve) => {
      const check = () => {
        const nowMs = performance.now();
        if (this.getOutputRms() < threshold) {
          resolve({
            bargeInMs: Number((nowMs - onsetMs).toFixed(2)),
            method: "analyser-rms",
          });
          return;
        }
        if (nowMs - pollStartMs >= timeoutMs) {
          resolve({ bargeInMs: null, method: "timeout" });
          return;
        }
        window.setTimeout(check, 4);
      };
      // Wait one short audio render interval so the AnalyserNode reflects post-stop silence.
      window.setTimeout(check, 4);
    });
  }

  /**
   * Decode an audio file/ArrayBuffer (WAV/MP3/OGG) to mono 16 kHz Float32 PCM,
   * with a pure-JS PCM WAV fallback if decodeAudioData is unavailable.
   */
  public async decodeAndResampleTo16k(arrayBuffer: ArrayBuffer): Promise<Float32Array> {
    const ctx = this.ensureContext();
    if (ctx && typeof ctx.decodeAudioData === "function") {
      try {
        const copy = arrayBuffer.slice(0);
        const audioBuffer = await ctx.decodeAudioData(copy);
        const channels = audioBuffer.numberOfChannels;
        const len = audioBuffer.length;
        const mono = new Float32Array(len);
        for (let c = 0; c < channels; c++) {
          const ch = audioBuffer.getChannelData(c);
          for (let i = 0; i < len; i++) {
            mono[i] += ch[i] / channels;
          }
        }
        return resampleToRate(mono, audioBuffer.sampleRate, LIPSYNC_SAMPLE_RATE);
      } catch {
        // Fall through to manual WAV parser.
      }
    }
    return parsePcmWavToFloat16k(arrayBuffer);
  }

  public isMicRunning(): boolean {
    return this.micActive;
  }

  /**
   * Start microphone capture with echo cancellation, downsampling to 16 kHz PCM16,
   * and RMS VAD speech-onset timestamp reporting.
   */
  public async startMic(options: {
    onPcm16kChunk?: (pcm16: Int16Array, pcmFloat: Float32Array, rms: number) => void;
    onVadSpeechStart?: (onsetMs: number) => void;
    vadThreshold?: number;
  }): Promise<void> {
    if (this.micActive) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone API (getUserMedia) unavailable in this browser context.");
    }

    const ctx = this.ensureContext();
    if (!ctx) throw new Error("WebAudio AudioContext unavailable.");

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });

    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(2048, 1, 1);
    const inputRate = ctx.sampleRate;
    const threshold = options.vadThreshold ?? 0.045;
    this.vadEnergyAboveCount = 0;
    let firstAboveMs = 0;

    processor.onaudioprocess = (event) => {
      if (!this.micActive) return;
      const input = event.inputBuffer.getChannelData(0);

      let sumSq = 0;
      for (let i = 0; i < input.length; i++) {
        sumSq += input[i] * input[i];
      }
      const rms = Math.sqrt(sumSq / input.length);
      if (rms >= threshold) {
        if (this.vadEnergyAboveCount === 0) {
          firstAboveMs = performance.now();
        }
        this.vadEnergyAboveCount++;
        if (this.vadEnergyAboveCount === 2) {
          options.onVadSpeechStart?.(firstAboveMs);
        }
      } else {
        this.vadEnergyAboveCount = 0;
      }

      if (options.onPcm16kChunk) {
        const resampled = resampleToRate(input, inputRate, LIPSYNC_SAMPLE_RATE);
        const pcm16 = floatToInt16(resampled);
        options.onPcm16kChunk(pcm16, resampled, rms);
      }
    };

    source.connect(processor);
    // Route through zero-gain node so ScriptProcessor fires without mic monitoring feedback.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    processor.connect(mute);
    mute.connect(ctx.destination);

    this.micStream = stream;
    this.micSource = source;
    this.micProcessor = processor;
    this.micActive = true;
  }

  public stopMic(): void {
    this.micActive = false;
    this.vadEnergyAboveCount = 0;
    if (this.micProcessor) {
      this.micProcessor.onaudioprocess = null;
      this.micProcessor.disconnect();
      this.micProcessor = null;
    }
    if (this.micSource) {
      this.micSource.disconnect();
      this.micSource = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) {
        track.stop();
      }
      this.micStream = null;
    }
  }

  public dispose(): void {
    this.stopMic();
    this.stopAll();
    if (this.outputGain) {
      this.outputGain.disconnect();
      this.outputGain = null;
    }
    if (this.outputAnalyser) {
      this.outputAnalyser.disconnect();
      this.outputAnalyser = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }
}

export function resampleToRate(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || input.length === 0) return input.slice();
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[Math.min(idx, input.length - 1)];
    const s1 = input[Math.min(idx + 1, input.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function floatToInt16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    out[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
  }
  return out;
}

export function int16Base64ToFloat(base64: string): Float32Array {
  const binStr = atob(base64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  const view = new DataView(bytes.buffer);
  const sampleCount = Math.floor(bytes.byteLength / 2);
  const floatBuf = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    floatBuf[i] = view.getInt16(i * 2, true) / 32768;
  }
  return floatBuf;
}

export function int16Base64ToFloat16k(base64: string, sourceSampleRate = 24000): Float32Array {
  return resampleToRate(int16Base64ToFloat(base64), sourceSampleRate, LIPSYNC_SAMPLE_RATE);
}

export function parsePcmWavToFloat16k(arrayBuffer: ArrayBuffer): Float32Array {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 44) {
    throw new Error("Invalid WAV: file too short");
  }
  const riff = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
  if (riff !== "RIFF") {
    throw new Error("Invalid WAV: missing RIFF header");
  }
  let offset = 12;
  let numChannels = 1;
  let sampleRate = LIPSYNC_SAMPLE_RATE;
  let bitsPerSample = 16;
  let audioFormat = 1;
  let dataOffset = -1;
  let dataLength = 0;

  while (offset + 8 <= view.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === "fmt " && size >= 16 && body + 16 <= view.byteLength) {
      audioFormat = view.getUint16(body, true);
      numChannels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
    } else if (id === "data") {
      dataOffset = body;
      dataLength = Math.min(size, view.byteLength - body);
      break;
    }
    offset = body + size + (size % 2);
  }

  if (dataOffset < 0 || dataLength <= 0) {
    throw new Error("Invalid WAV: missing data chunk");
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameCount = Math.floor(dataLength / (bytesPerSample * numChannels));
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let acc = 0;
    for (let c = 0; c < numChannels; c++) {
      const pos = dataOffset + (i * numChannels + c) * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        acc += view.getFloat32(pos, true);
      } else if (bitsPerSample === 16) {
        acc += view.getInt16(pos, true) / 32768;
      } else if (bitsPerSample === 8) {
        acc += (view.getUint8(pos) - 128) / 128;
      }
    }
    mono[i] = acc / numChannels;
  }

  return resampleToRate(mono, sampleRate, LIPSYNC_SAMPLE_RATE);
}

/**
 * Deterministic speech-like 16 kHz PCM generator for MockVoiceProvider.
 * Synthesizes syllable-paced vowel/consonant formant energy so WebAudio playback
 * and Wav2ArkitLipSync produce realistic jaw/lip motion without external TTS servers.
 */
export function synthesizeSpeechLikePcm(text: string, sampleRate = LIPSYNC_SAMPLE_RATE): Float32Array {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const totalSyllables = Math.max(
    4,
    words.reduce((acc, w) => acc + Math.max(1, Math.ceil(w.length / 3)), 0)
  );
  const syllableSec = 0.145;
  const durationSec = Math.min(9.5, Math.max(1.2, totalSyllables * syllableSec + words.length * 0.04));
  const totalSamples = Math.floor(durationSec * sampleRate);
  const pcm = new Float32Array(totalSamples);

  let seed = 1337;
  for (let i = 0; i < text.length; i++) {
    seed = (seed * 31 + text.charCodeAt(i)) >>> 0;
  }
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };

  let phase = 0;
  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const sylPos = (t / syllableSec) % 1;
    const sylIdx = Math.floor(t / syllableSec);

    // Pause rhythm across clauses.
    const isPause = sylIdx % 7 === 6 && sylPos > 0.2;
    if (isPause) {
      pcm[i] = 0;
      continue;
    }

    const env = Math.sin(Math.min(1, sylPos * 1.15) * Math.PI) ** 0.7;
    const f0 = 132 + Math.sin(t * 2.7 + (seed % 7)) * 18 - (t / durationSec) * 14;
    phase += (2 * Math.PI * f0) / sampleRate;

    const vowelKind = (sylIdx + seed) % 4;
    const f1Weight = vowelKind === 0 ? 0.55 : vowelKind === 1 ? 0.42 : 0.28;
    const f2Weight = vowelKind === 2 ? 0.46 : vowelKind === 1 ? 0.34 : 0.22;
    const f3Weight = vowelKind === 3 ? 0.28 : 0.14;

    const voiced =
      Math.sin(phase) * 0.25 +
      Math.sin(phase * 3) * f1Weight * 0.35 +
      Math.sin(phase * 9) * f2Weight * 0.22 +
      Math.sin(phase * 19) * f3Weight * 0.14;

    const burst =
      sylPos < 0.16 && sylIdx % 2 === 0
        ? (rand() * 2 - 1) * 0.16 * (1 - sylPos / 0.16)
        : 0;

    pcm[i] = Math.max(-0.9, Math.min(0.9, (voiced * env + burst) * 0.36));
  }

  return pcm;
}
