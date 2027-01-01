// SPDX-License-Identifier: Apache-2.0
// Shared WebAudio playback, 16 kHz PCM synthesis/resampling, mic capture & energy VAD.
// Feeds exact 16 kHz PCM timestamps into Wav2ArkitLipSync for tight audio-visual sync.

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";

export const LIPSYNC_SAMPLE_RATE = 16000;

export class AudioPipeline {
  private audioCtx: AudioContext | null = null;
  private activeSources = new Set<AudioBufferSourceNode>();
  private nextStartTimeSec = 0;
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
      return this.audioCtx;
    }
    const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) return null;
    try {
      this.audioCtx = new Ctx({ latencyHint: "interactive" });
      if (this.audioCtx.state === "suspended") {
        void this.audioCtx.resume().catch(() => {});
      }
    } catch {
      return null;
    }
    return this.audioCtx;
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
   * Schedule a 16 kHz mono Float32 PCM chunk through WebAudio and Wav2ArkitLipSync.
   * Returns exact scheduled start timestamp in seconds.
   */
  public enqueuePcm16k(pcm16k: Float32Array): number {
    const ctx = this.ensureContext();
    const nowSec = this.getClockSec();
    const lookaheadSec = 0.015;
    const startSec = Math.max(this.nextStartTimeSec, nowSec + lookaheadSec);
    const durationSec = pcm16k.length / LIPSYNC_SAMPLE_RATE;

    // Feed exact 16 kHz PCM and start timestamp straight into Wav2ArkitLipSync.
    this.lipSync.schedulePcm(pcm16k, startSec);

    if (ctx && ctx.state === "running") {
      const buffer = ctx.createBuffer(1, pcm16k.length, LIPSYNC_SAMPLE_RATE);
      const channelCopy = new Float32Array(pcm16k.length);
      channelCopy.set(pcm16k);
      buffer.copyToChannel(channelCopy, 0);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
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
   * Immediately stop all WebAudio playback, clear scheduled lip-sync frames,
   * and return measured stop latency in ms.
   */
  public stopAll(): number {
    const t0 = performance.now();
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

  public isMicRunning(): boolean {
    return this.micActive;
  }

  /**
   * Start microphone capture with echo cancellation, downsampling to 16 kHz PCM16,
   * and simple RMS VAD barge-in callback.
   */
  public async startMic(options: {
    onPcm16kChunk?: (pcm16: Int16Array, pcmFloat: Float32Array) => void;
    onVadSpeechStart?: () => void;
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

    processor.onaudioprocess = (event) => {
      if (!this.micActive) return;
      const input = event.inputBuffer.getChannelData(0);

      let sumSq = 0;
      for (let i = 0; i < input.length; i++) {
        sumSq += input[i] * input[i];
      }
      const rms = Math.sqrt(sumSq / input.length);
      if (rms >= threshold) {
        this.vadEnergyAboveCount++;
        if (this.vadEnergyAboveCount === 2) {
          options.onVadSpeechStart?.();
        }
      } else {
        this.vadEnergyAboveCount = 0;
      }

      if (options.onPcm16kChunk) {
        const resampled = resampleToRate(input, inputRate, LIPSYNC_SAMPLE_RATE);
        const pcm16 = floatToInt16(resampled);
        options.onPcm16kChunk(pcm16, resampled);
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

export function int16Base64ToFloat16k(base64: string, sourceSampleRate = 24000): Float32Array {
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
  return resampleToRate(floatBuf, sourceSampleRate, LIPSYNC_SAMPLE_RATE);
}

/**
 * Deterministic speech-like 16 kHz PCM generator for MockVoiceProvider.
 * Synthesizes syllable-paced vowel/consonant formant energy so WebAudio playback
 * and Wav2ArkitLipSync produce realistic jaw/lip motion without external TTS servers.
 */
export function synthesizeSpeechLikePcm(text: string, sampleRate = LIPSYNC_SAMPLE_RATE): Float32Array {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const totalSyllables = Math.max(4, words.reduce((acc, w) => acc + Math.max(1, Math.ceil(w.length / 3)), 0));
  const syllableSec = 0.145;
  const durationSec = Math.min(9.5, Math.max(1.2, totalSyllables * syllableSec + words.length * 0.04));
  const totalSamples = Math.floor(durationSec * sampleRate);
  const pcm = new Float32Array(totalSamples);

  // Simple deterministic hash seed per utterance.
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

    // Smooth syllable envelope (sharp onset, natural decay).
    const env = Math.sin(Math.min(1, sylPos * 1.15) * Math.PI) ** 0.7;
    // Gentle pitch contour (f0 ~ 128–168 Hz).
    const f0 = 132 + Math.sin(t * 2.7 + (seed % 7)) * 18 - (t / durationSec) * 14;
    phase += (2 * Math.PI * f0) / sampleRate;

    // Select pseudo-vowel formant emphasis per syllable.
    const vowelKind = (sylIdx + seed) % 4;
    const f1Weight = vowelKind === 0 ? 0.55 : vowelKind === 1 ? 0.42 : 0.28;
    const f2Weight = vowelKind === 2 ? 0.46 : vowelKind === 1 ? 0.34 : 0.22;
    const f3Weight = vowelKind === 3 ? 0.28 : 0.14;

    const voiced =
      Math.sin(phase) * 0.25 +
      Math.sin(phase * 3) * f1Weight * 0.35 +
      Math.sin(phase * 9) * f2Weight * 0.22 +
      Math.sin(phase * 19) * f3Weight * 0.14;

    // Occasional unvoiced consonant burst at syllable onset.
    const burst = sylPos < 0.16 && sylIdx % 2 === 0 ? (rand() * 2 - 1) * 0.16 * (1 - sylPos / 0.16) : 0;

    pcm[i] = Math.max(-0.9, Math.min(0.9, (voiced * env + burst) * 0.36));
  }

  return pcm;
}
