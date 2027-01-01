// SPDX-License-Identifier: Apache-2.0
// Audio-to-ARKit-52 lip-sync engine supporting:
//   1. onnxruntime-web WebGPU execution provider ("onnx-webgpu")
//   2. onnxruntime-web WASM fallback ("onnx-wasm")
//   3. Deterministic DSP formant/energy-to-ARKit-52 fallback ("dsp-fallback")
//
// Model contract for wav2arkit_cpu.onnx:
//   input:  "audio_waveform"  float32 [1, samples] at 16 kHz mono
//   output: "blendshapes"     float32 [1, frames, 52] at 30 fps

import * as ort from "onnxruntime-web";
import { ARKIT_52_NAMES, clamp01, createNeutralExpression, type ExpressionMap } from "./arkit";

export type LipsyncEngine = "onnx-webgpu" | "onnx-wasm" | "dsp-fallback";

export interface LipSyncSample {
  expressions: ExpressionMap;
  lipsyncOffsetMs: number;
  engine: LipsyncEngine;
  jawOpen: number;
}

export interface GazeOffset {
  yawDeg: number;
  pitchDeg: number;
}

export interface NeckPoseOverride {
  neck: [number, number, number];
}

interface ScheduledFrame {
  timeSec: number;
  weights: Float32Array; // length 52
  source: LipsyncEngine;
}

const SAMPLE_RATE = 16000;
const FPS = 30;
const FRAME_DURATION_SEC = 1 / FPS;
const HOP_SAMPLES = Math.round(SAMPLE_RATE / FPS); // 533 samples ≈ 33.3 ms

function biquadCoeffsBandpass(fc: number, q: number, fs: number) {
  const omega = (2 * Math.PI * fc) / fs;
  const sin = Math.sin(omega);
  const cos = Math.cos(omega);
  const alpha = sin / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: alpha / a0,
    b1: 0,
    b2: -alpha / a0,
    a1: (-2 * cos) / a0,
    a2: (1 - alpha) / a0,
  };
}

function bandRms(samples: Float32Array, start: number, end: number, fc: number, q: number): number {
  const { b0, b1, b2, a1, a2 } = biquadCoeffsBandpass(fc, q, SAMPLE_RATE);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  let sumSq = 0;
  const len = Math.max(1, end - start);
  for (let i = start; i < end; i++) {
    const x0 = samples[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    sumSq += y0 * y0;
  }
  return Math.sqrt(sumSq / len);
}

/**
 * Deterministic DSP formant/energy-to-ARKit-52 mapper.
 * Runs synchronously in <1 ms per chunk so lip-sync begins immediately with <20 ms offset.
 */
function extractDspFrames(pcm16k: Float32Array): Float32Array[] {
  const frameCount = Math.max(1, Math.ceil(pcm16k.length / HOP_SAMPLES));
  const frames: Float32Array[] = [];
  let prevJaw = 0;
  let prevFunnel = 0;
  let prevSmile = 0;
  let prevClose = 0;

  for (let f = 0; f < frameCount; f++) {
    const start = f * HOP_SAMPLES;
    const end = Math.min(pcm16k.length, start + HOP_SAMPLES);
    const len = Math.max(1, end - start);

    let sumSq = 0;
    let zc = 0;
    let prev = start > 0 ? pcm16k[start - 1] : 0;
    for (let i = start; i < end; i++) {
      const s = pcm16k[i];
      sumSq += s * s;
      if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) zc++;
      prev = s;
    }

    const rms = Math.sqrt(sumSq / len);
    const zcr = zc / len;

    // Formant band proxies:
    //   low (F1 ~ 500 Hz): jaw openness / vowels /a/, /o/
    //   mid (F2 ~ 1450 Hz): lip spread vs rounding /i/, /e/ vs /u/
    //   high (fricatives ~ 3800 Hz): sibilants /s/, /sh/, /f/, lip tension
    const lowRms = bandRms(pcm16k, start, end, 500, 1.4);
    const midRms = bandRms(pcm16k, start, end, 1450, 1.8);
    const highRms = bandRms(pcm16k, start, end, 3800, 2.0);

    const energyNorm = clamp01((rms - 0.012) * 5.2);
    const totalBands = lowRms + midRms + highRms + 1e-6;
    const lowRatio = lowRms / totalBands;
    const midRatio = midRms / totalBands;
    const highRatio = highRms / totalBands;

    const rawJaw = clamp01(energyNorm * (0.35 + lowRatio * 1.15) * (1 - clamp01((zcr - 0.28) * 1.8)));
    const rawFunnel = clamp01(energyNorm * Math.max(0, lowRatio - 0.32) * 1.8);
    const rawSmile = clamp01(energyNorm * Math.max(0, midRatio - 0.26) * 1.6);
    const rawClose = clamp01((1 - energyNorm) * 0.14 + highRatio * energyNorm * 0.28);

    // Light exponential smoothing for natural articulator inertia.
    const jaw = prevJaw * 0.28 + rawJaw * 0.72;
    const funnel = prevFunnel * 0.35 + rawFunnel * 0.65;
    const smile = prevSmile * 0.38 + rawSmile * 0.62;
    const close = prevClose * 0.4 + rawClose * 0.6;
    prevJaw = jaw;
    prevFunnel = funnel;
    prevSmile = smile;
    prevClose = close;

    const weights = new Float32Array(52);
    const set = (name: (typeof ARKIT_52_NAMES)[number], val: number) => {
      const idx = ARKIT_52_NAMES.indexOf(name);
      if (idx >= 0) weights[idx] = clamp01(val);
    };

    const pucker = clamp01(funnel * 0.68);
    const stretch = clamp01(smile * 0.6 + highRatio * energyNorm * 0.42);
    const upperLip = clamp01(jaw * 0.38 + highRatio * energyNorm * 0.32);
    const lowerLip = clamp01(jaw * 0.55);
    const browAccent = clamp01(Math.max(0, energyNorm - 0.35) * 0.42);

    set("jawOpen", jaw);
    set("jawForward", jaw * 0.08 + funnel * 0.12);
    set("mouthClose", close);
    set("mouthFunnel", funnel);
    set("mouthPucker", pucker);
    set("mouthSmileLeft", smile * 0.65 + 0.04);
    set("mouthSmileRight", smile * 0.65 + 0.04);
    set("mouthStretchLeft", stretch * 0.5);
    set("mouthStretchRight", stretch * 0.5);
    set("mouthUpperUpLeft", upperLip);
    set("mouthUpperUpRight", upperLip);
    set("mouthLowerDownLeft", lowerLip);
    set("mouthLowerDownRight", lowerLip);
    set("mouthRollUpper", close * 0.35);
    set("mouthRollLower", close * 0.4 + funnel * 0.15);
    set("mouthShrugUpper", highRatio * energyNorm * 0.25);
    set("mouthShrugLower", energyNorm * 0.18);
    set("cheekSquintLeft", smile * 0.28);
    set("cheekSquintRight", smile * 0.28);
    set("browInnerUp", browAccent * 0.75);
    set("browOuterUpLeft", browAccent * 0.45);
    set("browOuterUpRight", browAccent * 0.45);

    frames.push(weights);
  }

  return frames;
}

export class Wav2ArkitLipSync {
  private session: ort.InferenceSession | null = null;
  private activeEngine: LipsyncEngine = "dsp-fallback";
  private isLoadingModel = false;
  private modelStatusMessage = "DSP formant fallback active";
  private readonly scheduled: ScheduledFrame[] = [];
  private readonly smoothed: ExpressionMap = createNeutralExpression();
  private lastOffsetMs = 0;
  private lastJawOpen = 0;
  private lastSpeechActivitySec = -10;

  // Procedural blink & idle state
  private nextBlinkAtSec = 2.4;
  private blinkStartSec = -10;
  private isDoubleBlink = false;
  private readonly startClockSec = performance.now() / 1000;
  private onEngineChange?: (engine: LipsyncEngine, status: string) => void;

  constructor(onEngineChange?: (engine: LipsyncEngine, status: string) => void) {
    this.onEngineChange = onEngineChange;
  }

  public getEngine(): LipsyncEngine {
    return this.activeEngine;
  }

  public getStatusMessage(): string {
    return this.modelStatusMessage;
  }

  public getLastOffsetMs(): number {
    return this.lastOffsetMs;
  }

  public isModelLoading(): boolean {
    return this.isLoadingModel;
  }

  /**
   * Load wav2arkit_cpu.onnx with WebGPU execution provider first and automatic WASM fallback.
   * Keeps DSP fallback running throughout download and on failure.
   */
  public async loadOnnxModel(modelUrl: string): Promise<LipsyncEngine> {
    if (this.isLoadingModel) return this.activeEngine;
    this.isLoadingModel = true;
    this.notify("dsp-fallback", `Loading ONNX lip-sync model from ${modelUrl}...`);

    try {
      // Load external WASM binaries from configurable path (R2 or CDN) so Worker assets stay <25 MiB.
      ort.env.wasm.wasmPaths =
        (import.meta.env.VITE_ORT_WASM_PATHS as string | undefined)?.trim() ||
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      // Enable multi-threaded WASM when COOP/COEP isolation is active.
      ort.env.wasm.numThreads =
        typeof crossOriginIsolated !== "undefined" && crossOriginIsolated
          ? Math.min(4, navigator.hardwareConcurrency || 2)
          : 1;

      const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
      const providersToTry: Array<{ ep: "webgpu" | "wasm"; label: LipsyncEngine }> = [];
      if (hasWebGpu) {
        providersToTry.push({ ep: "webgpu", label: "onnx-webgpu" });
      }
      providersToTry.push({ ep: "wasm", label: "onnx-wasm" });

      let lastErr: unknown = null;
      for (const candidate of providersToTry) {
        try {
          const session = await ort.InferenceSession.create(modelUrl, {
            executionProviders: [candidate.ep],
            graphOptimizationLevel: "all",
          });
          this.session = session;
          this.activeEngine = candidate.label;
          this.isLoadingModel = false;
          this.notify(
            candidate.label,
            `wav2arkit_cpu.onnx ready (${candidate.label === "onnx-webgpu" ? "WebGPU" : "WASM"})`
          );
          return candidate.label;
        } catch (err) {
          lastErr = err;
        }
      }

      throw lastErr ?? new Error("No ONNX execution provider succeeded");
    } catch (err) {
      this.session = null;
      this.activeEngine = "dsp-fallback";
      this.isLoadingModel = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.notify("dsp-fallback", `DSP fallback active (ONNX unavailable: ${msg})`);
      return "dsp-fallback";
    }
  }

  /**
   * Schedule a 16 kHz mono PCM chunk aligned to playbackStartAudioTimeSec.
   * Immediately inserts DSP frames so playback never lags, then upgrades pending
   * future frames with ONNX wav2arkit outputs if an ONNX session is loaded.
   */
  public schedulePcm(pcm16k: Float32Array, playbackStartAudioTimeSec: number): void {
    if (pcm16k.length === 0) return;

    const dspFrames = extractDspFrames(pcm16k);
    for (let i = 0; i < dspFrames.length; i++) {
      this.scheduled.push({
        timeSec: playbackStartAudioTimeSec + i * FRAME_DURATION_SEC,
        weights: dspFrames[i],
        source: "dsp-fallback",
      });
    }
    this.lastSpeechActivitySec = Math.max(
      this.lastSpeechActivitySec,
      playbackStartAudioTimeSec + pcm16k.length / SAMPLE_RATE
    );

    if (this.scheduled.length > 900) {
      this.scheduled.splice(0, this.scheduled.length - 900);
    }

    if (this.session) {
      void this.upgradeWithOnnx(pcm16k, playbackStartAudioTimeSec);
    }
  }

  private async upgradeWithOnnx(
    pcm16k: Float32Array,
    playbackStartAudioTimeSec: number
  ): Promise<void> {
    if (!this.session) return;
    try {
      const inputName = this.session.inputNames.includes("audio_waveform")
        ? "audio_waveform"
        : this.session.inputNames[0];
      const outputName = this.session.outputNames.includes("blendshapes")
        ? "blendshapes"
        : this.session.outputNames[0];

      const inputTensor = new ort.Tensor("float32", pcm16k, [1, pcm16k.length]);
      const outputs = await this.session.run({ [inputName]: inputTensor });
      const blendshapesTensor = outputs[outputName];
      if (!blendshapesTensor) return;

      const data = blendshapesTensor.data as Float32Array;
      const dims = blendshapesTensor.dims; // [1, frames, 52]
      const frameCount = dims.length === 3 ? dims[1] : Math.floor(data.length / 52);
      const stride = dims.length === 3 ? dims[2] : 52;
      const count = Math.min(frameCount, Math.ceil(pcm16k.length / HOP_SAMPLES));

      const windowStart = playbackStartAudioTimeSec - FRAME_DURATION_SEC * 0.5;
      const windowEnd = playbackStartAudioTimeSec + count * FRAME_DURATION_SEC + FRAME_DURATION_SEC;

      // Replace existing DSP frames inside this chunk window.
      let writeIdx = 0;
      for (let i = 0; i < this.scheduled.length; i++) {
        const item = this.scheduled[i];
        if (item.timeSec < windowStart || item.timeSec > windowEnd) {
          this.scheduled[writeIdx++] = item;
        }
      }
      this.scheduled.length = writeIdx;

      for (let f = 0; f < count; f++) {
        const weights = new Float32Array(52);
        const offset = f * stride;
        for (let b = 0; b < 52 && b < stride; b++) {
          weights[b] = clamp01(data[offset + b]);
        }
        this.scheduled.push({
          timeSec: playbackStartAudioTimeSec + f * FRAME_DURATION_SEC,
          weights,
          source: this.activeEngine,
        });
      }
      this.scheduled.sort((a, b) => a.timeSec - b.timeSec);
    } catch {
      // Keep DSP fallback frames undisturbed on transient inference failure.
    }
  }

  /**
   * Immediately drop queued audio-driven frames and snap mouth weights to neutral (barge-in).
   */
  public clear(): void {
    this.scheduled.length = 0;
    this.lastOffsetMs = 0;
    this.lastJawOpen = 0;
    for (const name of ARKIT_52_NAMES) {
      if (!name.startsWith("eyeBlink") && !name.startsWith("eyeLook")) {
        this.smoothed[name] = 0;
      }
    }
  }

  /**
   * Alias for clear() to reset lip-sync state on barge-in interrupts.
   */
  public reset(): void {
    this.clear();
  }

  /**
   * Sample current ARKit-52 expression map against the active audio playback clock.
   * Returns exact lipsyncOffsetMs = (nowAudioTimeSec - matchedFrame.timeSec) * 1000.
   */
  public sample(nowAudioTimeSec: number): LipSyncSample {
    const wallSec = performance.now() / 1000 - this.startClockSec;

    // Drop stale frames well behind the playback head.
    const pruneBefore = nowAudioTimeSec - FRAME_DURATION_SEC * 2;
    while (this.scheduled.length > 0 && this.scheduled[0].timeSec < pruneBefore) {
      this.scheduled.shift();
    }

    // Pick closest scheduled frame within the active playback window.
    let activeFrame: ScheduledFrame | null = null;
    let bestDeltaSec = Infinity;
    for (let i = 0; i < this.scheduled.length; i++) {
      const candidate = this.scheduled[i];
      const deltaSec = nowAudioTimeSec - candidate.timeSec;
      const absDelta = Math.abs(deltaSec);
      if (absDelta < bestDeltaSec) {
        bestDeltaSec = absDelta;
        activeFrame = candidate;
      }
      if (candidate.timeSec > nowAudioTimeSec + FRAME_DURATION_SEC) {
        break;
      }
    }

    let offsetMs = 0;
    let frameEngine: LipsyncEngine = this.activeEngine;

    if (activeFrame && bestDeltaSec <= 0.12) {
      offsetMs = Number(((nowAudioTimeSec - activeFrame.timeSec) * 1000).toFixed(2));
      frameEngine = activeFrame.source;
      for (let i = 0; i < 52; i++) {
        const name = ARKIT_52_NAMES[i];
        const target = activeFrame.weights[i];
        this.smoothed[name] = this.smoothed[name] * 0.25 + target * 0.75;
      }
    } else {
      // Smoothly relax mouth back to calm idle smile.
      for (let i = 0; i < 52; i++) {
        const name = ARKIT_52_NAMES[i];
        if (name === "mouthSmileLeft" || name === "mouthSmileRight") {
          this.smoothed[name] = this.smoothed[name] * 0.85 + 0.06 * 0.15;
        } else if (!name.startsWith("eyeBlink")) {
          this.smoothed[name] = this.smoothed[name] * 0.72;
        }
      }
    }

    // Subtle procedural eye blinks (occasional natural double blink).
    const blinkValue = this.computeBlink(wallSec);
    this.smoothed.eyeBlinkLeft = blinkValue;
    this.smoothed.eyeBlinkRight = blinkValue;

    // Subtle idle breathing / brow micro-expression.
    const idleBreath = Math.sin(wallSec * 1.15) * 0.5 + 0.5;
    if (!activeFrame || bestDeltaSec > 0.12) {
      this.smoothed.browInnerUp = Math.max(this.smoothed.browInnerUp, idleBreath * 0.04);
    }

    this.lastOffsetMs = offsetMs;
    this.lastJawOpen = clamp01(this.smoothed.jawOpen ?? 0);

    return {
      expressions: { ...this.smoothed },
      lipsyncOffsetMs: offsetMs,
      engine: frameEngine,
      jawOpen: this.lastJawOpen,
    };
  }

  /**
   * Subtle procedural gaze drift for @myned-ai/gsplat-flame-avatar-renderer getGazeOffset.
   */
  public getGazeOffset(): GazeOffset {
    const t = performance.now() / 1000 - this.startClockSec;
    const isSpeaking = this.scheduled.length > 0;
    const ampYaw = isSpeaking ? 2.1 : 3.2;
    const ampPitch = isSpeaking ? 1.4 : 1.9;
    return {
      yawDeg: Math.sin(t * 0.43) * ampYaw + Math.sin(t * 1.17) * 0.65,
      pitchDeg: Math.cos(t * 0.31) * ampPitch + Math.sin(t * 0.89) * 0.45,
    };
  }

  /**
   * Subtle idle head/neck motion for @myned-ai/gsplat-flame-avatar-renderer getNeckPose.
   */
  public getNeckPose(): NeckPoseOverride {
    const t = performance.now() / 1000 - this.startClockSec;
    const speakingBoost = this.scheduled.length > 0 ? 1.45 : 1.0;
    const pitch = (Math.sin(t * 0.7) * 0.018 + this.lastJawOpen * 0.025) * speakingBoost;
    const yaw = Math.sin(t * 0.42) * 0.03 * speakingBoost;
    const roll = Math.sin(t * 0.29) * 0.014;
    return {
      neck: [pitch, yaw, roll],
    };
  }

  private computeBlink(wallSec: number): number {
    if (wallSec >= this.nextBlinkAtSec) {
      this.blinkStartSec = wallSec;
      this.isDoubleBlink = Math.random() < 0.22;
      this.nextBlinkAtSec = wallSec + 2.6 + Math.random() * 3.4;
    }

    const elapsed = wallSec - this.blinkStartSec;
    if (elapsed >= 0 && elapsed < 0.16) {
      return Math.sin((elapsed / 0.16) * Math.PI);
    }
    if (this.isDoubleBlink && elapsed >= 0.22 && elapsed < 0.36) {
      return Math.sin(((elapsed - 0.22) / 0.14) * Math.PI);
    }
    return 0;
  }

  private notify(engine: LipsyncEngine, status: string): void {
    this.modelStatusMessage = status;
    this.onEngineChange?.(engine, status);
  }
}
