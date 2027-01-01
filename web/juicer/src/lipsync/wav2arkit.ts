// SPDX-License-Identifier: Apache-2.0
// Audio-to-ARKit-52 lip-sync engine supporting:
//   1. onnxruntime-web WebGPU execution provider ("onnx-webgpu")
//   2. onnxruntime-web WASM fallback ("onnx-wasm")
//   3. Upgraded multi-band formant/spectral DSP fallback ("dsp-fallback")
//
// Model contract for wav2arkit_q4.onnx (quantized myned-ai/wav2arkit_cpu, 58.69 MB):
//   input:  "audio_waveform"  float32 [1, samples] at 16 kHz mono
//   output: "blendshapes"     float32 [1, frames, 52] at 30 fps

import * as ort from "onnxruntime-web";
import type { ChatState } from "../metrics";
import { ARKIT_52_NAMES, clamp01, createNeutralExpression, type ExpressionMap } from "./arkit";
import { DSP_FPS, DSP_HOP_SAMPLES, DSP_SAMPLE_RATE, DspVisemeExtractor } from "./dspViseme";
import {
  ExpressionController,
  type GazeOffset,
  type NeckPoseOverride,
} from "./expressions";
import { VisemeSmoother, postProcessVisemeSequence } from "./visemeProcessor";

export type { GazeOffset, NeckPoseOverride } from "./expressions";
export type LipsyncEngine = "onnx-webgpu" | "onnx-wasm" | "dsp-fallback";

export const DEFAULT_WAV2ARKIT_MODEL_URL = "/api/assets/wav2arkit_q4.onnx";
export const MODEL_CACHE_NAME = "sparklive-models-v1";

export interface LipSyncSample {
  expressions: ExpressionMap;
  lipsyncOffsetMs: number; // Internal frame scheduler jitter (NOT perceptual A/V offset)
  schedulerJitterMs: number;
  engine: LipsyncEngine;
  jawOpen: number;
  lastInferenceMs: number;
}

interface ScheduledFrame {
  timeSec: number;
  weights: Float32Array; // length 52
  source: LipsyncEngine;
}

const FRAME_DURATION_SEC = 1 / DSP_FPS;

export function resolveOnnxModelUrl(): string {
  const params = new URLSearchParams(window.location.search);
  const queryUrl = params.get("onnx")?.trim();
  if (queryUrl) return queryUrl;

  const envUrl = (import.meta.env.VITE_WAV2ARKIT_MODEL_URL as string | undefined)?.trim();
  if (envUrl) return envUrl;

  return DEFAULT_WAV2ARKIT_MODEL_URL;
}

export function isWeakDevice(): boolean {
  const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof mem === "number" && mem > 0 && mem <= 2;
}

export function shouldAutoLoadOnnx(): boolean {
  const params = new URLSearchParams(window.location.search);
  const override = params.get("lipsync")?.toLowerCase();
  if (override === "dsp") return false;
  if (override === "onnx" || params.has("onnx")) return true;
  if (isWeakDevice()) return false;
  return true;
}

async function fetchModelBytesWithCache(
  modelUrl: string
): Promise<{ bytes: Uint8Array; cacheHit: boolean }> {
  const canUseCache = typeof caches !== "undefined" && typeof caches.open === "function";
  if (canUseCache) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(modelUrl);
      if (cached && cached.ok) {
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 0) {
          return { bytes: new Uint8Array(buf), cacheHit: true };
        }
      }
    } catch {
      // Cache read failure is non-fatal; fall back to network fetch.
    }
  }

  const resp = await fetch(modelUrl, { method: "GET" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${modelUrl}`);
  }
  const contentType = resp.headers.get("Content-Type") ?? "";
  if (contentType.includes("text/html")) {
    throw new Error(`Unexpected HTML response for ${modelUrl}`);
  }

  if (canUseCache) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      void cache.put(modelUrl, resp.clone()).catch(() => {
        // Ignore quota / opaque errors gracefully.
      });
    } catch {
      // Ignore cache open errors.
    }
  }

  const buf = await resp.arrayBuffer();
  return { bytes: new Uint8Array(buf), cacheHit: false };
}

export class Wav2ArkitLipSync {
  private session: ort.InferenceSession | null = null;
  private activeEngine: LipsyncEngine = "dsp-fallback";
  private isLoadingModel = false;
  private modelStatusMessage = "DSP multi-band fallback active";
  private modelCacheHit = false;
  private lastInferenceMs = 0;

  private readonly dsp = new DspVisemeExtractor();
  private readonly smoother = new VisemeSmoother();
  private readonly expressionsCtrl = new ExpressionController();

  private readonly scheduled: ScheduledFrame[] = [];
  private readonly currentMap: ExpressionMap = createNeutralExpression();
  private lastTailFrame: Float32Array | null = null;
  private lastOffsetMs = 0;
  private lastAudioClockSec = 0;
  private inferenceQueue: Promise<void> = Promise.resolve();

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

  public getLastInferenceMs(): number {
    return this.lastInferenceMs;
  }

  public wasCacheHit(): boolean {
    return this.modelCacheHit;
  }

  public isModelLoading(): boolean {
    return this.isLoadingModel;
  }

  public setChatState(state: ChatState): void {
    this.expressionsCtrl.setChatState(state);
  }

  /**
   * Feed streaming Grok Voice transcript delta text to bias DSP fallback phoneme classes
   * and trigger sustained eyebrow lift on questions ("?").
   */
  public feedTranscriptHint(text: string): void {
    const hasQuestion = this.dsp.feedTranscriptHint(text);
    if (hasQuestion) {
      const wallSec = performance.now() / 1000 - this.startClockSec;
      this.expressionsCtrl.notifyQuestion(wallSec);
    }
  }

  /**
   * Load wav2arkit_q4.onnx with Cache API persistence ("sparklive-models-v1"),
   * WebGPU execution provider first, and automatic WASM fallback.
   */
  public async loadOnnxModel(modelUrl: string = resolveOnnxModelUrl()): Promise<LipsyncEngine> {
    if (this.session) return this.activeEngine;
    if (this.isLoadingModel) return this.activeEngine;
    this.isLoadingModel = true;
    this.notify("dsp-fallback", `Loading ONNX lip-sync model (${modelUrl})...`);

    try {
      const { bytes, cacheHit } = await fetchModelBytesWithCache(modelUrl);
      this.modelCacheHit = cacheHit;

      // Load external WASM binaries from CDN so Worker static assets stay <25 MiB.
      ort.env.wasm.wasmPaths =
        (import.meta.env.VITE_ORT_WASM_PATHS as string | undefined)?.trim() ||
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      // Multi-threaded WASM (1..4 threads) when COOP/COEP crossOriginIsolated is active.
      ort.env.wasm.numThreads =
        typeof crossOriginIsolated !== "undefined" && crossOriginIsolated
          ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2))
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
          const session = await ort.InferenceSession.create(bytes, {
            executionProviders: [candidate.ep],
            graphOptimizationLevel: "all",
          });
          this.session = session;
          this.activeEngine = candidate.label;
          this.isLoadingModel = false;
          const epLabel = candidate.label === "onnx-webgpu" ? "WebGPU" : `WASM/${ort.env.wasm.numThreads}t`;
          const cacheLabel = cacheHit ? "cache hit" : "cached";
          this.notify(candidate.label, `wav2arkit_q4.onnx ready (${epLabel}, ${cacheLabel})`);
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
   * Immediately inserts post-processed DSP frames so mouth motion starts with minimal jitter,
   * then upgrades pending future frames with post-processed ONNX wav2arkit outputs when loaded.
   */
  public schedulePcm(pcm16k: Float32Array, playbackStartAudioTimeSec: number): void {
    if (pcm16k.length === 0) return;

    const wallSec = performance.now() / 1000 - this.startClockSec;
    const analysis = this.dsp.extract(pcm16k);
    const processedDsp = postProcessVisemeSequence(analysis.frames, this.lastTailFrame);
    if (processedDsp.length > 0) {
      this.lastTailFrame = processedDsp[processedDsp.length - 1];
    }

    for (let i = 0; i < processedDsp.length; i++) {
      this.scheduled.push({
        timeSec: playbackStartAudioTimeSec + i * FRAME_DURATION_SEC,
        weights: processedDsp[i],
        source: "dsp-fallback",
      });
    }

    // Drive organic head nods & eyebrow lifts from detected speech stress peaks.
    for (const peak of analysis.stressPeaks) {
      const leadMs = Math.max(0, (playbackStartAudioTimeSec - this.lastAudioClockSec) * 1000);
      if (leadMs < 450) {
        this.expressionsCtrl.notifySpeechStress(wallSec + peak.frameIndex * FRAME_DURATION_SEC, peak.strength);
      }
    }

    if (this.scheduled.length > 900) {
      this.scheduled.splice(0, this.scheduled.length - 900);
    }

    if (this.session) {
      // Serialize async inference chunks to avoid overlapping WebGPU/WASM executions.
      const chunkCopy = pcm16k.slice();
      this.inferenceQueue = this.inferenceQueue
        .then(() => this.upgradeWithOnnx(chunkCopy, playbackStartAudioTimeSec))
        .catch(() => {});
    }
  }

  private async upgradeWithOnnx(
    pcm16k: Float32Array,
    playbackStartAudioTimeSec: number
  ): Promise<void> {
    const session = this.session;
    if (!session) return;

    const inputName = session.inputNames.includes("audio_waveform")
      ? "audio_waveform"
      : session.inputNames[0];
    const outputName = session.outputNames.includes("blendshapes")
      ? "blendshapes"
      : session.outputNames[0];

    const inputTensor = new ort.Tensor("float32", pcm16k, [1, pcm16k.length]);
    let blendshapesTensor: ort.Tensor | undefined;
    const t0 = performance.now();
    try {
      const outputs = await session.run({ [inputName]: inputTensor });
      blendshapesTensor = outputs[outputName];
      this.lastInferenceMs = Number((performance.now() - t0).toFixed(2));
      if (!blendshapesTensor) return;

      const data = blendshapesTensor.data as Float32Array;
      const dims = blendshapesTensor.dims; // [1, frames, 52]
      const frameCount = dims.length === 3 ? dims[1] : Math.floor(data.length / 52);
      const stride = dims.length === 3 ? dims[2] : 52;
      const count = Math.min(frameCount, Math.ceil(pcm16k.length / DSP_HOP_SAMPLES));
      if (count <= 0) return;

      const rawFrames: Float32Array[] = new Array(count);
      for (let f = 0; f < count; f++) {
        const weights = new Float32Array(52);
        const offset = f * stride;
        for (let b = 0; b < 52 && b < stride; b++) {
          weights[b] = clamp01(data[offset + b]);
        }
        rawFrames[f] = weights;
      }

      // Apply the exact same viseme post-processor, coupling, and coarticulation to ONNX output.
      const processedFrames = postProcessVisemeSequence(rawFrames, this.lastTailFrame);
      if (processedFrames.length > 0) {
        this.lastTailFrame = processedFrames[processedFrames.length - 1];
      }

      const windowStart = Math.max(
        this.lastAudioClockSec - FRAME_DURATION_SEC * 0.5,
        playbackStartAudioTimeSec - FRAME_DURATION_SEC * 0.5
      );
      const windowEnd = playbackStartAudioTimeSec + count * FRAME_DURATION_SEC + FRAME_DURATION_SEC;

      // Replace existing DSP frames inside this still-future chunk window.
      let writeIdx = 0;
      for (let i = 0; i < this.scheduled.length; i++) {
        const item = this.scheduled[i];
        if (item.timeSec < windowStart || item.timeSec > windowEnd) {
          this.scheduled[writeIdx++] = item;
        }
      }
      this.scheduled.length = writeIdx;

      for (let f = 0; f < processedFrames.length; f++) {
        const frameTimeSec = playbackStartAudioTimeSec + f * FRAME_DURATION_SEC;
        if (frameTimeSec < this.lastAudioClockSec - FRAME_DURATION_SEC) continue;
        this.scheduled.push({
          timeSec: frameTimeSec,
          weights: processedFrames[f],
          source: this.activeEngine,
        });
      }
      this.scheduled.sort((a, b) => a.timeSec - b.timeSec);
    } catch {
      // Keep DSP fallback frames undisturbed on transient inference failure.
    } finally {
      (inputTensor as { dispose?: () => void }).dispose?.();
      (blendshapesTensor as { dispose?: () => void } | undefined)?.dispose?.();
    }
  }

  /**
   * Immediately drop queued audio-driven frames and reset mouth weights (barge-in).
   * Preserves natural eye blinks, gaze, and idle breathing.
   */
  public clear(): void {
    this.scheduled.length = 0;
    this.lastTailFrame = null;
    this.lastOffsetMs = 0;
    this.dsp.reset();
    this.smoother.reset();
    for (const name of ARKIT_52_NAMES) {
      if (!name.startsWith("eyeBlink") && !name.startsWith("eyeLook")) {
        this.currentMap[name] = 0;
      }
    }
  }

  public reset(): void {
    this.clear();
  }

  /**
   * Sample current ARKit-52 expression map against the active audio playback clock.
   * `schedulerJitterMs` measures internal audio-clock vs scheduled-frame alignment only
   * (NOT physical/perceptual A/V sync offset).
   */
  public sample(nowAudioTimeSec: number): LipSyncSample {
    const wallSec = performance.now() / 1000 - this.startClockSec;
    this.lastAudioClockSec = nowAudioTimeSec;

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
      const deltaSec = Math.abs(nowAudioTimeSec - candidate.timeSec);
      if (deltaSec < bestDeltaSec) {
        bestDeltaSec = deltaSec;
        activeFrame = candidate;
      }
      if (candidate.timeSec > nowAudioTimeSec + FRAME_DURATION_SEC) {
        break;
      }
    }

    const isSpeaking = Boolean(activeFrame && bestDeltaSec <= 0.12);
    let schedulerJitterMs = 0;
    let frameEngine: LipsyncEngine = this.activeEngine;

    const smoothedWeights = isSpeaking && activeFrame
      ? this.smoother.step(activeFrame.weights, wallSec)
      : this.smoother.relax(wallSec);

    if (isSpeaking && activeFrame) {
      schedulerJitterMs = Number(((nowAudioTimeSec - activeFrame.timeSec) * 1000).toFixed(2));
      frameEngine = activeFrame.source;
    }

    for (let i = 0; i < 52; i++) {
      this.currentMap[ARKIT_52_NAMES[i]] = smoothedWeights[i];
    }

    const jawOpen = clamp01(this.currentMap.jawOpen ?? 0);

    // Blend natural blinks, saccades, brows, listening smile, nods, and breathing.
    this.expressionsCtrl.apply(this.currentMap, wallSec, isSpeaking, jawOpen);

    this.lastOffsetMs = schedulerJitterMs;

    return {
      expressions: { ...this.currentMap },
      lipsyncOffsetMs: schedulerJitterMs,
      schedulerJitterMs,
      engine: frameEngine,
      jawOpen,
      lastInferenceMs: this.lastInferenceMs,
    };
  }

  public getGazeOffset(): GazeOffset {
    return this.expressionsCtrl.getGazeOffset();
  }

  public getNeckPose(): NeckPoseOverride {
    return this.expressionsCtrl.getNeckPose();
  }

  private notify(engine: LipsyncEngine, status: string): void {
    this.modelStatusMessage = status;
    this.onEngineChange?.(engine, status);
  }
}

export { DSP_SAMPLE_RATE };
