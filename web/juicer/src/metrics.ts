// SPDX-License-Identifier: Apache-2.0
// Raw JSONL / JSON metrics recorder exposed via window.__SPARKLIVE_METRICS__.
// Distinguishes internal scheduler jitter (`schedulerJitterMs`) from real measured
// A/V cross-correlation offset (`avOffsetMs`).

import type { LipsyncEngine } from "./lipsync/wav2arkit";

export type ChatState = "Idle" | "Listening" | "Thinking" | "Responding";

export interface FrameMetric {
  type: "frame";
  ts: number;
  fps: number;
  frameMs: number;
  lipsyncOffsetMs: number; // Back-compat alias for schedulerJitterMs (NOT perceptual A/V offset)
  schedulerJitterMs: number;
  lipsyncEngine: LipsyncEngine;
  lastInferenceMs: number;
  avatarLoaded: boolean;
  chatState: ChatState;
  jawOpen: number;
}

export interface TurnMetric {
  type: "turn";
  ts: number;
  provider: string;
  responseLatencyMs: number | null;
  responseLatencyMethod?: string;
  bargeInMs: number | null;
  bargeInMethod?: string;
  lipsyncOffsetMs: number; // Back-compat alias for schedulerJitterMs
  schedulerJitterMs: number;
  interrupted: boolean;
}

export interface AvSample {
  tMs: number;
  audioRms: number;
  jawOpen: number;
  mouthClose: number;
  mouthFunnel: number;
  mouthPucker: number;
  mouthSmile: number;
  mouthRollLower: number;
}

export interface AvCrossCorrelation {
  bestLagMs: number | null;
  maxCorr: number | null;
  sampleCount: number;
  audioSource: "analyser-rms" | "scheduled-pcm";
}

export type MetricRecord = FrameMetric | TurnMetric;

export interface MetricsSummary {
  generatedAt: string;
  frameCount: number;
  turnCount: number;
  interruptedTurnCount: number;
  fps: {
    p50: number | null;
    p95: number | null;
    min: number | null;
    max: number | null;
    source: "1000/frameMs";
  };
  frameMs: {
    p50: number | null;
    p95: number | null;
  };
  responseLatencyMs: {
    median: number | null;
    p95: number | null;
    methods: string[];
  };
  bargeInMs: {
    median: number | null;
    p95: number | null;
    methods: string[];
  };
  schedulerJitterMs: {
    medianAbs: number | null;
    p95Abs: number | null;
  };
  measuredAvOffsetMs: number | null;
  avCorrelation: AvCrossCorrelation | null;
  inferenceMs: {
    p50: number | null;
    p95: number | null;
  };
  enginesUsed: string[];
  providersUsed: string[];
  avatarLoadedAny: boolean;
}

declare global {
  interface Window {
    __SPARKLIVE_METRICS__?: MetricRecord[];
  }
}

function percentile(values: number[], p: number): number | null {
  const valid = values
    .filter((v) => typeof v === "number" && Number.isFinite(v))
    .sort((a, b) => a - b);
  if (valid.length === 0) return null;
  const rank = (p / 100) * (valid.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  if (low === high) return Number(valid[low].toFixed(3));
  return Number((valid[low] + (valid[high] - valid[low]) * (rank - low)).toFixed(3));
}

export function computeAvCrossCorrelation(
  samples: AvSample[],
  audioSource: "analyser-rms" | "scheduled-pcm"
): AvCrossCorrelation {
  const n = samples.length;
  if (n < 12) {
    return { bestLagMs: null, maxCorr: null, sampleCount: n, audioSource };
  }

  // Average step spacing (~16.67 ms at 60 Hz).
  const stepMs = (samples[n - 1].tMs - samples[0].tMs) / Math.max(1, n - 1);
  if (!Number.isFinite(stepMs) || stepMs <= 0) {
    return { bestLagMs: null, maxCorr: null, sampleCount: n, audioSource };
  }

  const audio = samples.map((s) => s.audioRms);
  const jaw = samples.map((s) => s.jawOpen);
  const meanA = audio.reduce((a, b) => a + b, 0) / n;
  const meanJ = jaw.reduce((a, b) => a + b, 0) / n;

  const maxLagSteps = Math.max(1, Math.min(Math.floor(n / 3), Math.round(250 / stepMs)));
  let bestLagSteps = 0;
  let bestCorr = -Infinity;

  for (let lag = -maxLagSteps; lag <= maxLagSteps; lag++) {
    // Positive lag means jawOpen trails audioRms by lag * stepMs.
    let num = 0;
    let denA = 0;
    let denJ = 0;
    for (let i = 0; i < n; i++) {
      const jIdx = i + lag;
      if (jIdx < 0 || jIdx >= n) continue;
      const da = audio[i] - meanA;
      const dj = jaw[jIdx] - meanJ;
      num += da * dj;
      denA += da * da;
      denJ += dj * dj;
    }
    const denom = Math.sqrt(denA * denJ);
    if (denom <= 1e-9) continue;
    const corr = num / denom;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLagSteps = lag;
    }
  }

  if (!Number.isFinite(bestCorr) || bestCorr === -Infinity) {
    return { bestLagMs: null, maxCorr: null, sampleCount: n, audioSource };
  }

  return {
    bestLagMs: Number((bestLagSteps * stepMs).toFixed(2)),
    maxCorr: Number(bestCorr.toFixed(4)),
    sampleCount: n,
    audioSource,
  };
}

export class MetricsRecorder {
  private readonly records: MetricRecord[] = [];
  private readonly maxRecords: number;
  private avSamples: AvSample[] = [];
  private avCorrelation: AvCrossCorrelation | null = null;
  public enabled: boolean;

  constructor(enabled: boolean, maxRecords = 20000) {
    this.enabled = enabled;
    this.maxRecords = maxRecords;
    window.__SPARKLIVE_METRICS__ = this.records;
  }

  public recordFrame(entry: Omit<FrameMetric, "type" | "ts">): void {
    if (!this.enabled) return;
    if (!Number.isFinite(entry.frameMs) || entry.frameMs <= 0) return;
    const honestFps = Number((1000 / entry.frameMs).toFixed(2));
    this.push({
      type: "frame",
      ts: Date.now(),
      ...entry,
      fps: honestFps,
    });
  }

  public recordTurn(entry: Omit<TurnMetric, "type" | "ts">): void {
    // Always store turn records so programmatic benchmarks capture turns reliably.
    this.push({
      type: "turn",
      ts: Date.now(),
      ...entry,
    });
  }

  public recordAvRun(samples: AvSample[], correlation: AvCrossCorrelation): void {
    this.avSamples = samples;
    this.avCorrelation = correlation;
  }

  public getAvCorrelation(): AvCrossCorrelation | null {
    return this.avCorrelation;
  }

  public getAvSamples(): AvSample[] {
    return this.avSamples;
  }

  public summarize(): MetricsSummary {
    const frames = this.records.filter((r): r is FrameMetric => r.type === "frame");
    const turns = this.records.filter((r): r is TurnMetric => r.type === "turn");

    const frameMsValues = frames
      .map((f) => f.frameMs)
      .filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
    // Compute honest FPS directly from real frameMs samples (never emit 10000 fps).
    const fpsFromFrameMs = frameMsValues.map((ms) => 1000 / ms);

    const p50FrameMs = percentile(frameMsValues, 50);
    const p95FrameMs = percentile(frameMsValues, 95);
    const responseLatencies = turns
      .map((t) => t.responseLatencyMs)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    const responseMethods = [
      ...new Set(turns.map((t) => t.responseLatencyMethod).filter((m): m is string => Boolean(m))),
    ];
    const bargeIns = turns
      .filter((t) => t.interrupted && typeof t.bargeInMs === "number" && Number.isFinite(t.bargeInMs))
      .map((t) => t.bargeInMs as number);
    const bargeInMethods = [
      ...new Set(
        turns
          .filter((t) => t.interrupted)
          .map((t) => t.bargeInMethod)
          .filter((m): m is string => Boolean(m))
      ),
    ];
    const jitterAbs = frames
      .map((f) => Math.abs(f.schedulerJitterMs ?? f.lipsyncOffsetMs ?? 0))
      .filter((v) => Number.isFinite(v));
    const inferenceValues = frames
      .map((f) => f.lastInferenceMs)
      .filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);

    return {
      generatedAt: new Date().toISOString(),
      frameCount: frames.length,
      turnCount: turns.length,
      interruptedTurnCount: bargeIns.length,
      fps: {
        // p50 FPS derived directly from p50 frameMs for exact honesty.
        p50: p50FrameMs !== null && p50FrameMs > 0 ? Number((1000 / p50FrameMs).toFixed(2)) : null,
        p95: percentile(fpsFromFrameMs, 95),
        min: fpsFromFrameMs.length ? Number(Math.min(...fpsFromFrameMs).toFixed(2)) : null,
        max: fpsFromFrameMs.length ? Number(Math.max(...fpsFromFrameMs).toFixed(2)) : null,
        source: "1000/frameMs",
      },
      frameMs: {
        p50: p50FrameMs,
        p95: p95FrameMs,
      },
      responseLatencyMs: {
        median: percentile(responseLatencies, 50),
        p95: percentile(responseLatencies, 95),
        methods: responseMethods,
      },
      bargeInMs: {
        median: percentile(bargeIns, 50),
        p95: percentile(bargeIns, 95),
        methods: bargeInMethods,
      },
      schedulerJitterMs: {
        medianAbs: percentile(jitterAbs, 50),
        p95Abs: percentile(jitterAbs, 95),
      },
      measuredAvOffsetMs: this.avCorrelation?.bestLagMs ?? null,
      avCorrelation: this.avCorrelation,
      inferenceMs: {
        p50: percentile(inferenceValues, 50),
        p95: percentile(inferenceValues, 95),
      },
      enginesUsed: [...new Set(frames.map((f) => f.lipsyncEngine))],
      providersUsed: [...new Set(turns.map((t) => t.provider))],
      avatarLoadedAny: frames.some((f) => Boolean(f.avatarLoaded)),
    };
  }

  public toJsonl(): string {
    if (this.records.length === 0) return "";
    return this.records.map((r) => JSON.stringify(r)).join("\n") + "\n";
  }

  public toJsonReport(extra: Record<string, unknown> = {}): string {
    const frames = this.records.filter((r): r is FrameMetric => r.type === "frame");
    const turns = this.records.filter((r): r is TurnMetric => r.type === "turn");
    const report = {
      summary: this.summarize(),
      device: {
        userAgent: typeof navigator !== "undefined" ? navigator.userAgent : "",
        viewport: {
          width: typeof window !== "undefined" ? window.innerWidth : 0,
          height: typeof window !== "undefined" ? window.innerHeight : 0,
          devicePixelRatio: typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1,
        },
        deviceMemoryGb:
          typeof navigator !== "undefined"
            ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? null
            : null,
        hardwareConcurrency:
          typeof navigator !== "undefined" ? navigator.hardwareConcurrency ?? null : null,
        crossOriginIsolated:
          typeof crossOriginIsolated !== "undefined" ? crossOriginIsolated : false,
      },
      ...extra,
      turns,
      frames,
      avCorrelation: this.avCorrelation,
      avSamples: this.avSamples,
    };
    return JSON.stringify(report, null, 2) + "\n";
  }

  public count(): { total: number; frames: number; turns: number } {
    let frames = 0;
    let turns = 0;
    for (const r of this.records) {
      if (r.type === "frame") frames++;
      else turns++;
    }
    return { total: this.records.length, frames, turns };
  }

  public clear(): void {
    this.records.length = 0;
    this.avSamples = [];
    this.avCorrelation = null;
  }

  public downloadJsonl(filename = `sparklive-juicer-metrics-${Date.now()}.jsonl`): void {
    this.triggerDownload(this.toJsonl(), filename, "application/x-ndjson;charset=utf-8");
  }

  public downloadJson(
    extra: Record<string, unknown> = {},
    filename = `sparklive-juicer-metrics-${Date.now()}.json`
  ): void {
    this.triggerDownload(this.toJsonReport(extra), filename, "application/json;charset=utf-8");
  }

  private triggerDownload(content: string, filename: string, mimeType: string): void {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  private push(record: MetricRecord): void {
    if (this.records.length >= this.maxRecords) {
      this.records.shift();
    }
    this.records.push(record);
  }
}
