// SPDX-License-Identifier: Apache-2.0
// Raw JSONL metrics recorder exposed via window.__SPARKLIVE_METRICS__.

import type { LipsyncEngine } from "./lipsync/wav2arkit";

export type ChatState = "Idle" | "Listening" | "Thinking" | "Responding";

export interface FrameMetric {
  type: "frame";
  ts: number;
  fps: number;
  frameMs: number;
  lipsyncOffsetMs: number;
  lipsyncEngine: LipsyncEngine;
  avatarLoaded: boolean;
  chatState: ChatState;
  jawOpen: number;
}

export interface TurnMetric {
  type: "turn";
  ts: number;
  provider: string;
  responseLatencyMs: number | null;
  bargeInMs: number | null;
  lipsyncOffsetMs: number;
  interrupted: boolean;
}

export type MetricRecord = FrameMetric | TurnMetric;

declare global {
  interface Window {
    __SPARKLIVE_METRICS__?: MetricRecord[];
  }
}

export class MetricsRecorder {
  private readonly records: MetricRecord[] = [];
  private readonly maxRecords: number;
  public enabled: boolean;

  constructor(enabled: boolean, maxRecords = 20000) {
    this.enabled = enabled;
    this.maxRecords = maxRecords;
    window.__SPARKLIVE_METRICS__ = this.records;
  }

  public recordFrame(entry: Omit<FrameMetric, "type" | "ts">): void {
    if (!this.enabled) return;
    this.push({
      type: "frame",
      ts: Date.now(),
      ...entry,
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

  public toJsonl(): string {
    if (this.records.length === 0) return "";
    return this.records.map((r) => JSON.stringify(r)).join("\n") + "\n";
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
  }

  public downloadJsonl(filename = `sparklive-juicer-metrics-${Date.now()}.jsonl`): void {
    const content = this.toJsonl();
    const blob = new Blob([content], { type: "application/x-ndjson;charset=utf-8" });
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
