// SPDX-License-Identifier: Apache-2.0
// XaiRealtimeVoiceProvider: connects to xAI Realtime API (grok-voice, brain grok-4.7)
// via Worker ephemeral token endpoint (/api/realtime/token) or Worker WS proxy (/api/realtime/ws).
// Routes incoming PCM16 audio through the exact same AudioPipeline + Wav2ArkitLipSync.

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";
import { AudioPipeline, int16Base64ToFloat16k } from "./audioPipeline";
import type { VoiceProvider, VoiceProviderCallbacks } from "./types";

export const XAI_REALTIME_CONFIG = {
  voiceModel: "grok-voice-latest",
  brainModel: "grok-4.7",
  fallbackModels: ["gemini-helium-xhigh"] as const,
  voice: "Ara",
} as const;

const SESSION_CREATED_GRACE_MS = 1500;
const SOCKET_CONNECT_TIMEOUT_MS = 10000;

function int16ToBase64(pcm: Int16Array): string {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

export class XaiRealtimeVoiceProvider implements VoiceProvider {
  public readonly id = "xai" as const;
  public readonly label = `xAI Grok Voice (${XAI_REALTIME_CONFIG.brainModel})`;

  private readonly audio: AudioPipeline;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly callbacks: VoiceProviderCallbacks;
  private readonly preferProxy: boolean;

  private ws: WebSocket | null = null;
  private isConnected = false;
  private connectPromise: Promise<void> | null = null;
  private onSessionCreatedWaiter: (() => void) | null = null;
  private turnStartMs: number | null = null;
  private firstAudioMs: number | null = null;
  private assistantTranscriptBuffer = "";
  private activeResponse = false;
  private pendingTurn = false;

  constructor(
    audio: AudioPipeline,
    lipSync: Wav2ArkitLipSync,
    callbacks: VoiceProviderCallbacks,
    preferProxy = false
  ) {
    this.audio = audio;
    this.lipSync = lipSync;
    this.callbacks = callbacks;
    this.preferProxy = preferProxy;
  }

  public async connect(): Promise<void> {
    if (this.isConnected && this.ws?.readyState === WebSocket.OPEN) return;
    if (this.connectPromise) return this.connectPromise;

    this.callbacks.onStatus("Connecting to xAI Realtime API...");
    this.connectPromise = (async () => {
      if (!this.preferProxy) {
        const connectedDirect = await this.tryEphemeralTokenConnect();
        if (connectedDirect) return;
      }
      await this.connectViaWorkerProxy();
    })();

    try {
      await this.connectPromise;
    } finally {
      this.connectPromise = null;
    }
  }

  private async tryEphemeralTokenConnect(): Promise<boolean> {
    try {
      const resp = await fetch("/api/realtime/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expires_after: { seconds: 300 } }),
      });

      if (!resp.ok) {
        return false;
      }

      const data = (await resp.json()) as {
        value?: string;
        expires_at?: number;
        client_secret?: { value?: string };
      };
      const token = data.value ?? data.client_secret?.value;
      if (!token) return false;

      const ws = new WebSocket("wss://api.x.ai/v1/realtime", [
        `xai-client-secret.${token}`,
      ]);
      await this.attachSocket(ws, "xAI Realtime connected (ephemeral token)");
      return true;
    } catch {
      return false;
    }
  }

  private async connectViaWorkerProxy(): Promise<void> {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/api/realtime/ws?model=${encodeURIComponent(XAI_REALTIME_CONFIG.voiceModel)}`;
    const ws = new WebSocket(wsUrl);
    await this.attachSocket(ws, "xAI Realtime connected (Worker WS proxy)");
  }

  private attachSocket(ws: WebSocket, connectedMessage: string): Promise<void> {
    this.ws = ws;

    return new Promise<void>((resolve, reject) => {
      let settled = false;
      let graceTimer: number | null = null;
      const connectTimer = window.setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanupTimers();
        if (this.ws === ws) {
          this.ws = null;
          this.isConnected = false;
        }
        try {
          ws.close(1000, "connect timeout");
        } catch {
          // Ignore.
        }
        reject(new Error("Timed out connecting to xAI Realtime WebSocket."));
      }, SOCKET_CONNECT_TIMEOUT_MS);

      const cleanupTimers = () => {
        window.clearTimeout(connectTimer);
        if (graceTimer !== null) {
          window.clearTimeout(graceTimer);
          graceTimer = null;
        }
        if (this.onSessionCreatedWaiter === handleSessionCreated) {
          this.onSessionCreatedWaiter = null;
        }
      };

      const settleResolve = () => {
        if (settled) return;
        settled = true;
        cleanupTimers();
        resolve();
      };

      const settleReject = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanupTimers();
        if (this.ws === ws) {
          this.ws = null;
          this.isConnected = false;
        }
        reject(err);
      };

      const handleSessionCreated = () => {
        if (this.ws !== ws) return;
        if (ws.readyState === WebSocket.OPEN) {
          settleResolve();
        }
      };

      this.onSessionCreatedWaiter = handleSessionCreated;

      ws.onopen = () => {
        if (this.ws !== ws) {
          settleReject(new Error("xAI Realtime WebSocket superseded."));
          return;
        }
        this.isConnected = true;
        this.callbacks.onStateChange("Idle");
        this.callbacks.onStatus(connectedMessage);

        ws.send(
          JSON.stringify({
            type: "session.update",
            session: {
              voice: XAI_REALTIME_CONFIG.voice,
              instructions:
                `You are Juicer, a concise bilingual Polish/English voice assistant. Primary brain metadata: ${XAI_REALTIME_CONFIG.brainModel} (fallbacks: ${XAI_REALTIME_CONFIG.fallbackModels.join(", ")}).`,
              turn_detection: { type: "server_vad" },
            },
          })
        );

        // Prefer waiting for session.created, but resolve once open if the server omits it.
        window.clearTimeout(connectTimer);
        graceTimer = window.setTimeout(() => {
          if (this.ws === ws && ws.readyState === WebSocket.OPEN) {
            settleResolve();
          }
        }, SESSION_CREATED_GRACE_MS);
      };

      ws.onmessage = (event) => {
        if (this.ws !== ws || typeof event.data !== "string") return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          return;
        }
        this.handleRealtimeEvent(msg);
      };

      ws.onclose = (event) => {
        if (this.ws !== ws) return;
        this.isConnected = false;
        this.activeResponse = false;
        this.pendingTurn = false;
        this.callbacks.onStateChange("Idle");
        this.callbacks.onStatus(
          `xAI Realtime disconnected (code ${event.code || 1000})`
        );
        settleReject(
          new Error(`xAI Realtime WebSocket closed before ready (code ${event.code || 1000}).`)
        );
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        const errMsg =
          "xAI Realtime WebSocket error. Verify XAI_API_KEY is configured on the Worker.";
        this.callbacks.onError(errMsg);
        settleReject(new Error(errMsg));
      };
    });
  }

  private finalizeTurn(): void {
    const shouldEmit = this.pendingTurn || this.activeResponse;
    const latencyMs =
      this.turnStartMs !== null && this.firstAudioMs !== null
        ? Number((this.firstAudioMs - this.turnStartMs).toFixed(2))
        : null;
    this.activeResponse = false;
    this.pendingTurn = false;
    this.turnStartMs = null;
    this.firstAudioMs = null;
    this.callbacks.onStateChange(this.audio.isMicRunning() ? "Listening" : "Idle");
    if (shouldEmit) {
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs: latencyMs,
        bargeInMs: null,
        lipsyncOffsetMs: this.lipSync.getLastOffsetMs(),
        interrupted: false,
      });
    }
  }

  private handleRealtimeEvent(msg: Record<string, unknown>): void {
    const type = String(msg.type ?? "");

    switch (type) {
      case "session.created":
        this.onSessionCreatedWaiter?.();
        break;
      case "input_audio_buffer.speech_started":
        this.callbacks.onStateChange("Listening");
        if (this.activeResponse) {
          this.interrupt();
        }
        break;
      case "input_audio_buffer.speech_stopped":
        this.turnStartMs = performance.now();
        this.firstAudioMs = null;
        this.pendingTurn = true;
        this.callbacks.onStateChange("Thinking");
        break;
      case "conversation.item.input_audio_transcription.completed":
      case "conversation.item.input_audio_transcription.updated": {
        const transcript = String(msg.transcript ?? "");
        if (transcript) this.callbacks.onUserTranscript(transcript);
        break;
      }
      case "response.output_audio.delta":
      case "response.audio.delta": {
        const delta = msg.delta;
        if (typeof delta !== "string" || delta.length === 0) break;
        const pcm16k = int16Base64ToFloat16k(delta, 24000);
        this.audio.enqueuePcm16k(pcm16k);
        this.activeResponse = true;
        this.pendingTurn = true;
        if (this.firstAudioMs === null) {
          this.firstAudioMs = performance.now();
          this.callbacks.onStateChange("Responding");
        }
        break;
      }
      case "response.output_audio_transcript.delta":
      case "response.audio_transcript.delta": {
        const delta = String(msg.delta ?? "");
        this.assistantTranscriptBuffer += delta;
        this.callbacks.onAssistantText(this.assistantTranscriptBuffer, false);
        break;
      }
      case "response.output_audio_transcript.done":
      case "response.audio_transcript.done": {
        const transcript = String(msg.transcript ?? this.assistantTranscriptBuffer);
        this.assistantTranscriptBuffer = "";
        this.callbacks.onAssistantText(transcript, true);
        break;
      }
      case "response.output_audio.done":
      case "response.done":
        this.finalizeTurn();
        break;
      case "error": {
        const err = msg.error as { message?: string } | undefined;
        this.callbacks.onError(err?.message ?? "Unknown xAI Realtime error");
        break;
      }
      default:
        break;
    }
  }

  public disconnect(): void {
    this.audio.stopMic();
    this.audio.stopAll();
    this.onSessionCreatedWaiter = null;
    this.connectPromise = null;
    const existingWs = this.ws;
    this.ws = null;
    if (existingWs) {
      try {
        existingWs.close(1000, "client disconnect");
      } catch {
        // Ignore.
      }
    }
    this.isConnected = false;
    this.activeResponse = false;
    this.pendingTurn = false;
  }

  public setSpeechApiEnabled(_enabled: boolean): void {
    // xAI Realtime streams native neural audio directly.
  }

  public isMicActive(): boolean {
    return this.audio.isMicRunning();
  }

  public async sendText(text: string): Promise<void> {
    return this.sendTextTurn(text);
  }

  public async sendTextTurn(text: string): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed) return;
    if (!this.isConnected || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      await this.connect();
    }
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.callbacks.onError("xAI Realtime socket is not connected.");
      return;
    }

    this.turnStartMs = performance.now();
    this.firstAudioMs = null;
    this.assistantTranscriptBuffer = "";
    this.pendingTurn = true;
    this.callbacks.onUserTranscript(trimmed);
    this.callbacks.onStateChange("Thinking");

    this.ws.send(
      JSON.stringify({
        type: "conversation.item.create",
        item: {
          type: "message",
          role: "user",
          content: [{ type: "input_text", text: trimmed }],
        },
      })
    );
    this.ws.send(
      JSON.stringify({
        type: "response.create",
        response: {
          modalities: ["audio", "text"],
        },
      })
    );
  }

  public async startMic(): Promise<void> {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      await this.connect();
    }
    await this.audio.startMic({
      vadThreshold: 0.05,
      onVadSpeechStart: () => {
        if (this.activeResponse) this.interrupt();
      },
      onPcm16kChunk: (pcm16) => {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        this.ws.send(
          JSON.stringify({
            type: "input_audio_buffer.append",
            audio: int16ToBase64(pcm16),
          })
        );
      },
    });
    this.callbacks.onStateChange("Listening");
    this.callbacks.onStatus("Streaming mic PCM16 to xAI Realtime");
  }

  public stopMic(): void {
    this.audio.stopMic();
    if (!this.activeResponse) this.callbacks.onStateChange("Idle");
  }

  public interrupt(): number {
    const t0 = performance.now();
    this.audio.stopAll();
    this.lipSync.reset();
    if (this.activeResponse && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "response.cancel" }));
      if (this.audio.isMicRunning()) {
        this.ws.send(JSON.stringify({ type: "input_audio_buffer.clear" }));
      }
    }
    const bargeInMs = Number((performance.now() - t0).toFixed(2));
    const latencyMs =
      this.turnStartMs !== null && this.firstAudioMs !== null
        ? Number((this.firstAudioMs - this.turnStartMs).toFixed(2))
        : null;

    this.activeResponse = false;
    this.pendingTurn = false;
    this.assistantTranscriptBuffer = "";
    this.turnStartMs = null;
    this.firstAudioMs = null;
    this.callbacks.onStateChange("Listening");
    this.callbacks.onTurnComplete({
      provider: this.id,
      responseLatencyMs: latencyMs,
      bargeInMs,
      lipsyncOffsetMs: this.lipSync.getLastOffsetMs(),
      interrupted: true,
    });
    return bargeInMs;
  }
}
