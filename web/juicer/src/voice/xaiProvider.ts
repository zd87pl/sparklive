// SPDX-License-Identifier: Apache-2.0
// XaiRealtimeVoiceProvider: connects to xAI Realtime API (grok-voice-latest, brain grok-4.7)
// via Worker ephemeral token endpoint (/api/realtime/token) or Worker WS proxy (/api/realtime/ws).
//
// Cost guards:
//   - NEVER connects automatically; caller must explicitly invoke connect().
//   - Enforces idle silence auto-disconnect (default 60 s, resets only on real speech/text activity).
//   - Enforces hard maximum session duration (default 600 s / 10 min).
//   - Honest latency measurement (end of user speech -> first audible output RMS >= 0.002).
//   - Honest barge-in measurement (user speech onset -> output AnalyserNode RMS < 0.003).

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";
import {
  AudioPipeline,
  floatToInt16,
  int16Base64ToFloat,
  int16Base64ToFloat16k,
  resampleToRate,
} from "./audioPipeline";
import type {
  ConnectionState,
  SessionTimeouts,
  VoiceProvider,
  VoiceProviderCallbacks,
} from "./types";

export const XAI_REALTIME_CONFIG = {
  voiceModel: "grok-voice-latest",
  brainModel: "grok-4.7",
  fallbackModels: ["gemini-helium-xhigh"] as const,
  voice: "Ara",
} as const;

const SESSION_CREATED_GRACE_MS = 1500;
const SOCKET_CONNECT_TIMEOUT_MS = 10000;
const DEFAULT_IDLE_TIMEOUT_SEC = 60;
const DEFAULT_MAX_SESSION_SEC = 600;
const MIC_ACTIVITY_RMS_THRESHOLD = 0.025;

function int16ToBase64(pcm: Int16Array): string {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

function formatDuration(sec: number): string {
  const clamped = Math.max(0, Math.floor(sec));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export class XaiRealtimeVoiceProvider implements VoiceProvider {
  public readonly id = "xai" as const;
  public readonly label = `xAI Grok Voice (${XAI_REALTIME_CONFIG.brainModel})`;

  private readonly audio: AudioPipeline;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly callbacks: VoiceProviderCallbacks;
  private readonly preferProxy: boolean;

  private ws: WebSocket | null = null;
  private connected = false;
  private connectPromise: Promise<void> | null = null;
  private onSessionCreatedWaiter: (() => void) | null = null;

  private connectedAtMs = 0;
  private lastActivityMs = 0;
  private idleTimeoutSec = DEFAULT_IDLE_TIMEOUT_SEC;
  private maxSessionSec = DEFAULT_MAX_SESSION_SEC;
  private watchdogTimer: number | null = null;

  private pushToTalkMode = false;
  private pttHasAudio = false;

  private turnStartMs: number | null = null;
  private firstAudioScheduled = false;
  private measuredLatencyMs: number | null = null;
  private measuredLatencyMethod = "none";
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

  public isConnected(): boolean {
    return this.connected && this.ws?.readyState === WebSocket.OPEN;
  }

  public getSessionElapsedSec(): number {
    if (!this.connected || this.connectedAtMs === 0) return 0;
    return Math.max(0, (performance.now() - this.connectedAtMs) / 1000);
  }

  public setTimeouts(timeouts: SessionTimeouts): void {
    if (Number.isFinite(timeouts.idleTimeoutSec) && timeouts.idleTimeoutSec > 0) {
      this.idleTimeoutSec = timeouts.idleTimeoutSec;
    }
    if (Number.isFinite(timeouts.maxSessionSec) && timeouts.maxSessionSec > 0) {
      this.maxSessionSec = timeouts.maxSessionSec;
    }
  }

  public setPushToTalkMode(enabled: boolean): void {
    this.pushToTalkMode = enabled;
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.sendSessionUpdate(this.ws);
    }
  }

  public commitPushToTalk(): void {
    this.audio.stopMic();
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || !this.pttHasAudio) {
      if (!this.activeResponse) this.callbacks.onStateChange("Idle");
      return;
    }
    this.pttHasAudio = false;
    this.markActivity();
    this.turnStartMs = performance.now();
    this.firstAudioScheduled = false;
    this.measuredLatencyMs = null;
    this.measuredLatencyMethod = "none";
    this.pendingTurn = true;
    this.callbacks.onStateChange("Thinking");
    this.ws.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
    this.ws.send(
      JSON.stringify({
        type: "response.create",
        response: { modalities: ["audio", "text"] },
      })
    );
  }

  public async connect(): Promise<void> {
    if (this.isConnected()) return;
    if (this.connectPromise) return this.connectPromise;

    this.notifyConnection("connecting", "Connecting to xAI Realtime API...");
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
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.notifyConnection("disconnected", msg);
      throw err;
    } finally {
      this.connectPromise = null;
    }
  }

  private async tryEphemeralTokenConnect(): Promise<boolean> {
    try {
      const resp = await fetch("/api/realtime/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: XAI_REALTIME_CONFIG.voiceModel,
          expires_after: { seconds: 300 },
        }),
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

  private sendSessionUpdate(ws: WebSocket): void {
    ws.send(
      JSON.stringify({
        type: "session.update",
        session: {
          voice: XAI_REALTIME_CONFIG.voice,
          instructions:
            `You are Juicer, a concise bilingual Polish/English voice assistant. Primary brain metadata: ${XAI_REALTIME_CONFIG.brainModel} (fallbacks: ${XAI_REALTIME_CONFIG.fallbackModels.join(", ")}).`,
          turn_detection: this.pushToTalkMode ? null : { type: "server_vad" },
        },
      })
    );
  }

  private startWatchdog(): void {
    this.stopWatchdog();
    this.watchdogTimer = window.setInterval(() => {
      if (!this.connected) return;
      const now = performance.now();
      const elapsedSec = (now - this.connectedAtMs) / 1000;
      const idleSec = (now - this.lastActivityMs) / 1000;

      if (elapsedSec >= this.maxSessionSec) {
        this.disconnect(
          `Session ended: maximum duration (${formatDuration(this.maxSessionSec)}) reached. Click Talk to reconnect.`
        );
        return;
      }

      if (idleSec >= this.idleTimeoutSec && !this.activeResponse) {
        this.disconnect(
          `Auto-disconnected after ${Math.round(this.idleTimeoutSec)} s of silence ($0 idle). Click Talk to resume.`
        );
      }
    }, 1000);
  }

  private stopWatchdog(): void {
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  private markActivity(): void {
    this.lastActivityMs = performance.now();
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
          this.connected = false;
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
          this.connected = false;
          this.stopWatchdog();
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
        this.connected = true;
        this.connectedAtMs = performance.now();
        this.markActivity();
        this.startWatchdog();
        this.notifyConnection("connected", connectedMessage);
        this.callbacks.onStateChange("Idle");
        this.callbacks.onStatus(connectedMessage);

        this.sendSessionUpdate(ws);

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
        this.connected = false;
        this.activeResponse = false;
        this.pendingTurn = false;
        this.connectedAtMs = 0;
        this.stopWatchdog();
        this.callbacks.onStateChange("Idle");
        const reason = `xAI Realtime disconnected (code ${event.code || 1000})`;
        this.notifyConnection("disconnected", reason);
        this.callbacks.onStatus(reason);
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
    const latencyMs = this.measuredLatencyMs;
    const latencyMethod = this.measuredLatencyMethod;
    const jitter = this.lipSync.getLastOffsetMs();

    this.activeResponse = false;
    this.pendingTurn = false;
    this.turnStartMs = null;
    this.firstAudioScheduled = false;
    this.measuredLatencyMs = null;
    this.measuredLatencyMethod = "none";

    this.callbacks.onStateChange(this.audio.isMicRunning() ? "Listening" : "Idle");
    if (shouldEmit) {
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs: latencyMs,
        responseLatencyMethod: latencyMethod,
        bargeInMs: null,
        lipsyncOffsetMs: jitter,
        schedulerJitterMs: jitter,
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
      case "input_audio_buffer.speech_started": {
        const onsetMs = performance.now();
        this.markActivity();
        this.callbacks.onStateChange("Listening");
        if (this.activeResponse) {
          void this.interrupt(onsetMs);
        }
        break;
      }
      case "input_audio_buffer.speech_stopped":
        this.markActivity();
        this.turnStartMs = performance.now();
        this.firstAudioScheduled = false;
        this.measuredLatencyMs = null;
        this.measuredLatencyMethod = "none";
        this.pendingTurn = true;
        this.callbacks.onStateChange("Thinking");
        break;
      case "conversation.item.input_audio_transcription.completed":
      case "conversation.item.input_audio_transcription.updated": {
        const transcript = String(msg.transcript ?? "");
        if (transcript) {
          this.markActivity();
          this.callbacks.onUserTranscript(transcript);
        }
        break;
      }
      case "response.output_audio.delta":
      case "response.audio.delta": {
        const delta = msg.delta;
        if (typeof delta !== "string" || delta.length === 0) break;
        this.markActivity();
        const pcm16k = int16Base64ToFloat16k(delta, 24000);
        const startSec = this.audio.enqueuePcm16k(pcm16k);
        this.activeResponse = true;
        this.pendingTurn = true;
        if (!this.firstAudioScheduled) {
          this.firstAudioScheduled = true;
          this.callbacks.onStateChange("Responding");
          if (this.turnStartMs !== null) {
            const turnOriginMs = this.turnStartMs;
            void this.audio.waitForFirstAudibleFrame(startSec, turnOriginMs).then((res) => {
              if (this.turnStartMs !== turnOriginMs) return;
              this.measuredLatencyMs = res.latencyMs;
              this.measuredLatencyMethod = res.method;
            });
          }
        }
        break;
      }
      case "response.output_audio_transcript.delta":
      case "response.audio_transcript.delta": {
        const delta = String(msg.delta ?? "");
        if (delta) {
          this.markActivity();
          this.lipSync.feedTranscriptHint(delta);
        }
        this.assistantTranscriptBuffer += delta;
        this.callbacks.onAssistantText(this.assistantTranscriptBuffer, false);
        break;
      }
      case "response.output_audio_transcript.done":
      case "response.audio_transcript.done": {
        const transcript = String(msg.transcript ?? this.assistantTranscriptBuffer);
        if (transcript) {
          this.markActivity();
          this.lipSync.feedTranscriptHint(transcript);
        }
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

  public disconnect(reason = "Disconnected ($0 idle)"): void {
    this.stopWatchdog();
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
    this.connected = false;
    this.connectedAtMs = 0;
    this.activeResponse = false;
    this.pendingTurn = false;
    this.pttHasAudio = false;
    this.callbacks.onStateChange("Idle");
    this.notifyConnection("disconnected", reason);
    this.callbacks.onStatus(reason);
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
    if (!this.isConnected()) {
      await this.connect();
    }
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.callbacks.onError("xAI Realtime socket is not connected.");
      return;
    }

    this.markActivity();
    this.turnStartMs = performance.now();
    this.firstAudioScheduled = false;
    this.measuredLatencyMs = null;
    this.measuredLatencyMethod = "none";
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
        response: { modalities: ["audio", "text"] },
      })
    );
  }

  /**
   * Stream a PCM16 audio turn (used by automated real-voice testing).
   * Records `turnStartMs` at the exact end of the user audio commit.
   */
  public async sendAudioTurn(pcm16kBase64: string, sampleRate = 16000): Promise<void> {
    if (!pcm16kBase64) return;
    if (!this.isConnected()) {
      await this.connect();
    }
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.callbacks.onError("xAI Realtime socket is not connected.");
      return;
    }

    this.markActivity();
    const floatSamples = int16Base64ToFloat(pcm16kBase64);
    const pcm24k = floatToInt16(resampleToRate(floatSamples, sampleRate, 24000));
    const chunkSamples = Math.floor(24000 * 0.2);

    for (let i = 0; i < pcm24k.length; i += chunkSamples) {
      const slice = pcm24k.subarray(i, Math.min(pcm24k.length, i + chunkSamples));
      this.ws.send(
        JSON.stringify({
          type: "input_audio_buffer.append",
          audio: int16ToBase64(slice),
        })
      );
    }

    this.ws.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
    this.turnStartMs = performance.now();
    this.firstAudioScheduled = false;
    this.measuredLatencyMs = null;
    this.measuredLatencyMethod = "none";
    this.assistantTranscriptBuffer = "";
    this.pendingTurn = true;
    this.callbacks.onStateChange("Thinking");
    this.ws.send(
      JSON.stringify({
        type: "response.create",
        response: { modalities: ["audio", "text"] },
      })
    );
  }

  public async startMic(): Promise<void> {
    if (!this.isConnected()) {
      await this.connect();
    }
    await this.audio.startMic({
      vadThreshold: 0.05,
      onVadSpeechStart: (onsetMs) => {
        this.markActivity();
        if (!this.pushToTalkMode && this.activeResponse) {
          void this.interrupt(onsetMs);
        }
      },
      onPcm16kChunk: (pcm16, _pcmFloat, rms) => {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        // Only reset idle timeout on real speech energy (silent mic must NOT defeat 60s timeout).
        if (rms >= MIC_ACTIVITY_RMS_THRESHOLD) {
          this.markActivity();
        }
        if (this.pushToTalkMode) {
          this.pttHasAudio = true;
        }
        this.ws.send(
          JSON.stringify({
            type: "input_audio_buffer.append",
            audio: int16ToBase64(pcm16),
          })
        );
      },
    });
    this.callbacks.onStateChange("Listening");
    this.callbacks.onStatus(
      this.pushToTalkMode
        ? "Push-to-Talk recording... release to send"
        : "Streaming mic PCM16 to xAI Realtime"
    );
  }

  public stopMic(): void {
    this.audio.stopMic();
    if (!this.activeResponse) this.callbacks.onStateChange("Idle");
  }

  public async interrupt(userSpeechOnsetMs?: number): Promise<number | null> {
    const onsetMs = typeof userSpeechOnsetMs === "number" ? userSpeechOnsetMs : performance.now();
    this.audio.stopAll();
    this.lipSync.reset();

    if (this.activeResponse && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "response.cancel" }));
      if (this.audio.isMicRunning()) {
        this.ws.send(JSON.stringify({ type: "input_audio_buffer.clear" }));
      }
    }

    const latencyMs = this.measuredLatencyMs;
    const latencyMethod = this.measuredLatencyMethod;
    const jitter = this.lipSync.getLastOffsetMs();

    this.activeResponse = false;
    this.pendingTurn = false;
    this.assistantTranscriptBuffer = "";
    this.turnStartMs = null;
    this.firstAudioScheduled = false;
    this.measuredLatencyMs = null;
    this.measuredLatencyMethod = "none";
    this.callbacks.onStateChange("Listening");

    // Honest barge-in latency: wait until output AnalyserNode RMS drops below 0.003.
    const silence = await this.audio.measureOutputSilenceMs(onsetMs);

    this.callbacks.onTurnComplete({
      provider: this.id,
      responseLatencyMs: latencyMs,
      responseLatencyMethod: latencyMethod,
      bargeInMs: silence.bargeInMs,
      bargeInMethod: silence.method,
      lipsyncOffsetMs: jitter,
      schedulerJitterMs: jitter,
      interrupted: true,
    });
    return silence.bargeInMs;
  }

  private notifyConnection(state: ConnectionState, reason?: string): void {
    this.callbacks.onConnectionChange?.(state, reason);
  }
}
