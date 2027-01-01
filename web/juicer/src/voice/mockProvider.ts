// SPDX-License-Identifier: Apache-2.0
// MockVoiceProvider: realistic bilingual (Polish + English) Juicer replies with
// synthesized 16 kHz speech-like PCM routed through WebAudio + Wav2ArkitLipSync.

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";
import {
  AudioPipeline,
  LIPSYNC_SAMPLE_RATE,
  synthesizeSpeechLikePcm,
} from "./audioPipeline";
import type {
  ConnectionState,
  SessionTimeouts,
  VoiceProvider,
  VoiceProviderCallbacks,
} from "./types";

const POLISH_REPLIES = [
  "Cześć! Działam w trybie lokalnym mock i renderuję twarz 3D Gaussian Splat prosto w przeglądarce. Jak się masz?",
  "Wszystko śmiga na zegarze WebAudio 16 kHz. Kiedy przełączysz klucz XAI_API_KEY na Workerze, od razu przejdę na prawdziwy strumień Grok Voice!",
  "Jasne! Najpierw używam wielopasmowego fallbacku DSP, a po załadowaniu modelu wav2arkit_q4.onnx przechodzę na WebGPU albo WASM.",
  "Gdy tylko klikniesz Interrupt, wciśniesz spację albo zaczniesz mówić, natychmiast zatrzymuję audio i wracam do słuchania.",
];

const ENGLISH_REPLIES = [
  "Hey! I'm Juicer running on the local mock voice provider with real 16 kHz WebAudio PCM driving ARKit blendshapes. Ready to test?",
  "My architecture pairs a stateless Cloudflare Worker proxy with @myned-ai/gsplat-flame-avatar-renderer and swappable voice providers.",
  "Multi-band DSP formant lip-sync keeps shapes natural right away, and wav2arkit_q4.onnx upgrades seamlessly via WebGPU or WASM.",
  "Interruption is wired straight into WebAudio output silence measurement: hit Interrupt, press Space, or speak over me anytime.",
];

const POLISH_HINT_RE =
  /[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]|\b(cześć|czesc|jak|dzięki|dzieki|jest|opowiedz|wyjaśnij|wyjasnij|co|gdzie|kiedy|juicer.*masz)\b/i;

export class MockVoiceProvider implements VoiceProvider {
  public readonly id = "mock" as const;
  public readonly label = "Mock Voice (Bilingual PL/EN)";

  private readonly audio: AudioPipeline;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly callbacks: VoiceProviderCallbacks;

  private connected = false;
  private connectedAtMs = 0;
  private speechApiEnabled = false;
  private pushToTalkMode = false;
  private turnSeq = 0;
  private replyIdxPl = 0;
  private replyIdxEn = 0;

  private activeTurnId: number | null = null;
  private activeTurnStartMs = 0;
  private activeLatencyMs: number | null = null;
  private activeLatencyMethod = "none";
  private activeInterrupted = false;
  private chunkTimers: number[] = [];

  constructor(
    audio: AudioPipeline,
    lipSync: Wav2ArkitLipSync,
    callbacks: VoiceProviderCallbacks
  ) {
    this.audio = audio;
    this.lipSync = lipSync;
    this.callbacks = callbacks;
  }

  public isConnected(): boolean {
    return this.connected;
  }

  public getSessionElapsedSec(): number {
    if (!this.connected || this.connectedAtMs === 0) return 0;
    return Math.max(0, (performance.now() - this.connectedAtMs) / 1000);
  }

  public setTimeouts(_timeouts: SessionTimeouts): void {
    // Mock voice has $0 cost; timeout UI still managed consistently in main.ts.
  }

  public async connect(): Promise<void> {
    if (this.connected) return;
    this.connected = true;
    this.connectedAtMs = performance.now();
    this.notifyConnection("connected", "Mock voice ready (bilingual PL/EN, synthesized 16 kHz PCM)");
    this.callbacks.onStateChange("Idle");
    this.callbacks.onStatus("Mock voice ready (bilingual PL/EN, synthesized 16 kHz PCM)");
  }

  public disconnect(reason = "Disconnected ($0 idle)"): void {
    this.cancelTimers();
    this.audio.stopMic();
    this.audio.stopAll();
    this.stopSpeechSynthesis();
    this.connected = false;
    this.connectedAtMs = 0;
    this.activeTurnId = null;
    this.callbacks.onStateChange("Idle");
    this.notifyConnection("disconnected", reason);
    this.callbacks.onStatus(reason);
  }

  public setSpeechApiEnabled(enabled: boolean): void {
    this.speechApiEnabled = enabled;
    if (!enabled) this.stopSpeechSynthesis();
  }

  public setPushToTalkMode(enabled: boolean): void {
    this.pushToTalkMode = enabled;
  }

  public commitPushToTalk(): void {
    if (!this.pushToTalkMode) return;
    this.audio.stopMic();
    void this.sendText("Push-to-talk audio check.");
  }

  public isMicActive(): boolean {
    return this.audio.isMicRunning();
  }

  public async startMic(): Promise<void> {
    if (!this.connected) await this.connect();
    await this.audio.startMic({
      vadThreshold: 0.055,
      onVadSpeechStart: (onsetMs) => {
        if (this.activeTurnId !== null) {
          void this.interrupt(onsetMs);
        }
      },
    });
    this.callbacks.onStateChange("Listening");
    this.callbacks.onStatus(
      this.pushToTalkMode
        ? "Push-to-Talk active (release to send)"
        : "Mic listening (VAD barge-in active)"
    );
  }

  public stopMic(): void {
    this.audio.stopMic();
    if (this.activeTurnId === null) {
      this.callbacks.onStateChange("Idle");
    }
    this.callbacks.onStatus("Mic stopped");
  }

  public async sendAudioTurn(_pcm16kBase64: string, _sampleRate = LIPSYNC_SAMPLE_RATE): Promise<void> {
    if (!this.connected) await this.connect();
    await this.sendText("Test audio turn received — verifying honest latency and lip-sync.");
  }

  public async sendText(text: string): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed) return;
    if (!this.connected) await this.connect();

    if (this.activeTurnId !== null) {
      await this.interrupt();
    }

    const turnId = ++this.turnSeq;
    const turnStartMs = performance.now();
    this.activeTurnId = turnId;
    this.activeTurnStartMs = turnStartMs;
    this.activeLatencyMs = null;
    this.activeLatencyMethod = "none";
    this.activeInterrupted = false;

    this.callbacks.onUserTranscript(trimmed);
    this.callbacks.onStateChange("Thinking");

    const reply = this.pickReply(trimmed);
    const pcm = synthesizeSpeechLikePcm(reply, LIPSYNC_SAMPLE_RATE);

    const thinkDelayMs = 45;
    await new Promise<void>((resolve) => {
      const id = window.setTimeout(resolve, thinkDelayMs);
      this.chunkTimers.push(id);
    });

    if (this.activeTurnId !== turnId || this.activeInterrupted) {
      return;
    }

    this.callbacks.onStateChange("Responding");
    this.callbacks.onAssistantText(reply, true);
    this.lipSync.feedTranscriptHint(reply);

    if (this.speechApiEnabled && typeof window.speechSynthesis !== "undefined") {
      this.speakWithBrowserApi(reply);
    }

    const chunkSamples = Math.floor(LIPSYNC_SAMPLE_RATE * 0.2);
    const totalChunks = Math.ceil(pcm.length / chunkSamples);
    let firstStartSec: number | null = null;

    for (let i = 0; i < totalChunks; i++) {
      if (this.activeTurnId !== turnId || this.activeInterrupted) {
        return;
      }
      const start = i * chunkSamples;
      const end = Math.min(pcm.length, start + chunkSamples);
      const chunk = pcm.subarray(start, end);
      const scheduledSec = this.audio.enqueuePcm16k(chunk);
      if (firstStartSec === null) firstStartSec = scheduledSec;
    }

    if (firstStartSec !== null) {
      void this.audio
        .waitForFirstAudibleFrame(firstStartSec, this.activeTurnStartMs)
        .then((res) => {
          if (this.activeTurnId !== turnId) return;
          this.activeLatencyMs = res.latencyMs;
          this.activeLatencyMethod = res.method;
        });
    }

    const durationMs = Math.round((pcm.length / LIPSYNC_SAMPLE_RATE) * 1000);
    const finishId = window.setTimeout(() => {
      if (this.activeTurnId !== turnId || this.activeInterrupted) return;
      this.activeTurnId = null;
      const jitter = this.lipSync.getLastOffsetMs();
      this.callbacks.onStateChange(this.audio.isMicRunning() ? "Listening" : "Idle");
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs: this.activeLatencyMs,
        responseLatencyMethod: this.activeLatencyMethod,
        bargeInMs: null,
        lipsyncOffsetMs: jitter,
        schedulerJitterMs: jitter,
        interrupted: false,
      });
    }, durationMs + 60);
    this.chunkTimers.push(finishId);
  }

  public async interrupt(userSpeechOnsetMs?: number): Promise<number | null> {
    const onsetMs = typeof userSpeechOnsetMs === "number" ? userSpeechOnsetMs : performance.now();
    this.cancelTimers();
    this.stopSpeechSynthesis();
    this.audio.stopAll();

    const responseLatencyMs = this.activeLatencyMs;
    const responseLatencyMethod = this.activeLatencyMethod;
    const jitter = this.lipSync.getLastOffsetMs();

    this.activeInterrupted = true;
    this.activeTurnId = null;
    this.callbacks.onStateChange("Listening");

    // Measure actual output AnalyserNode RMS dropping below 0.003 (NOT JS stopAll time).
    const silence = await this.audio.measureOutputSilenceMs(onsetMs);

    this.callbacks.onTurnComplete({
      provider: this.id,
      responseLatencyMs,
      responseLatencyMethod,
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

  private pickReply(input: string): string {
    if (POLISH_HINT_RE.test(input)) {
      const reply = POLISH_REPLIES[this.replyIdxPl % POLISH_REPLIES.length];
      this.replyIdxPl++;
      return reply;
    }
    const reply = ENGLISH_REPLIES[this.replyIdxEn % ENGLISH_REPLIES.length];
    this.replyIdxEn++;
    return reply;
  }

  private cancelTimers(): void {
    for (const id of this.chunkTimers) {
      window.clearTimeout(id);
    }
    this.chunkTimers.length = 0;
  }

  private speakWithBrowserApi(text: string): void {
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = POLISH_HINT_RE.test(text) ? "pl-PL" : "en-US";
      utterance.rate = 1.04;
      window.speechSynthesis.speak(utterance);
    } catch {
      // Optional toggle; ignore synthesis errors silently.
    }
  }

  private stopSpeechSynthesis(): void {
    if (typeof window.speechSynthesis !== "undefined") {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore.
      }
    }
  }
}
