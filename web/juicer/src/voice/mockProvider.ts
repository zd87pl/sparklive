// SPDX-License-Identifier: Apache-2.0
// MockVoiceProvider: realistic bilingual (Polish + English) Juicer replies with
// synthesized 16 kHz speech-like PCM routed through WebAudio + Wav2ArkitLipSync.

import type { Wav2ArkitLipSync } from "../lipsync/wav2arkit";
import { AudioPipeline, LIPSYNC_SAMPLE_RATE, synthesizeSpeechLikePcm } from "./audioPipeline";
import type { VoiceProvider, VoiceProviderCallbacks } from "./types";

const POLISH_REPLIES = [
  "Cześć! Działam w trybie lokalnym mock i renderuję twarz 3D Gaussian Splat prosto w przeglądarce. Synchronizacja ust i przerwanie mowy są już gotowe!",
  "Wszystko śmiga na zegarze WebAudio 16 kHz. Kiedy przełączysz klucz XAI_API_KEY na Workerze, od razu przejdę na prawdziwy strumień Grok Voice!",
  "Jasne! Najpierw używam szybkiego fallbacku DSP o opóźnieniu poniżej 20 ms, a po załadowaniu modelu ONNX mogę przejść na WebGPU albo WASM.",
  "Gdy tylko klikniesz Interrupt, wciśniesz spację albo zaczniesz mówić, natychmiast zatrzymuję audio i wracam do stanu słuchania.",
];

const ENGLISH_REPLIES = [
  "Hey! I'm Juicer running on the local mock voice provider with real 16 kHz WebAudio PCM driving ARKit blendshapes right in your browser.",
  "My architecture pairs a stateless Cloudflare Worker proxy with @myned-ai/gsplat-flame-avatar-renderer and swappable voice providers. Set XAI_API_KEY to go live on Grok Voice!",
  "Right now DSP formant lip-sync keeps mouth timing under 20 milliseconds immediately, and wav2arkit_cpu.onnx upgrades seamlessly via WebGPU or WASM when available.",
  "Interruption is wired straight into WebAudio: hit Interrupt, press Space, or speak over me and I'll flush every pending audio buffer and snap back to Listening.",
];

const POLISH_HINT_RE = /[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]|\b(cześć|czesc|jak|dzięki|dzieki|jest|opowiedz|wyjaśnij|wyjasnij|co|gdzie|kiedy|juicer.*masz)\b/i;

export class MockVoiceProvider implements VoiceProvider {
  public readonly id = "mock" as const;
  public readonly label = "Mock Voice (Bilingual PL/EN)";

  private readonly audio: AudioPipeline;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly callbacks: VoiceProviderCallbacks;

  private speechApiEnabled = false;
  private turnSeq = 0;
  private replyIdxPl = 0;
  private replyIdxEn = 0;

  private activeTurnId: number | null = null;
  private activeTurnStartMs = 0;
  private activeFirstAudioMs: number | null = null;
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

  public async connect(): Promise<void> {
    this.callbacks.onStateChange("Idle");
    this.callbacks.onStatus("Mock voice ready (bilingual PL/EN, synthesized 16 kHz PCM)");
  }

  public disconnect(): void {
    this.cancelTimers();
    this.audio.stopAll();
    this.stopSpeechSynthesis();
    this.callbacks.onStateChange("Idle");
  }

  public setSpeechApiEnabled(enabled: boolean): void {
    this.speechApiEnabled = enabled;
    if (!enabled) this.stopSpeechSynthesis();
  }

  public isMicActive(): boolean {
    return this.audio.isMicRunning();
  }

  public async startMic(): Promise<void> {
    await this.audio.startMic({
      vadThreshold: 0.055,
      onVadSpeechStart: () => {
        if (this.activeTurnId !== null) {
          this.interrupt();
        }
      },
    });
    this.callbacks.onStateChange("Listening");
    this.callbacks.onStatus("Mic listening (VAD barge-in active)");
  }

  public stopMic(): void {
    this.audio.stopMic();
    if (this.activeTurnId === null) {
      this.callbacks.onStateChange("Idle");
    }
    this.callbacks.onStatus("Mic stopped");
  }

  public async sendText(text: string): Promise<void> {
    const trimmed = text.trim();
    if (!trimmed) return;

    // Cancel any overlapping reply cleanly first.
    if (this.activeTurnId !== null) {
      this.interrupt();
    }

    const turnId = ++this.turnSeq;
    const turnStartMs = performance.now();
    this.activeTurnId = turnId;
    this.activeTurnStartMs = turnStartMs;
    this.activeFirstAudioMs = null;
    this.activeInterrupted = false;

    this.callbacks.onUserTranscript(trimmed);
    this.callbacks.onStateChange("Thinking");

    const reply = this.pickReply(trimmed);
    const pcm = synthesizeSpeechLikePcm(reply, LIPSYNC_SAMPLE_RATE);

    // Brief realistic thinking tick before first audio chunk.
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

    if (this.speechApiEnabled && typeof window.speechSynthesis !== "undefined") {
      this.speakWithBrowserApi(reply);
    }

    // Stream PCM in 200 ms chunks so barge-in can abort cleanly mid-utterance.
    const chunkSamples = Math.floor(LIPSYNC_SAMPLE_RATE * 0.2);
    const totalChunks = Math.ceil(pcm.length / chunkSamples);

    for (let i = 0; i < totalChunks; i++) {
      if (this.activeTurnId !== turnId || this.activeInterrupted) {
        return;
      }
      const start = i * chunkSamples;
      const end = Math.min(pcm.length, start + chunkSamples);
      const chunk = pcm.subarray(start, end);

      this.audio.enqueuePcm16k(chunk);

      if (this.activeFirstAudioMs === null) {
        this.activeFirstAudioMs = performance.now();
      }
    }

    const durationMs = Math.round((pcm.length / LIPSYNC_SAMPLE_RATE) * 1000);
    const finishId = window.setTimeout(() => {
      if (this.activeTurnId !== turnId || this.activeInterrupted) return;
      const responseLatencyMs =
        this.activeFirstAudioMs !== null
          ? Number((this.activeFirstAudioMs - this.activeTurnStartMs).toFixed(2))
          : null;
      this.activeTurnId = null;
      this.callbacks.onStateChange(this.audio.isMicRunning() ? "Listening" : "Idle");
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs,
        bargeInMs: null,
        lipsyncOffsetMs: this.lipSync.getLastOffsetMs(),
        interrupted: false,
      });
    }, durationMs + 40);
    this.chunkTimers.push(finishId);
  }

  public interrupt(): number {
    const t0 = performance.now();
    this.cancelTimers();
    this.stopSpeechSynthesis();
    this.audio.stopAll();
    const bargeInMs = Number((performance.now() - t0).toFixed(2));

    const hadActiveTurn = this.activeTurnId !== null;
    const responseLatencyMs =
      this.activeFirstAudioMs !== null
        ? Number((this.activeFirstAudioMs - this.activeTurnStartMs).toFixed(2))
        : null;

    this.activeInterrupted = true;
    this.activeTurnId = null;
    this.callbacks.onStateChange("Listening");

    if (hadActiveTurn) {
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs,
        bargeInMs,
        lipsyncOffsetMs: this.lipSync.getLastOffsetMs(),
        interrupted: true,
      });
    } else {
      // Record manual barge-in stop measurement even if triggered between turns.
      this.callbacks.onTurnComplete({
        provider: this.id,
        responseLatencyMs: null,
        bargeInMs,
        lipsyncOffsetMs: 0,
        interrupted: true,
      });
    }

    return bargeInMs;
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
