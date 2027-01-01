// SPDX-License-Identifier: Apache-2.0
// Clean swappable voice provider contract (MockVoiceProvider / XaiRealtimeVoiceProvider).

import type { ChatState } from "../metrics";

export type VoiceProviderId = "mock" | "xai";
export type ConnectionState = "disconnected" | "connecting" | "connected";

export interface TurnMetricsEvent {
  provider: VoiceProviderId;
  responseLatencyMs: number | null;
  responseLatencyMethod?: string;
  bargeInMs: number | null;
  bargeInMethod?: string;
  lipsyncOffsetMs: number; // Back-compat alias for schedulerJitterMs
  schedulerJitterMs: number;
  interrupted: boolean;
}

export interface SessionTimeouts {
  idleTimeoutSec: number;
  maxSessionSec: number;
}

export interface VoiceProviderCallbacks {
  onStateChange: (state: ChatState) => void;
  onConnectionChange?: (state: ConnectionState, reason?: string) => void;
  onUserTranscript: (text: string) => void;
  onAssistantText: (text: string, isFinal: boolean) => void;
  onTurnComplete: (metrics: TurnMetricsEvent) => void;
  onStatus: (message: string) => void;
  onError: (message: string) => void;
}

export interface VoiceProvider {
  readonly id: VoiceProviderId;
  readonly label: string;
  connect(): Promise<void>;
  disconnect(reason?: string): void;
  isConnected(): boolean;
  getSessionElapsedSec(): number;
  setTimeouts(timeouts: SessionTimeouts): void;
  sendText(text: string): Promise<void>;
  sendAudioTurn(pcm16kBase64: string, sampleRate?: number): Promise<void>;
  startMic(): Promise<void>;
  stopMic(): void;
  setPushToTalkMode(enabled: boolean): void;
  commitPushToTalk(): void;
  interrupt(userSpeechOnsetMs?: number): Promise<number | null>;
  setSpeechApiEnabled(enabled: boolean): void;
  isMicActive(): boolean;
}
