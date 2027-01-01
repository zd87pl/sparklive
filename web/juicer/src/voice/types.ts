// SPDX-License-Identifier: Apache-2.0
// Clean swappable voice provider contract (MockVoiceProvider / XaiRealtimeVoiceProvider).

import type { ChatState } from "../metrics";

export type VoiceProviderId = "mock" | "xai";

export interface TurnMetricsEvent {
  provider: VoiceProviderId;
  responseLatencyMs: number | null;
  bargeInMs: number | null;
  lipsyncOffsetMs: number;
  interrupted: boolean;
}

export interface VoiceProviderCallbacks {
  onStateChange: (state: ChatState) => void;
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
  disconnect(): void;
  sendText(text: string): Promise<void>;
  startMic(): Promise<void>;
  stopMic(): void;
  interrupt(): number; // Returns exact bargeInMs (interrupt -> audio + mouth stopped)
  setSpeechApiEnabled(enabled: boolean): void;
  isMicActive(): boolean;
}
