// SPDX-License-Identifier: Apache-2.0

export interface SparkLiveOptions {
  url?: string;
  entity?: string;
  mic?: boolean;
  camera?: boolean;
}

export interface DirectOptions {
  mood?: string;
  gesture?: string;
}

export interface SpeakOptions {
  entity?: string;
  mood?: string;
  voiceRegister?: "warm" | "curious" | "playful" | "excited" | "soft" | "thoughtful" | "";
}

export class SparkLiveClient extends EventTarget {
  url: string;
  entity: string;
  micEnabled: boolean;
  cameraEnabled: boolean;
  screenEnabled: boolean;
  connected: boolean;

  constructor(options?: SparkLiveOptions);
  health(): Promise<Record<string, unknown>>;
  connect(videoEl?: HTMLVideoElement | null, opts?: { mic?: boolean; camera?: boolean }): Promise<void>;
  disconnect(): Promise<void>;
  startCamera(opts?: { intervalMs?: number; width?: number; height?: number }): Promise<void>;
  stopCamera(): Promise<void>;
  startScreen(opts?: { intervalMs?: number; maxWidth?: number; quality?: number }): Promise<void>;
  stopScreen(): Promise<void>;
  sendText(text: string, opts?: { attachCamera?: boolean; attachScreen?: boolean }): void;
  respondApproval(
    approvalId: string,
    decision: "allow_once" | "allow_session" | "allow_always" | "deny"
  ): Promise<Record<string, unknown>>;
  speak(text: string, opts?: SpeakOptions): Promise<Record<string, unknown>>;
  direct(opts?: DirectOptions): Promise<Record<string, unknown>>;
  bargeIn(): Promise<Record<string, unknown>>;
  emergencyStop(reason?: string): Promise<Record<string, unknown>>;
  switchEntity(entity: string, opts?: { mood?: string }): Promise<Record<string, unknown>>;
  setBridgeConfig(patch: Record<string, unknown>): Promise<Record<string, unknown>>;
}

export class SparkLiveElement extends HTMLElement {
  video: HTMLVideoElement;
  client: SparkLiveClient | null;
  connect(opts?: { mic?: boolean; camera?: boolean }): Promise<void>;
  disconnect(): Promise<void>;
  startScreen(opts?: { intervalMs?: number; maxWidth?: number; quality?: number }): Promise<void> | undefined;
  stopScreen(): Promise<void> | undefined;
  sendText(text: string, opts?: { attachCamera?: boolean; attachScreen?: boolean }): void;
  respondApproval(
    approvalId: string,
    decision: "allow_once" | "allow_session" | "allow_always" | "deny"
  ): Promise<Record<string, unknown>> | undefined;
  speak(text: string, opts?: SpeakOptions): Promise<Record<string, unknown>> | undefined;
  direct(opts?: DirectOptions): Promise<Record<string, unknown>> | undefined;
  bargeIn(): Promise<Record<string, unknown>> | undefined;
  emergencyStop(reason?: string): Promise<Record<string, unknown>> | undefined;
}
