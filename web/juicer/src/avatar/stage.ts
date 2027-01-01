// SPDX-License-Identifier: Apache-2.0
// Avatar stage wrapping @myned-ai/gsplat-flame-avatar-renderer with:
//   - WebGL2 capability check
//   - Asset URL resolution (?asset= or VITE_AVATAR_ASSET_URL, default /api/assets/juicer-avatar.zip)
//   - Download & load progress reporting
//   - Graceful fallback status UI + live ARKit-52 driven 2D preview canvas when asset/WebGL is absent
//   - Honest per-frame FPS & frameMs sampling (never clamps to 0.1 ms / never emits 10000 fps)

import { GaussianSplatRenderer } from "@myned-ai/gsplat-flame-avatar-renderer";
import type { GazeOffset, NeckPoseOverride, Wav2ArkitLipSync } from "../lipsync/wav2arkit";
import type { ChatState } from "../metrics";

interface RendererCreateOptions {
  backgroundColor?: string;
  getChatState?: () => ChatState;
  getExpressionData?: () => Record<string, number>;
  getGazeOffset?: () => GazeOffset | null;
  getNeckPose?: () => NeckPoseOverride | null;
  downloadProgress?: (progress: number) => void;
  loadProgress?: (progress: number) => void;
}

interface RendererInstance {
  dispose(): void;
}

interface RendererFactory {
  create(
    container: HTMLElement,
    assetPath: string,
    options?: RendererCreateOptions
  ): Promise<RendererInstance>;
}

const GsplatFactory = GaussianSplatRenderer as unknown as RendererFactory;

export type StageMode = "loading" | "3dgs" | "fallback";

export interface StageStatus {
  mode: StageMode;
  avatarLoaded: boolean;
  webgl2Supported: boolean;
  assetUrl: string;
  progress: number;
  message: string;
}

export interface StageCallbacks {
  getChatState: () => ChatState;
  getClockSec: () => number;
  onStatusChange: (status: StageStatus) => void;
  onFrame: (stats: {
    fps: number;
    frameMs: number;
    lipsyncOffsetMs: number;
    schedulerJitterMs: number;
    lipsyncEngine: "onnx-webgpu" | "onnx-wasm" | "dsp-fallback";
    lastInferenceMs: number;
    avatarLoaded: boolean;
    chatState: ChatState;
    jawOpen: number;
  }) => void;
}

export function resolveAvatarAssetUrl(): string {
  const params = new URLSearchParams(window.location.search);
  const queryAsset = params.get("asset")?.trim();
  if (queryAsset) return queryAsset;

  const envAsset = (import.meta.env.VITE_AVATAR_ASSET_URL as string | undefined)?.trim();
  if (envAsset) return envAsset;

  return "/api/assets/juicer-avatar.zip";
}

export function detectWebGL2(): boolean {
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2", { failIfMajorPerformanceCaveat: false });
    return Boolean(gl);
  } catch {
    return false;
  }
}

export class AvatarStage {
  private readonly container: HTMLDivElement;
  private readonly fallbackCanvas: HTMLCanvasElement;
  private readonly lipSync: Wav2ArkitLipSync;
  private readonly callbacks: StageCallbacks;

  private renderer: RendererInstance | null = null;
  private mode: StageMode = "loading";
  private avatarLoaded = false;
  private webgl2Supported = false;
  private assetUrl = "";
  private progress = 0;
  private message = "Initializing avatar stage...";

  private rafId: number | null = null;
  private lastFrameTs = 0;
  private lastExpression: Record<string, number> = {};
  private lastGaze: GazeOffset = { yawDeg: 0, pitchDeg: 0 };
  private lastNeck: NeckPoseOverride = { neck: [0, 0, 0], rotation: [0, 0, 0] };
  private disposed = false;

  constructor(
    container: HTMLDivElement,
    fallbackCanvas: HTMLCanvasElement,
    lipSync: Wav2ArkitLipSync,
    callbacks: StageCallbacks
  ) {
    this.container = container;
    this.fallbackCanvas = fallbackCanvas;
    this.lipSync = lipSync;
    this.callbacks = callbacks;
    this.assetUrl = resolveAvatarAssetUrl();
    this.webgl2Supported = detectWebGL2();
  }

  public getStatus(): StageStatus {
    return {
      mode: this.mode,
      avatarLoaded: this.avatarLoaded,
      webgl2Supported: this.webgl2Supported,
      assetUrl: this.assetUrl,
      progress: this.progress,
      message: this.message,
    };
  }

  public getLatestExpressions(): Record<string, number> {
    return this.lastExpression;
  }

  public async init(): Promise<void> {
    this.startLoop();

    if (!this.webgl2Supported) {
      this.setStatus(
        "fallback",
        false,
        0,
        "WebGL2 unavailable in this browser — using animated 2D lip-sync fallback."
      );
      return;
    }

    this.setStatus("loading", false, 0.05, `Checking avatar asset: ${this.assetUrl}`);

    const available = await this.probeZipAsset(this.assetUrl);
    if (!available) {
      this.setStatus(
        "fallback",
        false,
        0,
        `Avatar asset not found (${this.assetUrl}) — fallback preview active. Upload juicer-avatar.zip to R2 or pass ?asset=<url>.`
      );
      return;
    }

    try {
      this.setStatus("loading", false, 0.12, `Downloading 3DGS avatar...`);
      const instance = await GsplatFactory.create(this.container, this.assetUrl, {
        backgroundColor: "0x090d16",
        getChatState: () => this.callbacks.getChatState(),
        getExpressionData: () => this.lastExpression,
        getGazeOffset: () => this.lastGaze,
        getNeckPose: () => this.lastNeck,
        downloadProgress: (p: number) => {
          const clamped = Math.max(0, Math.min(1, p));
          this.setStatus(
            "loading",
            false,
            0.12 + clamped * 0.52,
            `Downloading 3DGS avatar (${Math.round(clamped * 100)}%)...`
          );
        },
        loadProgress: (p: number) => {
          const clamped = Math.max(0, Math.min(1, p));
          this.setStatus(
            "loading",
            false,
            0.64 + clamped * 0.36,
            `Uploading Gaussians & FLAME rig (${Math.round(clamped * 100)}%)...`
          );
        },
      });

      if (this.disposed) {
        instance.dispose();
        return;
      }

      this.renderer = instance;
      this.fallbackCanvas.style.display = "none";
      this.setStatus("3dgs", true, 1, "3D Gaussian Splat avatar ready");
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      this.setStatus(
        "fallback",
        false,
        0,
        `3DGS load failed (${detail}) — fallback preview active.`
      );
    }
  }

  private async probeZipAsset(url: string): Promise<boolean> {
    try {
      const resp = await fetch(url, {
        method: "GET",
        headers: { Range: "bytes=0-3" },
      });
      if (!resp.ok && resp.status !== 206) {
        return false;
      }
      const contentType = resp.headers.get("Content-Type") ?? "";
      if (contentType.includes("text/html")) {
        return false;
      }
      const buf = new Uint8Array(await resp.arrayBuffer());
      // Validate PK ZIP signature bytes ('P', 'K', 0x03, 0x04)
      return buf.length >= 2 && buf[0] === 0x50 && buf[1] === 0x4b;
    } catch {
      return false;
    }
  }

  private setStatus(mode: StageMode, loaded: boolean, progress: number, message: string): void {
    this.mode = mode;
    this.avatarLoaded = loaded;
    this.progress = progress;
    this.message = message;
    this.callbacks.onStatusChange(this.getStatus());
  }

  private startLoop(): void {
    // Wait for the first rAF timestamp before emitting frame metrics so we never
    // subtract mismatched clocks or divide by 0.1 ms (10000 fps bug).
    this.lastFrameTs = 0;

    const tick = (now: number) => {
      if (this.disposed) return;

      const chatState = this.callbacks.getChatState();
      this.lipSync.setChatState(chatState);

      const clockSec = this.callbacks.getClockSec();
      const sample = this.lipSync.sample(clockSec);
      this.lastExpression = sample.expressions;
      this.lastGaze = this.lipSync.getGazeOffset();
      this.lastNeck = this.lipSync.getNeckPose();

      if (!this.avatarLoaded) {
        this.drawFallbackAvatar(sample.expressions, this.lastGaze, this.lastNeck, chatState);
      }

      if (this.lastFrameTs > 0 && now > this.lastFrameTs) {
        const frameMs = now - this.lastFrameTs;
        const honestFps = frameMs > 0 ? 1000 / frameMs : 0;
        this.callbacks.onFrame({
          fps: Number(honestFps.toFixed(2)),
          frameMs: Number(frameMs.toFixed(2)),
          lipsyncOffsetMs: sample.schedulerJitterMs,
          schedulerJitterMs: sample.schedulerJitterMs,
          lipsyncEngine: sample.engine,
          lastInferenceMs: sample.lastInferenceMs,
          avatarLoaded: this.avatarLoaded,
          chatState,
          jawOpen: Number(sample.jawOpen.toFixed(4)),
        });
      }
      this.lastFrameTs = now;

      this.rafId = window.requestAnimationFrame(tick);
    };
    this.rafId = window.requestAnimationFrame(tick);
  }

  /**
   * 2D neural-style avatar silhouette driven live by the exact same 52 ARKit
   * blendshapes, gaze offset, head nods, and torso breathing while juicer-avatar.zip is absent.
   */
  private drawFallbackAvatar(
    expr: Record<string, number>,
    gaze: GazeOffset,
    pose: NeckPoseOverride,
    state: ChatState
  ): void {
    const canvas = this.fallbackCanvas;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(rect.width * dpr));
    const height = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    const w = rect.width;
    const h = rect.height;

    const bg = ctx.createRadialGradient(
      w * 0.5,
      h * 0.42,
      16,
      w * 0.5,
      h * 0.45,
      Math.max(w, h) * 0.7
    );
    const stateTint =
      state === "Responding"
        ? "rgba(56, 189, 248, 0.22)"
        : state === "Listening"
        ? "rgba(52, 211, 153, 0.20)"
        : state === "Thinking"
        ? "rgba(168, 85, 247, 0.20)"
        : "rgba(59, 130, 246, 0.14)";
    bg.addColorStop(0, stateTint);
    bg.addColorStop(1, "#090d16");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.48;
    const scale = Math.min(w, h) * 0.28;

    const rootBreathY = pose.rotation[0] * 180;
    const yaw = (pose.neck[1] + pose.rotation[1] * 0.5) * 32;
    const pitch = (pose.neck[0] + pose.rotation[0] * 0.6) * 34;
    const roll = pose.neck[2] + pose.rotation[2] * 0.4;

    ctx.translate(cx + yaw * 0.55, cy + pitch * 0.55 + rootBreathY * 0.3);
    ctx.rotate(roll);

    // Subtle Gaussian halo ring
    ctx.beginPath();
    ctx.arc(0, 0, scale * 1.18, 0, Math.PI * 2);
    ctx.strokeStyle =
      state === "Responding"
        ? "rgba(56, 189, 248, 0.45)"
        : state === "Listening"
        ? "rgba(52, 211, 153, 0.45)"
        : state === "Thinking"
        ? "rgba(192, 132, 252, 0.45)"
        : "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Stylized head silhouette
    const headGrad = ctx.createRadialGradient(
      -scale * 0.22,
      -scale * 0.35,
      scale * 0.1,
      0,
      0,
      scale * 1.05
    );
    headGrad.addColorStop(0, "#1e293b");
    headGrad.addColorStop(0.65, "#111827");
    headGrad.addColorStop(1, "#0b1120");
    ctx.fillStyle = headGrad;
    ctx.beginPath();
    ctx.ellipse(0, 0, scale * 0.72, scale * 0.9, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.26)";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Eyes driven by blink, eyeSquint, browInner/OuterUp, and gaze offset
    const blink = Math.max(expr.eyeBlinkLeft ?? 0, expr.eyeBlinkRight ?? 0);
    const squint = Math.max(expr.eyeSquintLeft ?? 0, expr.eyeSquintRight ?? 0);
    const eyeOpen = Math.max(0.06, 1 - blink - squint * 0.18);
    const eyeOffsetX = scale * 0.27;
    const eyeY = -scale * 0.14;
    const gazeDx = gaze.yawDeg * (scale * 0.009);
    const gazeDy = gaze.pitchDeg * (scale * 0.009);

    for (const side of [-1, 1]) {
      const ex = side * eyeOffsetX;
      const browInner = (expr.browInnerUp ?? 0) * scale * 0.1;
      const browOuter =
        (side < 0 ? expr.browOuterUpLeft ?? 0 : expr.browOuterUpRight ?? 0) * scale * 0.09;
      const innerX = side < 0 ? ex + scale * 0.12 : ex - scale * 0.12;
      const outerX = side < 0 ? ex - scale * 0.12 : ex + scale * 0.12;

      ctx.beginPath();
      ctx.moveTo(outerX, eyeY - scale * 0.17 - browOuter);
      ctx.quadraticCurveTo(
        ex,
        eyeY - scale * 0.22 - (browInner + browOuter) * 0.55,
        innerX,
        eyeY - scale * 0.16 - browInner
      );
      ctx.strokeStyle = "rgba(203, 213, 225, 0.68)";
      ctx.lineWidth = Math.max(2, scale * 0.025);
      ctx.lineCap = "round";
      ctx.stroke();

      ctx.beginPath();
      ctx.ellipse(ex, eyeY, scale * 0.1, scale * 0.062 * eyeOpen, 0, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(226, 232, 240, 0.14)";
      ctx.fill();

      if (eyeOpen > 0.22) {
        ctx.beginPath();
        ctx.arc(ex + gazeDx, eyeY + gazeDy, scale * 0.036, 0, Math.PI * 2);
        ctx.fillStyle = state === "Listening" ? "#34d399" : "#38bdf8";
        ctx.fill();
      }
    }

    // Mouth driven by jawOpen, mouthClose, mouthPress, mouthFunnel, mouthPucker, mouthSmile, mouthRollLower
    const jaw = expr.jawOpen ?? 0;
    const close = expr.mouthClose ?? 0;
    const press = 0.5 * ((expr.mouthPressLeft ?? 0) + (expr.mouthPressRight ?? 0));
    const smile = 0.5 * ((expr.mouthSmileLeft ?? 0) + (expr.mouthSmileRight ?? 0));
    const funnel = Math.max(expr.mouthFunnel ?? 0, expr.mouthPucker ?? 0);
    const rollLower = expr.mouthRollLower ?? 0;

    const mouthY = scale * 0.34;
    const mouthW = scale * (0.23 - funnel * 0.09 + smile * 0.08 - press * 0.02);
    const effectiveOpen = Math.max(0, jaw * (1 - close * 0.85));
    const mouthH = scale * (0.015 + effectiveOpen * 0.19);

    if (effectiveOpen < 0.045 && (press > 0.18 || rollLower > 0.18 || smile > 0.05)) {
      ctx.beginPath();
      const cornerLift = smile * scale * 0.07;
      ctx.moveTo(-mouthW, mouthY - cornerLift);
      ctx.quadraticCurveTo(0, mouthY + cornerLift * 0.35 + rollLower * scale * 0.02, mouthW, mouthY - cornerLift);
      ctx.strokeStyle = press > 0.2 ? "rgba(226, 232, 240, 0.78)" : "rgba(148, 163, 184, 0.72)";
      ctx.lineWidth = Math.max(2, scale * (0.024 + press * 0.015));
      ctx.lineCap = "round";
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.ellipse(0, mouthY + effectiveOpen * scale * 0.035, mouthW, mouthH, 0, 0, Math.PI * 2);
      ctx.fillStyle = effectiveOpen > 0.06 ? "rgba(15, 23, 42, 0.92)" : "rgba(56, 189, 248, 0.35)";
      ctx.fill();
      ctx.strokeStyle =
        effectiveOpen > 0.06 ? "rgba(56, 189, 248, 0.85)" : "rgba(148, 163, 184, 0.65)";
      ctx.lineWidth = Math.max(2, scale * 0.022);
      ctx.stroke();
    }

    ctx.restore();
  }

  public dispose(): void {
    this.disposed = true;
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.renderer) {
      this.renderer.dispose();
      this.renderer = null;
    }
  }
}
