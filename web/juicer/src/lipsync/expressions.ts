// SPDX-License-Identifier: Apache-2.0
// Procedural facial expressions & natural life controller blended seamlessly with lip sync:
//   - Random eye blinks every 2.0-6.0 s (asymmetric ~150 ms close/open, ~20% double-blink, eyeSquint coupling)
//   - Saccadic eye gaze fixations every 1.2-4.0 s with micro-drift and state-dependent eye contact
//   - Micro head motion & speech-stress nods + listening tilt/nods + ~0.22 Hz idle breathing
//   - Eyebrow lifts on speech stresses and questions ("?"), micro-brow motion in Thinking
//   - Warm slight smile while Listening (mouthSmileLeft/Right ~0.14, cheekSquintLeft/Right ~0.06)

import type { ChatState } from "../metrics";
import { clamp01, type ExpressionMap } from "./arkit";

export interface GazeOffset {
  yawDeg: number;
  pitchDeg: number;
}

export interface NeckPoseOverride {
  neck: [number, number, number];
  rotation: [number, number, number];
}

function randRange(min: number, max: number): number {
  return min + Math.random() * (max - min);
}

export class ExpressionController {
  private chatState: ChatState = "Idle";
  private lastTickSec = -1;

  // Eye blinks (2.0-6.0 s interval, ~150 ms asymmetric curve, ~20% double blink)
  private nextBlinkAtSec = randRange(2.0, 4.5);
  private blinkStartSec = -10;
  private isDoubleBlink = false;

  // Saccadic eye gaze fixations (1.2-4.0 s interval)
  private nextSaccadeAtSec = randRange(1.2, 2.8);
  private gazeTargetYaw = 0;
  private gazeTargetPitch = 0;
  private gazeCurrentYaw = 0;
  private gazeCurrentPitch = 0;

  // Speech stress & nod envelope
  private stressBrowEnv = 0;
  private questionBrowUntilSec = -10;
  private questionBrowEnv = 0;
  private lastStressNodSec = -10;
  private nodStartSec = -10;
  private nodStrength = 0;

  // Active listening periodic encouraging nods (every 2.0-3.5 s)
  private nextListenNodAtSec = randRange(2.0, 3.5);
  private listenNodStartSec = -10;

  // Smoothly blended pose channels so state changes never snap
  private smoothNeckPitch = 0;
  private smoothNeckYaw = 0;
  private smoothNeckRoll = 0;
  private smoothRootPitch = 0;
  private smoothRootYaw = 0;
  private smoothRootRoll = 0;

  // Smoothly blended state smile / cheek squint
  private smoothSmileBias = 0.04;
  private smoothCheekBias = 0.02;

  private lastGaze: GazeOffset = { yawDeg: 0, pitchDeg: 0 };
  private lastPose: NeckPoseOverride = {
    neck: [0, 0, 0],
    rotation: [0, 0, 0],
  };

  public setChatState(state: ChatState): void {
    this.chatState = state;
  }

  public notifyQuestion(wallSec: number, holdSec = 2.4): void {
    this.questionBrowUntilSec = Math.max(this.questionBrowUntilSec, wallSec + holdSec);
  }

  public notifySpeechStress(wallSec: number, strength: number): void {
    const clamped = clamp01(strength);
    if (clamped < 0.15) return;
    this.stressBrowEnv = Math.max(this.stressBrowEnv, clamped * 0.55);

    if (wallSec - this.lastStressNodSec >= 0.36) {
      this.lastStressNodSec = wallSec;
      this.nodStartSec = wallSec;
      this.nodStrength = clamped;
    }
  }

  /**
   * Update procedural state and blend subtle expressions onto `expr` (mutated in place).
   */
  public apply(
    expr: ExpressionMap,
    wallSec: number,
    isSpeaking: boolean,
    jawOpen: number
  ): { gaze: GazeOffset; pose: NeckPoseOverride } {
    const rawDt = this.lastTickSec >= 0 ? wallSec - this.lastTickSec : 1 / 60;
    this.lastTickSec = wallSec;
    const dt = Math.max(0.004, Math.min(0.1, rawDt));

    // 1. Eye blinks + subtle eyeSquint coupling.
    const blink = this.computeBlink(wallSec);
    expr.eyeBlinkLeft = clamp01(blink);
    expr.eyeBlinkRight = clamp01(blink);
    const blinkSquint = blink * 0.22;
    expr.eyeSquintLeft = clamp01(Math.max(expr.eyeSquintLeft ?? 0, blinkSquint));
    expr.eyeSquintRight = clamp01(Math.max(expr.eyeSquintRight ?? 0, blinkSquint));

    // 2. Eye saccades & micro-drift.
    this.updateGaze(wallSec, dt);

    // 3. Eyebrows: speech stresses, question lift (sustained on "?"), Thinking micro-brow, Idle breathing.
    const stressDecay = Math.exp(-dt / 0.28);
    this.stressBrowEnv *= stressDecay;

    const questionTarget = wallSec <= this.questionBrowUntilSec ? 0.34 : 0;
    const qTau = questionTarget > this.questionBrowEnv ? 0.11 : 0.42;
    this.questionBrowEnv += (questionTarget - this.questionBrowEnv) * (1 - Math.exp(-dt / qTau));

    let stateBrowInner = 0;
    let stateBrowOuter = 0;
    let stateBrowDown = 0;

    // Neutral slow idle breathing ~0.22 Hz (~4.5 s period).
    const breathWave = Math.sin(wallSec * 2 * Math.PI * 0.22);
    if (this.chatState === "Idle" && !isSpeaking) {
      stateBrowInner = (breathWave * 0.5 + 0.5) * 0.04;
      stateBrowOuter = (breathWave * 0.5 + 0.5) * 0.025;
    } else if (this.chatState === "Thinking") {
      // Subtle reflective micro-brow motion.
      const thinkWave = Math.sin(wallSec * 1.15) * 0.5 + 0.5;
      stateBrowInner = 0.09 + thinkWave * 0.08;
      stateBrowOuter = 0.03;
      stateBrowDown = 0.04 + (1 - thinkWave) * 0.05;
    } else if (this.chatState === "Listening") {
      // Slightly engaged attentive brows.
      stateBrowInner = 0.06 + (breathWave * 0.5 + 0.5) * 0.02;
      stateBrowOuter = 0.04;
    }

    const totalBrowInner = clamp01(
      Math.max(expr.browInnerUp ?? 0, this.stressBrowEnv * 0.72 + this.questionBrowEnv + stateBrowInner)
    );
    const totalBrowOuter = clamp01(
      Math.max(
        expr.browOuterUpLeft ?? 0,
        expr.browOuterUpRight ?? 0,
        this.stressBrowEnv * 0.48 + this.questionBrowEnv * 0.78 + stateBrowOuter
      )
    );
    expr.browInnerUp = Math.min(0.68, totalBrowInner);
    expr.browOuterUpLeft = Math.min(0.58, totalBrowOuter);
    expr.browOuterUpRight = Math.min(0.58, totalBrowOuter);
    if (stateBrowDown > 0) {
      expr.browDownLeft = clamp01(Math.max(expr.browDownLeft ?? 0, stateBrowDown));
      expr.browDownRight = clamp01(Math.max(expr.browDownRight ?? 0, stateBrowDown));
    }

    // 4. Warm slight smile while Listening (mouthSmileLeft/Right ~0.14, cheekSquintLeft/Right ~0.06).
    const smileTarget =
      this.chatState === "Listening" && !isSpeaking
        ? 0.14
        : this.chatState === "Idle" && !isSpeaking
        ? 0.045
        : this.chatState === "Thinking" && !isSpeaking
        ? 0.02
        : 0.0;
    const cheekTarget =
      this.chatState === "Listening" && !isSpeaking
        ? 0.06
        : this.chatState === "Idle" && !isSpeaking
        ? 0.015
        : 0.0;
    const smileAlpha = 1 - Math.exp(-dt / 0.28);
    this.smoothSmileBias += (smileTarget - this.smoothSmileBias) * smileAlpha;
    this.smoothCheekBias += (cheekTarget - this.smoothCheekBias) * smileAlpha;

    if (!isSpeaking) {
      expr.mouthSmileLeft = clamp01(Math.max(expr.mouthSmileLeft ?? 0, this.smoothSmileBias));
      expr.mouthSmileRight = clamp01(Math.max(expr.mouthSmileRight ?? 0, this.smoothSmileBias));
      expr.cheekSquintLeft = clamp01(Math.max(expr.cheekSquintLeft ?? 0, this.smoothCheekBias));
      expr.cheekSquintRight = clamp01(Math.max(expr.cheekSquintRight ?? 0, this.smoothCheekBias));
    }

    // 5. Micro head/neck motion, speech-stress nods, listening tilt/nods, and idle breathing.
    this.updatePose(wallSec, dt, isSpeaking, jawOpen, breathWave);

    return { gaze: this.lastGaze, pose: this.lastPose };
  }

  public getGazeOffset(): GazeOffset {
    return this.lastGaze;
  }

  public getNeckPose(): NeckPoseOverride {
    return this.lastPose;
  }

  /**
   * Asymmetric blink curve (~150 ms total): fast close (~55 ms), tiny hold (~10 ms),
   * smoother open (~85 ms). ~20% double-blink chance, 2.0-6.0 s interval.
   */
  private computeBlink(wallSec: number): number {
    if (wallSec >= this.nextBlinkAtSec) {
      this.blinkStartSec = wallSec;
      this.isDoubleBlink = Math.random() < 0.2;
      this.nextBlinkAtSec = wallSec + randRange(2.0, 6.0);
    }

    const elapsed = wallSec - this.blinkStartSec;
    const primary = this.evalAsymmetricBlink(elapsed, 0.15);
    if (primary > 0) return primary;

    if (this.isDoubleBlink) {
      return this.evalAsymmetricBlink(elapsed - 0.22, 0.135);
    }
    return 0;
  }

  private evalAsymmetricBlink(t: number, duration: number): number {
    if (t < 0 || t >= duration) return 0;
    const closeEnd = duration * 0.36; // ~54 ms
    const holdEnd = duration * 0.43; // ~10 ms hold
    if (t < closeEnd) {
      const u = t / closeEnd;
      // Fast ease-in close
      return u * u;
    }
    if (t < holdEnd) {
      return 1;
    }
    const u = (t - holdEnd) / (duration - holdEnd);
    // Smoother ease-out open (~85 ms)
    return 1 - (1 - Math.pow(1 - u, 2.1));
  }

  private updateGaze(wallSec: number, dt: number): void {
    if (wallSec >= this.nextSaccadeAtSec) {
      this.nextSaccadeAtSec = wallSec + randRange(1.2, 4.0);

      if (this.chatState === "Listening" || this.chatState === "Responding") {
        // Steadier eye contact anchored close to camera.
        this.gazeTargetYaw = randRange(-1.7, 1.7);
        this.gazeTargetPitch = randRange(-1.1, 1.1);
      } else if (this.chatState === "Thinking") {
        // Reflective glances slightly up and to the side.
        const side = Math.random() < 0.5 ? -1 : 1;
        this.gazeTargetYaw = side * randRange(2.4, 5.6);
        this.gazeTargetPitch = randRange(1.6, 4.4);
      } else {
        // Idle relaxed fixations.
        this.gazeTargetYaw = randRange(-3.2, 3.2);
        this.gazeTargetPitch = randRange(-1.8, 1.8);
      }
    }

    // Crisp saccade transition (~90 ms time constant).
    const saccadeAlpha = 1 - Math.exp(-dt / 0.085);
    this.gazeCurrentYaw += (this.gazeTargetYaw - this.gazeCurrentYaw) * saccadeAlpha;
    this.gazeCurrentPitch += (this.gazeTargetPitch - this.gazeCurrentPitch) * saccadeAlpha;

    // Gentle physiological micro-drift.
    const driftYaw = Math.sin(wallSec * 0.53) * 0.35 + Math.sin(wallSec * 1.41) * 0.18;
    const driftPitch = Math.cos(wallSec * 0.41) * 0.25 + Math.sin(wallSec * 1.13) * 0.12;

    this.lastGaze = {
      yawDeg: Number((this.gazeCurrentYaw + driftYaw).toFixed(3)),
      pitchDeg: Number((this.gazeCurrentPitch + driftPitch).toFixed(3)),
    };
  }

  private updatePose(
    wallSec: number,
    dt: number,
    isSpeaking: boolean,
    jawOpen: number,
    breathWave: number
  ): void {
    // Organic damped nod from speech stress peaks.
    let stressNodPitch = 0;
    const nodElapsed = wallSec - this.nodStartSec;
    if (nodElapsed >= 0 && nodElapsed < 0.55) {
      stressNodPitch =
        Math.sin((nodElapsed / 0.55) * Math.PI) *
        Math.exp(-nodElapsed * 2.2) *
        0.045 *
        this.nodStrength;
    }

    // Periodic encouraging nods during Listening (every 2.0-3.5 s).
    let listenNodPitch = 0;
    if (this.chatState === "Listening") {
      if (wallSec >= this.nextListenNodAtSec) {
        this.listenNodStartSec = wallSec;
        this.nextListenNodAtSec = wallSec + randRange(2.0, 3.5);
      }
      const lElapsed = wallSec - this.listenNodStartSec;
      if (lElapsed >= 0 && lElapsed < 0.65) {
        listenNodPitch = Math.sin((lElapsed / 0.65) * Math.PI) * 0.036;
      }
    }

    // Conversational yaw/roll drift scaled by state.
    const convScale = isSpeaking || this.chatState === "Responding" ? 1.3 : 1.0;
    const driftYaw = (Math.sin(wallSec * 0.37) * 0.022 + Math.sin(wallSec * 0.83) * 0.01) * convScale;
    const driftRoll = (Math.sin(wallSec * 0.27) * 0.012 + Math.cos(wallSec * 0.61) * 0.006) * convScale;

    let targetNeckPitch = breathWave * 0.012 + stressNodPitch + jawOpen * 0.028;
    let targetNeckYaw = driftYaw;
    let targetNeckRoll = driftRoll;

    // Gentle torso/root breathing at ~0.22 Hz.
    let targetRootPitch = breathWave * 0.016;
    let targetRootYaw = Math.sin(wallSec * 0.19) * 0.012;
    let targetRootRoll = Math.sin(wallSec * 0.15) * 0.008;

    if (this.chatState === "Listening") {
      // Attentive slight head tilt and forward lean + encouraging nods.
      targetNeckPitch += 0.028 + listenNodPitch;
      targetNeckRoll += 0.032;
      targetRootPitch += 0.02;
    } else if (this.chatState === "Thinking") {
      // Reflective slight lift and head tilt.
      targetNeckPitch -= 0.022;
      targetNeckYaw += 0.026 * Math.sin(wallSec * 0.32);
      targetNeckRoll -= 0.024;
    } else if (isSpeaking || this.chatState === "Responding") {
      targetRootPitch += stressNodPitch * 0.35;
    }

    const alpha = 1 - Math.exp(-dt / 0.16);
    this.smoothNeckPitch += (targetNeckPitch - this.smoothNeckPitch) * alpha;
    this.smoothNeckYaw += (targetNeckYaw - this.smoothNeckYaw) * alpha;
    this.smoothNeckRoll += (targetNeckRoll - this.smoothNeckRoll) * alpha;
    this.smoothRootPitch += (targetRootPitch - this.smoothRootPitch) * alpha;
    this.smoothRootYaw += (targetRootYaw - this.smoothRootYaw) * alpha;
    this.smoothRootRoll += (targetRootRoll - this.smoothRootRoll) * alpha;

    this.lastPose = {
      neck: [this.smoothNeckPitch, this.smoothNeckYaw, this.smoothNeckRoll],
      rotation: [this.smoothRootPitch, this.smoothRootYaw, this.smoothRootRoll],
    };
  }
}
