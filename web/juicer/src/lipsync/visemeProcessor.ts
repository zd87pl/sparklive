// SPDX-License-Identifier: Apache-2.0
// Dedicated viseme post-processor & coarticulation smoother applied to BOTH
// wav2arkit ONNX outputs and the multi-band DSP fallback.

import {
  ARKIT_52_NAMES,
  ARKIT_INDEX,
  clamp01,
  type ArkitBlendshapeName,
} from "./arkit";

export const JAW_OPEN_KNEE = 0.4;
export const JAW_OPEN_MAX = 0.56;

interface SmoothingGroup {
  attackMs: number;
  releaseMs: number;
  kernelSide: number; // Adjacent-frame coarticulation blend weight per side.
}

const BILABIAL_GROUP: SmoothingGroup = {
  attackMs: 48,
  releaseMs: 95,
  kernelSide: 0.1,
};

const LABIODENTAL_GROUP: SmoothingGroup = {
  attackMs: 52,
  releaseMs: 105,
  kernelSide: 0.12,
};

const JAW_GROUP: SmoothingGroup = {
  attackMs: 65,
  releaseMs: 125,
  kernelSide: 0.18,
};

const VOWEL_GROUP: SmoothingGroup = {
  attackMs: 75,
  releaseMs: 130,
  kernelSide: 0.2,
};

const DEFAULT_GROUP: SmoothingGroup = {
  attackMs: 70,
  releaseMs: 120,
  kernelSide: 0.15,
};

const GROUP_BY_NAME: Partial<Record<ArkitBlendshapeName, SmoothingGroup>> = {
  // Bilabial closures (M / B / P)
  mouthClose: BILABIAL_GROUP,
  mouthPressLeft: BILABIAL_GROUP,
  mouthPressRight: BILABIAL_GROUP,
  mouthRollUpper: BILABIAL_GROUP,
  // Labiodentals (F / V)
  mouthRollLower: LABIODENTAL_GROUP,
  mouthUpperUpLeft: LABIODENTAL_GROUP,
  mouthUpperUpRight: LABIODENTAL_GROUP,
  // Jaw
  jawOpen: JAW_GROUP,
  jawForward: JAW_GROUP,
  jawLeft: JAW_GROUP,
  jawRight: JAW_GROUP,
  mouthLowerDownLeft: JAW_GROUP,
  mouthLowerDownRight: JAW_GROUP,
  // Vowels (O / U / E / I)
  mouthFunnel: VOWEL_GROUP,
  mouthPucker: VOWEL_GROUP,
  mouthSmileLeft: VOWEL_GROUP,
  mouthSmileRight: VOWEL_GROUP,
  mouthStretchLeft: VOWEL_GROUP,
  mouthStretchRight: VOWEL_GROUP,
  cheekSquintLeft: VOWEL_GROUP,
  cheekSquintRight: VOWEL_GROUP,
};

const GROUP_BY_INDEX: SmoothingGroup[] = ARKIT_52_NAMES.map(
  (name) => GROUP_BY_NAME[name] ?? DEFAULT_GROUP
);

const IDX_JAW_OPEN = ARKIT_INDEX.jawOpen;
const IDX_JAW_FORWARD = ARKIT_INDEX.jawForward;
const IDX_MOUTH_CLOSE = ARKIT_INDEX.mouthClose;
const IDX_MOUTH_PRESS_L = ARKIT_INDEX.mouthPressLeft;
const IDX_MOUTH_PRESS_R = ARKIT_INDEX.mouthPressRight;
const IDX_MOUTH_FUNNEL = ARKIT_INDEX.mouthFunnel;
const IDX_MOUTH_PUCKER = ARKIT_INDEX.mouthPucker;
const IDX_MOUTH_SMILE_L = ARKIT_INDEX.mouthSmileLeft;
const IDX_MOUTH_SMILE_R = ARKIT_INDEX.mouthSmileRight;
const IDX_MOUTH_STRETCH_L = ARKIT_INDEX.mouthStretchLeft;
const IDX_MOUTH_STRETCH_R = ARKIT_INDEX.mouthStretchRight;
const IDX_MOUTH_ROLL_LOWER = ARKIT_INDEX.mouthRollLower;
const IDX_MOUTH_ROLL_UPPER = ARKIT_INDEX.mouthRollUpper;
const IDX_MOUTH_UPPER_L = ARKIT_INDEX.mouthUpperUpLeft;
const IDX_MOUTH_UPPER_R = ARKIT_INDEX.mouthUpperUpRight;
const IDX_MOUTH_LOWER_L = ARKIT_INDEX.mouthLowerDownLeft;
const IDX_MOUTH_LOWER_R = ARKIT_INDEX.mouthLowerDownRight;

/**
 * C1-continuous soft-knee compression for jawOpen:
 *   - <= 0.40: linear passthrough
 *   - >  0.40: smooth tanh knee approaching 0.56 ceiling
 */
export function compressJawOpen(raw: number): number {
  const x = clamp01(raw);
  if (x <= JAW_OPEN_KNEE) return x;
  const headroom = JAW_OPEN_MAX - JAW_OPEN_KNEE;
  const compressed = JAW_OPEN_KNEE + headroom * Math.tanh((x - JAW_OPEN_KNEE) / headroom);
  return Math.min(JAW_OPEN_MAX, compressed);
}

/**
 * Enforce realistic ARKit phoneme coupling and suppression on a single 52-weight frame.
 * Mutates `weights` in place.
 */
export function applyPhonemeCoupling(weights: Float32Array): void {
  // Clamp everything to [0, 1] first.
  for (let i = 0; i < 52; i++) {
    weights[i] = clamp01(weights[i]);
  }

  // 1. Bilabial M/B/P closures: mouthClose + mouthPress suppress jawOpen.
  const mouthClose = weights[IDX_MOUTH_CLOSE];
  const pressAvg = 0.5 * (weights[IDX_MOUTH_PRESS_L] + weights[IDX_MOUTH_PRESS_R]);
  const closureStrength = Math.max(mouthClose, pressAvg * 0.9);
  if (closureStrength > 0.12) {
    const suppress = clamp01(1 - (closureStrength - 0.1) * 1.35);
    weights[IDX_JAW_OPEN] *= suppress;
    weights[IDX_MOUTH_LOWER_L] *= suppress;
    weights[IDX_MOUTH_LOWER_R] *= suppress;
    // Gently reinforce symmetric lip press during firm closures.
    const minPress = clamp01((closureStrength - 0.18) * 0.65);
    weights[IDX_MOUTH_PRESS_L] = Math.max(weights[IDX_MOUTH_PRESS_L], minPress);
    weights[IDX_MOUTH_PRESS_R] = Math.max(weights[IDX_MOUTH_PRESS_R], minPress);
    weights[IDX_MOUTH_ROLL_UPPER] = Math.max(weights[IDX_MOUTH_ROLL_UPPER], minPress * 0.45);
  }

  // 2. Labiodentals F/V: mouthRollLower + mouthUpperUpLeft/Right coupled cleanly.
  const rollLower = weights[IDX_MOUTH_ROLL_LOWER];
  const upperAvg = 0.5 * (weights[IDX_MOUTH_UPPER_L] + weights[IDX_MOUTH_UPPER_R]);
  if (rollLower > 0.12) {
    const upperTarget = clamp01(rollLower * 0.72);
    weights[IDX_MOUTH_UPPER_L] = Math.max(weights[IDX_MOUTH_UPPER_L], upperTarget);
    weights[IDX_MOUTH_UPPER_R] = Math.max(weights[IDX_MOUTH_UPPER_R], upperTarget);
    const labioSuppress = clamp01(1 - rollLower * 0.45);
    weights[IDX_JAW_OPEN] *= labioSuppress;
  } else if (upperAvg > 0.35 && weights[IDX_JAW_OPEN] < 0.25) {
    weights[IDX_MOUTH_ROLL_LOWER] = Math.max(weights[IDX_MOUTH_ROLL_LOWER], clamp01(upperAvg * 0.45));
  }

  // 3. Rounded vowels O/U: mouthFunnel + mouthPucker work together and reduce wide smile/stretch.
  let funnel = weights[IDX_MOUTH_FUNNEL];
  let pucker = weights[IDX_MOUTH_PUCKER];
  const roundStrength = Math.max(funnel, pucker);
  if (roundStrength > 0.1) {
    funnel = clamp01(Math.max(funnel, pucker * 0.58));
    pucker = clamp01(Math.max(pucker, funnel * 0.62));
    weights[IDX_MOUTH_FUNNEL] = funnel;
    weights[IDX_MOUTH_PUCKER] = pucker;
    weights[IDX_JAW_FORWARD] = Math.max(weights[IDX_JAW_FORWARD], roundStrength * 0.14);

    const spreadSuppress = clamp01(1 - roundStrength * 0.55);
    weights[IDX_MOUTH_SMILE_L] *= spreadSuppress;
    weights[IDX_MOUTH_SMILE_R] *= spreadSuppress;
    weights[IDX_MOUTH_STRETCH_L] *= spreadSuppress;
    weights[IDX_MOUTH_STRETCH_R] *= spreadSuppress;
  }

  // 4. Front spread vowels E/I: coordinate mouthSmileLeft/Right + mouthStretchLeft/Right.
  const smileAvg = 0.5 * (weights[IDX_MOUTH_SMILE_L] + weights[IDX_MOUTH_SMILE_R]);
  const stretchAvg = 0.5 * (weights[IDX_MOUTH_STRETCH_L] + weights[IDX_MOUTH_STRETCH_R]);
  if (roundStrength < 0.28 && (smileAvg > 0.12 || stretchAvg > 0.12)) {
    const spreadPair = Math.min(0.62, Math.max(smileAvg * 0.68, stretchAvg * 0.85));
    weights[IDX_MOUTH_SMILE_L] = Math.min(0.68, Math.max(weights[IDX_MOUTH_SMILE_L], stretchAvg * 0.58));
    weights[IDX_MOUTH_SMILE_R] = Math.min(0.68, Math.max(weights[IDX_MOUTH_SMILE_R], stretchAvg * 0.58));
    weights[IDX_MOUTH_STRETCH_L] = Math.min(0.58, Math.max(weights[IDX_MOUTH_STRETCH_L], spreadPair * 0.72));
    weights[IDX_MOUTH_STRETCH_R] = Math.min(0.58, Math.max(weights[IDX_MOUTH_STRETCH_R], spreadPair * 0.72));
  }

  // 5. Final soft-knee clamp on jawOpen so mouth never flaps like a fish.
  const clampedJaw = compressJawOpen(weights[IDX_JAW_OPEN]);
  weights[IDX_JAW_OPEN] = clampedJaw;
  // Keep lower lip drop proportionate to jawOpen to prevent vertical over-extension.
  const maxLowerDrop = clamp01(clampedJaw * 0.92 + 0.06);
  weights[IDX_MOUTH_LOWER_L] = Math.min(weights[IDX_MOUTH_LOWER_L], maxLowerDrop);
  weights[IDX_MOUTH_LOWER_R] = Math.min(weights[IDX_MOUTH_LOWER_R], maxLowerDrop);
}

/**
 * Process a sequence of 30 fps ARKit-52 frames (ONNX or DSP):
 *   1. Cross-frame coarticulation blending (preserving crisp bilabials)
 *   2. Phoneme coupling & suppression
 *   3. Soft-knee jawOpen clamp <= 0.56
 */
export function postProcessVisemeSequence(
  rawFrames: Float32Array[],
  previousTail?: Float32Array | null
): Float32Array[] {
  const count = rawFrames.length;
  if (count === 0) return [];

  const out: Float32Array[] = new Array(count);
  for (let f = 0; f < count; f++) {
    const prev = f > 0 ? rawFrames[f - 1] : previousTail ?? rawFrames[f];
    const curr = rawFrames[f];
    const next = f + 1 < count ? rawFrames[f + 1] : rawFrames[f];

    const blended = new Float32Array(52);
    for (let i = 0; i < 52; i++) {
      const side = GROUP_BY_INDEX[i].kernelSide;
      const center = 1 - side * 2;
      blended[i] = prev[i] * side + curr[i] * center + next[i] * side;
    }

    applyPhonemeCoupling(blended);
    out[f] = blended;
  }

  return out;
}

/**
 * Stateful real-time asymmetric attack/release smoother across ARKit viseme groups.
 */
export class VisemeSmoother {
  private readonly state = new Float32Array(52);
  private readonly scratch = new Float32Array(52);
  private lastSampleSec = -1;

  public reset(): void {
    this.state.fill(0);
    this.lastSampleSec = -1;
  }

  /**
   * Advance smoother toward `target` (52-element array) using exact frame delta time.
   * Returns an internal scratch Float32Array (valid until the next step).
   */
  public step(target: Float32Array, nowSec: number): Float32Array {
    const rawDtSec = this.lastSampleSec >= 0 ? nowSec - this.lastSampleSec : 1 / 60;
    this.lastSampleSec = nowSec;
    const dtMs = Math.max(4, Math.min(100, rawDtSec * 1000));

    for (let i = 0; i < 52; i++) {
      const name = ARKIT_52_NAMES[i];
      // Eye blinks and gaze are managed by the procedural expression layer.
      if (name.startsWith("eyeBlink") || name.startsWith("eyeLook")) {
        this.state[i] = target[i];
        this.scratch[i] = target[i];
        continue;
      }

      const group = GROUP_BY_INDEX[i];
      const desired = clamp01(target[i]);
      const current = this.state[i];
      const tauMs = desired > current ? group.attackMs : group.releaseMs;
      const alpha = 1 - Math.exp(-dtMs / tauMs);
      const nextVal = current + (desired - current) * alpha;
      this.state[i] = nextVal;
      this.scratch[i] = nextVal;
    }

    applyPhonemeCoupling(this.scratch);
    return this.scratch;
  }

  /**
   * Smoothly relax active mouth weights toward zero when no speech frame is scheduled.
   */
  public relax(nowSec: number): Float32Array {
    this.scratch.fill(0);
    return this.step(this.scratch, nowSec);
  }
}
