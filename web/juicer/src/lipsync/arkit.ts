// SPDX-License-Identifier: Apache-2.0
// Canonical 52 Apple ARKit blendshape names matching wav2arkit_cpu.onnx / wav2arkit_q4.onnx
// and @myned-ai/gsplat-flame-avatar-renderer expectations.

export const ARKIT_52_NAMES = [
  "browDownLeft",
  "browDownRight",
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "cheekPuff",
  "cheekSquintLeft",
  "cheekSquintRight",
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeLookDownLeft",
  "eyeLookDownRight",
  "eyeLookInLeft",
  "eyeLookInRight",
  "eyeLookOutLeft",
  "eyeLookOutRight",
  "eyeLookUpLeft",
  "eyeLookUpRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "eyeWideLeft",
  "eyeWideRight",
  "jawForward",
  "jawLeft",
  "jawOpen",
  "jawRight",
  "mouthClose",
  "mouthDimpleLeft",
  "mouthDimpleRight",
  "mouthFrownLeft",
  "mouthFrownRight",
  "mouthFunnel",
  "mouthLeft",
  "mouthLowerDownLeft",
  "mouthLowerDownRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthPucker",
  "mouthRight",
  "mouthRollLower",
  "mouthRollUpper",
  "mouthShrugLower",
  "mouthShrugUpper",
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthUpperUpLeft",
  "mouthUpperUpRight",
  "noseSneerLeft",
  "noseSneerRight",
  "tongueOut",
] as const;

export type ArkitBlendshapeName = (typeof ARKIT_52_NAMES)[number];
export type ExpressionMap = Record<string, number>;

export const ARKIT_INDEX: Readonly<Record<ArkitBlendshapeName, number>> = Object.fromEntries(
  ARKIT_52_NAMES.map((name, idx) => [name, idx])
) as Record<ArkitBlendshapeName, number>;

export function createNeutralExpression(): ExpressionMap {
  const map: ExpressionMap = {};
  for (const name of ARKIT_52_NAMES) {
    map[name] = 0;
  }
  return map;
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

export function getBlendshapeWeight(weights: Float32Array, name: ArkitBlendshapeName): number {
  return weights[ARKIT_INDEX[name]] ?? 0;
}

export function setBlendshapeWeight(
  weights: Float32Array,
  name: ArkitBlendshapeName,
  value: number
): void {
  weights[ARKIT_INDEX[name]] = clamp01(value);
}
