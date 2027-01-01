// SPDX-License-Identifier: Apache-2.0
// Upgraded deterministic multi-band formant & spectral DSP viseme extractor.
// Not amplitude-only: analyzes F1 (300-750 Hz), F2 (900-2200 Hz), F3 (2400-3500 Hz),
// fricative/sibilant (3800-7500 Hz), zero-crossing rate, spectral centroid,
// short-term energy flux (plosive/bilabial closure detection), and optional
// transcript phoneme biasing from Grok Voice output_audio_transcript.delta.

import { clamp01, setBlendshapeWeight } from "./arkit";

export const DSP_SAMPLE_RATE = 16000;
export const DSP_FPS = 30;
export const DSP_HOP_SAMPLES = Math.round(DSP_SAMPLE_RATE / DSP_FPS); // 533 samples ≈ 33.3 ms

interface BiquadState {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
  x1: number;
  x2: number;
  y1: number;
  y2: number;
}

interface TranscriptBias {
  bilabial: number;
  labiodental: number;
  rounding: number;
  spread: number;
}

export interface DspFrameAnalysis {
  frames: Float32Array[];
  stressPeaks: Array<{ frameIndex: number; strength: number }>;
}

function createBandpass(fLow: number, fHigh: number, fs: number): BiquadState {
  const fc = Math.sqrt(fLow * fHigh);
  const q = Math.max(0.4, fc / (fHigh - fLow));
  const omega = (2 * Math.PI * fc) / fs;
  const sin = Math.sin(omega);
  const cos = Math.cos(omega);
  const alpha = sin / (2 * q);
  const a0 = 1 + alpha;
  return {
    b0: alpha / a0,
    b1: 0,
    b2: -alpha / a0,
    a1: (-2 * cos) / a0,
    a2: (1 - alpha) / a0,
    x1: 0,
    x2: 0,
    y1: 0,
    y2: 0,
  };
}

function runBandRms(state: BiquadState, samples: Float32Array, start: number, end: number): number {
  let { x1, x2, y1, y2 } = state;
  const { b0, b1, b2, a1, a2 } = state;
  let sumSq = 0;
  const len = Math.max(1, end - start);
  for (let i = start; i < end; i++) {
    const x0 = samples[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    sumSq += y0 * y0;
  }
  state.x1 = x1;
  state.x2 = x2;
  state.y1 = y1;
  state.y2 = y2;
  return Math.sqrt(sumSq / len);
}

const BILABIAL_RE = /[mbp]/gi;
const LABIODENTAL_RE = /[fv]/gi;
const ROUND_RE = /[ouó]/gi;
const SPREAD_RE = /[eiyę]/gi;

export class DspVisemeExtractor {
  private readonly f1 = createBandpass(300, 750, DSP_SAMPLE_RATE);
  private readonly f2 = createBandpass(900, 2200, DSP_SAMPLE_RATE);
  private readonly f3 = createBandpass(2400, 3500, DSP_SAMPLE_RATE);
  private readonly fric = createBandpass(3800, 7500, DSP_SAMPLE_RATE);

  private prevRms = 0;
  private prevPrevRms = 0;
  private prevFlux = 0;
  private closureCooldownFrames = 0;
  private recentBias: TranscriptBias = {
    bilabial: 0,
    labiodental: 0,
    rounding: 0,
    spread: 0,
  };
  private lastHintMs = 0;

  public reset(): void {
    for (const band of [this.f1, this.f2, this.f3, this.fric]) {
      band.x1 = 0;
      band.x2 = 0;
      band.y1 = 0;
      band.y2 = 0;
    }
    this.prevRms = 0;
    this.prevPrevRms = 0;
    this.prevFlux = 0;
    this.closureCooldownFrames = 0;
    this.recentBias = { bilabial: 0, labiodental: 0, rounding: 0, spread: 0 };
    this.lastHintMs = 0;
  }

  /**
   * Bias fallback phoneme classes gently from streaming Grok Voice transcript deltas.
   * Returns true if the hint contains a question mark ("?").
   */
  public feedTranscriptHint(text: string): boolean {
    if (!text) return false;
    const nowMs = performance.now();
    const decayed = this.decayedBias(nowMs);
    const cleaned = text.trim();
    const denom = Math.max(4, cleaned.length);

    const bilabialHits = (cleaned.match(BILABIAL_RE) ?? []).length;
    const labioHits = (cleaned.match(LABIODENTAL_RE) ?? []).length;
    const roundHits = (cleaned.match(ROUND_RE) ?? []).length;
    const spreadHits = (cleaned.match(SPREAD_RE) ?? []).length;

    // Gentle biasing (capped so audio acoustics always dominate).
    this.recentBias = {
      bilabial: clamp01(decayed.bilabial * 0.55 + Math.min(0.45, (bilabialHits / denom) * 1.4)),
      labiodental: clamp01(decayed.labiodental * 0.55 + Math.min(0.45, (labioHits / denom) * 1.8)),
      rounding: clamp01(decayed.rounding * 0.55 + Math.min(0.45, (roundHits / denom) * 1.2)),
      spread: clamp01(decayed.spread * 0.55 + Math.min(0.45, (spreadHits / denom) * 1.1)),
    };
    this.lastHintMs = nowMs;

    return cleaned.includes("?");
  }

  public extract(pcm16k: Float32Array): DspFrameAnalysis {
    const frameCount = Math.max(1, Math.ceil(pcm16k.length / DSP_HOP_SAMPLES));
    const frames: Float32Array[] = [];
    const stressPeaks: Array<{ frameIndex: number; strength: number }> = [];
    const bias = this.decayedBias(performance.now());

    for (let f = 0; f < frameCount; f++) {
      const start = f * DSP_HOP_SAMPLES;
      const end = Math.min(pcm16k.length, start + DSP_HOP_SAMPLES);
      const len = Math.max(1, end - start);

      let sumSq = 0;
      let zc = 0;
      let prevSample = start > 0 ? pcm16k[start - 1] : 0;
      for (let i = start; i < end; i++) {
        const s = pcm16k[i];
        sumSq += s * s;
        if ((s >= 0 && prevSample < 0) || (s < 0 && prevSample >= 0)) {
          zc++;
        }
        prevSample = s;
      }

      const rms = Math.sqrt(sumSq / len);
      const zcr = zc / len;

      const f1Rms = runBandRms(this.f1, pcm16k, start, end);
      const f2Rms = runBandRms(this.f2, pcm16k, start, end);
      const f3Rms = runBandRms(this.f3, pcm16k, start, end);
      const fricRms = runBandRms(this.fric, pcm16k, start, end);

      const bandTotal = f1Rms + f2Rms + f3Rms + fricRms + 1e-6;
      const f1Ratio = f1Rms / bandTotal;
      const f2Ratio = f2Rms / bandTotal;
      const f3Ratio = f3Rms / bandTotal;
      const fricRatio = fricRms / bandTotal;

      // Spectral centroid proxy in Hz (normalized to [0..1] over ~5500 Hz).
      const centroidHz =
        (f1Rms * 525 + f2Rms * 1550 + f3Rms * 2950 + fricRms * 5650) / bandTotal;
      const centroidNorm = clamp01((centroidHz - 450) / 4800);

      // Short-term energy flux for plosive/bilabial closures & speech stress accents.
      const energyFlux = rms - this.prevRms;
      const accelFlux = energyFlux - this.prevFlux;
      const energyNorm = clamp01((rms - 0.01) * 5.0);

      // Detect prosodic stress peak (rising energy + voiced formant energy).
      if (energyFlux > 0.022 && rms > 0.055 && (f1Ratio + f2Ratio) > 0.52) {
        stressPeaks.push({
          frameIndex: f,
          strength: clamp01((energyFlux * 10 + energyNorm * 0.6) * 0.75),
        });
      }

      // Detect bilabial/plosive closure (M/B/P):
      // sharp drop in energy into a quiet dip between voiced syllables, OR
      // sudden burst immediately following a brief closure dip.
      const sharpDrop = energyFlux < -0.024 && this.prevRms > 0.04 && rms < this.prevRms * 0.62;
      const quietGapInSpeech = this.prevPrevRms > 0.045 && rms < 0.024 && zcr < 0.16;
      const plosiveBurstAfterGap = accelFlux > 0.032 && this.prevRms < 0.032 && rms > 0.038;
      let bilabialClosure = 0;

      if ((sharpDrop || quietGapInSpeech) && this.closureCooldownFrames === 0) {
        bilabialClosure = clamp01(0.55 + Math.abs(energyFlux) * 7.5 + bias.bilabial * 0.35);
        this.closureCooldownFrames = 2;
      } else if (plosiveBurstAfterGap) {
        bilabialClosure = clamp01(0.32 + bias.bilabial * 0.25);
      } else if (this.closureCooldownFrames > 0) {
        this.closureCooldownFrames--;
      }

      // Slight transcript bias during low-energy consonants or voiced transitions.
      const textBilabial = bias.bilabial * (1 - energyNorm * 0.65) * 0.28;
      const mouthClose = clamp01(Math.max(bilabialClosure, textBilabial) + (1 - energyNorm) * 0.08);
      const mouthPress = clamp01(bilabialClosure * 0.78 + textBilabial * 0.55);

      // Fricative / labiodental cues (F/V/S/SH): high fric band, high ZCR, higher centroid.
      const sibilance = clamp01(fricRatio * 1.65 + Math.max(0, zcr - 0.14) * 1.45) * energyNorm;
      const labiodentalScore = clamp01(
        sibilance * (0.55 + f3Ratio * 0.8 + centroidNorm * 0.3) * (1 - f1Ratio * 0.5) +
          bias.labiodental * energyNorm * 0.24
      );
      const mouthRollLower = clamp01(labiodentalScore * 0.75);
      const mouthUpperUp = clamp01(sibilance * 0.48 + labiodentalScore * 0.35 + f3Ratio * energyNorm * 0.22);

      // Vowel space classification from F1/F2/F3 and spectral centroid:
      //   - O/U (rounded): strong F1, weaker F2, lower centroid
      //   - E/I (spread): strong F2/F3 relative to F1, mid-high centroid
      //   - A/open: high F1 + moderate F2, low fricative
      const roundAcoustic = clamp01(
        energyNorm *
          Math.max(0, f1Ratio - f2Ratio * 0.55 + 0.08) *
          (1 - centroidNorm * 0.75) *
          1.45
      );
      const spreadAcoustic = clamp01(
        energyNorm *
          Math.max(0, f2Ratio * 1.15 + f3Ratio * 0.55 - f1Ratio * 0.55) *
          (0.65 + centroidNorm * 0.35) *
          1.35
      );

      const funnel = clamp01(roundAcoustic * 0.85 + bias.rounding * energyNorm * 0.25);
      const pucker = clamp01(roundAcoustic * 0.68 + bias.rounding * energyNorm * 0.2);
      const smile = clamp01(spreadAcoustic * 0.58 + bias.spread * energyNorm * 0.22);
      const stretch = clamp01(spreadAcoustic * 0.48 + sibilance * 0.22 + bias.spread * energyNorm * 0.16);

      // Jaw openness driven by voiced F1 energy (reduced on fricatives, rounded U, and closures).
      const rawJaw =
        energyNorm *
        (0.24 + f1Ratio * 0.78 + f2Ratio * 0.18) *
        (1 - clamp01((zcr - 0.24) * 1.9)) *
        (1 - funnel * 0.28) *
        (1 - sibilance * 0.32) *
        (1 - clamp01(mouthClose * 1.25));

      const jawOpen = clamp01(rawJaw * 0.88);
      const browAccent = energyFlux > 0.015 ? clamp01((energyFlux - 0.01) * 5.2) * 0.32 : 0;

      const weights = new Float32Array(52);
      setBlendshapeWeight(weights, "jawOpen", jawOpen);
      setBlendshapeWeight(weights, "jawForward", jawOpen * 0.06 + funnel * 0.14);
      setBlendshapeWeight(weights, "mouthClose", mouthClose);
      setBlendshapeWeight(weights, "mouthPressLeft", mouthPress);
      setBlendshapeWeight(weights, "mouthPressRight", mouthPress);
      setBlendshapeWeight(weights, "mouthFunnel", funnel);
      setBlendshapeWeight(weights, "mouthPucker", pucker);
      setBlendshapeWeight(weights, "mouthSmileLeft", smile);
      setBlendshapeWeight(weights, "mouthSmileRight", smile);
      setBlendshapeWeight(weights, "mouthStretchLeft", stretch);
      setBlendshapeWeight(weights, "mouthStretchRight", stretch);
      setBlendshapeWeight(weights, "mouthRollLower", mouthRollLower);
      setBlendshapeWeight(weights, "mouthRollUpper", mouthPress * 0.38);
      setBlendshapeWeight(weights, "mouthUpperUpLeft", mouthUpperUp);
      setBlendshapeWeight(weights, "mouthUpperUpRight", mouthUpperUp);
      setBlendshapeWeight(weights, "mouthLowerDownLeft", jawOpen * 0.62);
      setBlendshapeWeight(weights, "mouthLowerDownRight", jawOpen * 0.62);
      setBlendshapeWeight(weights, "mouthShrugUpper", sibilance * 0.22);
      setBlendshapeWeight(weights, "mouthShrugLower", energyNorm * 0.14);
      setBlendshapeWeight(weights, "cheekSquintLeft", smile * 0.28);
      setBlendshapeWeight(weights, "cheekSquintRight", smile * 0.28);
      setBlendshapeWeight(weights, "browInnerUp", browAccent);
      setBlendshapeWeight(weights, "browOuterUpLeft", browAccent * 0.62);
      setBlendshapeWeight(weights, "browOuterUpRight", browAccent * 0.62);

      frames.push(weights);

      this.prevPrevRms = this.prevRms;
      this.prevRms = rms;
      this.prevFlux = energyFlux;
    }

    return { frames, stressPeaks };
  }

  private decayedBias(nowMs: number): TranscriptBias {
    const dtSec = Math.max(0, (nowMs - this.lastHintMs) / 1000);
    if (this.lastHintMs === 0 || dtSec > 2.5) {
      return { bilabial: 0, labiodental: 0, rounding: 0, spread: 0 };
    }
    const decay = Math.exp(-dtSec / 0.85);
    return {
      bilabial: this.recentBias.bilabial * decay,
      labiodental: this.recentBias.labiodental * decay,
      rounding: this.recentBias.rounding * decay,
      spread: this.recentBias.spread * decay,
    };
  }
}
