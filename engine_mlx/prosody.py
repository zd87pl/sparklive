# SPDX-License-Identifier: Apache-2.0
"""Zero-latency CPU speech prosody extractor for SparkLive `/v1/audio/transcriptions`."""

from __future__ import annotations

import io
import math
import wave
from typing import Any

import numpy as np


def decode_wav_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode a WAV byte buffer into mono float32 samples in [-1, 1] and sample rate."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return np.zeros(0, dtype=np.float32), 16000

    if not raw:
        return np.zeros(0, dtype=np.float32), sr or 16000

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return np.zeros(0, dtype=np.float32), sr or 16000

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr, sr


def compute_prosody(samples: np.ndarray, sample_rate: int, text: str = "") -> dict[str, Any]:
    """Compute acoustic prosody metrics compatible with SparkLive's Voice-Call Bridge."""
    if samples.size == 0 or sample_rate <= 0:
        return {
            "rms_db": -60.0,
            "peak_db": -60.0,
            "dynamic_range_db": 0.0,
            "brightness_db": 0.0,
            "f0_median_hz": 0.0,
            "f0_range_st": 0.0,
            "f0_end_rise_st": 0.0,
            "voicing_pct": 0.0,
            "speech_ratio": 0.0,
            "active_secs": 0.0,
            "words_per_sec": 0.0,
        }

    eps = 1e-9
    rms = float(np.sqrt(np.mean(samples * samples)) + eps)
    peak = float(np.max(np.abs(samples)) + eps)
    rms_db = round(20.0 * math.log10(rms), 2)
    peak_db = round(20.0 * math.log10(peak), 2)

    # Frame-level energy (20 ms frames, 10 ms hop)
    frame_len = max(1, int(sample_rate * 0.02))
    hop = max(1, int(sample_rate * 0.01))
    n_frames = max(1, 1 + (samples.size - frame_len) // hop)
    frame_rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = samples[i * hop : i * hop + frame_len]
        frame_rms[i] = float(np.sqrt(np.mean(seg * seg)) + eps)

    frame_db = 20.0 * np.log10(frame_rms)
    p95 = float(np.percentile(frame_db, 95))
    p10 = float(np.percentile(frame_db, 10))
    dynamic_range_db = round(max(0.0, p95 - p10), 2)

    active_thresh = max(-45.0, rms_db - 12.0)
    active_mask = frame_db > active_thresh
    speech_ratio = round(float(np.mean(active_mask)), 3)
    active_secs = round(float(np.sum(active_mask)) * (hop / float(sample_rate)), 3)

    # Spectral brightness (high-band > 2 kHz vs low-band <= 2 kHz)
    n_fft = min(4096, 1 << (samples.size - 1).bit_length()) if samples.size > 1 else 256
    n_fft = max(256, n_fft)
    windowed = samples[:n_fft] * np.hanning(min(samples.size, n_fft))
    spec = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    low_e = float(np.sum(spec[freqs <= 2000.0]) + eps)
    high_e = float(np.sum(spec[freqs > 2000.0]) + eps)
    brightness_db = round(10.0 * math.log10(high_e / low_e), 2)

    # Simple autocorrelation pitch (F0) on voiced frames (75 Hz .. 400 Hz)
    min_lag = max(1, int(sample_rate / 400.0))
    max_lag = min(frame_len - 1, int(sample_rate / 75.0))
    f0_vals: list[float] = []
    if max_lag > min_lag and frame_len >= 64:
        for i in range(0, n_frames, 2):
            if not active_mask[i]:
                continue
            seg = samples[i * hop : i * hop + frame_len]
            if seg.size < frame_len:
                continue
            seg = seg - float(np.mean(seg))
            energy = float(np.dot(seg, seg))
            if energy < 1e-6:
                continue
            corr = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
            window = corr[min_lag:max_lag]
            if window.size == 0:
                continue
            best_idx = int(np.argmax(window))
            peak_norm = float(window[best_idx]) / energy
            if peak_norm >= 0.35:
                f0_vals.append(float(sample_rate) / float(min_lag + best_idx))

    voicing_pct = round(100.0 * len(f0_vals) / max(1, int(np.sum(active_mask)) // 2 or 1), 1)
    voicing_pct = min(100.0, voicing_pct)
    if f0_vals:
        f0_arr = np.array(f0_vals, dtype=np.float32)
        f0_median = float(np.median(f0_arr))
        f0_p10 = float(np.percentile(f0_arr, 10))
        f0_p90 = float(np.percentile(f0_arr, 90))
        f0_range_st = round(12.0 * math.log2(max(f0_p90, 1.0) / max(f0_p10, 1.0)), 2)
        tail_n = max(1, len(f0_vals) // 5)
        tail_med = float(np.median(f0_arr[-tail_n:]))
        f0_end_rise_st = round(12.0 * math.log2(max(tail_med, 1.0) / max(f0_median, 1.0)), 2)
    else:
        f0_median = 0.0
        f0_range_st = 0.0
        f0_end_rise_st = 0.0

    word_count = len([w for w in text.strip().split() if w]) if text else 0
    words_per_sec = round(word_count / active_secs, 2) if active_secs > 0.1 and word_count else 0.0

    return {
        "rms_db": rms_db,
        "peak_db": peak_db,
        "dynamic_range_db": dynamic_range_db,
        "brightness_db": brightness_db,
        "f0_median_hz": round(f0_median, 1),
        "f0_range_st": f0_range_st,
        "f0_end_rise_st": f0_end_rise_st,
        "voicing_pct": voicing_pct,
        "speech_ratio": speech_ratio,
        "active_secs": active_secs,
        "words_per_sec": words_per_sec,
    }
