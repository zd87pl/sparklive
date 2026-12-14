# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon Speech-to-Text powered by `parakeet-mlx` (NVIDIA Parakeet 0.6B on MLX Metal)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from . import detect_apple_silicon
from .prosody import compute_prosody, decode_wav_to_float32

DEFAULT_PARAKEET_MODEL = os.environ.get(
    "SPARKLIVE_MLX_STT_MODEL", "mlx-community/parakeet-tdt-0.6b-v2"
)


def _resolve_cached_hf_path(model_id: str) -> str:
    """Return local HF snapshot directory if already cached so boot does zero network checks."""
    p = Path(model_id).expanduser()
    if p.exists():
        return str(p)
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id=model_id, local_files_only=True))
        if (snap / "config.json").is_file() and (snap / "model.safetensors").is_file():
            return str(snap)
    except Exception:
        pass
    return model_id


def _resample_mono_float32(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if samples.size == 0 or src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return np.asarray(samples, dtype=np.float32)
    g = math.gcd(int(dst_sr), int(src_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return resample_poly(np.asarray(samples, dtype=np.float32), up, down).astype(np.float32)


class MLXTranscriber:
    """Warm Metal-accelerated Parakeet MLX speech recognizer with zero-latency CPU prosody."""

    def __init__(self, model_id: str = DEFAULT_PARAKEET_MODEL) -> None:
        self.model_id = model_id
        self._model: Any = None
        self._lock = threading.Lock()
        self._load_error: str = ""
        self._warmed: bool = False

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def last_error(self) -> str:
        return self._load_error

    def ensure_loaded(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if not detect_apple_silicon().get("metal_available"):
                self._load_error = "Apple Silicon Metal GPU unavailable in this session"
                return None
            try:
                import mlx.core as mx
                from parakeet_mlx import from_pretrained

                resolved = _resolve_cached_hf_path(self.model_id)
                model = from_pretrained(resolved, dtype=mx.bfloat16)
                # Materialize the lazy bfloat16 parameter cast upfront so first turn stays <100 ms
                mx.eval(model.parameters())
                self._model = model
                self._load_error = ""
                return self._model
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                return None

    def preload(self) -> bool:
        """Load Parakeet weights onto Metal GPU and compile Conformer + TDT decoder kernels."""
        model = self.ensure_loaded()
        if model is None:
            return False
        with self._lock:
            if self._warmed:
                return True
            try:
                import mlx.core as mx
                from parakeet_mlx.audio import get_logmel

                sr = int(getattr(model.preprocessor_config, "sample_rate", 16000) or 16000)
                # Warm on a 3.2s (>32 subsampled Conformer frames) buffer so masked SDPA kernels compile upfront
                t = np.linspace(0.0, 3.2, int(sr * 3.2), endpoint=False, dtype=np.float32)
                warm_audio = (
                    0.15 * np.sin(2.0 * np.pi * 185.0 * t)
                    + 0.07 * np.sin(2.0 * np.pi * 370.0 * t)
                ).astype(np.float32)
                mel = get_logmel(mx.array(warm_audio, dtype=mx.float32), model.preprocessor_config).astype(
                    mx.bfloat16
                )
                features, lengths = model.encoder(mel)
                mx.eval(features, lengths)

                # Compile both initial (None state) and recurrent (token + state) TDT decoder steps
                if hasattr(model, "decoder") and hasattr(model, "joint"):
                    feat_step = features[:, :1]
                    dec0, (h0, c0) = model.decoder(None, None)
                    dec0 = dec0.astype(feat_step.dtype)
                    st0 = (h0.astype(feat_step.dtype), c0.astype(feat_step.dtype))
                    j0 = model.joint(feat_step, dec0)
                    dec1, (h1, c1) = model.decoder(mx.array([[1]]), st0)
                    j1 = model.joint(feat_step, dec1.astype(feat_step.dtype))
                    mx.eval(j0, j1, h1, c1)

                _ = model.generate(mel)
                mx.clear_cache()
                self._warmed = True
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                return False

    def _transcribe_samples_in_memory(self, model: Any, samples: np.ndarray, sr: int) -> str:
        """Direct in-memory Metal transcription (zero temp files, zero ffmpeg subprocess overhead)."""
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        target_sr = int(getattr(model.preprocessor_config, "sample_rate", 16000) or 16000)
        audio = _resample_mono_float32(samples, sr, target_sr)
        min_samples = max(int(getattr(model.preprocessor_config, "hop_length", 160)) * 2, 320)
        if audio.size < min_samples:
            audio = np.pad(audio, (0, min_samples - audio.size))

        # For long recordings (>30s), fall back to Parakeet's overlapping chunked transcriber
        if audio.size > target_sr * 30:
            from .tts import pcm16_to_wav_bytes

            pcm16 = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
            return self._transcribe_via_tempfile(model, pcm16_to_wav_bytes(pcm16, target_sr))[0]

        mel = get_logmel(mx.array(audio, dtype=mx.float32), model.preprocessor_config).astype(
            mx.bfloat16
        )
        results = model.generate(mel)
        if not results:
            return ""
        return str(getattr(results[0], "text", results[0]) or "").strip()

    def _transcribe_via_tempfile(
        self, model: Any, raw_audio_bytes: bytes
    ) -> tuple[str, np.ndarray, int]:
        """Fallback path for non-WAV containers (WebM/Opus/MP3) or >30s recordings via ffmpeg."""
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(raw_audio_bytes)
                tmp_path = tf.name
            result = model.transcribe(tmp_path, chunk_duration=30.0)
            text = str(getattr(result, "text", result) or "").strip()
            decoded = np.zeros(0, dtype=np.float32)
            target_sr = int(getattr(model.preprocessor_config, "sample_rate", 16000) or 16000)
            try:
                from parakeet_mlx.audio import load_audio

                decoded = np.asarray(load_audio(Path(tmp_path), target_sr), dtype=np.float32)
            except Exception:
                pass
            return text, decoded, target_sr
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def transcribe_wav(self, wav_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        samples, sr = decode_wav_to_float32(wav_bytes)
        text = ""
        backend = "none"

        if samples.size > 0 or len(wav_bytes) > 44:
            model = self.ensure_loaded()
            if model is not None:
                backend = "parakeet-mlx"
                try:
                    with self._lock:
                        if samples.size > 0:
                            text = self._transcribe_samples_in_memory(model, samples, sr)
                        else:
                            text, samples, sr = self._transcribe_via_tempfile(model, wav_bytes)
                except Exception as exc:
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    backend = "error"

        prosody = compute_prosody(samples, sr, text=text)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out: dict[str, Any] = {
            "text": text,
            "backend": backend,
            "model": self.model_id,
            "elapsed_ms": elapsed_ms,
            "prosody": prosody,
        }
        if self._load_error and backend != "parakeet-mlx":
            out["warning"] = self._load_error
        return out
