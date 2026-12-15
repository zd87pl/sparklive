# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon Neural Text-to-Speech powered by `mlx-audio` on Metal GPU.

Always outputs 44.1 kHz mono int16 PCM (matching SparkLive's `SRC_SR = 44100`) and supports
SparkLive's six expressive voice registers (`warm`, `curious`, `playful`, `excited`, `soft`,
`thoughtful`) plus `whisper` and inline stage cues (`[laughs]`, `[whispering]`, `[sighs]`).
"""

from __future__ import annotations

import inspect
import io
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from bridge.embodiment import strip_html_tags

from . import detect_apple_silicon

TARGET_SR = 44100
DEFAULT_TTS_MODEL = os.environ.get("SPARKLIVE_MLX_TTS_MODEL", "mlx-community/Kokoro-82M-bf16")

# Register delivery profiles: (kokoro_voice, speed, macos_rate_wpm, gain)
REGISTER_PROFILES: dict[str, tuple[str, float, int, float]] = {
    "warm": ("af_heart", 1.00, 178, 1.00),
    "curious": ("af_bella", 1.04, 186, 1.00),
    "playful": ("af_sky", 1.08, 196, 1.03),
    "excited": ("af_nova", 1.12, 206, 1.06),
    "soft": ("af_nicole", 0.93, 162, 0.88),
    "thoughtful": ("af_sarah", 0.94, 166, 0.95),
    "whisper": ("af_nicole", 0.89, 152, 0.68),
}

# Cohesive single-speaker Kokoro style blends:
# Kokoro voice packs have shape (510, 1, 256) where [:, :, :128] encodes vocal-tract speaker timbre
# and [:, :, 128:] encodes prosodic pitch/energy/rhythm style. Anchoring [:128] primarily to
# `af_heart` keeps one consistent human voice identity ("Mira") while shifting [128:] strongly
# across emotional registers.
_KOKORO_STYLE_RECIPES: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    "warm": (
        {"af_heart": 0.90, "af_bella": 0.10},
        {"af_heart": 0.85, "af_bella": 0.15},
    ),
    "curious": (
        {"af_heart": 0.82, "af_bella": 0.18},
        {"af_heart": 0.25, "af_bella": 0.75},
    ),
    "playful": (
        {"af_heart": 0.80, "af_sky": 0.20},
        {"af_heart": 0.20, "af_sky": 0.55, "af_bella": 0.25},
    ),
    "excited": (
        {"af_heart": 0.78, "af_nova": 0.22},
        {"af_heart": 0.15, "af_nova": 0.70, "af_bella": 0.15},
    ),
    "soft": (
        {"af_heart": 0.84, "af_nicole": 0.16},
        {"af_heart": 0.25, "af_nicole": 0.75},
    ),
    "thoughtful": (
        {"af_heart": 0.85, "af_sarah": 0.15},
        {"af_heart": 0.25, "af_sarah": 0.60, "af_kore": 0.15},
    ),
    "whisper": (
        {"af_heart": 0.72, "af_nicole": 0.28},
        {"af_heart": 0.10, "af_nicole": 0.90},
    ),
}

_CUE_RE = re.compile(
    r"\[([^\]]{1,32})\]|<(/?(?:whisper|whispers|whispering|soft|sigh|sighs|laugh|laughs|chuckle|excited|normal)[^>]*)>",
    re.IGNORECASE,
)


def clean_spoken_text(text: str) -> tuple[str, list[str]]:
    """Strip HTML tags and inline stage cues like `[laughs]` or `[whispering]` and return `(clean_text, cues)`."""
    text = strip_html_tags(text, preserve_cues=True)
    cues: list[str] = []
    for m in _CUE_RE.finditer(text):
        raw = (m.group(1) or m.group(2) or "").strip().lower()
        if raw:
            cues.append(raw)
    cleaned = _CUE_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, cues


def _cue_to_effect(cue: str, base_register: str) -> tuple[str | None, float, float, int]:
    """Map an inline cue to `(register_override, speed_mult, gain_mult, pre_pause_ms)`."""
    c = cue.strip().lower()
    if c.startswith("/") or c in ("normal", "normal voice", "normally"):
        return (base_register if base_register != "whisper" else "warm", 1.0, 1.0, 45)
    if "whisper" in c:
        return ("whisper", 0.94, 0.82, 75)
    if "sigh" in c or "exhal" in c:
        return ("soft", 0.94, 0.92, 120)
    if any(k in c for k in ("laugh", "chuckl", "giggl", "amused", "playful", "teas")):
        return ("playful", 1.04, 1.03, 65)
    if any(k in c for k in ("excit", "surpris", "cheer", "delight")):
        return ("excited", 1.05, 1.04, 40)
    if any(k in c for k in ("soft", "gentle", "quiet", "tender")):
        return ("soft", 0.95, 0.90, 60)
    if any(k in c for k in ("curious", "wonder")):
        return ("curious", 1.02, 1.00, 40)
    if any(k in c for k in ("thought", "reflect", "serious", "slow")):
        return ("thoughtful", 0.95, 0.96, 70)
    if "pause" in c or "beat" in c:
        return (None, 1.0, 1.0, 160)
    return (None, 1.0, 1.0, 0)


def _plan_expressive_clauses(
    text: str, base_register: str
) -> list[tuple[str, str, float, float, int, bool]]:
    """Split `text` around inline stage cues into expressive clauses.

    Returns list of `(spoken_text, register, speed_mult, gain_mult, pre_pause_ms, is_whisper)`.
    Plain text with no mid-sentence cues stays a single clause for maximum Metal speed.
    """
    text = strip_html_tags(text, preserve_cues=True)
    reg = base_register.lower() if base_register.lower() in REGISTER_PROFILES else "warm"
    matches = list(_CUE_RE.finditer(text))
    if not matches:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        return [(cleaned, reg, 1.0, 1.0, 0, reg == "whisper")]

    clauses: list[tuple[str, str, float, float, int, bool]] = []
    cur_reg = reg
    cur_speed = 1.0
    cur_gain = 1.0
    pending_pause = 0
    cursor = 0

    for idx, m in enumerate(matches):
        before = re.sub(r"\s+", " ", text[cursor : m.start()]).strip()
        if before and re.search(r"[\w]", before):
            clauses.append(
                (
                    before,
                    cur_reg,
                    cur_speed,
                    cur_gain,
                    pending_pause if clauses else 0,
                    cur_reg == "whisper",
                )
            )
            pending_pause = 0
        cue = (m.group(1) or m.group(2) or "").strip().lower()
        new_reg, sp_m, gn_m, pause_ms = _cue_to_effect(cue, reg)
        if new_reg is not None:
            cur_reg = new_reg
        cur_speed = sp_m
        cur_gain = gn_m
        pending_pause = max(pending_pause, pause_ms)
        cursor = m.end()

    tail = re.sub(r"\s+", " ", text[cursor:]).strip()
    if tail and re.search(r"[\w]", tail):
        clauses.append(
            (
                tail,
                cur_reg,
                cur_speed,
                cur_gain,
                pending_pause if clauses else min(pending_pause, 80),
                cur_reg == "whisper",
            )
        )

    # Merge adjacent clauses that share identical delivery settings when no pause separates them
    merged: list[tuple[str, str, float, float, int, bool]] = []
    for item in clauses:
        if (
            merged
            and item[4] == 0
            and merged[-1][1] == item[1]
            and abs(merged[-1][2] - item[2]) < 1e-3
            and abs(merged[-1][3] - item[3]) < 1e-3
        ):
            prev = merged[-1]
            merged[-1] = (f"{prev[0]} {item[0]}", prev[1], prev[2], prev[3], prev[4], prev[5])
        else:
            merged.append(item)
    return merged


def _shape_whisper_audio(samples: np.ndarray, sr: int) -> np.ndarray:
    """Apply subtle breathy intimacy shaping for `[whispering]` without robotic artifacts."""
    if samples.size < 32 or sr <= 0:
        return samples
    arr = np.asarray(samples, dtype=np.float32)
    # Gentle first-difference high-shelf blend to soften chest boom and accentuate airy consonants
    diff = np.empty_like(arr)
    diff[0] = arr[0]
    diff[1:] = arr[1:] - 0.82 * arr[:-1]
    shaped = 0.72 * arr + 0.28 * diff
    return shaped.astype(np.float32)


def _trim_excess_edge_silence(
    samples: np.ndarray,
    sr: int,
    *,
    threshold: float = 0.0025,
    lead_ms: float = 16.0,
    trail_ms: float = 36.0,
) -> np.ndarray:
    """Trim dead leading/trailing padding while keeping natural consonant onset & release room."""
    if samples.size < 64 or sr <= 0:
        return samples
    active = np.flatnonzero(np.abs(samples) > threshold)
    if active.size == 0:
        return samples
    lead = int(sr * (lead_ms / 1000.0))
    trail = int(sr * (trail_ms / 1000.0))
    start = max(0, int(active[0]) - lead)
    end = min(samples.size, int(active[-1]) + 1 + trail)
    return samples[start:end]


def _apply_edge_fades(samples: np.ndarray, sr: int, fade_ms: float = 8.0) -> np.ndarray:
    """Micro-fade segment boundaries so concatenated expressive clauses never click."""
    n_fade = min(samples.size // 4, max(1, int(sr * (fade_ms / 1000.0))))
    if n_fade <= 1 or samples.size < 8:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def resample_to_44100_int16(samples: np.ndarray, src_sr: int, gain: float = 1.0) -> np.ndarray:
    """Convert mono float32/int16 audio at `src_sr` to 44.1 kHz mono int16 PCM."""
    if samples.size == 0:
        return np.zeros(0, dtype=np.int16)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.size > 0 and np.max(np.abs(arr)) > 1.5:
        arr = arr / 32768.0
    if src_sr != TARGET_SR and src_sr > 0:
        g = math.gcd(TARGET_SR, int(src_sr))
        up = TARGET_SR // g
        down = int(src_sr) // g
        arr = resample_poly(arr, up, down).astype(np.float32)
    if gain != 1.0:
        arr = arr * float(gain)
    # Smooth soft-knee peak limiter so expressive speech never clips
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.94:
        arr = np.tanh(arr * (1.15 / peak)) * 0.94
    return np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)


def pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    return buf.getvalue()


def _resolve_cached_hf_path(model_id: str) -> str:
    """Return local HF snapshot path if already cached so startup does zero network I/O."""
    p = Path(model_id).expanduser()
    if p.exists():
        return str(p)
    try:
        from huggingface_hub import snapshot_download

        try:
            return snapshot_download(repo_id=model_id, local_files_only=True)
        except Exception:
            snap = snapshot_download(
                repo_id=model_id,
                allow_patterns=["*.json", "*.safetensors"],
                local_files_only=True,
            )
            if (Path(snap) / "config.json").is_file():
                return snap
            return model_id
    except Exception:
        return model_id


class MLXTTS:
    """Native Apple Silicon neural TTS powered by `mlx-audio` on Metal GPU."""

    def __init__(
        self,
        model_id: str = DEFAULT_TTS_MODEL,
        backend: str = "auto",
        macos_voice: str = "",
        ref_audio_path: str | Path | None = None,
        register_ref_paths: dict[str, str | Path] | None = None,
    ) -> None:
        self.model_id = model_id
        self.backend_pref = backend  # "auto" | "mlx" | "macos" | "synth"
        self.macos_voice = macos_voice or os.environ.get("SPARKLIVE_MACOS_VOICE", "Samantha")
        self.ref_audio_path: Path | None = Path(ref_audio_path) if ref_audio_path else None
        self.register_ref_paths: dict[str, Path] = {
            k.lower(): Path(v) for k, v in (register_ref_paths or {}).items() if v
        }
        self._model: Any = None
        self._kokoro_pipeline: Any = None
        self._cached_voices: dict[str, Any] = {}
        self._supports_ref_audio: bool = False
        self._ref_rms_cache: dict[str, float] = {}
        self._lock = threading.Lock()
        self._mlx_failed = False
        self._last_error = ""
        self._active_backend = "synth" if backend == "synth" else "uninitialized"
        self.last_synthesis_ms: float = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def last_error(self) -> str:
        return self._last_error

    def set_voice_references(
        self,
        ref_audio_path: str | Path | None = None,
        register_ref_paths: dict[str, str | Path] | None = None,
    ) -> None:
        """Configure optional reference voice WAVs (e.g. Mira's starter voice references)."""
        if ref_audio_path is not None:
            self.ref_audio_path = Path(ref_audio_path) if ref_audio_path else None
        if register_ref_paths is not None:
            self.register_ref_paths = {
                k.lower(): Path(v) for k, v in register_ref_paths.items() if v
            }

    def _resolve_ref_audio(
        self, register: str, explicit_ref: str | Path | None = None
    ) -> Path | None:
        cand = Path(explicit_ref) if explicit_ref else None
        if cand is None:
            cand = self.register_ref_paths.get(register.lower()) or self.ref_audio_path
        if cand is not None and cand.is_file():
            return cand
        return None

    def _ref_gain_scale(self, ref_path: Path | None, pcm_float: np.ndarray) -> float:
        """Match synthesized RMS gently toward reference voice WAV energy when available."""
        if ref_path is None or ref_path.suffix.lower() != ".wav" or pcm_float.size == 0:
            return 1.0
        key = str(ref_path)
        target_rms = self._ref_rms_cache.get(key)
        if target_rms is None:
            try:
                with wave.open(key, "rb") as wf:
                    if wf.getsampwidth() == 2:
                        raw = wf.readframes(min(wf.getnframes(), wf.getframerate() * 8))
                        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if arr.size > 256:
                            target_rms = float(np.sqrt(np.mean(arr * arr)))
            except Exception:
                target_rms = 0.0
            self._ref_rms_cache[key] = target_rms or 0.0
        if not target_rms or target_rms <= 0.01:
            return 1.0
        cur_rms = float(np.sqrt(np.mean(pcm_float * pcm_float))) + 1e-6
        ratio = target_rms / cur_rms
        # Gentle +-2.5 dB clamp so reference alignment stays natural
        return max(0.75, min(1.33, 0.5 + 0.5 * ratio))

    def _prepare_kokoro_voices(self, model: Any, resolved_path: str = "") -> None:
        """Pre-load and blend Kokoro register style tensors so per-turn synthesis does zero disk I/O."""
        get_pipe = getattr(model, "_get_pipeline", None)
        if not callable(get_pipe):
            return
        import mlx.core as mx

        if getattr(model, "repo_id", None) is None and "/" in str(self.model_id):
            model.repo_id = self.model_id
        pipe = get_pipe("a")
        if resolved_path:
            rp = Path(resolved_path)
            if rp.is_dir() and getattr(pipe, "model_path", None) is None:
                pipe.model_path = rp
        self._kokoro_pipeline = pipe

        # Collect all base voice tensors needed across our 6 registers + whisper
        needed: set[str] = {v[0] for v in REGISTER_PROFILES.values()}
        for t_weights, p_weights in _KOKORO_STYLE_RECIPES.values():
            needed.update(t_weights.keys())
            needed.update(p_weights.keys())

        base_tensors: dict[str, Any] = {}
        for vname in sorted(needed):
            vt = pipe.load_single_voice(vname)
            mx.eval(vt)
            base_tensors[vname] = vt
            self._cached_voices[vname] = vt

        for reg_name, (timbre_w, prosody_w) in _KOKORO_STYLE_RECIPES.items():
            timbre = sum(base_tensors[k][:, :, :128] * float(w) for k, w in timbre_w.items())
            prosody = sum(base_tensors[k][:, :, 128:] * float(w) for k, w in prosody_w.items())
            blended = mx.concatenate([timbre, prosody], axis=-1)
            mx.eval(blended)
            style_key = f"sparklive_{reg_name}"
            self._cached_voices[style_key] = blended
            pipe.voices[style_key] = blended

    def _ensure_mlx_model(self) -> Any:
        if self.backend_pref in ("macos", "synth"):
            return None
        if self._mlx_failed and self.backend_pref == "auto":
            return None
        if not detect_apple_silicon().get("metal_available"):
            self._last_error = "Apple Silicon Metal GPU unavailable in this session"
            self._mlx_failed = True
            return None
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from mlx_audio.tts.utils import load_model

                resolved = _resolve_cached_hf_path(self.model_id)
                load_kwargs: dict[str, Any] = {}
                if resolved != self.model_id and Path(resolved).is_dir():
                    try:
                        from mlx_audio.utils import get_model_name_parts

                        load_kwargs["model_name_parts"] = get_model_name_parts(self.model_id)
                    except Exception:
                        pass
                    resolved_input: Any = Path(resolved)
                else:
                    resolved_input = resolved
                model = load_model(resolved_input, **load_kwargs)
                if getattr(model, "repo_id", None) is None and "/" in str(self.model_id):
                    model.repo_id = self.model_id

                # Detect whether this mlx-audio model natively takes `ref_audio` (e.g. Chatterbox / Drama3 / CSM)
                try:
                    sig = inspect.signature(model.generate)
                    self._supports_ref_audio = "ref_audio" in sig.parameters or bool(
                        getattr(model, "preserve_ref_audio_path", False)
                    )
                except (TypeError, ValueError):
                    self._supports_ref_audio = False

                self._prepare_kokoro_voices(model, resolved_path=resolved)
                self._model = model
                self._active_backend = "mlx-audio"
                self._mlx_failed = False
                self._last_error = ""
                return self._model
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._mlx_failed = True
                return None

    def preload(self) -> bool:
        """Load neural TTS weights onto Metal GPU and run a warm-up synthesis pass (<120 ms first turn)."""
        if self.backend_pref == "synth":
            self._active_backend = "synth"
            return True
        model = self._ensure_mlx_model()
        if model is None:
            if self.backend_pref == "mlx":
                raise RuntimeError(f"Failed to preload mlx-audio model '{self.model_id}': {self._last_error}")
            return False
        try:
            pcm, backend = self.synthesize(
                "Hello there, welcome to SparkLive on Apple Silicon!", register="warm"
            )
            return backend == "mlx-audio" and pcm.size > 0
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            if self.backend_pref == "mlx":
                raise
            return False

    def _synthesize_kokoro_fast(
        self,
        clauses: list[tuple[str, str, float, float, int, bool]],
        *,
        voice_override: str,
        speed_scale: float,
        ref_path: Path | None,
    ) -> tuple[np.ndarray, int]:
        """Fast Metal Kokoro synthesis using cached voice tensors (avoids per-call safetensors reloads)."""
        import mlx.core as mx

        pipe = self._kokoro_pipeline
        assert pipe is not None
        sr = int(getattr(getattr(self._model, "config", None), "sample_rate", 24000) or 24000)

        # Ensure cached voices stay populated even if external code called model.generate()
        if len(pipe.voices) < len(self._cached_voices):
            pipe.voices.update(self._cached_voices)

        custom_safetensors_key = ""
        if ref_path is not None and ref_path.suffix.lower() == ".safetensors":
            custom_safetensors_key = str(ref_path)
            if custom_safetensors_key not in pipe.voices:
                vt = pipe.load_single_voice(custom_safetensors_key)
                mx.eval(vt)
                self._cached_voices[custom_safetensors_key] = vt

        pieces: list[np.ndarray] = []
        for clause_text, reg, sp_mult, gn_mult, pre_pause_ms, is_whisper in clauses:
            if pre_pause_ms > 0 and pieces:
                pieces.append(np.zeros(int(sr * (pre_pause_ms / 1000.0)), dtype=np.float32))

            default_voice, base_speed, _, reg_gain = REGISTER_PROFILES.get(
                reg, REGISTER_PROFILES["warm"]
            )
            if custom_safetensors_key:
                voice_key = custom_safetensors_key
            elif voice_override:
                voice_key = voice_override
            else:
                style_key = f"sparklive_{reg}"
                voice_key = style_key if style_key in pipe.voices else default_voice

            speed = max(0.72, min(1.38, base_speed * speed_scale * sp_mult))
            seg_chunks: list[np.ndarray] = []
            for _, _, audio in pipe(clause_text, voice=voice_key, speed=speed, split_pattern=r"\n+"):
                if audio is not None:
                    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
                    if arr.size > 0:
                        seg_chunks.append(arr)

            if seg_chunks:
                seg_audio = np.concatenate(seg_chunks) if len(seg_chunks) > 1 else seg_chunks[0]
                seg_audio = _trim_excess_edge_silence(seg_audio, sr)
                if is_whisper:
                    seg_audio = _shape_whisper_audio(seg_audio, sr)
                seg_audio = _apply_edge_fades(seg_audio, sr) * float(reg_gain * gn_mult)
                pieces.append(seg_audio)

        mx.clear_cache()
        if not pieces:
            return np.zeros(0, dtype=np.float32), sr
        full = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        return full, sr

    def _synthesize_generic_mlx(
        self,
        model: Any,
        clauses: list[tuple[str, str, float, float, int, bool]],
        *,
        voice_override: str,
        speed_scale: float,
        ref_path: Path | None,
    ) -> tuple[np.ndarray, int]:
        """Generic `mlx-audio` model synthesis (supports zero-shot `ref_audio` models like Chatterbox/CSM/Drama3)."""
        sr = int(getattr(model, "sample_rate", 24000) or 24000)
        pieces: list[np.ndarray] = []
        for clause_text, reg, sp_mult, gn_mult, pre_pause_ms, is_whisper in clauses:
            if pre_pause_ms > 0 and pieces:
                pieces.append(np.zeros(int(sr * (pre_pause_ms / 1000.0)), dtype=np.float32))
            kokoro_voice, base_speed, _, reg_gain = REGISTER_PROFILES.get(
                reg, REGISTER_PROFILES["warm"]
            )
            voice = voice_override or kokoro_voice
            speed = max(0.72, min(1.38, base_speed * speed_scale * sp_mult))
            gen_kwargs: dict[str, Any] = {"text": clause_text}
            if self._supports_ref_audio and ref_path is not None:
                gen_kwargs["ref_audio"] = str(ref_path)
            else:
                gen_kwargs["voice"] = voice
                gen_kwargs["speed"] = speed

            seg_chunks: list[np.ndarray] = []
            for res in model.generate(**gen_kwargs):
                audio = getattr(res, "audio", None)
                res_sr = getattr(res, "sample_rate", None)
                if res_sr:
                    sr = int(res_sr)
                if audio is not None:
                    seg_chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            if seg_chunks:
                seg_audio = np.concatenate(seg_chunks) if len(seg_chunks) > 1 else seg_chunks[0]
                seg_audio = _trim_excess_edge_silence(seg_audio, sr)
                if is_whisper:
                    seg_audio = _shape_whisper_audio(seg_audio, sr)
                seg_audio = _apply_edge_fades(seg_audio, sr) * float(reg_gain * gn_mult)
                pieces.append(seg_audio)

        if not pieces:
            return np.zeros(0, dtype=np.float32), sr
        full = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        return full, sr

    def synthesize(
        self,
        text: str,
        *,
        register: str = "warm",
        voice_override: str = "",
        speed_scale: float = 1.0,
        ref_audio_path: str | Path | None = None,
    ) -> tuple[np.ndarray, str]:
        """Return `(pcm44_int16, backend_name)` for `text`."""
        t0 = time.perf_counter()
        reg_key = (register or "warm").strip().lower()
        if reg_key not in REGISTER_PROFILES:
            reg_key = "warm"

        clauses = _plan_expressive_clauses(text, reg_key)
        if not clauses:
            return np.zeros(0, dtype=np.int16), "empty"

        cleaned, cues = clean_spoken_text(text)
        if not cleaned:
            return np.zeros(0, dtype=np.int16), "empty"

        _, _, macos_wpm, base_gain = REGISTER_PROFILES[reg_key]
        ref_path = self._resolve_ref_audio(reg_key, ref_audio_path)

        # 1. Native MLX neural TTS (`mlx-audio` on Metal GPU)
        model = self._ensure_mlx_model()
        if model is not None:
            try:
                with self._lock:
                    if self._kokoro_pipeline is not None and not self._supports_ref_audio:
                        full, sr = self._synthesize_kokoro_fast(
                            clauses,
                            voice_override=voice_override,
                            speed_scale=speed_scale,
                            ref_path=ref_path,
                        )
                    else:
                        full, sr = self._synthesize_generic_mlx(
                            model,
                            clauses,
                            voice_override=voice_override,
                            speed_scale=speed_scale,
                            ref_path=ref_path,
                        )
                if full.size > 0:
                    gain_align = self._ref_gain_scale(ref_path, full)
                    pcm44 = resample_to_44100_int16(full, sr, gain=gain_align)
                    self._active_backend = "mlx-audio"
                    self.last_synthesis_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return pcm44, "mlx-audio"
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                if self.backend_pref == "mlx":
                    raise RuntimeError(f"mlx-audio synthesis failed: {self._last_error}") from exc
        elif self.backend_pref == "mlx":
            raise RuntimeError(f"mlx-audio model '{self.model_id}' unavailable: {self._last_error}")

        # 2. Optional macOS `say` fallback ONLY when backend_pref explicitly permits it ("macos" or "auto" if MLX missing)
        fallback_gain = base_gain
        if "whispering" in cues or "softly" in cues:
            fallback_gain *= 0.72
        if self.backend_pref != "synth" and platform.system() == "Darwin" and shutil.which("say"):
            pcm = self._synthesize_macos_say(
                cleaned, rate_wpm=int(macos_wpm * speed_scale), gain=fallback_gain
            )
            if pcm.size > 0:
                self._active_backend = "macos-say"
                self.last_synthesis_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return pcm, "macos-say"

        # 3. Deterministic formant-like speech envelope fallback (`backend="synth"` for fast unit/CI tests)
        self._active_backend = "synth"
        self.last_synthesis_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._synthesize_fallback(cleaned, gain=fallback_gain), "synth"

    def _synthesize_macos_say(self, text: str, *, rate_wpm: int = 180, gain: float = 1.0) -> np.ndarray:
        aiff_path = ""
        wav_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
                aiff_path = tf.name
            wav_path = aiff_path.replace(".aiff", ".wav")
            cmd = ["say", "-r", str(max(110, min(280, rate_wpm))), "-o", aiff_path]
            if self.macos_voice:
                cmd.extend(["-v", self.macos_voice])
            cmd.append(text)
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25.0)
            if proc.returncode != 0:
                proc = subprocess.run(
                    ["say", "-r", str(max(110, min(280, rate_wpm))), "-o", aiff_path, text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=25.0,
                )
            if proc.returncode != 0 or not os.path.exists(aiff_path):
                return np.zeros(0, dtype=np.int16)

            if shutil.which("afconvert"):
                conv = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@44100", "-c", "1", aiff_path, wav_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15.0,
                )
                if conv.returncode == 0 and os.path.exists(wav_path):
                    with wave.open(wav_path, "rb") as wf:
                        raw = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(raw, dtype=np.int16)
                    if gain != 1.0:
                        return resample_to_44100_int16(
                            pcm.astype(np.float32) / 32768.0, TARGET_SR, gain=gain
                        )
                    return pcm.copy()
        except Exception:
            return np.zeros(0, dtype=np.int16)
        finally:
            for p in (aiff_path, wav_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
        return np.zeros(0, dtype=np.int16)

    @staticmethod
    def _synthesize_fallback(text: str, *, gain: float = 1.0) -> np.ndarray:
        """Clean speech-cadence synthesized audio for headless/CI environments."""
        dur = max(0.35, min(6.0, len(text) * 0.055))
        n = int(dur * TARGET_SR)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        syllable_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 4.2 * t)
        fade = np.minimum(1.0, np.minimum(t / 0.04, (dur - t) / 0.06))
        sig = (
            0.18 * np.sin(2.0 * np.pi * 210.0 * t)
            + 0.09 * np.sin(2.0 * np.pi * 420.0 * t)
            + 0.04 * np.sin(2.0 * np.pi * 630.0 * t)
        ) * syllable_env * fade * float(gain)
        return np.clip(sig * 32767.0, -32768.0, 32767.0).astype(np.int16)
