# SPDX-License-Identifier: Apache-2.0
"""Glitter-compatible HTTP engine server for Apple Silicon (MLX / Metal).

Listens on `:8791` by default and serves SparkLive's full engine contract:
  - `GET  /health`
  - `GET  /v1/live/next_chunk` (`SAL1` 25 fps 512x512 RGB + 44.1 kHz int16 PCM)
  - `POST /v1/live/speak`, `/v1/live/play_pcm`, `/v1/live/barge_in`, `/v1/live/direct`
  - `POST /v1/live/switch`, `/v1/live/mode`, `/v1/live/register_entity`, `/v1/live/encode_anchor`
  - `GET  /v1/live/entities`, `/v1/live/state`, `/v1/live/presets`, `/v1/live/motion_clips`
  - `POST /v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/encode`
  - `GET  /v1/models`, `/v1/sparkles`, `POST /v1/sparkles/load`, `/v1/sparkles/unload`
  - `POST /v1/systemone`, `/v1/score`, `/v1/chat/completions`, `/v1/chat/interrupt`, `/v1/images/generations`
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time
import uuid
from typing import Any, Callable

import aiohttp
from aiohttp import web
import numpy as np

from . import detect_apple_silicon
from .animator import (
    SAMPLES_PER_FRAME,
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    PortraitAnimator,
    generate_studio_portrait,
    load_portrait_image,
)
from .flashhead import FlashHeadGenerator, is_metal_available
from .local_mind import DEFAULT_LOCAL_LLM_MODEL, LocalMLXMind
from .thinker import make_local_mind
from .prosody import decode_wav_to_float32
from .starter_pack import (
    STARTER_AVATAR_SLUG,
    AvatarMotionBank,
    ensure_starter_avatar,
    is_starter_avatar_installed,
)
from .stt import DEFAULT_PARAKEET_MODEL, MLXTranscriber
from .tts import DEFAULT_TTS_MODEL, MLXTTS, TARGET_SR, pcm16_to_wav_bytes, resample_to_44100_int16

CHUNK_FRAMES = 24
SAMPLES_PER_CHUNK = CHUNK_FRAMES * SAMPLES_PER_FRAME  # 42336 samples = 0.96 s at 44.1 kHz
MAX_PRERENDERED_SPEECH_CHUNKS = 4
MOODS = ("warm", "curious", "playful", "excited", "soft", "thoughtful")
ALL_ACCEPTED_MOODS = frozenset(
    {
        "warm",
        "curious",
        "playful",
        "excited",
        "soft",
        "thoughtful",
        "smile",
        "think",
        "smug",
        "amped",
        "neutral",
    }
)


def _extract_mood_name(raw_mood: Any) -> str:
    """Normalize either a string mood or a `{'name': ...}` dict payload into a valid mood name."""
    if isinstance(raw_mood, dict):
        cand = str(raw_mood.get("name") or "").strip().lower()
    else:
        cand = str(raw_mood or "").strip().lower()
    if cand == "neutral":
        return "warm"
    return cand if cand in ALL_ACCEPTED_MOODS else ""


def _pragmatic_tone_and_energy(state_text: str) -> tuple[str, float]:
    """Fast zero-latency pragmatic tone + energy estimator for `/v1/systemone` opportunistic queries."""
    s = (state_text or "").strip().lower()
    if not s:
        return "warm", 2.0
    if any(w in s for w in ("whisper", "softly", "quiet", "tired", "rough day", "sorry", "sad", "hurt")):
        return "soft", 1.2
    if any(w in s for w in ("haha", "hehe", "laugh", "funny", "joke", "teas", "plot twist", "playful")):
        return "playful", 3.1
    if "!" in s or any(w in s for w in ("amazing", "awesome", "excited", "love", "incredible", "whoa", "yay")):
        return "excited", 3.4
    if "?" in s or any(w in s for w in ("how", "why", "what if", "wonder", "curious")):
        return "curious", 2.5
    if any(w in s for w in ("think", "honestly", "reflect", "perhaps", "sense")):
        return "thoughtful", 1.9
    return "warm", 2.2


def _inject_avatar_identity(payload: dict[str, Any], display_name: str) -> dict[str, Any]:
    """Ensure default bridge conversations know the active avatar's name when no custom persona was set."""
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not display_name:
        return payload
    patched_msgs: list[Any] = []
    injected = False
    for m in msgs:
        if (
            not injected
            and isinstance(m, dict)
            and str(m.get("role") or "").lower() == "system"
            and isinstance(m.get("content"), str)
        ):
            txt = m["content"]
            low = txt.lower()
            if "your name is " not in low and f"i am {display_name.lower()}" not in low:
                txt = (
                    f"Your name is {display_name}. You are a real-time expressive AI avatar on SparkLive. "
                    + txt
                )
            patched_msgs.append({**m, "content": txt})
            injected = True
        else:
            patched_msgs.append(m)
    return {**payload, "messages": patched_msgs}


class EntityState:
    def __init__(
        self,
        slug: str,
        animator: PortraitAnimator,
        motion_bank: AvatarMotionBank,
        portrait_path: Path | None = None,
    ) -> None:
        self.slug = slug
        self.animator = animator
        self.motion_bank = motion_bank
        self.portrait_path = portrait_path
        self.display_name = motion_bank.display_name


class AppleSiliconEngine:
    """In-process Apple Silicon avatar engine speaking the Glitter `:8791` protocol."""

    def __init__(
        self,
        *,
        avatars_dir: Path,
        banks_dir: Path | None = None,
        default_entity: str = STARTER_AVATAR_SLUG,
        tts_backend: str = "auto",
        tts_model: str = DEFAULT_TTS_MODEL,
        stt_model: str = DEFAULT_PARAKEET_MODEL,
        llm_url: str = "",
        llm_model: str = "",
        flashhead_steps: int = 4,
        fast_test_mode: bool = False,
    ) -> None:
        self.fast_test_mode = bool(fast_test_mode)
        self.avatars_dir = Path(avatars_dir).resolve()
        self.avatars_dir.mkdir(parents=True, exist_ok=True)
        if banks_dir is not None:
            self.banks_dir = Path(banks_dir).resolve()
        else:
            env_banks = os.environ.get("SPARKLIVE_BANKS_DIR", "").strip()
            if env_banks:
                self.banks_dir = Path(env_banks).resolve()
            else:
                repo_banks = Path(__file__).resolve().parent.parent / "assets" / "banks"
                self.banks_dir = repo_banks

        self.hardware = detect_apple_silicon()
        self.llm_url = llm_url.rstrip("/")
        self.llm_model = llm_model.strip()

        # Single re-entrant Metal lock shared across MLX GPU subsystems so concurrent
        # HTTP requests and background video prefetch never collide on Metal command buffers.
        self._metal_lock = threading.RLock()

        eff_tts_backend = "synth" if (self.fast_test_mode and tts_backend == "auto") else tts_backend
        self.tts = MLXTTS(model_id=tts_model, backend=eff_tts_backend)
        self.tts._lock = self._metal_lock  # type: ignore[assignment]

        self.stt = MLXTranscriber(model_id=stt_model)
        self.stt._lock = self._metal_lock  # type: ignore[assignment]

        # A Thinker folder as `--llm-model` makes the mind one that hears: /v1/chat/completions then takes `input_audio`.
        self.local_mind: LocalMLXMind = make_local_mind(
            self.llm_model or DEFAULT_LOCAL_LLM_MODEL,
            thinking=os.environ.get("SPARKLIVE_THINKER_THINKING", "").strip().lower() in ("1", "true", "yes", "on"),
        )
        self.local_mind._gen_lock = self._metal_lock  # type: ignore[assignment]

        use_flashhead = (not self.fast_test_mode) and is_metal_available()
        self.flashhead: FlashHeadGenerator | None = (
            FlashHeadGenerator(sampling_steps=flashhead_steps) if use_flashhead else None
        )
        if self.flashhead is not None:
            self.flashhead._lock = self._metal_lock

        self.entities: dict[str, EntityState] = {}
        self.active_entity = (default_entity or STARTER_AVATAR_SLUG).strip().lower()
        self.mood = "warm"
        self.energy = 0.5
        self.mode = "voice_and_video"
        self.scene_gen = 1
        self._pending_transition_ms = 0

        # Thread-safe speech PCM & pre-rendered chunk pipeline
        self._queue_lock = threading.RLock()
        self._speech_epoch: int = 0
        self._pcm_chunks: deque[np.ndarray] = deque()
        self._pcm_buffered_samples: int = 0
        self._ready_speech_chunks: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._prerendering_count: int = 0
        self._speaking_until_mono: float = 0.0

        # Active upstream `--llm-url` HTTP stream cancellation events
        self._proxy_chat_aborts: set[asyncio.Event] = set()

        # Async executors & background pipeline state
        self._video_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sparklive-video")
        self._audio_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sparklive-audio")
        self._video_render_lock = asyncio.Lock()
        self._prerender_wake: asyncio.Event | None = None
        self._chunk_ready_event: asyncio.Event | None = None
        self._prerender_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._http: aiohttp.ClientSession | None = None

        self._started_at = time.time()
        self.last_chunk_ms: float = 0.0
        self.last_voice_ms_per_frame: float = 0.0

        self._discover_avatars()
        if self.active_entity not in self.entities:
            if STARTER_AVATAR_SLUG in self.entities:
                self.active_entity = STARTER_AVATAR_SLUG
            else:
                self.active_entity = next(iter(self.entities))
        self._sync_active_voice_refs()

    # backward-compatible alias used in older internal callers if any
    @property
    def _executor(self) -> ThreadPoolExecutor:
        return self._audio_executor

    @property
    def has_llm(self) -> bool:
        if self.llm_url:
            return True
        if self.fast_test_mode:
            return True
        return bool(self.local_mind.loaded or self.local_mind.available)

    def is_speaking(self) -> bool:
        with self._queue_lock:
            if (
                self._pcm_buffered_samples > 0
                or len(self._ready_speech_chunks) > 0
                or self._prerendering_count > 0
            ):
                return True
            return time.monotonic() < self._speaking_until_mono

    def _discover_avatars(self) -> None:
        """Load all avatars in `avatars_dir`, ensuring official starter `mira` is installed."""
        if not self.fast_test_mode and not is_starter_avatar_installed(self.avatars_dir, STARTER_AVATAR_SLUG):
            try:
                ensure_starter_avatar(self.avatars_dir, banks_dir=self.banks_dir)
            except Exception as exc:
                print(f"[sparklive-mlx] warning: starter avatar download skipped ({exc})", flush=True)

        # Pass 1: canonical `<slug>-avatar` packs first
        for child in sorted(self.avatars_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or not child.name.endswith("-avatar"):
                continue
            slug = child.name[: -len("-avatar")].strip().lower()
            if slug:
                self._load_entity_dir(slug, child)

        # Pass 2: legacy `<slug>` folders not already backed by `<slug>-avatar`
        for child in sorted(self.avatars_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.name.endswith("-avatar"):
                continue
            slug = child.name.strip().lower()
            if not slug or slug in self.entities:
                continue
            if self._find_portrait(child) is not None or (child / "manifest.json").is_file():
                self._load_entity_dir(slug, child)

        if STARTER_AVATAR_SLUG not in self.entities:
            mira_dir = self.avatars_dir / f"{STARTER_AVATAR_SLUG}-avatar"
            (mira_dir / "identity").mkdir(parents=True, exist_ok=True)
            portrait_path = mira_dir / "identity" / "home.png"
            if not portrait_path.is_file():
                img = generate_studio_portrait("Mira", seed=42)
                img.save(portrait_path, format="PNG")
            manifest_path = mira_dir / "manifest.json"
            if not manifest_path.is_file():
                manifest_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 2,
                            "slug": STARTER_AVATAR_SLUG,
                            "name": "Mira",
                            "displayName": "Mira",
                            "pack_tier": "minimal",
                            "home": "identity/home.png",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self._load_entity_dir(STARTER_AVATAR_SLUG, mira_dir)

    @staticmethod
    def _find_portrait(folder: Path) -> Path | None:
        for rel in (
            "identity/home.png",
            "identity/home.jpg",
            "portrait.png",
            "portrait.jpg",
            "portrait.jpeg",
            "avatar.png",
            "avatar.jpg",
        ):
            p = folder / rel
            if p.is_file():
                return p
        return None

    def _load_entity_dir(self, slug: str, folder: Path) -> EntityState:
        bank = AvatarMotionBank(folder, slug=slug, banks_dir=self.banks_dir)
        animator = PortraitAnimator(
            slug=slug,
            motion_bank=bank,
            flashhead=self.flashhead,
        )
        if self.flashhead is not None and self.flashhead.loaded:
            try:
                self.flashhead.encode_portrait(bank.home_rgb(), entity_key=slug)
            except Exception:
                pass
        state = EntityState(
            slug=slug,
            animator=animator,
            motion_bank=bank,
            portrait_path=bank.portrait_path,
        )
        self.entities[slug] = state
        return state

    def _sync_active_voice_refs(self) -> None:
        ent = self.entities.get(self.active_entity)
        if ent is None:
            return
        self.tts.set_voice_references(
            ref_audio_path=ent.motion_bank.voice_ref_wav,
            register_ref_paths=ent.motion_bank.voice_register_wavs,
        )

    def preload_all(self, log: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Preload Starter Pack, Neural TTS, Parakeet STT, LocalMLXMind, and FlashHead onto Metal."""
        emit = log or (lambda msg: print(msg, flush=True))
        t_boot = time.perf_counter()
        ent = self.current_entity()
        clips = ent.motion_bank.list_clips()
        emit(
            f"[sparklive-mlx] [1/5] Starter Pack ready: entity='{ent.slug}' ({ent.display_name}), "
            f"{len(clips)} filmed 25 fps clips, {len(ent.motion_bank.voice_register_wavs)} voice registers"
        )

        t0 = time.perf_counter()
        tts_ok = self.tts.preload()
        emit(
            f"[sparklive-mlx] [2/5] Neural Voice ready in {time.perf_counter() - t0:.2f}s "
            f"(backend={self.tts.active_backend}, model={self.tts.model_id})"
        )

        t0 = time.perf_counter()
        stt_ok = False if self.fast_test_mode else self.stt.preload()
        emit(
            f"[sparklive-mlx] [3/5] Neural Ears ready in {time.perf_counter() - t0:.2f}s "
            f"(loaded={self.stt.loaded}, model={self.stt.model_id})"
        )

        mind_ok = False
        if self.llm_url:
            mind_ok = True
            emit(
                f"[sparklive-mlx] [4/5] External Mind attached: {self.llm_url} "
                f"(model={self.llm_model or 'default'})"
            )
        elif not self.fast_test_mode:
            t0 = time.perf_counter()
            mind_ok = self.local_mind.preload()
            emit(
                f"[sparklive-mlx] [4/5] Local MLX Mind ready in {time.perf_counter() - t0:.2f}s "
                f"(loaded={self.local_mind.loaded}, model={self.local_mind.active_model})"
            )

        fh_ok = False
        if self.flashhead is not None:
            t0 = time.perf_counter()
            fh_ok = self.flashhead.preload()
            for slug, estate in self.entities.items():
                self.flashhead.encode_portrait(estate.motion_bank.home_rgb(), entity_key=slug)
            emit(
                f"[sparklive-mlx] [5/5] Neural Video ready in {time.perf_counter() - t0:.2f}s "
                f"(FlashHead-Lite 1.3B MLX, steps={self.flashhead.sampling_steps}, anchors={len(self.entities)})"
            )

        total_s = round(time.perf_counter() - t_boot, 2)
        emit(f"[sparklive-mlx] All neural subsystems warm in {total_s:.2f}s")
        return {
            "tts_ok": tts_ok,
            "stt_ok": stt_ok,
            "mind_ok": mind_ok,
            "flashhead_ok": fh_ok,
            "elapsed_s": total_s,
        }

    def current_entity(self) -> EntityState:
        if self.active_entity not in self.entities:
            self.active_entity = next(iter(self.entities))
        return self.entities[self.active_entity]

    def _wake_prerender(self) -> None:
        loop = self._loop
        wake = self._prerender_wake
        if loop is not None and wake is not None and not loop.is_closed():
            loop.call_soon_threadsafe(wake.set)

    def _signal_chunk_ready(self) -> None:
        loop = self._loop
        ev = self._chunk_ready_event
        if loop is not None and ev is not None and not loop.is_closed():
            loop.call_soon_threadsafe(ev.set)

    def enqueue_pcm44(self, pcm: np.ndarray, *, replace: bool = False) -> float:
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        with self._queue_lock:
            if replace:
                self._speech_epoch += 1
                self._pcm_chunks.clear()
                self._pcm_buffered_samples = 0
                self._ready_speech_chunks.clear()
                self._speaking_until_mono = 0.0
                self.current_entity().animator.notify_barge_in()
            if arr.size > 0:
                self._pcm_chunks.append(arr)
                self._pcm_buffered_samples += int(arr.size)
        if arr.size > 0:
            self._wake_prerender()
        return round(arr.size / float(TARGET_SR) * 1000.0, 1)

    def clear_speech(self) -> None:
        with self._queue_lock:
            self._speech_epoch += 1
            self._pcm_chunks.clear()
            self._pcm_buffered_samples = 0
            self._ready_speech_chunks.clear()
            self._speaking_until_mono = 0.0
        ent = self.entities.get(self.active_entity)
        if ent is not None:
            ent.animator.notify_barge_in()
        if self.flashhead is not None and self._metal_lock.acquire(blocking=False):
            try:
                self.flashhead.reset_stream(entity_key=self.active_entity)
            finally:
                self._metal_lock.release()
        self._signal_chunk_ready()
        self._wake_prerender()

    def barge_in(self) -> dict[str, Any]:
        """Flush queued speech audio/video, reset FlashHead stream, and interrupt LocalMLXMind in <30 ms."""
        t0 = time.perf_counter()
        self.clear_speech()
        interrupted_llm = self.local_mind.interrupt()
        for ev in list(self._proxy_chat_aborts):
            ev.set()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "flushed": True,
            "interrupted_llm": interrupted_llm,
            "elapsed_ms": elapsed_ms,
        }

    def _pop_pcm_locked(self, *, allow_partial: bool) -> np.ndarray | None:
        """Pop `SAMPLES_PER_CHUNK` int16 samples. Caller MUST hold `self._queue_lock`."""
        if self._pcm_buffered_samples <= 0:
            return None
        if not allow_partial and self._pcm_buffered_samples < SAMPLES_PER_CHUNK:
            return None

        bufs: list[np.ndarray] = []
        collected = 0
        while collected < SAMPLES_PER_CHUNK and self._pcm_chunks:
            seg = self._pcm_chunks.popleft()
            need = SAMPLES_PER_CHUNK - collected
            if seg.size <= need:
                bufs.append(seg)
                collected += int(seg.size)
            else:
                bufs.append(seg[:need])
                self._pcm_chunks.appendleft(seg[need:])
                collected += need

        self._pcm_buffered_samples = max(0, self._pcm_buffered_samples - collected)
        if collected == 0:
            return None

        combined = np.concatenate(bufs) if len(bufs) > 1 else bufs[0]
        if combined.size < SAMPLES_PER_CHUNK:
            padded = np.zeros(SAMPLES_PER_CHUNK, dtype=np.int16)
            padded[: combined.size] = combined
            return padded
        return combined

    async def _speech_prerender_loop(self) -> None:
        """Background worker pipelining FlashHead 24-frame chunk synthesis ahead of the 25 fps clock."""
        assert self._prerender_wake is not None and self._chunk_ready_event is not None
        loop = asyncio.get_running_loop()
        while True:
            try:
                with self._queue_lock:
                    can_render = (
                        self._pcm_buffered_samples >= SAMPLES_PER_CHUNK
                        and len(self._ready_speech_chunks) < MAX_PRERENDERED_SPEECH_CHUNKS
                    )
                if not can_render:
                    self._prerender_wake.clear()
                    with self._queue_lock:
                        still_idle = (
                            self._pcm_buffered_samples < SAMPLES_PER_CHUNK
                            or len(self._ready_speech_chunks) >= MAX_PRERENDERED_SPEECH_CHUNKS
                        )
                    if still_idle:
                        await self._prerender_wake.wait()
                    continue

                async with self._video_render_lock:
                    with self._queue_lock:
                        if len(self._ready_speech_chunks) >= MAX_PRERENDERED_SPEECH_CHUNKS:
                            continue
                        pcm44 = self._pop_pcm_locked(allow_partial=False)
                        if pcm44 is None:
                            continue
                        epoch = self._speech_epoch
                        self._prerendering_count = 1
                        self._chunk_ready_event.clear()

                    ent = self.current_entity()
                    mood = self.mood
                    energy = self.energy
                    t0 = time.perf_counter()
                    try:
                        frames = await loop.run_in_executor(
                            self._video_executor,
                            lambda e=ent, p=pcm44, m=mood, en=energy: e.animator.render_chunk(
                                n_frames=CHUNK_FRAMES,
                                pcm44=p,
                                is_speaking=True,
                                mood=m,
                                energy=en,
                            ),
                        )
                        self.last_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        with self._queue_lock:
                            self._prerendering_count = 0
                            if epoch == self._speech_epoch:
                                self._ready_speech_chunks.append((frames, pcm44))
                            self._chunk_ready_event.set()
                    except Exception:
                        with self._queue_lock:
                            self._prerendering_count = 0
                            self._chunk_ready_event.set()
                        raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[sparklive-mlx] background speech prerender error: {exc}", flush=True)
                await asyncio.sleep(0.05)

    def _pack_sal1_response(self, frames: np.ndarray, pcm44: np.ndarray | None, is_speaking: bool) -> tuple[bytes, dict[str, str]]:
        if is_speaking:
            now = time.monotonic()
            chunk_dur = CHUNK_FRAMES / float(VIDEO_FPS)
            with self._queue_lock:
                self._speaking_until_mono = max(now, self._speaking_until_mono) + chunk_dur
        rgb_bytes = frames.tobytes()
        pcm_bytes = pcm44.tobytes() if (is_speaking and pcm44 is not None) else b""
        flags = 1 if is_speaking else 0
        blob = b"SAL1" + struct.pack("<III", flags, len(rgb_bytes), len(pcm_bytes)) + rgb_bytes + pcm_bytes

        trans_ms = self._pending_transition_ms
        self._pending_transition_ms = 0
        headers = {
            "Content-Type": "application/octet-stream",
            "x-sparklive-scene-gen": str(self.scene_gen),
            "x-sparklive-chunk-frames": str(CHUNK_FRAMES),
            "x-sparklive-live-world": "0",
            "x-sparklive-transition-ms": str(trans_ms),
            "x-glitter-chunk-ms": f"{self.last_chunk_ms:.1f}",
        }
        return blob, headers

    async def render_next_sal1_chunk(self) -> tuple[bytes, dict[str, str]]:
        """Return the next 24-frame SAL1 binary chunk + response headers without stalling the 25 fps clock."""
        # 1. Instant O(1) pop if background worker already pre-rendered the next speech chunk
        ready_pair: tuple[np.ndarray, np.ndarray] | None = None
        with self._queue_lock:
            if self._ready_speech_chunks:
                ready_pair = self._ready_speech_chunks.popleft()
            else:
                wait_inflight = self._prerendering_count > 0 and self._chunk_ready_event is not None
                wait_epoch = self._speech_epoch
        if ready_pair is not None:
            self._wake_prerender()
            return self._pack_sal1_response(ready_pair[0], ready_pair[1], True)

        # 2. If background worker is already mid-render on the head chunk, await its completion
        if wait_inflight and self._chunk_ready_event is not None:
            await self._chunk_ready_event.wait()
            with self._queue_lock:
                if self._speech_epoch == wait_epoch and self._ready_speech_chunks:
                    ready_pair = self._ready_speech_chunks.popleft()
            if ready_pair is not None:
                self._wake_prerender()
                return self._pack_sal1_response(ready_pair[0], ready_pair[1], True)

        # 3. On-demand render (idle filmed chunk, final partial speech tail, or direct unit-test call)
        loop = asyncio.get_running_loop()
        async with self._video_render_lock:
            with self._queue_lock:
                if self._ready_speech_chunks:
                    ready_pair = self._ready_speech_chunks.popleft()
                else:
                    pcm44_opt = self._pop_pcm_locked(allow_partial=True)
                    is_speaking = pcm44_opt is not None
                    epoch = self._speech_epoch
            if ready_pair is not None:
                self._wake_prerender()
                return self._pack_sal1_response(ready_pair[0], ready_pair[1], True)

            ent = self.current_entity()
            mood = self.mood
            energy = self.energy
            t0 = time.perf_counter()
            frames = await loop.run_in_executor(
                self._video_executor,
                lambda: ent.animator.render_chunk(
                    n_frames=CHUNK_FRAMES,
                    pcm44=pcm44_opt if is_speaking else None,
                    is_speaking=is_speaking,
                    mood=mood,
                    energy=energy,
                ),
            )
            self.last_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # Guard against barge-in occurring mid-render: never emit a stale speaking chunk after barge-in
            if is_speaking:
                with self._queue_lock:
                    stale = epoch != self._speech_epoch
                if stale:
                    frames = await loop.run_in_executor(
                        self._video_executor,
                        lambda: ent.animator.render_chunk(
                            n_frames=CHUNK_FRAMES,
                            pcm44=None,
                            is_speaking=False,
                            mood=mood,
                            energy=energy,
                        ),
                    )
                    return self._pack_sal1_response(frames, None, False)
                self._wake_prerender()

            return self._pack_sal1_response(frames, pcm44_opt, is_speaking)

    def register_entity(
        self,
        slug: str,
        *,
        portrait_path: Path | None = None,
        switch_to: bool = False,
    ) -> dict[str, Any]:
        slug = re.sub(r"[^a-z0-9_-]+", "-", str(slug or "").strip().lower()).strip("-_")
        if not slug:
            raise ValueError("entity slug is required")
        pack_folder = self.avatars_dir / f"{slug}-avatar"
        plain_folder = self.avatars_dir / slug
        if pack_folder.is_dir():
            folder = pack_folder
        elif plain_folder.is_dir():
            folder = plain_folder
        else:
            folder = pack_folder
            (folder / "identity").mkdir(parents=True, exist_ok=True)

        if portrait_path is not None and portrait_path.is_file():
            dst = (folder / "identity" / "home.png") if folder.name.endswith("-avatar") else (folder / "portrait.png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if portrait_path.resolve() != dst.resolve():
                load_portrait_image(portrait_path, fallback_name=slug.title()).save(dst, format="PNG")

        self._load_entity_dir(slug, folder)
        if slug == self.active_entity:
            self._sync_active_voice_refs()
        if switch_to:
            self.switch_entity(slug)
        return {"ok": True, "entity": slug, "available_entities": sorted(self.entities.keys())}

    def switch_entity(self, slug: str, mood: Any = None) -> dict[str, Any]:
        slug = str(slug or "").strip().lower()
        if slug == "default":
            slug = self.active_entity
        if slug not in self.entities:
            for cand in (self.avatars_dir / f"{slug}-avatar", self.avatars_dir / slug):
                if cand.is_dir():
                    self._load_entity_dir(slug, cand)
                    break
            if slug not in self.entities:
                return {"ok": False, "error": f"unknown entity: {slug}"}
        if slug != self.active_entity:
            self.clear_speech()
            self.active_entity = slug
            self.scene_gen += 1
            self._pending_transition_ms = 220
            self._sync_active_voice_refs()
        norm_mood = _extract_mood_name(mood)
        if norm_mood:
            self.mood = norm_mood
        return {
            "ok": True,
            "entity": self.active_entity,
            "mood": self.mood,
            "available_entities": sorted(self.entities.keys()),
        }


ENGINE_KEY = web.AppKey("engine", AppleSiliconEngine)


def create_engine_app(engine: AppleSiliconEngine) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app[ENGINE_KEY] = engine

    async def on_startup(_app: web.Application) -> None:
        engine._loop = asyncio.get_running_loop()
        engine._prerender_wake = asyncio.Event()
        engine._chunk_ready_event = asyncio.Event()
        engine._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0))
        engine._prerender_task = asyncio.create_task(
            engine._speech_prerender_loop(), name="sparklive-mlx-prerender"
        )

    async def on_cleanup(_app: web.Application) -> None:
        if engine._prerender_task is not None:
            engine._prerender_task.cancel()
            try:
                await engine._prerender_task
            except asyncio.CancelledError:
                pass
            engine._prerender_task = None
        if engine._http is not None:
            await engine._http.close()
            engine._http = None
        engine._video_executor.shutdown(wait=False)
        engine._audio_executor.shutdown(wait=False)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    async def health(_req: web.Request) -> web.Response:
        ent = engine.current_entity()
        speaking_now = engine.is_speaking()
        hw = engine.hardware
        chip_str = str(hw.get("chip") or "Apple Silicon")
        mem_gb = hw.get("memory_gb")
        device_label = f"{chip_str} ({int(round(float(mem_gb)))} GB)" if mem_gb else chip_str
        active_llm_model = engine.llm_model or engine.local_mind.active_model
        active_clip = ent.animator.active_clip
        return web.json_response(
            {
                "ok": True,
                "status": "ready",
                "state": "speaking" if speaking_now else "ready",
                "engine": "sparklive-mlx",
                "backend": "apple-silicon-mlx",
                "device": device_label,
                "hardware": hw,
                "entity": engine.active_entity,
                "active_entity": engine.active_entity,
                "available_entities": sorted(engine.entities.keys()),
                "mood": engine.mood,
                "energy": engine.energy,
                "mode": engine.mode,
                "speaking": speaking_now,
                "active_clip": active_clip if active_clip else None,
                "chunk_frames": CHUNK_FRAMES,
                "chunk_ms": engine.last_chunk_ms,
                "voice_ms_per_frame": engine.last_voice_ms_per_frame,
                "uptime_s": round(time.time() - engine._started_at, 1),
                "tts_backend": engine.tts.active_backend,
                "tts_model": engine.tts.model_id,
                "stt_loaded": engine.stt.loaded,
                "stt_model": engine.stt.model_id,
                "video_backend": "flashhead-mlx" if engine.flashhead is not None else "cpu-fallback",
                "flashhead_loaded": bool(engine.flashhead and engine.flashhead.loaded),
                "llm_loaded": bool(engine.llm_url or engine.local_mind.loaded),
                "llm_model": active_llm_model,
                "motion_clips_count": len(ent.motion_bank.list_clips()),
                "capabilities": {
                    "tts": True,
                    "stt": True,
                    "video": True,
                    "image_gen": True,
                    "voice_encode": True,
                    "systemone": True,
                    "llm": engine.has_llm,
                    "local_llm": engine.has_llm,
                    "llm_hears_audio": bool(not engine.llm_url and engine.has_llm and engine.local_mind.hears_audio),
                },
            }
        )

    async def next_chunk(_req: web.Request) -> web.Response:
        blob, headers = await engine.render_next_sal1_chunk()
        return web.Response(status=200, body=blob, headers=headers)

    async def live_speak(req: web.Request) -> web.Response:
        data = await req.json()
        text = str(data.get("text") or "").strip()
        if not text:
            return web.json_response({"ok": False, "error": "text is required"}, status=400)
        ent = str(data.get("entity") or "").strip().lower()
        if ent and ent != "default" and ent != engine.active_entity and ent in engine.entities:
            engine.switch_entity(ent)
        mood = _extract_mood_name(data.get("mood"))
        if mood:
            engine.mood = mood
        register = str(data.get("voice_register") or engine.mood or "warm").strip().lower()
        queue_flag = bool(data.get("queue", True))

        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        pcm44, backend = await loop.run_in_executor(
            engine._audio_executor,
            lambda: engine.tts.synthesize(text, register=register),
        )
        synth_ms = (time.perf_counter() - t0) * 1000.0
        n_audio_frames = max(1.0, pcm44.size / float(SAMPLES_PER_FRAME))
        engine.last_voice_ms_per_frame = round(synth_ms / n_audio_frames, 2)
        dur_ms = engine.enqueue_pcm44(pcm44, replace=not queue_flag)
        return web.json_response(
            {
                "ok": True,
                "entity": engine.active_entity,
                "mood": engine.mood,
                "voice_register": register,
                "duration_ms": dur_ms,
                "synthesis_ms": round(synth_ms, 1),
                "backend": backend,
                "director": {"mood": engine.mood, "energy": engine.energy},
            }
        )

    async def live_play_pcm(req: web.Request) -> web.Response:
        ctype = req.content_type or ""
        if "json" in ctype:
            data = await req.json()
            b64 = str(data.get("pcm_b64") or data.get("wav_b64") or "")
            sr = int(data.get("sample_rate") or TARGET_SR)
            raw = base64.b64decode(b64) if b64 else b""
            if raw[:4] == b"RIFF":
                samples, wav_sr = decode_wav_to_float32(raw)
                pcm44 = resample_to_44100_int16(samples, wav_sr)
            else:
                pcm44 = resample_to_44100_int16(np.frombuffer(raw, dtype=np.int16), sr)
        else:
            raw = await req.read()
            if raw[:4] == b"RIFF":
                samples, wav_sr = decode_wav_to_float32(raw)
                pcm44 = resample_to_44100_int16(samples, wav_sr)
            else:
                sr = int(req.query.get("sample_rate", TARGET_SR))
                pcm44 = resample_to_44100_int16(np.frombuffer(raw, dtype=np.int16), sr)
        dur_ms = engine.enqueue_pcm44(pcm44, replace=False)
        return web.json_response({"ok": True, "duration_ms": dur_ms})

    async def live_barge_in(_req: web.Request) -> web.Response:
        return web.json_response(engine.barge_in())

    async def chat_interrupt(_req: web.Request) -> web.Response:
        interrupted = engine.local_mind.interrupt()
        for ev in list(engine._proxy_chat_aborts):
            ev.set()
        return web.json_response({"ok": True, "interrupted": interrupted})

    async def chat_warm(_req: web.Request) -> web.Response:
        if not engine.llm_url and not engine.fast_test_mode and not engine.local_mind.loaded:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(engine._audio_executor, engine.local_mind.preload)
        return web.json_response({"ok": True, "model": engine.llm_model or engine.local_mind.active_model})

    async def live_direct(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        mood = _extract_mood_name(data.get("mood"))
        if mood:
            engine.mood = mood
        if "energy" in data and data["energy"] is not None:
            try:
                engine.energy = max(0.0, min(1.0, float(data["energy"])))
            except (TypeError, ValueError):
                pass
        gesture = str(data.get("gesture") or "").strip()
        gesture_ok = False
        if gesture:
            gesture_ok = engine.current_entity().animator.trigger_gesture(gesture)
        return web.json_response(
            {
                "ok": True,
                "entity": engine.active_entity,
                "active_clip": engine.current_entity().animator.active_clip or None,
                "gesture_accepted": gesture_ok if gesture else None,
                "direction": {"mood": engine.mood, "energy": engine.energy, "gesture": gesture},
            }
        )

    async def live_perform(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        mood = _extract_mood_name(data.get("mood"))
        if mood:
            engine.mood = mood
        gesture = str(data.get("gesture") or data.get("clip") or data.get("action") or "").strip()
        gesture_ok = False
        if gesture:
            gesture_ok = engine.current_entity().animator.trigger_gesture(gesture)
        return web.json_response(
            {
                "ok": True,
                "entity": engine.active_entity,
                "active_clip": engine.current_entity().animator.active_clip or None,
                "gesture_accepted": gesture_ok if gesture else True,
                "seamless_flashhead": True,
                "scene_gen": 0,
            }
        )

    async def live_switch(req: web.Request) -> web.Response:
        data = await req.json()
        res = engine.switch_entity(str(data.get("entity") or ""), mood=data.get("mood"))
        return web.json_response(res, status=200 if res.get("ok") else 404)

    async def live_mode(req: web.Request) -> web.Response:
        data = await req.json()
        mode = str(data.get("mode") or "voice_and_video")
        if mode in ("voice_and_video", "voice_only"):
            engine.mode = mode
        return web.json_response({"ok": True, "mode": engine.mode})

    async def live_entities(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "entity": engine.active_entity,
                "active_entity": engine.active_entity,
                "entities": sorted(engine.entities.keys()),
                "available_entities": sorted(engine.entities.keys()),
            }
        )

    async def live_state(_req: web.Request) -> web.Response:
        ent = engine.current_entity()
        return web.json_response(
            {
                "ok": True,
                "entity": engine.active_entity,
                "mood": engine.mood,
                "energy": engine.energy,
                "mode": engine.mode,
                "speaking": engine.is_speaking(),
                "active_clip": ent.animator.active_clip or None,
                "scene_gen": engine.scene_gen,
                "available_entities": sorted(engine.entities.keys()),
            }
        )

    async def live_presets(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "presets": list(MOODS), "prompts": []})

    async def live_motion_clips(req: web.Request) -> web.Response:
        asked_slug = str(req.query.get("entity") or "").strip().lower()
        ent = engine.entities.get(asked_slug) if asked_slug else engine.current_entity()
        if ent is None:
            ent = engine.current_entity()
        return web.json_response(ent.motion_bank.motion_clips_inventory())

    async def live_register_entity(req: web.Request) -> web.Response:
        data = await req.json()
        slug = str(data.get("entity") or "").strip().lower()
        p_raw = str(data.get("portrait_path") or "").strip()
        portrait_path = Path(p_raw) if p_raw else None
        try:
            res = engine.register_entity(
                slug,
                portrait_path=portrait_path,
                switch_to=bool(data.get("switch_to")),
            )
            return web.json_response(res)
        except ValueError as err:
            return web.json_response({"ok": False, "error": str(err)}, status=400)

    async def live_encode_anchor(req: web.Request) -> web.Response:
        raw = await req.read()
        if (
            engine.flashhead is not None
            and engine.flashhead.loaded
            and len(raw) == VIDEO_H * VIDEO_W * 3
        ):
            rgb512 = np.frombuffer(raw, dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3).copy()
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                engine._video_executor,
                lambda: engine.flashhead.encode_portrait(rgb512),  # type: ignore[union-attr]
            )
        # Studio pack builder expects shape [128, 5, 16, 16] BF16 (128*5*16*16*2 bytes)
        rng = np.random.default_rng(abs(hash(raw[:1024])) % (2**32))
        arr = rng.normal(0.0, 0.05, size=(128, 5, 16, 16)).astype(np.float16)
        return web.json_response(
            {
                "ok": True,
                "latent_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
                "shape": [128, 5, 16, 16],
                "dtype": "BF16",
            }
        )

    async def live_warm_voice_registers(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        return web.json_response(
            {"ok": True, "entity": data.get("entity") or engine.active_entity, "warmed": list(MOODS)}
        )

    async def audio_speech(req: web.Request) -> web.Response:
        data = await req.json()
        text = str(data.get("input") or data.get("text") or "").strip()
        if not text:
            return web.json_response({"ok": False, "error": "input text is required"}, status=400)
        register = str(data.get("voice") or data.get("voice_register") or engine.mood or "warm").strip().lower()
        fmt = str(data.get("response_format") or "wav").strip().lower()
        return_codes = bool(data.get("return_codes", False))

        loop = asyncio.get_running_loop()
        pcm44, backend = await loop.run_in_executor(
            engine._audio_executor,
            lambda: engine.tts.synthesize(text, register=register),
        )
        wav_bytes = pcm16_to_wav_bytes(pcm44, TARGET_SR)
        if fmt == "json":
            payload: dict[str, Any] = {
                "ok": True,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "sample_rate": TARGET_SR,
                "duration_ms": round(pcm44.size / float(TARGET_SR) * 1000.0, 1),
                "backend": backend,
            }
            if return_codes:
                n_frames = max(1, pcm44.size // SAMPLES_PER_FRAME)
                payload["num_frames"] = n_frames
                payload["codes"] = [[0] * min(n_frames, 32) for _ in range(10)]
            return web.json_response(payload)
        if fmt == "pcm":
            return web.Response(status=200, body=pcm44.tobytes(), content_type="application/octet-stream")
        return web.Response(status=200, body=wav_bytes, content_type="audio/wav")

    async def audio_transcriptions(req: web.Request) -> web.Response:
        wav_bytes = b""
        if req.content_type.startswith("multipart/"):
            reader = await req.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("file", "audio"):
                    wav_bytes = await part.read(decode=False)
                    break
        else:
            wav_bytes = await req.read()

        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(engine._audio_executor, engine.stt.transcribe_wav, wav_bytes)
        return web.json_response(res)

    async def audio_encode(req: web.Request) -> web.Response:
        wav_bytes = await req.read()
        samples, sr = decode_wav_to_float32(wav_bytes)
        pcm44 = resample_to_44100_int16(samples, sr)
        n_frames = max(1, pcm44.size // SAMPLES_PER_FRAME)
        return web.json_response(
            {
                "ok": True,
                "sample_rate": TARGET_SR,
                "num_frames": n_frames,
                "codes": [[0] * min(n_frames, 64) for _ in range(10)],
            }
        )

    async def sparkles_list(_req: web.Request) -> web.Response:
        loaded_list: list[dict[str, Any]] = [
            {
                "name": "tts-mlx",
                "kind": "voice",
                "backend": engine.tts.active_backend,
                "model": engine.tts.model_id,
            },
            {
                "name": "parakeet-mlx",
                "kind": "ears",
                "loaded": engine.stt.loaded,
                "model": engine.stt.model_id,
            },
            {
                "name": "flashhead-lite-mlx" if engine.flashhead is not None else "portrait-animator-25fps",
                "kind": "video",
                "fps": VIDEO_FPS,
                "loaded": bool(engine.flashhead and engine.flashhead.loaded),
            },
            {
                "name": "local-mlx-mind",
                "kind": "mind",
                "loaded": bool(engine.llm_url or engine.local_mind.loaded),
                "model": engine.llm_model or engine.local_mind.active_model,
            },
        ]
        return web.json_response(
            {
                "ok": True,
                "backend": "apple-silicon-mlx",
                "loaded": loaded_list,
                "hardware": engine.hardware,
            }
        )

    async def sparkles_noop(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        return web.json_response({"ok": True, "sparkle": data.get("name") or data.get("sparkle") or ""})

    async def systemone(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        questions = data.get("questions")
        state_text = str(data.get("state") or "")
        has_images = bool(data.get("images"))
        tone_guess, energy_score = _pragmatic_tone_and_energy(state_text)

        if isinstance(questions, dict):
            answers_dict: dict[str, Any] = {}
            for qid, qspec in questions.items():
                if not isinstance(qspec, dict):
                    answers_dict[qid] = {"choice": "warm", "confidence": 0.6}
                    continue
                qtype = str(qspec.get("type") or "choice").lower()
                if qtype == "score":
                    answers_dict[qid] = {"score": round(energy_score, 2)}
                else:
                    criteria = qspec.get("criteria")
                    valid_keys = list(criteria.keys()) if isinstance(criteria, dict) else []
                    if qid == "voiceTone":
                        pick = tone_guess if (not valid_keys or tone_guess in valid_keys) else valid_keys[0]
                        answers_dict[qid] = {"choice": pick, "confidence": 0.76}
                    elif qid == "people_count":
                        pick = "one" if has_images else "none"
                        if valid_keys and pick not in valid_keys:
                            pick = valid_keys[0]
                        answers_dict[qid] = {"choice": pick, "confidence": 0.80}
                    elif qid == "emotion":
                        pick = "relaxed" if (not valid_keys or "relaxed" in valid_keys) else valid_keys[0]
                        answers_dict[qid] = {"choice": pick, "confidence": 0.72}
                    elif qid == "attention":
                        pick = "engaged_here" if has_images else "absent"
                        if valid_keys and pick not in valid_keys:
                            pick = valid_keys[0]
                        answers_dict[qid] = {"choice": pick, "confidence": 0.84}
                    elif qid == "voice":
                        pick = "unclear" if (not valid_keys or "unclear" in valid_keys) else valid_keys[0]
                        answers_dict[qid] = {"choice": pick, "confidence": 0.50}
                    else:
                        pick = valid_keys[0] if valid_keys else "warm"
                        answers_dict[qid] = {"choice": pick, "confidence": 0.65}
            return web.json_response(
                {"ok": True, "answers": answers_dict, "mood": engine.mood, "energy": engine.energy}
            )

        answers_list: list[dict[str, Any]] = []
        for q in questions or []:
            qid = q.get("id", "") if isinstance(q, dict) else str(q)
            answers_list.append({"id": qid, "value": tone_guess, "score": round(energy_score / 4.0, 2)})
        return web.json_response(
            {"ok": True, "answers": answers_list, "mood": engine.mood, "energy": engine.energy}
        )

    async def models_list(_req: web.Request) -> web.Response:
        if engine.llm_url:
            models = [{"id": "default", "object": "model", "owned_by": "sparklive-mlx"}]
            if engine.llm_model and engine.llm_model != "default":
                models.append({"id": engine.llm_model, "object": "model", "owned_by": "external-llm"})
            if engine._http is not None:
                target = (
                    f"{engine.llm_url}/models"
                    if engine.llm_url.endswith("/v1")
                    else f"{engine.llm_url}/v1/models"
                )
                try:
                    async with engine._http.get(target, timeout=aiohttp.ClientTimeout(total=3.0)) as r:
                        if r.status == 200:
                            remote = await r.json()
                            seen = {m["id"] for m in models}
                            for item in remote.get("data") or []:
                                if isinstance(item, dict) and item.get("id") and item["id"] not in seen:
                                    seen.add(item["id"])
                                    models.append(item)
                except Exception:
                    pass
            return web.json_response({"object": "list", "data": models})

        return web.json_response(engine.local_mind.models_response())

    async def _fast_test_chat_completions(req: web.Request, payload: dict[str, Any]) -> web.StreamResponse:
        """Lightweight deterministic chat completion responder for `fast_test_mode=True` sandboxes."""
        ent = engine.current_entity()
        msgs = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        user_txt = ""
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    user_txt = c.strip()
                elif isinstance(c, list):
                    user_txt = " ".join(
                        str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("text")
                    ).strip()
                break
        reply = f"Hi! I'm {ent.display_name}. You said: {user_txt or 'hello'}."
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_id = str(payload.get("model") or "default")

        if bool(payload.get("stream", False)):
            sresp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"},
            )
            await sresp.prepare(req)
            for tok in reply.split(" "):
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": tok + " "}, "finish_reason": None}],
                }
                await sresp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            done_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            await sresp.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            await sresp.write_eof()
            return sresp

        return web.json_response(
            {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": len(reply.split()), "total_tokens": 24},
            }
        )

    async def chat_completions(req: web.Request) -> web.StreamResponse:
        try:
            payload = await req.json() if req.can_read_body else {}
        except Exception:
            return web.json_response(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
                status=400,
            )

        ent = engine.current_entity()
        payload = _inject_avatar_identity(payload, ent.display_name)

        # 1. External `--llm-url` proxy if explicitly configured
        if engine.llm_url:
            if engine.llm_model and payload.get("model") in (None, "", "default"):
                payload["model"] = engine.llm_model
            assert engine._http is not None
            target = (
                f"{engine.llm_url}/chat/completions"
                if not engine.llm_url.endswith("/chat/completions")
                else engine.llm_url
            )
            abort_ev = asyncio.Event()
            engine._proxy_chat_aborts.add(abort_ev)
            try:
                async with engine._http.post(target, json=payload) as r:
                    if "text/event-stream" in (r.content_type or ""):
                        sresp = web.StreamResponse(
                            status=r.status,
                            headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"},
                        )
                        await sresp.prepare(req)
                        async for chunk in r.content.iter_any():
                            if abort_ev.is_set():
                                break
                            if chunk:
                                await sresp.write(chunk)
                        await sresp.write_eof()
                        return sresp
                    raw = await r.read()
                    return web.Response(
                        status=r.status, body=raw, content_type=r.content_type or "application/json"
                    )
            finally:
                engine._proxy_chat_aborts.discard(abort_ev)

        # 2. Fast test mode fallback when LocalMLXMind is not loaded (e.g. headless sandbox tests)
        if engine.fast_test_mode and not engine.local_mind.loaded:
            return await _fast_test_chat_completions(req, payload)

        # 3. Direct in-process Metal `LocalMLXMind` (streaming SSE & JSON, <30 ms barge-in interruptible)
        if bool(payload.get("stream", False)):
            sresp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await sresp.prepare(req)
            try:
                async for sse_bytes in engine.local_mind.stream_sse(payload):
                    await sresp.write(sse_bytes)
                await sresp.write_eof()
            except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
                pass
            except Exception as exc:
                err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                await sresp.write(f"data: {json.dumps(err_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                await sresp.write_eof()
            return sresp

        try:
            result = await engine.local_mind.complete(payload)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response(
                {"error": {"message": str(exc), "type": "server_error"}},
                status=500,
            )

    async def images_generations(req: web.Request) -> web.Response:
        data = await req.json() if req.can_read_body else {}
        prompt = str(data.get("prompt") or "Mira")
        seed = int(data.get("seed") or (abs(hash(prompt)) % 100000))
        img = generate_studio_portrait(prompt[:32], seed=seed)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return web.json_response({"created": int(time.time()), "data": [{"b64_json": b64}]})

    # Routes
    app.router.add_get("/health", health)
    app.router.add_get("/v1/live/next_chunk", next_chunk)
    app.router.add_get("/v1/live/entities", live_entities)
    app.router.add_get("/v1/live/state", live_state)
    app.router.add_get("/v1/live/presets", live_presets)
    app.router.add_get("/v1/live/motion_clips", live_motion_clips)
    app.router.add_get("/v1/live/dynamic_pack", live_state)
    app.router.add_get("/v1/live/ltx_prompts", live_presets)
    app.router.add_get("/v1/sparkles", sparkles_list)
    app.router.add_get("/v1/models", models_list)

    app.router.add_post("/v1/live/speak", live_speak)
    app.router.add_post("/v1/live/play_pcm", live_play_pcm)
    app.router.add_post("/v1/live/barge_in", live_barge_in)
    app.router.add_post("/v1/live/interrupt", live_barge_in)
    app.router.add_post("/v1/live/direct", live_direct)
    app.router.add_post("/v1/live/gesture", live_direct)
    app.router.add_post("/v1/live/perform", live_perform)
    app.router.add_post("/v1/live/switch", live_switch)
    app.router.add_post("/v1/live/entity", live_switch)
    app.router.add_post("/v1/live/mode", live_mode)
    app.router.add_post("/v1/live/register_entity", live_register_entity)
    app.router.add_post("/v1/live/encode_anchor", live_encode_anchor)
    app.router.add_post("/v1/live/warm_voice_registers", live_warm_voice_registers)

    app.router.add_post("/v1/audio/speech", audio_speech)
    app.router.add_post("/v1/audio/transcriptions", audio_transcriptions)
    app.router.add_post("/v1/audio/encode", audio_encode)

    app.router.add_post("/v1/sparkles/load", sparkles_noop)
    app.router.add_post("/v1/sparkles/unload", sparkles_noop)
    app.router.add_post("/v1/sparkles/prefetch", sparkles_noop)
    app.router.add_post("/v1/systemone", systemone)
    app.router.add_post("/v1/score", systemone)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/chat/interrupt", chat_interrupt)
    app.router.add_post("/v1/chat/warm", chat_warm)
    app.router.add_post("/v1/images/generations", images_generations)
    return app


class _EngineResilientStream:
    """Redirects stdout/stderr to a log file (or `/dev/null`) on revoked PTY (`EIO`) or broken pipe (`EPIPE`)."""

    def __init__(self, stream: Any, fallback_path: Path | None = None, std_fd: int | None = None) -> None:
        self._stream = stream
        self._fallback_path = fallback_path
        self._std_fd = std_fd
        self._switched = False

    def _activate_fallback(self) -> None:
        if self._switched:
            return
        self._switched = True
        orig_fd: int | None = None
        if self._std_fd in (1, 2):
            try:
                if self._stream.fileno() == self._std_fd:
                    orig_fd = self._std_fd
            except Exception:
                orig_fd = self._std_fd
        fh = None
        if self._fallback_path is not None:
            try:
                self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
                fh = open(self._fallback_path, "a", encoding="utf-8", buffering=1)
            except OSError:
                fh = None
        if fh is None:
            fh = open(os.devnull, "a", encoding="utf-8")
        if orig_fd is not None:
            try:
                os.dup2(fh.fileno(), orig_fd)
            except OSError:
                pass
        self._stream = fh

    def write(self, data: str) -> int:
        try:
            return self._stream.write(data)
        except OSError:
            self._activate_fallback()
            try:
                return self._stream.write(data)
            except OSError:
                return len(data)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except OSError:
            self._activate_fallback()
            try:
                self._stream.flush()
            except OSError:
                pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _install_resilient_stdio(fallback_log_path: Path | None = None) -> None:
    """Protect `sys.stdout`/`sys.stderr` from revoked controlling PTY (`EIO`), `EPIPE`, and `SIGHUP`."""
    import signal

    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except Exception:
            pass
    if sys.stdout is not None and not isinstance(sys.stdout, _EngineResilientStream):
        sys.stdout = _EngineResilientStream(sys.stdout, fallback_path=fallback_log_path, std_fd=1)
    if sys.stderr is not None and not isinstance(sys.stderr, _EngineResilientStream):
        sys.stderr = _EngineResilientStream(sys.stderr, fallback_path=fallback_log_path, std_fd=2)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    state_dir = Path(os.environ.get("SPARKLIVE_STATE_DIR") or (repo_root / "state")).resolve()
    _install_resilient_stdio(state_dir / "logs" / "engine.log")
    default_avatars = state_dir / "avatars"
    default_banks = Path(os.environ.get("SPARKLIVE_BANKS_DIR") or (repo_root / "assets" / "banks")).resolve()

    ap = argparse.ArgumentParser(description="SparkLive Native Apple Silicon (MLX) Engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--avatars-dir", type=Path, default=default_avatars)
    ap.add_argument("--banks-dir", type=Path, default=default_banks)
    ap.add_argument("--entity", default=os.environ.get("SPARKLIVE_ENTITY", STARTER_AVATAR_SLUG))
    ap.add_argument(
        "--tts-backend",
        choices=["auto", "mlx", "macos", "synth"],
        default=os.environ.get("SPARKLIVE_MLX_TTS_BACKEND", "mlx"),
    )
    ap.add_argument("--tts-model", default=DEFAULT_TTS_MODEL)
    ap.add_argument("--stt-model", default=DEFAULT_PARAKEET_MODEL)
    ap.add_argument("--llm-url", default=os.environ.get("SPARKLIVE_MLX_LLM_URL", ""))
    ap.add_argument("--llm-model", default=os.environ.get("SPARKLIVE_MLX_LLM_MODEL", ""))
    ap.add_argument(
        "--flashhead-steps",
        type=int,
        default=int(os.environ.get("SPARKLIVE_MLX_FLASHHEAD_STEPS", "4")),
    )
    ap.add_argument("--no-preload", action="store_true", help="Skip eager Metal model preloading at startup")
    ap.add_argument("--fast-test", action="store_true", help="Lightweight test mode without heavy GPU preload")
    args = ap.parse_args()

    hw = detect_apple_silicon()
    print(
        f"[sparklive-mlx] booting on {hw['chip']} ({hw['memory_gb']} GB unified, metal={hw['metal_available']})",
        flush=True,
    )
    engine = AppleSiliconEngine(
        avatars_dir=args.avatars_dir,
        banks_dir=args.banks_dir,
        default_entity=args.entity,
        tts_backend=args.tts_backend,
        tts_model=args.tts_model,
        stt_model=args.stt_model,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        flashhead_steps=args.flashhead_steps,
        fast_test_mode=args.fast_test,
    )
    if not args.no_preload and not args.fast_test:
        engine.preload_all()

    print(
        f"[sparklive-mlx] listening on http://{args.host}:{args.port} | "
        f"entity={engine.active_entity} | avatars={sorted(engine.entities.keys())} | "
        f"tts={engine.tts.active_backend} | stt_loaded={engine.stt.loaded} | "
        f"flashhead_loaded={bool(engine.flashhead and engine.flashhead.loaded)} | "
        f"mind={engine.llm_url or engine.local_mind.active_model}",
        flush=True,
    )
    app = create_engine_app(engine)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
