# SPDX-License-Identifier: Apache-2.0
"""Real-time 25 fps 512x512 RGB avatar renderer for Apple Silicon.

Unites:
  - `AvatarMotionBank` (`engine_mlx/starter_pack.py`): real filmed 25 fps idle, accent,
    emotion, and gesture MP4 clips anchored to `home_rgb()` with mood switches and
    `0..1` energy pacing.
  - `FlashHeadGenerator` (`engine_mlx/flashhead.py`): real 25 fps neural lip-synced and
    mimic-rich talking-head video on Apple Silicon Metal (`SoulX-FlashHead-Lite` 1.3B MLX)
    conditioned on `home_rgb()` and 44.1 kHz neural TTS PCM audio.
  - Smooth 4-frame (160 ms) smoothstep crossfades at speech onset and speech-end
    return-to-idle so there is never a harsh jump cut or frozen frame.
  - Lightweight CPU fallback (`flashhead=None`) for fast headless/sandbox unit tests.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

VIDEO_W = 512
VIDEO_H = 512
VIDEO_FPS = 25
SAMPLES_PER_FRAME = 44100 // VIDEO_FPS  # 1764 samples/frame at 44.1 kHz
DEFAULT_CROSSFADE_FRAMES = 4  # 160 ms smoothstep blend at speech onset & return-to-idle

# Subtle studio color-grade tints per mood (used only in lightweight CPU fallback mode)
MOOD_GRADES: dict[str, tuple[float, float, float, tuple[int, int, int]]] = {
    "warm": (1.03, 1.00, 0.96, (255, 196, 132)),
    "curious": (0.98, 1.02, 1.04, (112, 224, 255)),
    "playful": (1.04, 1.02, 0.98, (255, 170, 210)),
    "smug": (1.04, 1.02, 0.98, (255, 170, 210)),
    "smile": (1.03, 1.01, 0.97, (255, 196, 152)),
    "excited": (1.05, 1.03, 0.97, (255, 212, 120)),
    "amped": (1.05, 1.03, 0.97, (255, 212, 120)),
    "soft": (0.99, 0.99, 1.02, (196, 184, 255)),
    "thoughtful": (0.95, 0.98, 1.05, (124, 178, 255)),
    "think": (0.95, 0.98, 1.05, (124, 178, 255)),
}


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def _blend_rgb_frame(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothstep blend between two `(512, 512, 3)` uint8 RGB frames (`0 -> a`, `1 -> b`)."""
    w = _smoothstep(alpha)
    if w <= 0.0:
        return a.copy()
    if w >= 1.0:
        return b.copy()
    mixed = a.astype(np.float32) * (1.0 - w) + b.astype(np.float32) * w
    return np.clip(np.rint(mixed), 0.0, 255.0).astype(np.uint8)


def generate_studio_portrait(name: str = "Mira", seed: int = 42) -> Image.Image:
    """Create a sleek, studio-lit 512x512 avatar portrait when no photo is provided."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:VIDEO_H, 0:VIDEO_W].astype(np.float32)
    nx = (xx - VIDEO_W * 0.5) / (VIDEO_W * 0.5)
    ny = (yy - VIDEO_H * 0.48) / (VIDEO_H * 0.5)

    # Studio radial backdrop with subtle key-light falloff
    r2 = nx * nx + ny * ny
    bg = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.float32)
    hue_shift = (seed % 5) * 8.0
    bg[..., 0] = 16.0 + 34.0 * np.exp(-r2 * 1.4) + 12.0 * np.exp(-((nx + 0.55) ** 2 + (ny + 0.45) ** 2) * 2.2)
    bg[..., 1] = 20.0 + 42.0 * np.exp(-r2 * 1.3) + hue_shift * 0.4
    bg[..., 2] = 32.0 + 62.0 * np.exp(-r2 * 1.2) + 22.0 * np.exp(-((nx - 0.5) ** 2 + (ny + 0.35) ** 2) * 2.0)

    for _ in range(5):
        bx = float(rng.uniform(-0.85, 0.85))
        by = float(rng.uniform(-0.85, 0.65))
        br = float(rng.uniform(0.18, 0.36))
        orb = np.exp(-((nx - bx) ** 2 + (ny - by) ** 2) / (br * br))
        bg[..., 0] += orb * 18.0
        bg[..., 1] += orb * 26.0
        bg[..., 2] += orb * 36.0

    img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    draw.ellipse((96, 355, 416, 610), fill=(32, 38, 54, 255), outline=(110, 175, 220, 120), width=3)
    draw.rounded_rectangle((222, 298, 290, 388), radius=24, fill=(198, 152, 130, 255))
    draw.ellipse((142, 86, 370, 336), fill=(34, 28, 38, 255))
    draw.ellipse((166, 114, 346, 334), fill=(224, 178, 154, 255))
    draw.ellipse((182, 224, 228, 256), fill=(232, 152, 146, 65))
    draw.ellipse((284, 224, 330, 256), fill=(232, 152, 146, 65))
    draw.pieslice((150, 88, 362, 250), start=185, end=355, fill=(38, 30, 42, 255))
    draw.arc((192, 186, 240, 206), start=195, end=345, fill=(52, 38, 42, 220), width=4)
    draw.arc((272, 186, 320, 206), start=195, end=345, fill=(52, 38, 42, 220), width=4)
    for cx in (216, 296):
        draw.ellipse((cx - 18, 206, cx + 18, 228), fill=(246, 248, 252, 255))
        draw.ellipse((cx - 9, 208, cx + 9, 226), fill=(58, 96, 128, 255))
        draw.ellipse((cx - 4, 212, cx + 4, 220), fill=(18, 22, 30, 255))
        draw.ellipse((cx - 7, 210, cx - 2, 215), fill=(255, 255, 255, 235))
    draw.line((256, 218, 253, 252), fill=(186, 138, 118, 140), width=3)
    draw.arc((244, 246, 268, 260), start=15, end=165, fill=(176, 128, 110, 150), width=2)
    draw.arc((228, 268, 284, 296), start=12, end=168, fill=(188, 96, 102, 230), width=4)

    img = img.filter(ImageFilter.SMOOTH_MORE)
    img = ImageEnhance.Contrast(img).enhance(1.06)
    return img


def load_portrait_image(path: Path | None, fallback_name: str = "Mira") -> Image.Image:
    """Load and center-crop a portrait image to 512x512 RGB."""
    if path is not None and path.is_file():
        try:
            im = Image.open(path).convert("RGB")
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = min(h - side, max(0, int((h - side) * 0.25)))
            im = im.crop((left, top, left + side, top + side))
            return im.resize((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
        except Exception:
            pass
    return generate_studio_portrait(fallback_name, seed=abs(hash(fallback_name)) % 10000)


def load_motion_clip_frames(mp4_path: Path, max_frames: int = 120) -> list[np.ndarray]:
    """Decode an MP4 motion clip into 512x512 RGB uint8 numpy frames using PyAV."""
    try:
        import av

        frames: list[np.ndarray] = []
        with av.open(str(mp4_path)) as container:
            for frame in container.decode(video=0):
                rgb = frame.to_ndarray(format="rgb24")
                if rgb.shape[0] != VIDEO_H or rgb.shape[1] != VIDEO_W:
                    im = Image.fromarray(rgb).resize((VIDEO_W, VIDEO_H), Image.Resampling.BILINEAR)
                    rgb = np.asarray(im, dtype=np.uint8)
                frames.append(rgb)
                if len(frames) >= max_frames:
                    break
        return frames
    except Exception:
        return []


class PortraitAnimator:
    """Seamless 25 fps avatar director bridging `AvatarMotionBank` idle clips and `FlashHeadGenerator` speech."""

    def __init__(
        self,
        slug: str,
        portrait: Image.Image | None = None,
        idle_clips: list[list[np.ndarray]] | None = None,
        *,
        motion_bank: Any | None = None,
        flashhead: Any | None = None,
        crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES,
    ) -> None:
        self._lock = threading.RLock()
        self.slug = slug
        self.motion_bank = motion_bank
        self.flashhead = flashhead
        self.crossfade_frames = max(0, int(crossfade_frames))

        if motion_bank is not None:
            self.base_rgb = np.asarray(motion_bank.home_rgb(), dtype=np.uint8).copy()
            self.portrait_pil = Image.fromarray(self.base_rgb, mode="RGB")
        else:
            pil = portrait if portrait is not None else generate_studio_portrait(slug.title())
            self.portrait_pil = pil.resize((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
            self.base_rgb = np.asarray(self.portrait_pil, dtype=np.uint8).copy()

        self.idle_clips = [c for c in (idle_clips or []) if c]
        self._frame_idx = 0
        self._gesture_name = ""
        self._gesture_left = 0
        self._gesture_total = 0

        # Transition continuity state across idle <-> neural speech
        self._was_speaking = False
        self._barge_epoch = 0
        self._handled_barge_epoch = 0
        self._has_emitted = False
        self._last_frame_rgb = self.base_rgb.copy()
        self._pending_gesture = ""

        # Precompute vignette & mouth masks for lightweight CPU fallback mode (`fast_test_mode=True`)
        yy, xx = np.mgrid[0:VIDEO_H, 0:VIDEO_W].astype(np.float32)
        nx = (xx - VIDEO_W * 0.5) / (VIDEO_W * 0.5)
        ny = (yy - VIDEO_H * 0.5) / (VIDEO_H * 0.5)
        r = np.sqrt(nx * nx + ny * ny)
        self._rim_mask = np.clip((r - 0.58) / 0.45, 0.0, 1.0)[..., None].astype(np.float32)
        mx_coord = (xx - 256.0) / 34.0
        my_coord = (yy - 284.0) / 18.0
        self._mouth_mask = np.exp(-(mx_coord * mx_coord + my_coord * my_coord) * 1.4).astype(np.float32)

    @property
    def active_clip(self) -> str:
        if self.motion_bank is not None:
            return str(self.motion_bank.active_clip or "")
        return self._gesture_name if self._gesture_left > 0 else ""

    def home_rgb(self) -> np.ndarray:
        return self.base_rgb.copy()

    def trigger_gesture(self, gesture: str, duration_frames: int = 30) -> bool:
        clean = str(gesture or "").strip()
        if not clean:
            return False
        with self._lock:
            if self._was_speaking:
                # Hold one-shot gesture while speaking and fire immediately as speech finishes
                self._pending_gesture = clean
                return True
            if self.motion_bank is not None:
                return bool(self.motion_bank.trigger_gesture(clean))
            self._gesture_name = clean.lower()
            self._gesture_total = max(12, int(duration_frames))
            self._gesture_left = self._gesture_total
            return True

    def notify_barge_in(self) -> None:
        """Lock-free (<0.05 ms) barge-in signal so in-flight GPU renders never block `/v1/live/barge_in`."""
        self._pending_gesture = ""
        self._barge_epoch += 1

    def render_chunk(
        self,
        *,
        n_frames: int = 24,
        pcm44: np.ndarray | None = None,
        is_speaking: bool = False,
        mood: str = "warm",
        energy: float = 0.5,
    ) -> np.ndarray:
        """Render `n_frames` of `(512, 512, 3)` uint8 RGB frames synchronized to `pcm44`."""
        n = max(0, int(n_frames))
        if n == 0:
            return np.empty((0, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

        with self._lock:
            cf = min(self.crossfade_frames, n)
            barge_triggered = self._barge_epoch != self._handled_barge_epoch
            start_barge_epoch = self._barge_epoch

            if is_speaking:
                pcm_arr = (
                    np.asarray(pcm44, dtype=np.int16).reshape(-1)
                    if pcm44 is not None
                    else np.zeros(n * SAMPLES_PER_FRAME, dtype=np.int16)
                )
                onset = (not self._was_speaking) or barge_triggered
                self._handled_barge_epoch = start_barge_epoch

                if self.flashhead is not None:
                    if onset:
                        self.flashhead.reset_stream(entity_key=self.slug)
                    speech_frames = self.flashhead.generate_chunk(
                        self.base_rgb,
                        pcm_arr,
                        sample_rate=44100,
                        n_frames=n,
                        mood=mood,
                        entity_key=self.slug,
                    )
                else:
                    speech_frames = self._render_cpu_fallback(
                        n_frames=n,
                        pcm44=pcm_arr,
                        is_speaking=True,
                        mood=mood,
                        energy=energy,
                    )

                if onset and self._has_emitted and cf > 0:
                    if self.motion_bank is not None:
                        lead_idle = self.motion_bank.next_idle_chunk(
                            n_frames=cf, mood=mood, energy=energy
                        )
                    else:
                        lead_idle = np.broadcast_to(
                            self._last_frame_rgb[None, ...], (cf, VIDEO_H, VIDEO_W, 3)
                        )
                    speech_frames = speech_frames.copy()
                    for k in range(cf):
                        alpha = (k + 1) / float(cf + 1)
                        speech_frames[k] = _blend_rgb_frame(lead_idle[k], speech_frames[k], alpha)

                # Only commit speaking state if no barge-in fired while we were rendering
                if self._barge_epoch == start_barge_epoch:
                    self._was_speaking = True
                    self._last_frame_rgb = speech_frames[-1].copy()
                    self._has_emitted = True
                return speech_frames

            # Idle / Gesture mode
            returning_from_speech = self._was_speaking or barge_triggered
            prev_rgb = self._last_frame_rgb.copy()
            self._was_speaking = False
            self._handled_barge_epoch = self._barge_epoch

            if returning_from_speech:
                if self.flashhead is not None:
                    self.flashhead.reset_stream(entity_key=self.slug)
                if self.motion_bank is not None:
                    self.motion_bank.reset_to_home(from_rgb=None, bridge_frames=0)
                    if self._pending_gesture:
                        queued_gesture = self._pending_gesture
                        self._pending_gesture = ""
                        self.motion_bank.trigger_gesture(queued_gesture)

            if self.motion_bank is not None:
                idle_frames = self.motion_bank.next_idle_chunk(
                    n_frames=n, mood=mood, energy=energy
                )
            else:
                idle_frames = self._render_cpu_fallback(
                    n_frames=n,
                    pcm44=None,
                    is_speaking=False,
                    mood=mood,
                    energy=energy,
                )

            if returning_from_speech and self._has_emitted and cf > 0:
                idle_frames = idle_frames.copy()
                for k in range(cf):
                    alpha = (k + 1) / float(cf + 1)
                    idle_frames[k] = _blend_rgb_frame(prev_rgb, idle_frames[k], alpha)

            self._last_frame_rgb = idle_frames[-1].copy()
            self._has_emitted = True
            return idle_frames

    def _render_cpu_fallback(
        self,
        *,
        n_frames: int,
        pcm44: np.ndarray | None,
        is_speaking: bool,
        mood: str,
        energy: float,
    ) -> np.ndarray:
        """Fast deterministic CPU renderer used ONLY when `fast_test_mode=True` (`flashhead=None`)."""
        out = np.empty((n_frames, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        r_g, g_g, b_g, rim_rgb = MOOD_GRADES.get(mood.lower(), MOOD_GRADES["warm"])
        gain_vec = np.array([r_g, g_g, b_g], dtype=np.float32)
        rim_vec = np.array(rim_rgb, dtype=np.float32)
        energy_clamped = max(0.0, min(1.0, float(energy)))
        motion_amp = 0.65 + 0.70 * energy_clamped

        env = np.zeros(n_frames, dtype=np.float32)
        if is_speaking and pcm44 is not None and pcm44.size > 0:
            pf = pcm44.astype(np.float32) / 32768.0
            for i in range(n_frames):
                s0 = i * SAMPLES_PER_FRAME
                s1 = min(pf.size, s0 + SAMPLES_PER_FRAME)
                if s1 > s0:
                    rms = float(np.sqrt(np.mean(pf[s0:s1] ** 2)))
                    env[i] = min(1.0, rms * 4.8)

        use_idle_clip = (not is_speaking) and bool(self.idle_clips)
        clip = self.idle_clips[0] if use_idle_clip else None

        for i in range(n_frames):
            t = self._frame_idx / float(VIDEO_FPS)
            self._frame_idx += 1
            amp = float(env[i])

            if clip is not None:
                clen = len(clip)
                out[i] = clip[self._frame_idx % clen]
                continue

            breath_scale = 1.0 + (0.0065 * math.sin(2.0 * math.pi * 0.24 * t)) * motion_amp
            dx = (3.0 * math.sin(2.0 * math.pi * 0.17 * t) + 1.4 * math.sin(2.0 * math.pi * 0.41 * t)) * motion_amp
            dy = (2.2 * math.sin(2.0 * math.pi * 0.24 * t - 0.6)) * motion_amp
            rot_deg = (0.75 * math.sin(2.0 * math.pi * 0.13 * t)) * motion_amp

            if is_speaking:
                dy += amp * 3.8
                breath_scale += amp * 0.009
                rot_deg += amp * 1.1 * math.sin(2.0 * math.pi * 1.8 * t)

            if self._gesture_left > 0:
                p = 1.0 - (self._gesture_left / float(self._gesture_total))
                self._gesture_left -= 1
                g_env = math.sin(math.pi * p)
                if "nod" in self._gesture_name:
                    dy += 11.0 * math.sin(2.0 * math.pi * 2.0 * p) * g_env
                elif "tilt" in self._gesture_name or "think" in self._gesture_name:
                    rot_deg += 4.5 * g_env
                    dx += 5.0 * g_env
                elif "laugh" in self._gesture_name:
                    dy += 6.0 * math.sin(2.0 * math.pi * 4.0 * p) * g_env
                    breath_scale += 0.018 * g_env
                else:
                    rot_deg += 3.0 * math.sin(2.0 * math.pi * p) * g_env
                    dy -= 4.0 * g_env

            cx, cy = VIDEO_W * 0.5, VIDEO_H * 0.5
            rad = math.radians(rot_deg)
            cos_a = math.cos(rad) / breath_scale
            sin_a = math.sin(rad) / breath_scale
            a, b = cos_a, sin_a
            c = cx - a * (cx + dx) - b * (cy + dy)
            d, e = -sin_a, cos_a
            f = cy - d * (cx + dx) - e * (cy + dy)
            warped = self.portrait_pil.transform(
                (VIDEO_W, VIDEO_H),
                Image.Transform.AFFINE,
                (a, b, c, d, e, f),
                resample=Image.Resampling.BILINEAR,
            )
            arr = np.asarray(warped, dtype=np.float32)

            if is_speaking and amp > 0.04:
                mouth_open = np.clip(amp * 0.42, 0.0, 0.42)
                arr *= 1.0 - mouth_open * self._mouth_mask[..., None]

            arr *= gain_vec
            rim_strength = (0.045 + 0.095 * amp) if is_speaking else 0.03
            arr = arr * (1.0 - rim_strength * self._rim_mask) + rim_vec * (rim_strength * self._rim_mask)
            out[i] = np.clip(arr, 0.0, 255.0).astype(np.uint8)

        return out

    def portrait_jpeg(self, quality: int = 92) -> bytes:
        buf = io.BytesIO()
        self.portrait_pil.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
