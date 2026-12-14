# SPDX-License-Identifier: Apache-2.0
"""Starter Avatar installer (`Enntity/SparkLive-Starter-Mira`) and real 25 fps filmed `AvatarMotionBank`.

Ensures an avatar at rest or reacting plays real filmed 25 fps video clips of itself
(natural breathing, blinking, gaze shifts, head nods, laughs, thoughtful tilts) that
return smoothly to the exact `512x512` RGB home anchor portrait with zero jump cuts,
while exposing every clip and voice reference to Avatar Studio and the live MLX engine.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import tarfile
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .animator import generate_studio_portrait

STARTER_AVATAR_REPO = "Enntity/SparkLive-Starter-Mira"
STARTER_AVATAR_REVISION = "b94d20e629113eb6207022d67b7503e77a826557"
STARTER_AVATAR_SPEC = f"hf:{STARTER_AVATAR_REPO}@{STARTER_AVATAR_REVISION}"
STARTER_AVATAR_SLUG = "mira"

VIDEO_W = 512
VIDEO_H = 512
VIDEO_FPS = 25

# Mood normalization between UI/Voice registers and Studio motion catalog moods
_MOOD_TO_IDLE_FAMILY: dict[str, str] = {
    "warm": "warm",
    "neutral": "warm",
    "default": "warm",
    "soft": "soft",
    "curious": "curious",
    "thoughtful": "think",
    "think": "think",
    "ponder": "think",
    "playful": "smug",
    "smug": "smug",
    "witty": "smug",
    "smile": "smile",
    "happy": "smile",
    "amused": "smile",
    "excited": "amped",
    "amped": "amped",
    "bright": "amped",
    "surprised": "amped",
}


def _load_standard_catalog() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Load `STANDARD_MOTION_CATALOG` from `studio.motions` (with zero-import fallback if unavailable)."""
    try:
        from studio.motions import STANDARD_MOTION_CATALOG as std_cat

        catalog = list(std_cat)
    except Exception:
        catalog = [
            {"id": "idle-warm", "title": "Warm Presence", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": True, "aliases": ["idle_warm", "warm"]},
            {"id": "idle-warm-b", "title": "Easy Presence", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": True, "aliases": ["idle_warm_b"]},
            {"id": "idle-warm-c", "title": "Calm Presence", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": True, "aliases": ["idle_warm_c"]},
            {"id": "idle-warm-d", "title": "Settled Presence", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": True, "aliases": ["idle_warm_d"]},
            {"id": "idle-breath", "title": "Deep Breath", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_breath", "idle_breathe", "idle-breathe"]},
            {"id": "idle-shrug", "title": "Easy Shrug", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_shrug"]},
            {"id": "idle-fidget", "title": "Natural Shift", "category": "idle", "mood": "warm", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_fidget", "fidget"]},
            {"id": "idle-curious", "title": "Curious Idle", "category": "idle", "mood": "curious", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_curious", "curious"]},
            {"id": "idle-think", "title": "Thoughtful Idle", "category": "idle", "mood": "think", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_think", "think", "ponder", "thoughtful"]},
            {"id": "idle-smug", "title": "Playful Idle", "category": "idle", "mood": "smug", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_smug", "smug", "playful"]},
            {"id": "idle-smile", "title": "Smiling Idle", "category": "idle", "mood": "smile", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_smile", "happy_idle"]},
            {"id": "idle-amped", "title": "Excited Idle", "category": "idle", "mood": "amped", "tier": "core", "one_shot": False, "is_base_idle": False, "aliases": ["idle_amped", "amped", "excited"]},
            {"id": "smile", "title": "Warm Smile", "category": "emotion", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["happy"]},
            {"id": "laugh", "title": "Natural Laugh", "category": "emotion", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["chuckle", "giggle", "laughs"]},
            {"id": "nod", "title": "Listening Nod", "category": "gesture", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["nod_a", "nod-a", "yes", "agree", "confirm", "nods"]},
            {"id": "head-shake", "title": "Gentle Head Shake", "category": "gesture", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["head_shake", "no", "nope", "disagree", "headshake"]},
            {"id": "wave", "title": "Friendly Wave", "category": "gesture", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["hi", "hello", "greet", "waves"]},
            {"id": "thumbs-up", "title": "Thumbs Up", "category": "gesture", "mood": "warm", "tier": "core", "one_shot": True, "is_base_idle": False, "aliases": ["thumbs_up", "thumbsup", "approve"]},
            {"id": "peace", "title": "Peace Sign", "category": "gesture", "mood": "warm", "tier": "extended", "one_shot": True, "is_base_idle": False, "aliases": ["peace-sign", "peace_sign", "v-sign"]},
            {"id": "shrug", "title": "Casual Shrug", "category": "gesture", "mood": "warm", "tier": "extended", "one_shot": True, "is_base_idle": False, "aliases": ["shrugs", "dunno"]},
            {"id": "wink", "title": "Playful Wink", "category": "gesture", "mood": "warm", "tier": "extended", "one_shot": True, "is_base_idle": False, "aliases": ["playful-wink", "winks"]},
            {"id": "eye-roll", "title": "Amused Eye Roll", "category": "gesture", "mood": "warm", "tier": "extended", "one_shot": True, "is_base_idle": False, "aliases": ["eye_roll", "eyeroll", "oh-you"]},
        ]

    by_id: dict[str, dict[str, Any]] = {}
    alias_map: dict[str, str] = {}
    for spec in catalog:
        cid = str(spec["id"])
        by_id[cid] = spec
        alias_map[cid] = cid
        for raw_alias in spec.get("aliases") or []:
            clean = re.sub(r"[^a-z0-9]+", "-", str(raw_alias).lower()).strip("-")
            if clean:
                alias_map[clean] = cid
    # Helpful mood-word aliases for direct preview triggers
    alias_map.setdefault("thoughtful", "idle-think")
    alias_map.setdefault("playful", "idle-smug")
    return catalog, by_id, alias_map


_CATALOG, _CATALOG_BY_ID, _ALIAS_MAP = _load_standard_catalog()


def canon_clip_id(raw: str) -> str:
    """Canonicalize a motion clip or gesture identifier (matching `studio.motions.canon_motion_id`)."""
    clean = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
    if clean.startswith("forged-"):
        clean = clean[len("forged-") :]
    return _ALIAS_MAP.get(clean, clean)


def _normalize_mood(mood: str) -> str:
    clean = str(mood or "warm").strip().lower()
    return _MOOD_TO_IDLE_FAMILY.get(clean, clean or "warm")


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def _blend_rgb(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Blend two uint8 RGB frames with smooth weight `alpha` in `[0, 1]` (`0 -> a`, `1 -> b`)."""
    w = _smoothstep(alpha)
    if w <= 0.0:
        return a.copy()
    if w >= 1.0:
        return b.copy()
    mixed = a.astype(np.float32) * (1.0 - w) + b.astype(np.float32) * w
    return np.clip(np.rint(mixed), 0.0, 255.0).astype(np.uint8)


def _crop_rgb_box(arr: np.ndarray, box: tuple[float, float, float, float], size: int = VIDEO_W) -> np.ndarray:
    """Crop an RGB numpy image by normalized `(x0, y0, x1, y1)` and resize to `(size, size)`."""
    h, w = arr.shape[:2]
    if box == (0.0, 0.0, 1.0, 1.0) and h == size and w == size:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    x0 = max(0, min(w - 1, int(round(w * box[0]))))
    y0 = max(0, min(h - 1, int(round(h * box[1]))))
    x1 = max(x0 + 1, min(w, int(round(w * box[2]))))
    y1 = max(y0 + 1, min(h, int(round(h * box[3]))))
    cropped = arr[y0:y1, x0:x1]
    if cropped.shape[0] == size and cropped.shape[1] == size:
        return np.ascontiguousarray(cropped, dtype=np.uint8)
    im = Image.fromarray(cropped, mode="RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8).copy()


def _center_crop_rgb512_array(image_bytes: bytes, face_crop: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """EXIF-correct portrait crop to `(512, 512, 3)` uint8, matching Studio's `_center_crop_rgb512`."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    if face_crop is not None and face_crop != (0.0, 0.0, 1.0, 1.0):
        arr = np.asarray(im, dtype=np.uint8)
        return _crop_rgb_box(arr, face_crop, VIDEO_W)
    w, h = im.size
    if w == VIDEO_W and h == VIDEO_H:
        return np.asarray(im, dtype=np.uint8).copy()
    side = min(w, h)
    x0 = (w - side) // 2
    y0 = min(h - side, max(0, int((h - side) * 0.25)))
    im = im.crop((x0, y0, x0 + side, y0 + side)).resize((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8).copy()


def _read_bank_color_neutral(bank_safetensors: Path) -> np.ndarray | None:
    """Extract `color.neutral` (`[512, 512, 3]` uint8) from a compiled WanderBank `.safetensors` if present."""
    if not bank_safetensors.is_file():
        return None
    try:
        raw = bank_safetensors.read_bytes()
        if len(raw) < 16:
            return None
        (hdr_len,) = struct.unpack("<Q", raw[:8])
        header = json.loads(raw[8 : 8 + hdr_len])
        entry = header.get("color.neutral")
        if not isinstance(entry, dict) or entry.get("shape") != [VIDEO_H, VIDEO_W, 3]:
            return None
        start, end = entry["data_offsets"]
        payload = raw[8 + hdr_len + int(start) : 8 + hdr_len + int(end)]
        if len(payload) != VIDEO_H * VIDEO_W * 3:
            return None
        return np.frombuffer(payload, dtype=np.uint8).reshape(VIDEO_H, VIDEO_W, 3).copy()
    except Exception:
        return None


def decode_mp4_clip_25fps(
    mp4_path: Path,
    *,
    home_rgb: np.ndarray | None = None,
    face_crop: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Decode an MP4 motion clip via PyAV into exact 25 fps `(T, 512, 512, 3)` uint8 RGB frames.

    Returns `(frames_u8, duration_s, is_bookended)`.
    Applies sub-level smoothstep bookend landing onto `home_rgb` so clip boundaries have zero jump cuts.
    """
    import av

    raw_frames: list[np.ndarray] = []
    use_custom_crop = face_crop is not None and face_crop != (0.0, 0.0, 1.0, 1.0)

    with av.open(str(mp4_path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            return np.zeros((0, VIDEO_H, VIDEO_W, 3), dtype=np.uint8), 0.0, False
        stream = v_streams[0]
        cctx = getattr(stream, "codec_context", None)
        if cctx is not None:
            cctx.thread_type = "AUTO"
        src_fps = float(stream.average_rate) if stream.average_rate else float(VIDEO_FPS)
        if src_fps <= 1.0 or src_fps > 240.0:
            src_fps = float(VIDEO_FPS)

        for frame in container.decode(video=0):
            if not use_custom_crop and frame.width == frame.height:
                if frame.width == VIDEO_W and frame.height == VIDEO_H:
                    raw_frames.append(frame.to_ndarray(format="rgb24"))
                else:
                    raw_frames.append(
                        frame.reformat(width=VIDEO_W, height=VIDEO_H, format="rgb24").to_ndarray()
                    )
            else:
                raw_frames.append(frame.to_ndarray(format="rgb24"))

    if not raw_frames:
        return np.zeros((0, VIDEO_H, VIDEO_W, 3), dtype=np.uint8), 0.0, False

    dur_s = len(raw_frames) / src_fps
    if abs(src_fps - float(VIDEO_FPS)) <= 0.25:
        selected = raw_frames
    else:
        n_out = max(1, int(round(dur_s * float(VIDEO_FPS))))
        idxs = np.linspace(0, len(raw_frames) - 1, n_out).round().astype(int)
        selected = [raw_frames[int(i)] for i in idxs]

    # Ensure every frame is cropped/resized to (512, 512, 3) matching home_rgb
    f0 = selected[0]
    if f0.shape[0] == VIDEO_H and f0.shape[1] == VIDEO_W and not use_custom_crop:
        frames = np.stack(selected, axis=0).astype(np.uint8, copy=False)
    else:
        # Self-verify crop box against home_rgb when face_crop is non-trivial
        chosen_box: tuple[float, float, float, float] | None = face_crop if use_custom_crop else None
        if chosen_box is not None and home_rgb is not None:
            cand_box = _crop_rgb_box(f0, chosen_box, VIDEO_W)
            h, w = f0.shape[:2]
            side = min(w, h)
            x0 = (w - side) / float(w) * 0.5
            y0 = min(h - side, max(0, int((h - side) * 0.25))) / float(h)
            sq_box = (x0, y0, x0 + side / float(w), y0 + side / float(h))
            cand_sq = _crop_rgb_box(f0, sq_box, VIDEO_W)
            err_box = float(np.abs(cand_box.astype(np.float32) - home_rgb.astype(np.float32)).mean())
            err_sq = float(np.abs(cand_sq.astype(np.float32) - home_rgb.astype(np.float32)).mean())
            if err_sq + 2.0 < err_box:
                chosen_box = sq_box
        if chosen_box is None:
            h, w = f0.shape[:2]
            side = min(w, h)
            px0 = (w - side) // 2
            py0 = min(h - side, max(0, int((h - side) * 0.25)))
            chosen_box = (px0 / float(w), py0 / float(h), (px0 + side) / float(w), (py0 + side) / float(h))
        frames = np.stack([_crop_rgb_box(fr, chosen_box, VIDEO_W) for fr in selected], axis=0)

    is_bookended = False
    n_total = len(frames)
    if home_rgb is not None and n_total >= 6:
        home_f = home_rgb.astype(np.float32)
        mae_start = float(np.abs(frames[0].astype(np.float32) - home_f).mean())
        mae_end = float(np.abs(frames[-1].astype(np.float32) - home_f).mean())
        is_bookended = mae_start <= 32.0 and mae_end <= 32.0

        # Smoothstep bookend landing onto exact home_rgb eliminates H.264 YUV quantization seams
        head_n = min(4 if mae_start <= 20.0 else 7, n_total // 4)
        if head_n >= 2 and mae_start > 0.25:
            for k in range(head_n):
                alpha = k / float(head_n)
                frames[k] = _blend_rgb(home_rgb, frames[k], alpha)
        elif mae_start <= 0.25:
            frames[0] = home_rgb

        tail_n = min(6 if mae_end <= 20.0 else 10, n_total // 3)
        if tail_n >= 2 and mae_end > 0.25:
            for j in range(tail_n):
                idx = n_total - tail_n + j
                alpha = (j + 1) / float(tail_n)
                frames[idx] = _blend_rgb(frames[idx], home_rgb, alpha)
        elif mae_end <= 0.25:
            frames[-1] = home_rgb

    eff_dur = round(len(frames) / float(VIDEO_FPS), 3)
    return frames, eff_dur, is_bookended


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """Safely extract a `.tar` / `.tar.gz` pack archive without path traversal."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        members = []
        for m in tf.getmembers():
            if m.issym() or m.islnk():
                continue
            target = (dest_resolved / m.name).resolve()
            if target == dest_resolved or dest_resolved in target.parents:
                members.append(m)
        tf.extractall(dest_resolved, members=members, filter="data")


def is_starter_avatar_installed(avatars_dir: Path, slug: str = STARTER_AVATAR_SLUG) -> bool:
    """Return True when the full official starter avatar pack (portrait, voice, manifest, filmed MP4s) is installed."""
    pack_dir = Path(avatars_dir) / f"{slug}-avatar"
    clips_dir = pack_dir / "clips"
    if not (
        (pack_dir / "manifest.json").is_file()
        and (pack_dir / "identity" / "home.png").is_file()
        and (pack_dir / "voice" / "reference.wav").is_file()
        and (clips_dir / "idle-warm.mp4").is_file()
    ):
        return False
    try:
        if (clips_dir / "idle-warm.mp4").stat().st_size <= 1024:
            return False
        mp4s = [p for p in clips_dir.glob("*.mp4") if p.is_file() and p.stat().st_size > 1024]
        return len(mp4s) >= 8
    except OSError:
        return False


def _adopt_starter_banks(avatars_dir: Path, pack_dir: Path, banks_dir: Path | None = None) -> None:
    """Copy shipped `bank/mira_*` files into `banks_dir` if configured, matching `studio.builder.adopt_shipped_avatars`."""
    eff_banks = banks_dir
    if eff_banks is None:
        env_banks = os.environ.get("SPARKLIVE_BANKS_DIR", "").strip()
        if env_banks:
            eff_banks = Path(env_banks)
        else:
            env_assets = os.environ.get("SPARKLIVE_ASSETS_DIR", "").strip()
            if env_assets:
                eff_banks = Path(env_assets) / "banks"
            else:
                repo_assets_banks = Path(avatars_dir).resolve().parent.parent / "assets" / "banks"
                if repo_assets_banks.parent.is_dir():
                    eff_banks = repo_assets_banks
    if eff_banks is None:
        return
    try:
        from studio.builder import adopt_shipped_avatars

        eff_banks.mkdir(parents=True, exist_ok=True)
        adopt_shipped_avatars(Path(avatars_dir), eff_banks)
    except Exception:
        bank_src = pack_dir / "bank"
        if bank_src.is_dir():
            eff_banks.mkdir(parents=True, exist_ok=True)
            for src in bank_src.glob("mira_*"):
                dst = eff_banks / src.name
                if src.is_file() and not src.is_symlink() and not dst.exists():
                    shutil.copyfile(src, dst)


def _sync_legacy_slug_folder(avatars_dir: Path, slug: str, pack_dir: Path) -> None:
    """Remove stale placeholder `<avatars_dir>/<slug>` dirs so `<slug>-avatar` is the sole canonical pack."""
    legacy_dir = Path(avatars_dir) / slug
    if not legacy_dir.is_dir() or legacy_dir.resolve() == pack_dir.resolve():
        return
    # Only clean up an auto-generated placeholder folder that has no manifest or clips of its own
    has_manifest = (legacy_dir / "manifest.json").is_file()
    has_clips = any(legacy_dir.glob("clips/*.mp4")) or any(legacy_dir.glob("motions/*.mp4"))
    if not has_manifest and not has_clips:
        entries = [p for p in legacy_dir.iterdir() if not p.name.startswith(".")]
        if all(p.is_file() and p.name in ("portrait.png", "portrait.jpg") for p in entries):
            shutil.rmtree(legacy_dir, ignore_errors=True)


def ensure_starter_avatar(
    avatars_dir: Path,
    *,
    repo_id: str = STARTER_AVATAR_REPO,
    revision: str = STARTER_AVATAR_REVISION,
    banks_dir: Path | None = None,
    include_glitclip: bool = False,
) -> Path:
    """Idempotently download and unpack `Enntity/SparkLive-Starter-Mira` into `avatars_dir / 'mira-avatar'`.

    Returns the resolved path to `avatars_dir / 'mira-avatar'`.
    """
    avatars_root = Path(avatars_dir).resolve()
    avatars_root.mkdir(parents=True, exist_ok=True)
    pack_dir = avatars_root / f"{STARTER_AVATAR_SLUG}-avatar"

    if is_starter_avatar_installed(avatars_root, STARTER_AVATAR_SLUG):
        _sync_legacy_slug_folder(avatars_root, STARTER_AVATAR_SLUG, pack_dir)
        _adopt_starter_banks(avatars_root, pack_dir, banks_dir=banks_dir)
        return pack_dir

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    pack_dir.mkdir(parents=True, exist_ok=True)
    ignore_patterns = None if include_glitclip else ["*.glitclip"]
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(pack_dir),
        ignore_patterns=ignore_patterns,
    )

    # If the repo delivered a packed .tar / .tar.gz archive instead of top-level manifest.json, unpack cleanly
    if not (pack_dir / "manifest.json").is_file():
        for archive in sorted(list(pack_dir.glob("*.tar")) + list(pack_dir.glob("*.tar.gz"))):
            _safe_extract_tar(archive, pack_dir)
        nested = [m.parent for m in pack_dir.glob("*/manifest.json") if m.parent.name != ".cache"]
        if nested and not (pack_dir / "manifest.json").is_file():
            src_root = nested[0]
            for item in src_root.iterdir():
                dst = pack_dir / item.name
                if not dst.exists():
                    shutil.move(str(item), str(dst))

    _sync_legacy_slug_folder(avatars_root, STARTER_AVATAR_SLUG, pack_dir)
    _adopt_starter_banks(avatars_root, pack_dir, banks_dir=banks_dir)
    return pack_dir


@dataclass
class MotionClip:
    """One decoded 25 fps `512x512` RGB filmed motion clip."""

    id: str
    title: str
    category: str  # "idle" | "emotion" | "gesture"
    mood: str
    tier: str
    one_shot: bool
    is_base_idle: bool
    aliases: tuple[str, ...]
    prompt: str
    mp4_path: Path
    frames: np.ndarray  # (T, 512, 512, 3) uint8
    fps: float = float(VIDEO_FPS)
    duration_s: float = 0.0
    bookended: bool = True

    def to_dict(self, slug: str) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "mood": self.mood,
            "tier": self.tier,
            "one_shot": self.one_shot,
            "is_base_idle": self.is_base_idle,
            "frames": int(len(self.frames)),
            "fps": self.fps,
            "duration_s": self.duration_s,
            "bookended": self.bookended,
            "status": "ready",
            "source": "studio_clip",
            "mp4_path": str(self.mp4_path),
            "preview_url": f"/v1/studio/clip/{slug}/{self.id}.mp4",
            "prompt": self.prompt,
        }


class AvatarMotionBank:
    """Real filmed 25 fps motion clip bank + anchor portrait & voice reference loader for an avatar."""

    def __init__(
        self,
        pack_dir: Path,
        *,
        slug: str | None = None,
        banks_dir: Path | None = None,
        seed: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._rng = random.Random(seed)
        resolved_dir, resolved_slug = self._resolve_pack_dir(Path(pack_dir), slug)
        self.pack_dir: Path = resolved_dir
        self.slug: str = resolved_slug
        self.banks_dir: Path | None = Path(banks_dir).resolve() if banks_dir is not None else None

        self.manifest: dict[str, Any] = self._load_manifest(self.pack_dir)
        self.display_name: str = str(
            self.manifest.get("displayName")
            or self.manifest.get("name")
            or self.slug.replace("-", " ").title()
        )
        self._face_crop: tuple[float, float, float, float] = self._parse_face_crop(self.manifest)

        # 1. Canonical 512x512 RGB anchor portrait (`home_rgb()`)
        self.portrait_path: Path | None = self._find_portrait_path(self.pack_dir, self.manifest)
        self._home_rgb: np.ndarray = self._load_home_rgb()
        self._home_pil: Image.Image = Image.fromarray(self._home_rgb, mode="RGB")

        # 2. Voice references & optional 10-codebook tokens
        self.voice_ref_wav: Path | None = None
        self.voice_ref_text: str = ""
        self.voice_register_wavs: dict[str, Path] = {}
        self.voice_register_texts: dict[str, str] = {}
        self.voice_codes: dict[str, Any] | None = None
        self._load_voice_references()

        # 3. Filmed 25 fps MP4 clips (`idle`, `accent`, `gesture`/`emotion`)
        self._clips: dict[str, MotionClip] = {}
        self._custom_aliases: dict[str, str] = {}
        self._base_idle_ids: list[str] = []
        self._warm_accent_ids: list[str] = []
        self._mood_idle_ids: dict[str, list[str]] = {}
        self._gesture_ids: list[str] = []
        self._seen_mp4_mtimes: dict[str, int] = {}
        self._clips_dir_mtime_ns: int = -1
        self._motions_dir_mtime_ns: int = -1
        self._discover_and_decode_clips(initial=True)

        # 4. Real-time 25 fps playback & smooth transition state
        self._current_clip: MotionClip | None = None
        self._current_kind: str = "none"  # "base" | "accent" | "gesture" | "fallback"
        self._clip_pos: int = 0
        self._active_clip_id: str = ""
        self._last_mood: str = "warm"
        self._base_deck: list[str] = []
        self._last_base_id: str = ""
        self._last_accent_id: str = ""
        self._bases_since_accent: int = 0
        self._accent_turn_counter: int = 0

        self._last_frame: np.ndarray = self._home_rgb.copy()
        self._has_emitted: bool = False
        self._bridge_from: np.ndarray | None = None
        self._bridge_total: int = 0
        self._bridge_idx: int = 0

        # Photo-only fallback state (used ONLY when an avatar has zero filmed MP4 clips)
        self._fallback_frame_idx: int = 0
        self._fallback_gesture_name: str = ""
        self._fallback_gesture_left: int = 0
        self._fallback_gesture_total: int = 0

    @classmethod
    def from_avatars_dir(
        cls,
        avatars_dir: Path,
        slug: str = STARTER_AVATAR_SLUG,
        *,
        banks_dir: Path | None = None,
        seed: int | None = None,
    ) -> AvatarMotionBank:
        """Load an `AvatarMotionBank` for `slug` inside `avatars_dir` (`<slug>-avatar` or `<slug>`)."""
        root = Path(avatars_dir)
        cand_pack = root / f"{slug}-avatar"
        if cand_pack.is_dir():
            return cls(cand_pack, slug=slug, banks_dir=banks_dir, seed=seed)
        return cls(root / slug, slug=slug, banks_dir=banks_dir, seed=seed)

    @staticmethod
    def _resolve_pack_dir(pack_dir: Path, slug: str | None) -> tuple[Path, str]:
        p = pack_dir.resolve()
        inferred_slug = slug.strip().lower() if slug else ""
        if p.name.endswith("-avatar"):
            if not inferred_slug:
                inferred_slug = p.name[: -len("-avatar")]
            return p, inferred_slug or "mira"
        # Check if sibling `<name>-avatar` exists and holds the actual studio pack
        if not inferred_slug:
            inferred_slug = p.name.lower()
        sibling = p.parent / f"{inferred_slug}-avatar"
        if sibling.is_dir() and (
            (sibling / "manifest.json").is_file()
            or (sibling / "clips").is_dir()
            or (sibling / "identity" / "home.png").is_file()
        ):
            return sibling.resolve(), inferred_slug
        # Check if `pack_dir` itself is `avatars_dir` and `slug` was provided
        if slug:
            inside_pack = p / f"{inferred_slug}-avatar"
            if inside_pack.is_dir():
                return inside_pack.resolve(), inferred_slug
            inside_plain = p / inferred_slug
            if inside_plain.is_dir():
                return inside_plain.resolve(), inferred_slug
        return p, inferred_slug or "mira"

    @staticmethod
    def _load_manifest(pack_dir: Path) -> dict[str, Any]:
        for name in ("manifest.json", "pack.json"):
            mf = pack_dir / name
            if mf.is_file():
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        return {}

    @staticmethod
    def _parse_face_crop(manifest: dict[str, Any]) -> tuple[float, float, float, float]:
        crop_list = (manifest.get("framing") or {}).get("faceCrop")
        if isinstance(crop_list, list) and len(crop_list) == 4:
            try:
                x0, y0, x1, y1 = (float(crop_list[0]), float(crop_list[1]), float(crop_list[2]), float(crop_list[3]))
                if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
                    return (x0, y0, x1, y1)
            except (TypeError, ValueError):
                pass
        return (0.0, 0.0, 1.0, 1.0)

    @staticmethod
    def _find_portrait_path(pack_dir: Path, manifest: dict[str, Any]) -> Path | None:
        candidates: list[str] = []
        home_rel = manifest.get("home") or (manifest.get("assets") or {}).get("base")
        if isinstance(home_rel, str) and home_rel.strip():
            candidates.append(home_rel.strip())
        candidates.extend(
            [
                "identity/home.png",
                "identity/home.jpg",
                "identity/home.jpeg",
                "portrait.png",
                "portrait.jpg",
                "portrait.jpeg",
                "avatar.png",
                "avatar.jpg",
            ]
        )
        for rel in candidates:
            p = pack_dir / rel
            if p.is_file() and p.stat().st_size > 0:
                return p
        return None

    def _load_home_rgb(self) -> np.ndarray:
        if self.portrait_path is not None and self.portrait_path.is_file():
            try:
                return _center_crop_rgb512_array(self.portrait_path.read_bytes(), face_crop=self._face_crop)
            except Exception:
                pass
        # Check compiled bank `color.neutral` if portrait PNG was omitted
        for bank_cand in self._candidate_bank_files(f"{self.slug}_wander_bank.safetensors"):
            arr = _read_bank_color_neutral(bank_cand)
            if arr is not None:
                return arr
        pil_fallback = generate_studio_portrait(self.display_name, seed=abs(hash(self.slug)) % 10000)
        return np.asarray(pil_fallback.resize((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS), dtype=np.uint8).copy()

    def _candidate_bank_files(self, filename: str) -> list[Path]:
        out = [self.pack_dir / "bank" / filename]
        if self.banks_dir is not None:
            out.insert(0, self.banks_dir / filename)
        env_banks = os.environ.get("SPARKLIVE_BANKS_DIR", "").strip()
        if env_banks:
            out.append(Path(env_banks) / filename)
        return out

    def _load_voice_references(self) -> None:
        voice_meta = self.manifest.get("voice") if isinstance(self.manifest.get("voice"), dict) else {}
        ref_rel = str(voice_meta.get("refAudio") or "voice/reference.wav").strip()
        ref_text = str(voice_meta.get("refText") or "").strip()

        for cand_rel in (ref_rel, "voice/reference.wav", "reference.wav", "voice.wav"):
            wav_p = self.pack_dir / cand_rel
            if wav_p.is_file() and wav_p.stat().st_size > 44:
                self.voice_ref_wav = wav_p
                break

        for vr_json in self._candidate_bank_files(f"{self.slug}_voice_ref.json"):
            if vr_json.is_file():
                try:
                    parsed = json.loads(vr_json.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        self.voice_codes = parsed
                        if not ref_text and isinstance(parsed.get("transcript"), str):
                            ref_text = parsed["transcript"].strip()
                        break
                except Exception:
                    pass

        self.voice_ref_text = ref_text
        if self.voice_ref_wav is not None:
            self.voice_register_wavs["warm"] = self.voice_ref_wav
        if self.voice_ref_text:
            self.voice_register_texts["warm"] = self.voice_ref_text

        regs_dir = self.pack_dir / "voice" / "registers"
        regs_json = regs_dir / "registers.json"
        if regs_json.is_file():
            try:
                rmeta = json.loads(regs_json.read_text(encoding="utf-8"))
                regs_map = rmeta.get("registers") if isinstance(rmeta, dict) else None
                if isinstance(regs_map, dict):
                    for rname, rinfo in regs_map.items():
                        key = str(rname).strip().lower()
                        if not isinstance(rinfo, dict) or not key:
                            continue
                        rtxt = str(rinfo.get("text") or rinfo.get("transcript") or self.voice_ref_text).strip()
                        if rtxt:
                            self.voice_register_texts[key] = rtxt
                        wav_field = str(rinfo.get("wav") or f"{key}.wav").strip()
                        cand_paths = [
                            regs_dir / Path(wav_field).name,
                            self.pack_dir / wav_field,
                            Path(wav_field),
                        ]
                        for cp in cand_paths:
                            if cp.is_file() and cp.stat().st_size > 44:
                                self.voice_register_wavs[key] = cp.resolve()
                                break
            except Exception:
                pass

        if regs_dir.is_dir():
            for wav_file in sorted(regs_dir.glob("*.wav")):
                key = wav_file.stem.strip().lower()
                if key and key not in self.voice_register_wavs and wav_file.stat().st_size > 44:
                    self.voice_register_wavs[key] = wav_file.resolve()
                    self.voice_register_texts.setdefault(key, self.voice_ref_text)

        # Also pull register transcripts from voice_codes if registers.json lacked them
        if isinstance(self.voice_codes, dict) and isinstance(self.voice_codes.get("registers"), dict):
            for rname, rinfo in self.voice_codes["registers"].items():
                key = str(rname).strip().lower()
                if isinstance(rinfo, dict) and key not in self.voice_register_texts:
                    rtxt = str(rinfo.get("transcript") or rinfo.get("text") or "").strip()
                    if rtxt:
                        self.voice_register_texts[key] = rtxt

    def voice_ref_for_register(self, register: str = "warm") -> tuple[Path | None, str]:
        """Return `(wav_path, transcript)` for an emotional voice register, falling back to `warm`."""
        key = str(register or "warm").strip().lower()
        if key == "whisper":
            key = "warm"
        wav_path = self.voice_register_wavs.get(key) or self.voice_ref_wav
        text = self.voice_register_texts.get(key) or self.voice_ref_text
        return wav_path, text

    def _collect_clip_specs_on_disk(self) -> list[tuple[str, Path, dict[str, Any]]]:
        """Find all MP4 clips declared in `manifest.json` or stored in `clips/` and `motions/`."""
        manifest_meta_by_id: dict[str, dict[str, Any]] = {}
        manifest_paths_by_id: dict[str, Path] = {}

        for section in ("clips", "idle", "emotions"):
            entries = self.manifest.get(section)
            if not isinstance(entries, list):
                continue
            for item in entries:
                if not isinstance(item, dict):
                    continue
                raw_id = str(item.get("id") or "").strip()
                cid = canon_clip_id(raw_id)
                if not cid:
                    continue
                manifest_meta_by_id[cid] = item
                rel_vid = str(item.get("video") or "").strip()
                if rel_vid:
                    cand = self.pack_dir / rel_vid
                    if cand.is_file() and cand.stat().st_size > 512:
                        manifest_paths_by_id[cid] = cand

        found_paths: dict[str, Path] = dict(manifest_paths_by_id)
        for subdir in ("clips", "motions"):
            d = self.pack_dir / subdir
            if not d.is_dir():
                continue
            for mp4 in sorted(d.glob("*.mp4")):
                try:
                    if not mp4.is_file() or mp4.stat().st_size <= 512:
                        continue
                except OSError:
                    continue
                cid = canon_clip_id(mp4.stem)
                if cid and cid not in found_paths:
                    found_paths[cid] = mp4

        specs_out: list[tuple[str, Path, dict[str, Any]]] = []
        for cid, mp4_path in sorted(found_paths.items()):
            std = _CATALOG_BY_ID.get(cid) or {}
            m_item = manifest_meta_by_id.get(cid) or {}

            default_cat = "idle" if cid.startswith("idle") else "gesture"
            category = str(m_item.get("category") or std.get("category") or default_cat).lower()
            mood = str(m_item.get("mood") or std.get("mood") or "warm").lower()
            tier = str(std.get("tier") or ("core" if cid in _CATALOG_BY_ID else "custom")).lower()

            if "one_shot" in m_item:
                one_shot = bool(m_item["one_shot"])
            elif "oneShot" in m_item:
                one_shot = bool(m_item["oneShot"])
            elif "one_shot" in std:
                one_shot = bool(std["one_shot"])
            else:
                one_shot = category != "idle"

            if "is_base_idle" in m_item:
                is_base_idle = bool(m_item["is_base_idle"])
            elif "isBaseIdle" in m_item:
                is_base_idle = bool(m_item["isBaseIdle"])
            elif "is_base_idle" in std:
                is_base_idle = bool(std["is_base_idle"])
            else:
                is_base_idle = not one_shot and cid.startswith("idle-warm")

            title = str(
                m_item.get("title")
                or std.get("title")
                or cid.replace("-", " ").replace("_", " ").title()
            )
            prompt = str(m_item.get("direction") or m_item.get("prompt") or std.get("prompt") or "")
            aliases = tuple(str(a) for a in (std.get("aliases") or ()))

            specs_out.append(
                (
                    cid,
                    mp4_path,
                    {
                        "title": title,
                        "category": category,
                        "mood": mood,
                        "tier": tier,
                        "one_shot": one_shot,
                        "is_base_idle": is_base_idle,
                        "aliases": aliases,
                        "prompt": prompt,
                    },
                )
            )
        return specs_out

    def _rebuild_indices(self) -> None:
        self._base_idle_ids.clear()
        self._warm_accent_ids.clear()
        self._mood_idle_ids.clear()
        self._gesture_ids.clear()
        self._custom_aliases.clear()

        for cid, clip in sorted(self._clips.items()):
            self._custom_aliases[cid] = cid
            stem_clean = re.sub(r"[^a-z0-9]+", "-", clip.mp4_path.stem.lower()).strip("-")
            if stem_clean:
                self._custom_aliases.setdefault(stem_clean, cid)
            for al in clip.aliases:
                al_clean = re.sub(r"[^a-z0-9]+", "-", al.lower()).strip("-")
                if al_clean:
                    self._custom_aliases.setdefault(al_clean, cid)

            if clip.is_base_idle and not clip.one_shot:
                self._base_idle_ids.append(cid)
            elif clip.category == "idle" and not clip.one_shot:
                norm_mood = _normalize_mood(clip.mood)
                if norm_mood in ("warm", "soft"):
                    self._warm_accent_ids.append(cid)
                else:
                    self._mood_idle_ids.setdefault(norm_mood, []).append(cid)
            else:
                self._gesture_ids.append(cid)

        # Fallback: if a pack has idle clips but none marked `is_base_idle`, rest on its warm/idle clips
        if not self._base_idle_ids:
            if self._warm_accent_ids:
                self._base_idle_ids = list(self._warm_accent_ids)
                self._warm_accent_ids.clear()
            else:
                all_idles = [cid for cid, c in sorted(self._clips.items()) if c.category == "idle" and not c.one_shot]
                if all_idles:
                    self._base_idle_ids = all_idles

    def _discover_and_decode_clips(self, *, initial: bool = False) -> None:
        clips_dir = self.pack_dir / "clips"
        motions_dir = self.pack_dir / "motions"
        c_mtime = clips_dir.stat().st_mtime_ns if clips_dir.is_dir() else 0
        m_mtime = motions_dir.stat().st_mtime_ns if motions_dir.is_dir() else 0
        if not initial and c_mtime == self._clips_dir_mtime_ns and m_mtime == self._motions_dir_mtime_ns:
            return

        specs = self._collect_clip_specs_on_disk()
        current_ids = {cid for cid, _, _ in specs}

        # Drop clips removed from disk
        removed = [cid for cid in self._clips if cid not in current_ids]
        for cid in removed:
            self._clips.pop(cid, None)
            self._seen_mp4_mtimes.pop(cid, None)

        to_decode: list[tuple[str, Path, dict[str, Any], int]] = []
        for cid, mp4_path, meta in specs:
            try:
                f_mtime = mp4_path.stat().st_mtime_ns
            except OSError:
                continue
            if cid in self._clips and self._seen_mp4_mtimes.get(cid) == f_mtime:
                continue
            to_decode.append((cid, mp4_path, meta, f_mtime))

        if to_decode:
            home = self._home_rgb
            fcrop = self._face_crop

            def _decode_one(item: tuple[str, Path, dict[str, Any], int]) -> tuple[str, MotionClip | None, int]:
                cid_i, path_i, meta_i, mtime_i = item
                try:
                    frames, dur_s, bookended = decode_mp4_clip_25fps(path_i, home_rgb=home, face_crop=fcrop)
                except Exception:
                    return cid_i, None, mtime_i
                if len(frames) == 0:
                    return cid_i, None, mtime_i
                clip_obj = MotionClip(
                    id=cid_i,
                    title=meta_i["title"],
                    category=meta_i["category"],
                    mood=meta_i["mood"],
                    tier=meta_i["tier"],
                    one_shot=meta_i["one_shot"],
                    is_base_idle=meta_i["is_base_idle"],
                    aliases=meta_i["aliases"],
                    prompt=meta_i["prompt"],
                    mp4_path=path_i,
                    frames=frames,
                    fps=float(VIDEO_FPS),
                    duration_s=dur_s,
                    bookended=bookended,
                )
                return cid_i, clip_obj, mtime_i

            if len(to_decode) >= 3:
                max_workers = min(4, len(to_decode))
                with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sal-clip-dec") as pool:
                    decoded_results = list(pool.map(_decode_one, to_decode))
            else:
                decoded_results = [_decode_one(it) for it in to_decode]

            for cid_i, clip_obj, mtime_i in decoded_results:
                if clip_obj is not None:
                    self._clips[cid_i] = clip_obj
                    self._seen_mp4_mtimes[cid_i] = mtime_i

        self._clips_dir_mtime_ns = c_mtime
        self._motions_dir_mtime_ns = m_mtime
        if to_decode or removed or initial:
            self._rebuild_indices()

    def refresh_if_changed(self) -> None:
        """Hot-discover any newly forged or deleted MP4 clips in `clips/` or `motions/`."""
        with self._lock:
            self._discover_and_decode_clips(initial=False)

    @property
    def has_filmed_clips(self) -> bool:
        with self._lock:
            return bool(self._clips)

    @property
    def active_clip(self) -> str:
        """Canonical ID of the clip currently playing on stage (reported via `/health` `active_clip`)."""
        with self._lock:
            return self._active_clip_id

    def home_rgb(self) -> np.ndarray:
        """Return the exact `(512, 512, 3)` `uint8` RGB anchor portrait for seamless FlashHead speech."""
        return self._home_rgb.copy()

    def current_frame_rgb(self) -> np.ndarray:
        """Return the most recently emitted `(512, 512, 3)` `uint8` RGB frame."""
        with self._lock:
            return self._last_frame.copy()

    def reset_to_home(self, *, from_rgb: np.ndarray | None = None, bridge_frames: int = 5) -> None:
        """Reset idle playback cleanly to the start of the next base idle clip (e.g. after speech ends)."""
        with self._lock:
            self._current_clip = None
            self._current_kind = "none"
            self._clip_pos = 0
            if from_rgb is not None and from_rgb.shape == (VIDEO_H, VIDEO_W, 3):
                self._last_frame = np.asarray(from_rgb, dtype=np.uint8).copy()
                self._has_emitted = True
                self._arm_bridge_if_needed(self._home_rgb, max_frames=bridge_frames)
            else:
                self._last_frame = self._home_rgb.copy()
                self._bridge_from = None
                self._bridge_total = 0
                self._bridge_idx = 0

    def _arm_bridge_if_needed(self, target_first_frame: np.ndarray, *, max_frames: int = 5) -> None:
        if not self._has_emitted or max_frames <= 1:
            self._bridge_from = None
            self._bridge_total = 0
            self._bridge_idx = 0
            return
        diff = float(np.abs(self._last_frame.astype(np.float32) - target_first_frame.astype(np.float32)).mean())
        if diff > 2.0:
            self._bridge_from = self._last_frame.copy()
            self._bridge_total = max_frames
            self._bridge_idx = 0
        else:
            self._bridge_from = None
            self._bridge_total = 0
            self._bridge_idx = 0

    def _resolve_clip_id(self, raw: str) -> str | None:
        clean = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
        if not clean:
            return None
        if clean.startswith("forged-"):
            clean = clean[len("forged-") :]
        if clean in self._clips:
            return clean
        canon = canon_clip_id(clean)
        if canon in self._clips:
            return canon
        mapped = self._custom_aliases.get(clean) or self._custom_aliases.get(canon)
        if mapped and mapped in self._clips:
            return mapped
        return None

    def trigger_gesture(self, gesture_or_clip_id: str) -> bool:
        """Trigger a real filmed gesture, emotion, or preview clip on stage immediately with smooth bridge."""
        with self._lock:
            self._discover_and_decode_clips(initial=False)
            cid = self._resolve_clip_id(gesture_or_clip_id)
            if cid is not None:
                clip = self._clips[cid]
                self._arm_bridge_if_needed(clip.frames[0], max_frames=min(5, len(clip.frames)))
                self._current_clip = clip
                self._current_kind = "gesture"
                self._clip_pos = 0
                self._active_clip_id = cid
                return True

            # Photo-only avatar fallback (when no filmed MP4s exist yet)
            if not self._clips:
                canon = canon_clip_id(gesture_or_clip_id)
                if canon and canon in (
                    "nod",
                    "laugh",
                    "smile",
                    "head-shake",
                    "wave",
                    "thumbs-up",
                    "peace",
                    "shrug",
                    "wink",
                    "eye-roll",
                    "idle-curious",
                    "idle-think",
                    "idle-smug",
                    "idle-smile",
                    "idle-amped",
                    "idle-warm",
                ):
                    self._fallback_gesture_name = canon
                    self._fallback_gesture_total = 36
                    self._fallback_gesture_left = 36
                    self._active_clip_id = canon
                    return True
            return False

    @staticmethod
    def _rest_quota_for_energy(energy: float) -> int:
        """Number of base rest idles between accents, paced by SparkLive's `0.0..1.0` energy director."""
        e = max(0.0, min(1.0, float(energy)))
        if e >= 0.80:
            return 1
        if e >= 0.40:
            return 2
        if e >= 0.15:
            return 3
        return 4

    def _next_base_idle_clip(self) -> MotionClip | None:
        if not self._base_idle_ids:
            return None
        # Keep deck valid against any hot-removed clips
        self._base_deck = [cid for cid in self._base_deck if cid in self._clips]
        if not self._base_deck:
            deck = list(self._base_idle_ids)
            self._rng.shuffle(deck)
            if len(deck) > 1 and deck[0] == self._last_base_id:
                deck[0], deck[-1] = deck[-1], deck[0]
            self._base_deck = deck
        cid = self._base_deck.pop(0)
        self._last_base_id = cid
        return self._clips.get(cid)

    def _next_accent_clip(self, norm_mood: str, energy: float) -> MotionClip | None:
        mood_pool = [cid for cid in self._mood_idle_ids.get(norm_mood, []) if cid in self._clips]
        warm_pool = [cid for cid in self._warm_accent_ids if cid in self._clips]

        # At higher energy in warm mood, allow occasional warm smiling idle accent too
        if norm_mood == "warm" and energy >= 0.60:
            for s_id in self._mood_idle_ids.get("smile", []):
                if s_id in self._clips and s_id not in warm_pool:
                    warm_pool.append(s_id)

        candidates: list[str] = []
        if norm_mood == "soft":
            if "idle-breath" in self._clips:
                candidates = ["idle-breath"]
            else:
                candidates = warm_pool
        elif mood_pool:
            # Favor the active mood's filmed expression, mixed organically with warm breathing/shifts
            if warm_pool and (self._accent_turn_counter % 3 == 2):
                candidates = warm_pool
            else:
                candidates = mood_pool
        else:
            candidates = warm_pool

        if not candidates:
            return None

        self._accent_turn_counter += 1
        filtered = [c for c in candidates if c != self._last_accent_id] or candidates
        chosen_id = self._rng.choice(filtered)
        self._last_accent_id = chosen_id
        return self._clips.get(chosen_id)

    def _select_next_idle_clip(self, norm_mood: str, energy: float) -> None:
        quota = self._rest_quota_for_energy(energy)
        if self._bases_since_accent >= quota:
            accent = self._next_accent_clip(norm_mood, energy)
            if accent is not None:
                self._bases_since_accent = 0
                self._arm_bridge_if_needed(accent.frames[0], max_frames=min(5, len(accent.frames)))
                self._current_clip = accent
                self._current_kind = "accent"
                self._clip_pos = 0
                self._active_clip_id = accent.id
                return

        base = self._next_base_idle_clip()
        if base is not None:
            self._bases_since_accent += 1
            self._arm_bridge_if_needed(base.frames[0], max_frames=min(5, len(base.frames)))
            self._current_clip = base
            self._current_kind = "base"
            self._clip_pos = 0
            self._active_clip_id = base.id
            return

        # Edge case: pack contains only one-shot gesture clips and zero idle clips
        self._current_clip = None
        self._current_kind = "fallback"
        self._clip_pos = 0
        self._active_clip_id = ""

    def next_idle_chunk(
        self,
        n_frames: int = 24,
        mood: str = "warm",
        energy: float = 0.5,
    ) -> np.ndarray:
        """Return `(n_frames, 512, 512, 3)` `uint8` RGB frames of real filmed 25 fps idle/reaction motion."""
        n = max(0, int(n_frames))
        if n == 0:
            return np.empty((0, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

        with self._lock:
            norm_mood = _normalize_mood(mood)
            eff_energy = max(0.0, min(1.0, float(energy)))

            if not self._clips:
                return self._next_photo_fallback_chunk(n, norm_mood, eff_energy)

            # Mood arrival: when mood changes to a distinct expressive mood while resting on a base idle,
            # smoothly transition into that mood's filmed performance clip right away.
            if norm_mood != self._last_mood:
                self._last_mood = norm_mood
                if self._current_kind in ("none", "base") and norm_mood not in ("warm", "soft"):
                    mood_clips = [cid for cid in self._mood_idle_ids.get(norm_mood, []) if cid in self._clips]
                    if mood_clips:
                        chosen = self._clips[self._rng.choice(mood_clips)]
                        self._arm_bridge_if_needed(chosen.frames[0], max_frames=min(5, len(chosen.frames)))
                        self._current_clip = chosen
                        self._current_kind = "accent"
                        self._clip_pos = 0
                        self._bases_since_accent = 0
                        self._active_clip_id = chosen.id

            out = np.empty((n, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
            written = 0

            while written < n:
                if self._current_clip is None or self._clip_pos >= len(self._current_clip.frames):
                    self._select_next_idle_clip(norm_mood, eff_energy)
                    if self._current_clip is None:
                        # Pack had only gesture clips and none is triggered right now: rest on exact home_rgb
                        rem = n - written
                        for k in range(rem):
                            frame = self._home_rgb
                            if self._bridge_from is not None and self._bridge_idx < self._bridge_total:
                                alpha = (self._bridge_idx + 1) / float(self._bridge_total + 1)
                                frame = _blend_rgb(self._bridge_from, frame, alpha)
                                self._bridge_idx += 1
                                if self._bridge_idx >= self._bridge_total:
                                    self._bridge_from = None
                            out[written + k] = frame
                            self._last_frame = frame
                            self._has_emitted = True
                        written = n
                        break

                clip_frames = self._current_clip.frames
                avail = len(clip_frames) - self._clip_pos
                take = min(n - written, avail)

                if self._bridge_from is not None and self._bridge_idx < self._bridge_total:
                    for k in range(take):
                        raw_f = clip_frames[self._clip_pos + k]
                        if self._bridge_from is not None and self._bridge_idx < self._bridge_total:
                            alpha = (self._bridge_idx + 1) / float(self._bridge_total + 1)
                            blended = _blend_rgb(self._bridge_from, raw_f, alpha)
                            out[written + k] = blended
                            self._last_frame = blended
                            self._bridge_idx += 1
                            if self._bridge_idx >= self._bridge_total:
                                self._bridge_from = None
                        else:
                            out[written + k] = raw_f
                            self._last_frame = raw_f
                        self._has_emitted = True
                else:
                    out[written : written + take] = clip_frames[self._clip_pos : self._clip_pos + take]
                    self._last_frame = out[written + take - 1].copy()
                    self._has_emitted = True

                self._clip_pos += take
                written += take

            return out

    def _next_photo_fallback_chunk(self, n_frames: int, norm_mood: str, energy: float) -> np.ndarray:
        """Clean natural fallback for a brand-new single-photo avatar with zero filmed MP4s yet."""
        out = np.empty((n_frames, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        motion_amp = 0.55 + 0.55 * energy
        cx, cy = VIDEO_W * 0.5, VIDEO_H * 0.5

        for i in range(n_frames):
            t = self._fallback_frame_idx / float(VIDEO_FPS)
            self._fallback_frame_idx += 1

            breath_scale = 1.0 + (0.0045 * math.sin(2.0 * math.pi * 0.23 * t)) * motion_amp
            dx = (1.8 * math.sin(2.0 * math.pi * 0.16 * t)) * motion_amp
            dy = (1.4 * math.sin(2.0 * math.pi * 0.23 * t - 0.5)) * motion_amp
            rot_deg = (0.45 * math.sin(2.0 * math.pi * 0.12 * t)) * motion_amp

            if norm_mood == "curious":
                rot_deg += 1.2 * math.sin(2.0 * math.pi * 0.10 * t)
            elif norm_mood == "think":
                dx += 1.5 * math.sin(2.0 * math.pi * 0.09 * t)

            if self._fallback_gesture_left > 0:
                p = 1.0 - (self._fallback_gesture_left / float(max(1, self._fallback_gesture_total)))
                self._fallback_gesture_left -= 1
                g_env = math.sin(math.pi * p)
                g_name = self._fallback_gesture_name
                if "nod" in g_name:
                    dy += 9.0 * math.sin(2.0 * math.pi * 2.0 * p) * g_env
                elif "head-shake" in g_name:
                    dx += 9.0 * math.sin(2.0 * math.pi * 2.0 * p) * g_env
                elif "laugh" in g_name:
                    dy += 5.0 * math.sin(2.0 * math.pi * 4.0 * p) * g_env
                    breath_scale += 0.014 * g_env
                else:
                    rot_deg += 3.2 * g_env
                    breath_scale += 0.008 * g_env
                if self._fallback_gesture_left == 0:
                    self._active_clip_id = ""

            rad = math.radians(rot_deg)
            cos_a = math.cos(rad) / breath_scale
            sin_a = math.sin(rad) / breath_scale
            a, b = cos_a, sin_a
            c = cx - a * (cx + dx) - b * (cy + dy)
            d, e = -sin_a, cos_a
            f = cy - d * (cx + dx) - e * (cy + dy)
            warped = self._home_pil.transform(
                (VIDEO_W, VIDEO_H),
                Image.Transform.AFFINE,
                (a, b, c, d, e, f),
                resample=Image.Resampling.BICUBIC,
            )
            frame_u8 = np.asarray(warped, dtype=np.uint8)
            out[i] = frame_u8
            self._last_frame = frame_u8
            self._has_emitted = True

        return out

    def list_clips(self) -> list[dict[str, Any]]:
        """List all loaded real filmed motion clips with metadata for Studio & `/v1/live/motion_clips`."""
        with self._lock:
            self._discover_and_decode_clips(initial=False)
            ordered: list[dict[str, Any]] = []
            seen: set[str] = set()
            for spec in _CATALOG:
                cid = str(spec["id"])
                clip = self._clips.get(cid)
                if clip is not None:
                    ordered.append(clip.to_dict(self.slug))
                    seen.add(cid)
            for cid, clip in sorted(self._clips.items()):
                if cid not in seen:
                    ordered.append(clip.to_dict(self.slug))
            return ordered

    def motion_clips_inventory(self) -> dict[str, Any]:
        """Return the full Glitter-compatible `/v1/live/motion_clips` inventory payload."""
        with self._lock:
            self._discover_and_decode_clips(initial=False)
            ready_list = self.list_clips()
            standard_out: list[dict[str, Any]] = []
            missing_std: list[str] = []
            seen_std: set[str] = set()

            for spec in _CATALOG:
                cid = str(spec["id"])
                seen_std.add(cid)
                clip = self._clips.get(cid)
                if clip is not None:
                    standard_out.append(clip.to_dict(self.slug))
                else:
                    missing_std.append(cid)
                    standard_out.append(
                        {
                            "id": cid,
                            "title": spec["title"],
                            "category": spec["category"],
                            "mood": spec["mood"],
                            "tier": spec.get("tier", "core"),
                            "one_shot": bool(spec.get("one_shot", spec["category"] != "idle")),
                            "is_base_idle": bool(spec.get("is_base_idle", False)),
                            "status": "missing",
                            "source": "none",
                        }
                    )

            custom_clips = [c for c in ready_list if c["id"] not in seen_std]
            return {
                "ok": True,
                "entity": self.slug,
                "motion_forge": False,
                "ltx_video": False,
                "standard": standard_out,
                "missing_standard": missing_std,
                "clips": ready_list,
                "bank": {"ok": True, "clips": ready_list},
                "dynamic": {"ok": True, "clips": custom_clips},
            }
