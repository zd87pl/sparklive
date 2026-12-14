# SPDX-License-Identifier: Apache-2.0
"""Avatar Studio cold-start builder for SparkLive.

Supports a 3-tier cold-start ladder from zero assets to live 25 fps voice + video:
  - Tier 0 (Instant, ~60 s, 100% local):
      * Face: upload any portrait photo (PNG/JPG) OR generate locally via on-demand `flux2` Sparkle
      * Voice: upload/record a 5-15 s WAV OR roll a fresh synthetic voice via Drama 3
      * Expressive Voice Bank: optionally mint all 6 emotional registers
        (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`) in one 1st-gen Drama 3 pass
      * Compile via `tools/compile_entity_pack.py` and hot-register via `/v1/live/register_entity`
  - Tier 1 (Local Motion, ~3-5 min):
      * Optionally synthesize short subtle idle/reaction clips via local `wan_motion` Sparkle
  - Tier 2 (Studio Pack):
      * Bring your own multi-clip video pack + `tools/build_wander_bank.py` / `tools/train_entity_lora.py`
"""

from __future__ import annotations

import array
import base64
import difflib
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from typing import Any, Callable

# What a voice says while it is being made. Each text is a line from the middle of an ordinary
# conversation, about ten seconds long: a reference that long holds a voice far better than a short
# one, and its transcript is exactly what was said. A voice is cloned with its delivery, so a greeting
# or an exclamation, which is read as a performance, makes an avatar that performs every line. A
# direction for the take ("[excited]") is a `cue`: it shapes the take and is never stored.
DEFAULT_VOICE_SEED_TEXT = (
    "Yeah, that sounds good to me. I'm around for most of the afternoon, so just let me know when "
    "you want to start, and we can go through it one step at a time."
)

PORTRAIT_VARIATIONS: list[str] = [
    "soft natural window daylight, neutral studio background, crisp 85mm lens",
    "warm golden rim lighting, clean minimalist indoor bokeh, relaxed natural expression",
    "editorial diffused softbox lighting, subtle depth of field, authentic candid warmth",
    "cool airy daylight portrait, soft neutral tones, natural skin texture, sharp eye contact",
    "cinematic warm key light, calm approachable presence, softly blurred modern room",
    "gentle overcast daylight, balanced contrast, natural relaxed posture, 50mm portrait",
]

VOICE_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "warm": {"label": "Warm & Friendly", "cue": "", "text": DEFAULT_VOICE_SEED_TEXT, "temperature": 1.00},
    "bright": {
        "label": "Bright & Upbeat",
        "cue": "[excited]",
        "text": "Oh, that's a great idea, honestly. I was just thinking we should try something like that, "
        "so let's pick a time this week and actually make it happen.",
        "temperature": 1.04,
    },
    "calm": {
        "label": "Calm & Grounded",
        "cue": "[soft]",
        "text": "That's fine, there's really no hurry. We can take it slowly, look at one thing at a time, "
        "and stop whenever you feel like you've had enough for the day.",
        "temperature": 0.96,
    },
    "witty": {
        "label": "Playful & Witty",
        "cue": "",
        "text": "Okay, so I have a theory about this, and you're probably not going to like it. "
        "But hear me out first, and then you can tell me exactly how wrong I am.",
        "temperature": 1.05,
    },
    "thoughtful": {
        "label": "Thoughtful & Sharp",
        "cue": "",
        "text": "Hmm, I've been thinking about what you said earlier. I'm not sure I agree with all of it, "
        "but the part about starting small makes a lot of sense to me.",
        "temperature": 0.98,
    },
    "surprise": {
        "label": "Surprise Me",
        "cue": "",
        "text": "So, I looked into it a bit more this morning. It turns out there are a few different ways "
        "we could do it, and I think one of them might actually be pretty easy.",
        "temperature": 1.06,
    },
}

# The moods an avatar speaks in besides its main voice. Each is spoken `REGISTER_TAKES` times in the
# avatar's voice and the best take is kept as that mood's reference (see `_fit`). `lift` is how many
# semitones above the main voice the mood naturally sits. The mood is in the wording and the cue:
# a script written to be acted out is acted out, in every line the avatar later says in that mood.
REGISTER_TAKES = 4
MAIN_VOICE_TAKES = 4  # how often a rolled voice reads its main line again (`reread_main_voice`)
REGISTER_SCRIPTS: dict[str, dict[str, Any]] = {
    "curious": {
        "cue": "",
        "text": "Wait, so how did you end up getting that to work? I tried something pretty similar last week "
        "and couldn't get it to behave, so I'm wondering what you did differently.",
        "temperature": 1.03,
        "top_p": 0.90,
        "top_k": 30,
    },
    "playful": {
        "cue": "",
        "text": "Okay, fine, you win this one. But I'm keeping track, just so you know, and I've got a pretty "
        "good memory for this kind of thing, so don't get too comfortable.",
        "temperature": 1.04,
        "top_p": 0.91,
        "top_k": 30,
    },
    "excited": {
        "cue": "[excited]",
        "lift": 3.0,
        "text": "Oh, nice, that actually worked. I really thought we'd be stuck on this for the rest of the "
        "week, and now it's just running. That is such a good feeling.",
        "temperature": 1.04,
        "top_p": 0.91,
        "top_k": 30,
    },
    "soft": {
        "cue": "[softly]",
        "lift": -1.0,
        "text": "Hey, it's okay. You don't have to sort all of it out tonight. Get some rest, and we can look "
        "at it together in the morning when things are a little quieter.",
        "temperature": 1.00,
        "top_p": 0.90,
        "top_k": 30,
    },
    "thoughtful": {
        "cue": "",
        "text": "Hmm. I've been thinking about that, and I'm not sure the plan is really the important part. "
        "I think it's more about what you do once the plan stops working.",
        "temperature": 1.00,
        "top_p": 0.90,
        "top_k": 30,
    },
}

MOTION_CLIP_SPECS: list[dict[str, Any]] = [
    {
        "id": "idle_breathe",
        "title": "Warm Presence Idle",
        "category": "idle",
        "mood": "warm",
        "one_shot": False,
        "is_base_idle": True,
        "prompt": "Subtle natural breathing, gentle blinking, relaxed warm eye contact, minimal head sway, returning to neutral pose",
    },
    {
        "id": "smile",
        "title": "Warm Smile",
        "category": "emotion",
        "mood": "smile",
        "one_shot": False,
        "is_base_idle": False,
        "prompt": "Warm genuine smile slowly blooming, relaxed eyes, gentle return to calm neutral expression",
    },
    {
        "id": "nod",
        "title": "Listening Nod",
        "category": "gesture",
        "mood": "warm",
        "one_shot": True,
        "is_base_idle": False,
        "prompt": "Two gentle attentive listening nods while maintaining soft eye contact, returning to neutral pose",
    },
    {
        "id": "curious",
        "title": "Curious Tilt",
        "category": "emotion",
        "mood": "curious",
        "one_shot": False,
        "is_base_idle": False,
        "prompt": "Slight head tilt with bright curious expression and subtle raised brow, returning to neutral pose",
    },
    {
        "id": "think",
        "title": "Thoughtful Pause",
        "category": "emotion",
        "mood": "think",
        "one_shot": False,
        "is_base_idle": False,
        "prompt": "Brief thoughtful glance slightly upward and to the side, subtle chin tilt, returning smoothly to camera",
    },
    {
        "id": "wave",
        "title": "Friendly Wave",
        "category": "gesture",
        "mood": "warm",
        "one_shot": True,
        "is_base_idle": False,
        "prompt": "Warm friendly hand wave near shoulder height with a gentle welcoming smile, hand lowering smoothly back to neutral pose",
    },
]

LOCAL_MOTION_CLIPS: dict[str, str] = {s["id"]: s["prompt"] for s in MOTION_CLIP_SPECS}

RESERVED_SLUGS = frozenset({"system", "admin", "root", "default", "api", "studio", "health"})

_MINOR_RE = re.compile(
    r"\b(?:child|kid|toddler|infant|preteen|tween|schoolgirl|schoolboy|minor|"
    r"(?:1[0-7]|[1-9])\s*(?:years?\s*old|yo|y/o)|under\s*18)\b",
    re.I,
)


def slugify_avatar(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(name or "").strip().lower()).strip("-_")
    return slug[:40]


_COMPILER = Path(__file__).resolve().parent.parent / "tools" / "compile_entity_pack.py"


def can_clone_voice(glitter_url: str) -> bool:
    """Whether this box can make a voice from a recording. That takes the voice model's audio encoder,
    which the engine reports when its voice pack carries one. Without it a voice is one the engine
    rolled, which comes with its codes."""
    try:
        health = _http_json(f"{glitter_url.rstrip('/')}/health", timeout=5.0)
    except Exception:
        return False
    return bool((health.get("capabilities") or {}).get("voice_encode"))


def validate_avatar_request(name: str, *, portrait_prompt: str = "") -> list[str]:
    errs: list[str] = []
    slug = slugify_avatar(name)
    if not slug or len(slug) < 2:
        errs.append("Avatar name must contain at least 2 alphanumeric characters.")
    if slug in RESERVED_SLUGS:
        errs.append(f"Avatar slug '{slug}' is reserved; choose a different name.")
    if portrait_prompt and _MINOR_RE.search(portrait_prompt):
        errs.append("Avatars must depict adults (18+).")
    return errs


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wav_stats(wav_bytes: bytes) -> tuple[float, float]:
    """Return `(duration_secs, rms_db)` for a PCM16 WAV buffer."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2 or n <= 0 or sr <= 0:
        return 0.0, -90.0
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    acc = 0.0
    for s in samples:
        v = s / 32768.0
        acc += v * v
    rms = math.sqrt(acc / max(1, len(samples)))
    db = 20.0 * math.log10(rms + 1e-9)
    return n / float(sr * max(1, ch)), db


_STYLE_RE = re.compile(
    r"\b(?:anime|manga|cartoon\w*|illustrat\w*|drawn|drawing|sketch\w*|paint\w*|watercolou?r|pixar|3d|cgi|"
    r"render\w*|styli[sz]ed|comic\w*|pixel[- ]art|claymation|low[- ]poly|cel[- ]shaded)\b",
    re.I,
)


def portrait_prompt(prompt: str, variation: str = "") -> str:
    """The full image prompt for an avatar face: photorealistic unless the description names a style."""
    look, light = ("Centered", "") if _STYLE_RE.search(prompt) else ("Photorealistic centered", "soft natural studio lighting, ")
    var_clause = f" {variation.strip()}." if variation.strip() else ""
    return (
        f"{look} head-and-shoulders portrait of an adult looking naturally at camera, "
        f"calm closed-mouth warm expression, {light}clean softly blurred background."
        f"{var_clause} {prompt.strip()}"
    )


def generate_portrait(
    glitter_url: str,
    prompt: str,
    out_png: Path,
    *,
    flux2_pack_path: str = "",
    size: str = "768x768",
    steps: int = 4,
    seed: int = 0,
    variation: str = "",
) -> dict[str, Any]:
    """Generate a centered head-and-shoulders adult portrait locally via on-demand `flux2` Sparkle."""
    errs = validate_avatar_request("preview", portrait_prompt=prompt)
    if errs:
        raise ValueError("; ".join(errs))
    base = glitter_url.rstrip("/")
    loaded_by_us = False
    loaded_id = 0
    health = _http_json(f"{base}/health", timeout=10.0)
    if not (health.get("capabilities") or {}).get("image_gen"):
        pack_path = flux2_pack_path or os.environ.get("SPARKLIVE_FLUX2_PACK", "")
        if not pack_path:
            raise RuntimeError(
                "No image_gen Sparkle loaded. Upload a portrait photo directly or pass --flux2-pack / SPARKLIVE_FLUX2_PACK."
            )
        lres = _http_json(f"{base}/v1/sparkles/load", {"pack_path": pack_path}, timeout=120.0)
        loaded_by_us = True
        loaded_id = int(lres.get("id", 0))
    eff_seed = int(seed) if int(seed or 0) > 0 else random.SystemRandom().randint(1, 2_147_483_646)
    try:
        full_prompt = portrait_prompt(prompt, variation)
        res = _http_json(
            f"{base}/v1/images/generations",
            {
                "prompt": full_prompt,
                "size": size,
                "steps": steps,
                "seed": eff_seed,
                "response_format": "b64_json",
            },
            timeout=240.0,
        )
        item = (res.get("data") or [{}])[0]
        raw_bytes: bytes | None = None
        if item.get("b64_json"):
            raw_bytes = base64.b64decode(item["b64_json"])
        elif item.get("path") and Path(item["path"]).is_file():
            raw_bytes = Path(item["path"]).read_bytes()
        if not raw_bytes:
            raise RuntimeError(f"Glitter image generation returned no image data: {res}")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(raw_bytes)
        return {"ok": True, "path": str(out_png), "bytes": len(raw_bytes), "seed": eff_seed, "source": "glitter-flux2"}
    finally:
        if loaded_by_us and loaded_id > 0:
            try:
                _http_json(f"{base}/v1/sparkles/unload", {"id": loaded_id}, timeout=30.0)
            except Exception:
                pass


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a standard HuggingFace `.safetensors` file with zero PyTorch dependency."""
    header: dict[str, Any] = {"__metadata__": {"format": "sparklive-v2"}}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")  # the engine may be reading the bank: swap it in whole
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _read_safetensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    """The inverse of `_write_safetensors`."""
    raw = path.read_bytes()
    (hdr_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + hdr_len])
    data = raw[8 + hdr_len :]
    return {
        name: (t["dtype"], t["shape"], data[t["data_offsets"][0] : t["data_offsets"][1]])
        for name, t in header.items()
        if name != "__metadata__"
    }


def _center_crop_rgb512(image_bytes: bytes) -> bytes:
    """EXIF-correct, head-biased square crop, and resize any portrait PNG/JPEG/WebP to 512x512 RGB."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    w, h = im.size
    side = min(w, h)
    x0 = (w - side) // 2
    # Slightly upper-biased vertical crop keeps head & shoulders centered on tall portraits.
    y0 = min(h - side, max(0, int((h - side) * 0.25)))
    im = im.crop((x0, y0, x0 + side, y0 + side)).resize((512, 512), Image.LANCZOS)
    return im.tobytes()


def _encode_anchor(glitter_url: str, rgb512: bytes) -> tuple[str, list[int], bytes]:
    """One 512x512 RGB face -> the FlashHead anchor latent a bank stores, via Glitter `/v1/live/encode_anchor`."""
    req = urllib.request.Request(
        f"{glitter_url.rstrip('/')}/v1/live/encode_anchor",
        data=rgb512,
        headers={"Content-Type": "application/octet-stream", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    if not res.get("ok") or not res.get("latent_b64"):
        raise RuntimeError(f"Glitter encode_anchor failed: {res}")
    lat_bytes = base64.b64decode(res["latent_b64"])
    expect_bytes = 128 * 5 * 16 * 16 * 2
    if len(lat_bytes) != expect_bytes:
        raise RuntimeError(f"Unexpected anchor latent size: got {len(lat_bytes)}, expected {expect_bytes}")
    return str(res.get("dtype") or "BF16"), list(res.get("shape") or [128, 5, 16, 16]), lat_bytes


# The moods an avatar has a filmed idle for. Each is a performance that starts and ends on the
# portrait, so the bank names the portrait as every mood's face; a mood the bank does not name
# is read as warm by the engine.
IDLE_MOODS = ("curious", "think", "smug", "smile", "amped")


def compile_minimal_bank_via_glitter(
    glitter_url: str,
    slug: str,
    display_name: str,
    home_png: Path,
    banks_dir: Path,
    *,
    voice_ref_file: str = "",
) -> tuple[Path, Path]:
    """Encode a still portrait into a FlashHead minimal WanderBank via Glitter `/v1/live/encode_anchor` (~4 ms)."""
    rgb512 = _center_crop_rgb512(home_png.read_bytes())
    dtype, shape, lat_bytes = _encode_anchor(glitter_url, rgb512)

    bank_path = banks_dir / f"{slug}_wander_bank.safetensors"
    _write_safetensors(
        bank_path,
        {
            "anchor.neutral": (dtype, shape, lat_bytes),
            "color.neutral": ("U8", [512, 512, 3], rgb512),
            "anchor.warm": (dtype, shape, lat_bytes),
            "color.warm": ("U8", [512, 512, 3], rgb512),
            **{f"anchor.{mood}": (dtype, shape, lat_bytes) for mood in IDLE_MOODS},
        },
    )
    manifest_path = banks_dir / f"{slug}_wander_manifest.json"
    manifest = {
        "schema_version": 2,
        "pack_tier": "minimal",
        "chunked_bookends": True,
        "entity": slug,
        "display_name": display_name,
        "fps": 25,
        "resolution": 512,
        "crop": [0.0, 0.0, 1.0, 1.0],
        "vae": "LTX-Video-Causal",
        "voice_ref_file": voice_ref_file or f"{slug}_voice_ref.json",
        # a mood with nothing of its own filmed yet rests on the warm clips
        "idle_mood_families": {"neutral": ["warm"], **{mood: [mood, "warm"] for mood in IDLE_MOODS}},
        "anchors": sorted(("neutral", "warm", *IDLE_MOODS)),
        "clips": [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o644)
    return bank_path, manifest_path


def _write_voice_ref_json(
    out_path: Path,
    *,
    entity: str,
    transcript: str,
    codes: list[list[int]],
    registers: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Write a Glitter-native `<entity>_voice_ref.json` directly from Drama 3's 10-codebook tokens."""
    num_frames = len(codes[0]) if codes and isinstance(codes[0], list) else 0
    payload: dict[str, Any] = {
        "entity": entity,
        "transcript": transcript,
        "sample_rate": 44100,
        "num_frames": num_frames,
        "codes": codes,
    }
    if registers:
        reg_map: dict[str, Any] = {}
        for rname, rinfo in registers.items():
            rcodes = rinfo.get("codes")
            if rcodes and isinstance(rcodes, list) and len(rcodes) == 10 and rcodes[0]:
                reg_map[rname] = {
                    "transcript": str(rinfo.get("text") or rinfo.get("transcript") or transcript),
                    "sample_rate": 44100,
                    "num_frames": len(rcodes[0]),
                    "codes": rcodes,
                }
        if reg_map:
            payload["registers"] = reg_map
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(out_path, 0o644)
    return out_path


def _engine_visible_path(host_path: Path, host_banks_dir: Path) -> str:
    """Map host `banks_dir` to container-visible `SPARKLIVE_ENGINE_BANKS_DIR` when Glitter runs in Docker."""
    eng_dir = os.environ.get("SPARKLIVE_ENGINE_BANKS_DIR", "").strip()
    if not eng_dir:
        return str(host_path)
    try:
        rel = host_path.resolve().relative_to(host_banks_dir.resolve())
        return str(Path(eng_dir) / rel)
    except Exception:
        return str(host_path)


def _bank_files(banks_dir: Path, slug: str) -> tuple[Path, Path]:
    return banks_dir / f"{slug}_wander_bank.safetensors", banks_dir / f"{slug}_wander_manifest.json"


STUDIO_TIERS = ("minimal", "core")  # what the studio builds: a pack of any other tier was made by hand


def _studio_bank_manifest(banks_dir: Path, slug: str) -> dict[str, Any] | None:
    """The manifest of a bank the studio built, and so may change. A hand-made pack's bank is never
    written here: its clips were compiled with the pack."""
    bank_path, manifest_path = _bank_files(banks_dir, slug)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if manifest.get("pack_tier") in STUDIO_TIERS and bank_path.is_file() else None


def bank_takes_clips(banks_dir: Path, slug: str) -> bool:
    """Whether the studio built this avatar's bank, and so may add filmed clips to it."""
    return _studio_bank_manifest(banks_dir, slug) is not None


def bank_clip_ids(banks_dir: Path, slug: str) -> set[str]:
    """The clips in a bank the studio built: the ones it may take out again."""
    return {str(c.get("id")) for c in (_studio_bank_manifest(banks_dir, slug) or {}).get("clips") or []}


def _save_bank(banks_dir: Path, slug: str, tensors: dict[str, Any], manifest: dict[str, Any], clips: dict[str, Any]) -> None:
    """Write a bank that holds these clips and no others, and the manifest that names them."""
    bank_path, manifest_path = _bank_files(banks_dir, slug)
    _write_safetensors(bank_path, {n: t for n, t in tensors.items() if not n.startswith("clip.") or n[5:] in clips})
    manifest["clips"] = list(clips.values())
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")  # swapped in whole, like the bank
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)


def remove_bank_clip(banks_dir: Path, slug: str, cid: str) -> bool:
    """Take a clip out of a studio-built avatar's bank. False when the bank holds no such clip, or
    is not the studio's to change."""
    manifest = _studio_bank_manifest(banks_dir, slug)
    clips = {c["id"]: c for c in (manifest or {}).get("clips") or []}
    if manifest is None or clips.pop(cid, None) is None:
        return False
    _save_bank(banks_dir, slug, _read_safetensors(_bank_files(banks_dir, slug)[0]), manifest, clips)
    return True


def add_bank_clip(
    banks_dir: Path, slug: str, spec: dict[str, Any], dtype: str, shape: list[int], latents: bytes
) -> None:
    """Put a filmed clip into a studio-built avatar's bank as latents, the form a hand-made pack
    keeps its clips in. Idle, gesture and speech then come out of one decoder, so one hands off to
    the next without a seam.

    An avatar rests on its base idles, which stay near the portrait, so the engine may leave one
    part-way for a gesture or a change of mood. Every other idle is an accent (`is_base_idle`
    false), which the engine brings in now and then, and a mood's own as the mood arrives. An
    accent is a performance, which the engine plays to its end, where it comes home."""
    bank_path, manifest_path = _bank_files(banks_dir, slug)
    tensors = _read_safetensors(bank_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cid, one_shot = str(spec["id"]), bool(spec["one_shot"])
    rest = not one_shot and bool(spec.get("is_base_idle"))
    chunks = shape[1] // 5  # the engine plays whole chunks: five latents, 24 frames
    clips = {c["id"]: c for c in manifest.get("clips") or []}
    clips[cid] = {
        "id": cid,
        "mood": cid if one_shot else str(spec.get("mood") or "warm"),  # a gesture is asked for by its own name
        "one_shot": one_shot,
        "is_base_idle": rest,
        "bookended": True,
        "anchor_mood": "neutral",
        **({} if one_shot or rest else {"playback_style": "performance"}),
        "duration_secs": chunks * 24 / 25,
        "num_frames_25fps": chunks * 24,
        "num_latents": shape[1],
        "num_chunks": chunks,
    }
    tensors[f"clip.{cid}"] = (dtype, shape, latents)
    manifest["pack_tier"] = "core"
    _save_bank(banks_dir, slug, tensors, manifest, clips)


def register_avatar_live(base: str, slug: str, banks_dir: Path, *, switch_to: bool) -> dict[str, Any] | None:
    """Put a built avatar's face and voice on the running engine: at the end of a build, and again
    whenever the engine has restarted and forgotten it. None when nothing is built for the slug."""
    paths = {
        key: _engine_visible_path(banks_dir / f"{slug}{suffix}", banks_dir) if (banks_dir / f"{slug}{suffix}").is_file() else ""
        for key, suffix in (
            ("voice_ref_path", "_voice_ref.json"),
            ("bank_path", "_wander_bank.safetensors"),
            ("manifest_path", "_wander_manifest.json"),
        )
    }
    if not (paths["bank_path"] or paths["voice_ref_path"]):
        return None
    return _http_json(f"{base}/v1/live/register_entity", {"entity": slug, **paths, "switch_to": switch_to}, timeout=60.0)


def register_forgotten_avatars(base: str, avatars: list[dict[str, Any]], banks_dir: Path) -> None:
    """Tell the engine of the finished avatars built or installed here that it does not know (a bank
    with no avatar folder is somebody's own, and theirs to load). An engine that has just
    started knows only its bundle's, and the page lists who the engine can show: without this a new
    install opens with no starter avatar, and a restart loses every avatar built here."""
    try:
        known = _http_json(f"{base}/health", timeout=3.0).get("available_entities") or []
        for avatar in avatars:
            if avatar["compiled"] and avatar["pack_dir"] and avatar["slug"] not in known:
                register_avatar_live(base, avatar["slug"], banks_dir, switch_to=False)
    except Exception:
        pass  # the engine is still starting: the page asks again


def _synth_drama3_with_codes(
    base_url: str, payload: dict[str, Any], *, timeout: float = 120.0
) -> tuple[bytes, list[list[int]] | None]:
    """Call Glitter `/v1/audio/speech` requesting both WAV + 10-codebook tokens (falls back to raw WAV)."""
    req_payload = dict(payload)
    req_payload["response_format"] = "json"
    req_payload["return_codes"] = True
    req = urllib.request.Request(
        f"{base_url}/v1/audio/speech",
        data=json.dumps(req_payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raw = resp.read()
    if "application/json" in ctype or raw.lstrip().startswith(b"{"):
        data = json.loads(raw.decode("utf-8"))
        wav_bytes = base64.b64decode(data["wav_b64"]) if data.get("wav_b64") else b""
        codes = data.get("codes") if isinstance(data.get("codes"), list) else None
        return wav_bytes, codes
    return raw, None


# Whose voice suits a face: the cue that asks Drama 3 for it (a direction, never spoken) and the
# speaking pitch in Hz that confirms it. Left to itself Drama 3 gives a woman's voice most of the time.
VOICE_KINDS: dict[str, tuple[str, float, float]] = {
    "man": ("[deep male voice]", 0.0, 155.0),
    "woman": ("[female voice]", 165.0, 1000.0),
}


def voice_kind_for_portrait(glitter_url: str, portrait: bytes) -> str:
    """Ask the engine whose voice fits a portrait: a `VOICE_KINDS` key, or "" when it cannot tell."""
    mime = "jpeg" if portrait[:2] == b"\xff\xd8" else "webp" if portrait[8:12] == b"WEBP" else "png"
    try:
        res = _http_json(
            f"{glitter_url.rstrip('/')}/v1/systemone",
            {
                "state": "A portrait of a character who needs a speaking voice.",
                "images": [f"data:image/{mime};base64,{base64.b64encode(portrait).decode('ascii')}"],
                "questions": {
                    "voice": {
                        "type": "choice",
                        "instructions": "Whose voice fits the character in the image?",
                        "criteria": {
                            "man": "a man's voice",
                            "woman": "a woman's voice",
                            "unclear": "cannot tell, or not a person",
                        },
                    }
                },
            },
            timeout=30.0,
        )
        answer = res["answers"]["voice"]
        return answer["choice"] if answer["choice"] in VOICE_KINDS and answer["confidence"] >= 0.8 else ""
    except Exception:
        return ""


def _level_recording(wav_bytes: bytes) -> bytes:
    """A recording without the dead air around it, at the level a rolled voice speaks at: a voice is
    cloned with its loudness and its pauses. Refused when it is far too long or holds too little
    voice. Anything but a 16-bit mono WAV is returned as it came, for the engine to judge."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate, frames = wf.getframerate(), wf.getnframes()
            mono16 = wf.getnchannels() == 1 and wf.getsampwidth() == 2
            too_long = frames > rate * 60  # no line read aloud is: and it bounds the work below
            pcm = array.array("h", wf.readframes(frames) if mono16 and not too_long else b"")
    except (wave.Error, EOFError):
        return wav_bytes
    if too_long:
        raise ValueError("That recording is too long. Read one line aloud: under half a minute.")
    if not mono16:
        return wav_bytes
    if sys.byteorder == "big":
        pcm.byteswap()
    # Loudness in 20 ms windows. Speech is judged against its own level (most windows of a read line
    # are speech), never against the loudest sample: one click must not make the voice look like silence.
    win = max(1, rate // 50)
    loud = [math.sqrt(sum(v * v for v in pcm[i : i + win]) / win) for i in range(0, len(pcm) - win + 1, win)]
    level = sorted(loud)[len(loud) * 9 // 10] if loud else 0.0
    voiced = [v > level * 0.1 for v in loud] if level > 0 else []
    # Voice starts and ends where five windows in a row are above the floor: a click is one or two.
    runs = [i for i in range(len(voiced) - 4) if all(voiced[i : i + 5])]
    if not runs or sum(voiced) * win < rate * 3:
        raise ValueError(
            "There are under three seconds of voice in that recording. "
            "Read the whole line aloud, close to the microphone."
        )
    margin = int(rate * 0.15)
    pcm = pcm[max(0, runs[0] * win - margin) : (runs[-1] + 5) * win + margin]
    rms = math.sqrt(sum(v * v for v in pcm) / len(pcm))
    top = 0.88 * 32768
    peaks = sorted(map(abs, pcm[::4]))
    peak = peaks[-max(1, len(peaks) // 1000)]  # where the voice peaks, not a stray click
    gain = min(10 ** (-22 / 20) * 32768 / rms, top / max(1, peak))
    pcm = array.array("h", (int(max(-top, min(top, v * gain))) for v in pcm))
    if sys.byteorder == "big":
        pcm.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return out.getvalue()


def encode_voice(base_url: str, wav_bytes: bytes) -> list[list[int]]:
    """The codes of a recorded voice, from the engine's audio encoder: what a rolled voice comes with.
    A recording the encoder will not take is a `ValueError`; an engine that fails is a `RuntimeError`."""
    req = urllib.request.Request(
        f"{base_url}/v1/audio/encode", data=wav_bytes, headers={"Content-Type": "audio/wav"}, method="POST"
    )
    failed = "The recording could not be made into a voice"
    try:
        # The encoder waits its turn behind whatever the engine is filming.
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            codes = json.loads(resp.read()).get("codes")
    except urllib.error.HTTPError as exc:
        if exc.code == 501:
            raise ValueError(
                "This box cannot turn a recording into a voice: that takes the voice model's audio "
                "encoder, which the installed voice pack does not carry. Pick one of the rolled voices."
            ) from exc
        try:
            why = str(json.loads(exc.read()).get("error") or exc)
        except ValueError:
            why = str(exc)
        raise (ValueError if exc.code < 500 else RuntimeError)(f"{failed}: {why}") from exc
    except (OSError, ValueError) as exc:  # no answer in time, no engine there, or not JSON
        raise RuntimeError(
            f"{failed}: the engine did not answer. It may be busy filming another avatar: try again in a few minutes."
        ) from exc
    if not (isinstance(codes, list) and len(codes) == 10 and codes[0]):
        raise RuntimeError(f"{failed}: the engine answered without its codes.")
    return codes


def _levelled(
    base_url: str, wav_bytes: bytes, codes: list[list[int]] | None
) -> tuple[bytes, list[list[int]] | None]:
    """A voice clip at the level every clip is kept at, with the codes of what it now sounds like: a
    voice is cloned with its loudness, so clips at different levels make an avatar louder and
    quieter as it changes mood. The clip comes back as it was given where it cannot be levelled or
    the engine has no audio encoder to give the levelled clip its codes."""
    try:
        level = _level_recording(wav_bytes)
        return level, encode_voice(base_url, level)
    except (ValueError, RuntimeError):
        return wav_bytes, codes


def _hears(base_url: str, wav_bytes: bytes) -> dict[str, Any]:
    """What the engine's listener makes of a take: its words (`text`) and how they were said
    (`f0_median_hz`, `f0_range_st`, `words_per_sec`, …). Empty when it cannot listen."""
    req = urllib.request.Request(
        f"{base_url}/v1/audio/transcriptions", data=wav_bytes, headers={"Content-Type": "audio/wav"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            heard = json.loads(resp.read())
        return {**heard["prosody"], "text": str(heard.get("text") or "")}
    except Exception:
        return {}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", re.sub(r"\[[^\]]*\]", " ", text.lower()))


def _said(script: str, heard: str) -> float:
    """How much of a script was heard in a take, 0 to 1. Cues are directions and do not count."""
    want, got = _words(script), _words(heard)
    same = difflib.SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks()
    return sum(block.size for block in same) / len(want) if want else 1.0


def _measure(base_url: str, wav_bytes: bytes, script: str) -> dict[str, float]:
    """A take in the numbers `_fit` judges it by. What cannot be told is 0."""
    try:
        dur_s, rms_db = _wav_stats(wav_bytes)
    except (wave.Error, EOFError, struct.error):  # a voice someone uploaded need not be a PCM WAV
        dur_s, rms_db = 0.0, 0.0
    heard = _hears(base_url, wav_bytes)
    return {
        "dur": dur_s,
        "rms": rms_db,
        "pitch": float(heard.get("f0_median_hz") or 0.0),
        "range": float(heard.get("f0_range_st") or 0.0),
        "pace": float(heard.get("words_per_sec") or 0.0),
        "said": _said(script, heard["text"]) if heard else 1.0,
    }


def _fit(take: dict[str, float], main: dict[str, float], *, lift: float = 0.0) -> float:
    """How well a take serves as a voice reference; higher is better. A lively pitch counts for it.
    Against it count sounding like someone else, a pace or loudness unlike the main voice's (the
    avatar changes reference from sentence to sentence, and would lurch), a length that holds a
    voice badly, and lost words. `lift`: semitones above the main voice where this mood sits."""
    score = min(take["range"], 14.0)  # past lively, a wider range is only an odd take
    if take["pitch"] and main["pitch"]:
        score -= 2.0 * max(0.0, abs(12.0 * math.log2(take["pitch"] / main["pitch"]) - lift) - 2.0)
    if take["pace"] and main["pace"]:
        score -= 40.0 * max(0.0, abs(take["pace"] / main["pace"] - 1.0) - 0.20)
    if main["dur"]:
        score -= max(0.0, abs(take["rms"] - main["rms"]) - 2.0)
    if not 6.0 <= take["dur"] <= 11.8:
        score -= 10.0
    if take["said"] < 0.85:
        score -= 20.0
    return score


def _new_seed() -> int:
    return random.SystemRandom().randint(1, 2_147_483_646)


def reread_main_voice(
    glitter_url: str, entity_slug: str, first_wav: bytes, *, takes: int = MAIN_VOICE_TAKES
) -> tuple[bytes, list[list[int]]] | None:
    """A rolled voice's main line, spoken again in that voice: the best of `takes`, with its codes.

    The first sample of a voice is the model inventing a speaker while it reads, and it is often a
    stiff read. Every mood is a take in that voice, so the stiffness went into all of them and the
    avatar performed every line it spoke. A line spoken again by the voice it now has comes out
    as speech. `entity_slug` is registered with the first sample. None when no take said the line.
    """
    base = glitter_url.rstrip("/")
    # The same voice by its pitch. A take is not held to the first sample's pace, which is part of
    # what a stiff read gets wrong, nor to its level, which is set afterwards.
    first = {"pitch": float(_hears(base, first_wav).get("f0_median_hz") or 0.0), "pace": 0.0, "dur": 0.0, "rms": 0.0}
    best: tuple[float, bytes, list[list[int]]] | None = None
    for _take in range(max(1, takes)):
        try:
            cand, codes = _synth_drama3_with_codes(
                base,
                {
                    "input": DEFAULT_VOICE_SEED_TEXT,
                    "voice": entity_slug,
                    "temperature": 1.00,
                    "top_p": 0.90,
                    "top_k": 30,
                    "tower_temperature": 1.00,
                    "tower_top_p": 0.90,
                    "cfg_gamma": 1.0,
                    "seed": _new_seed(),
                },
                timeout=120.0,
            )
        except Exception:
            continue
        judged = _measure(base, cand, DEFAULT_VOICE_SEED_TEXT)
        if not codes or judged["dur"] < 2.0 or judged["rms"] < -40.0 or judged["said"] < 0.85:
            continue  # silence, or not the line: not a take
        score = _fit(judged, first)
        if best is None or score > best[0]:
            best = (score, cand, codes)
    return best[1:] if best else None


def roll_voice_seed(
    glitter_url: str,
    out_wav: Path,
    *,
    seed_text: str = DEFAULT_VOICE_SEED_TEXT,
    cue: str = "",
    voice_hint: str = "__unconditioned__",
    seed: int = 0,
    temperature: float = 1.02,
    kind: str = "",
    takes: int = 1,
) -> dict[str, Any]:
    """Synthesize a brand-new 44.1 kHz voice seed WAV + exact Fish DAC codes via Glitter Drama 3.

    `kind` (a `VOICE_KINDS` key) asks for a voice that suits the face, and rolls again when the pitch
    of what came back says otherwise. `cue` directs the delivery. Someone choosing by ear wants one
    take; a build with nobody listening asks for several (`takes`) and keeps the one `_fit` rates best.
    """
    base = glitter_url.rstrip("/")
    kind_cue, pitch_lo, pitch_hi = VOICE_KINDS.get(kind, ("", 0.0, 0.0))
    takes = max(1, takes)
    best: tuple[bool, float] | None = None
    suited = 0
    for attempt in range(takes + (3 if kind_cue else 0)):
        take_seed = int(seed) if int(seed or 0) > 0 and not attempt else _new_seed()
        try:
            take_wav, take_codes = _synth_drama3_with_codes(
                base,
                {
                    "input": " ".join(part for part in (kind_cue, cue, seed_text) if part),
                    "voice": voice_hint,
                    "temperature": temperature,
                    "top_p": 0.90,
                    "top_k": 30,
                    "seed": take_seed,
                },
                timeout=120.0,
            )
        except Exception:
            if best is None:
                raise  # the engine is not speaking at all
            continue  # one failed take does not lose the ones already made
        judged = _measure(base, take_wav, seed_text) if kind_cue or takes > 1 else None
        suits = not (kind_cue and judged["pitch"]) or pitch_lo <= judged["pitch"] <= pitch_hi
        rated = (suits, _fit(judged, judged) if judged else 0.0)
        if best is None or rated > best:
            best, wav_bytes, codes, eff_seed = rated, take_wav, take_codes, take_seed
        suited += suits
        if suited >= takes:
            break
    dur_s, rms_db = _wav_stats(wav_bytes)
    if dur_s < 1.5 or rms_db < -48.0:
        raise RuntimeError(f"Generated voice seed failed acoustic check (dur={dur_s:.2f}s, rms={rms_db:.1f}dB)")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_wav.write_bytes(wav_bytes)
    return {
        "ok": True,
        "path": str(out_wav),
        "bytes": len(wav_bytes),
        "duration_s": round(dur_s, 2),
        "rms_db": round(rms_db, 1),
        "seed": eff_seed,
        "text": seed_text,
        "codes": codes,
    }


def mint_expressive_voice_registers(
    glitter_url: str,
    entity_slug: str,
    seed_wav: Path,
    seed_text: str,
    out_dir: Path,
    *,
    seed_codes: list[list[int]] | None = None,
    on_register_done: Callable[[str, int, int], None] | None = None,
    takes: int = REGISTER_TAKES,
) -> dict[str, Any]:
    """Give a registered seed voice its moods (`REGISTER_SCRIPTS`; the seed itself is `warm`).

    Each mood is spoken `takes` times in the seed's voice and the take `_fit` rates best against the
    seed is kept, levelled (`_levelled`), as a WAV and as its codebook tokens.
    """
    base = glitter_url.rstrip("/")
    out_dir.mkdir(parents=True, exist_ok=True)
    registers: dict[str, dict[str, Any]] = {
        "warm": {
            "wav": str(seed_wav.resolve()),
            "text": seed_text,
            "source": "seed",
            **({"codes": seed_codes} if seed_codes else {}),
        }
    }
    warnings: list[str] = []
    main = _measure(base, seed_wav.read_bytes() if seed_wav.is_file() else b"", seed_text)

    for done, (reg_name, spec) in enumerate(REGISTER_SCRIPTS.items(), 1):
        best: tuple[float, bytes, list[list[int]] | None, dict[str, float]] | None = None
        for _take in range(takes):
            try:
                cand, codes = _synth_drama3_with_codes(
                    base,
                    {
                        "input": f"{spec['cue']} {spec['text']}".strip(),
                        "voice": entity_slug,
                        "temperature": spec["temperature"],
                        "top_p": spec["top_p"],
                        "top_k": spec["top_k"],
                        "tower_temperature": 1.00,
                        "tower_top_p": 0.90,
                        "cfg_gamma": 1.0,
                        "seed": _new_seed(),
                    },
                    timeout=120.0,
                )
            except Exception as exc:
                warnings.append(f"register '{reg_name}' synth error: {exc}")
                continue
            judged = _measure(base, cand, spec["text"])
            if judged["dur"] < 2.0 or judged["rms"] < -40.0:
                continue  # silence, or nearly: not a take
            score = _fit(judged, main, lift=spec.get("lift", 0.0))
            if best is None or score > best[0]:
                best = (score, cand, codes, judged)
        if best is not None:
            score, best_wav, best_codes, judged = best
            best_wav, best_codes = _levelled(base, best_wav, best_codes)
            dur_s, rms_db = _wav_stats(best_wav)
            reg_wav = out_dir / f"{reg_name}.wav"
            reg_wav.write_bytes(best_wav)
            entry: dict[str, Any] = {
                "wav": str(reg_wav.resolve()),
                "text": spec["text"],
                "duration_s": round(dur_s, 2),
                "rms_db": round(rms_db, 1),
                "pitch_range_st": round(judged["range"], 1),
                "pace_wps": round(judged["pace"], 2),
                "fit": round(score, 1),
                "takes": takes,
                "source": "drama3-1st-gen",
            }
            if best_codes:
                entry["codes"] = best_codes
            registers[reg_name] = entry
        else:
            warnings.append(f"register '{reg_name}' fell back to seed")
            registers[reg_name] = dict(registers["warm"])
        if on_register_done is not None:
            try:
                on_register_done(reg_name, done, len(REGISTER_SCRIPTS))
            except Exception:
                pass

    manifest_path = out_dir / "registers.json"
    # Keep on-disk registers.json compact (metadata + WAV paths; codes live in `<slug>_voice_ref.json`)
    disk_regs = {k: {fk: fv for fk, fv in v.items() if fk != "codes"} for k, v in registers.items()}
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entity": entity_slug,
                "minted_at": datetime.now(timezone.utc).isoformat(),
                "registers": disk_regs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "manifest": str(manifest_path), "registers": registers, "warnings": warnings}


def _engine_visible_avatar_path(host_path: Path, host_packs_root: Path | None = None) -> str:
    """Map host `packs_root` to container-visible `SPARKLIVE_ENGINE_AVATARS_DIR` when Glitter runs in Docker."""
    eng_dir = os.environ.get("SPARKLIVE_ENGINE_AVATARS_DIR", "").strip()
    if not eng_dir or host_packs_root is None:
        return str(host_path)
    try:
        rel = host_path.resolve().relative_to(host_packs_root.resolve())
        return str(Path(eng_dir) / rel)
    except Exception:
        return str(host_path)


def generate_local_motion_clips(
    glitter_url: str,
    home_png: Path,
    clips_dir: Path,
    *,
    slug: str = "",
    wan_pack_path: str = "",
    clip_ids: list[str] | None = None,
    tier: str = "core",
    packs_root: Path | None = None,
    banks_dir: Path | None = None,
    on_clip_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Synthesize bookended idle/emotion/gesture clips locally via resident LTX-2.5 (or `wan_motion` fallback)."""
    base = glitter_url.rstrip("/")
    health = _http_json(f"{base}/health", timeout=10.0)
    caps = health.get("capabilities") or {}

    if caps.get("motion_forge") or caps.get("ltx_video"):
        from .motions import STANDARD_MOTION_CATALOG, MotionForgeManager, canon_motion_id

        eff_slug = slugify_avatar(slug or home_png.parent.parent.name.removesuffix("-avatar"))
        eff_packs = (packs_root or home_png.parent.parent.parent).resolve()
        eff_banks = (banks_dir or (eff_packs.parent / "banks")).resolve()
        mgr = MotionForgeManager(engine_url=base, packs_root=eff_packs, banks_dir=eff_banks)
        want_ids = {canon_motion_id(c) for c in (clip_ids or [])} if clip_ids else None
        selected_ltx = [
            dict(s)
            for s in STANDARD_MOTION_CATALOG
            if (want_ids is not None and canon_motion_id(s["id"]) in want_ids)
            or (want_ids is None and (tier != "core" or s.get("tier") == "core"))
        ]
        clips_dir.mkdir(parents=True, exist_ok=True)
        generated_ltx: dict[str, str] = {}
        forged: list[dict[str, Any]] = []
        for idx, spec in enumerate(selected_ltx):
            cid = spec["id"]
            if on_clip_event is not None:
                on_clip_event(
                    {
                        "type": "clip_start",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "index": idx,
                        "total": len(selected_ltx),
                    }
                )
            try:
                res = mgr.forge_single_motion_sync(eff_slug, spec, engine="ltx25")
            except Exception as exc:  # no take passed: the pack goes without this clip, the rest are still filmed
                res = {"ok": False, "error": str(exc)}
            forged.append(res)
            mp4_p = res.get("mp4_path") or ""
            if mp4_p and Path(mp4_p).is_file():
                generated_ltx[cid] = str(mp4_p)
            elif res.get("ok"):
                generated_ltx[cid] = str(res.get("disk_path") or cid)
            if on_clip_event is not None:
                on_clip_event(
                    {
                        "type": "clip_done",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "index": idx,
                        "total": len(selected_ltx),
                        "ok": cid in generated_ltx,
                        "bytes": int(res.get("bytes") or 0),
                    }
                )
        mgr._show_new_bank(eff_slug, forged)
        return {"ok": True, "engine": "ltx25", "clips": generated_ltx}

    loaded_by_us = False
    loaded_id = 0
    if not caps.get("video_gen"):
        pack_path = wan_pack_path or os.environ.get("SPARKLIVE_WAN_PACK", "")
        if not pack_path:
            raise RuntimeError(
                "No video_gen Sparkle loaded (ltx25 or wan_motion). Load ltx25 or wan-motion.sparkle to generate motion clips."
            )
        lres = _http_json(f"{base}/v1/sparkles/load", {"pack_path": pack_path}, timeout=180.0)
        loaded_by_us = True
        loaded_id = int(lres.get("id", 0))

    selected = [s for s in MOTION_CLIP_SPECS if not clip_ids or s["id"] in clip_ids]
    if not selected:
        selected = list(MOTION_CLIP_SPECS)

    clips_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    eng_img = _engine_visible_avatar_path(home_png, packs_root)
    try:
        for idx, spec in enumerate(selected):
            cid = spec["id"]
            out_mp4 = clips_dir / f"{cid}.mp4"
            eng_out = _engine_visible_avatar_path(out_mp4, packs_root)
            if on_clip_event is not None:
                on_clip_event(
                    {
                        "type": "clip_start",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "index": idx,
                        "total": len(selected),
                    }
                )
            res = _http_json(
                f"{base}/v1/videos/generations",
                {
                    "engine": "wan_motion",
                    "image_path": eng_img,
                    "first_frame_path": eng_img,
                    "last_frame_path": eng_img,
                    "output_path": eng_out,
                    "prompt": spec["prompt"],
                    "fps": 25,
                    "duration_secs": 5,
                    "size": 720,
                },
                timeout=600.0,
            )
            if out_mp4.is_file():
                generated[cid] = str(out_mp4)
            elif res.get("b64_mp4"):
                out_mp4.write_bytes(base64.b64decode(res["b64_mp4"]))
                generated[cid] = str(out_mp4)
            if on_clip_event is not None:
                on_clip_event(
                    {
                        "type": "clip_done",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "index": idx,
                        "total": len(selected),
                        "ok": cid in generated,
                        "bytes": out_mp4.stat().st_size if out_mp4.is_file() else 0,
                    }
                )
        return {"ok": True, "clips": generated}
    finally:
        if loaded_by_us and loaded_id > 0:
            try:
                _http_json(f"{base}/v1/sparkles/unload", {"id": loaded_id}, timeout=30.0)
            except Exception:
                pass


@dataclass
class AvatarBuildResult:
    name: str
    slug: str
    pack_dir: str
    banks_dir: str
    pack_tier: str
    voice_registers: list[str] = field(default_factory=list)
    compiled: bool = False
    registered_live: bool = False
    activated: bool = False
    warnings: list[str] = field(default_factory=list)


def build_avatar_pack(
    *,
    name: str,
    packs_root: Path,
    banks_dir: Path,
    glitter_url: str = "http://127.0.0.1:8791",
    portrait_bytes: bytes | None = None,
    portrait_prompt: str = "",
    voice_wav_bytes: bytes | None = None,
    voice_ref_text: str = "",
    voice_codes: list[list[int]] | None = None,
    flux2_pack_path: str = "",
    wan_pack_path: str = "",
    mint_registers: bool = True,
    generate_motion: bool = False,
    compile_bank: bool = True,
    register_live: bool = True,
    activate: bool = False,
    on_progress: Callable[[str, str, int], None] | None = None,
) -> AvatarBuildResult:
    """Create a complete SparkLive Avatar Pack from scratch, compile it natively via Glitter, and hot-register it live."""
    def _emit(stage: str, label: str, pct: int) -> None:
        if on_progress is not None:
            try:
                on_progress(stage, label, pct)
            except Exception:
                pass

    errs = validate_avatar_request(name, portrait_prompt=portrait_prompt)
    if errs:
        raise ValueError(" | ".join(errs))

    effective_codes: list[list[int]] | None = (
        voice_codes if (isinstance(voice_codes, list) and len(voice_codes) == 10 and voice_codes[0]) else None
    )
    base = glitter_url.rstrip("/")
    effective_ref_text = voice_ref_text.strip() or DEFAULT_VOICE_SEED_TEXT
    recorded = bool(voice_wav_bytes) and effective_codes is None  # someone's own voice, not a rolled one
    if recorded and compile_bank:
        # A recording becomes a voice before anything is written: an avatar with no voice of its own
        # would speak in a different voice every line.
        voice_wav_bytes = _level_recording(voice_wav_bytes)
        effective_codes = encode_voice(base, voice_wav_bytes)
        # A voice is cloned from a recording and its words together: keep the words that were said.
        heard = _hears(base, voice_wav_bytes).get("text", "")
        if heard and _said(effective_ref_text, heard) < 0.8:
            effective_ref_text = heard

    slug = slugify_avatar(name)
    _emit("prepare", f"Preparing {name.strip()} avatar pack…", 8)
    pack_dir = (packs_root / f"{slug}-avatar").resolve()
    banks_dir = banks_dir.resolve()
    (pack_dir / "identity").mkdir(parents=True, exist_ok=True)
    (pack_dir / "voice").mkdir(parents=True, exist_ok=True)
    banks_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    # 1. Portrait (`identity/home.png`)
    home_png = pack_dir / "identity" / "home.png"
    if portrait_bytes:
        home_png.write_bytes(portrait_bytes)
    elif portrait_prompt.strip():
        generate_portrait(glitter_url, portrait_prompt, home_png, flux2_pack_path=flux2_pack_path)
    elif not home_png.is_file():
        raise ValueError("Provide either a portrait image upload or a portrait_prompt.")

    # 2. Seed Voice (`voice/reference.wav` + exact Fish DAC `codes` when rolled via Drama 3)
    ref_wav = pack_dir / "voice" / "reference.wav"
    if voice_wav_bytes:
        ref_wav.write_bytes(voice_wav_bytes)
    elif not ref_wav.is_file():
        rolled = roll_voice_seed(
            glitter_url,
            ref_wav,
            seed_text=effective_ref_text,
            kind=voice_kind_for_portrait(glitter_url, home_png.read_bytes()),
            takes=3,  # nobody is listening to choose one
        )
        effective_ref_text = str(rolled.get("text") or effective_ref_text)
        if isinstance(rolled.get("codes"), list) and len(rolled["codes"]) == 10:
            effective_codes = rolled["codes"]

    # 3. Initialize tier (`core` upgrade runs after live registration so LTX-2.5 hot-registers `.glitclip` live!)
    pack_tier = "minimal"

    # 4. Write clean v2 `manifest.json` compatible with both native Glitter compilation and `compile_entity_pack.py`
    pack_meta = {
        "schema_version": 2,
        "entityId": slug,
        "displayName": name.strip(),
        "name": name.strip(),
        "slug": slug,
        "pack_tier": pack_tier,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "home": "identity/home.png",
        "framing": {"faceCrop": [0.0, 0.0, 1.0, 1.0]},
        "voice": {
            "refAudio": "voice/reference.wav",
            "refText": effective_ref_text,
        },
        "portraitPrompt": portrait_prompt.strip(),
    }
    (pack_dir / "manifest.json").write_text(json.dumps(pack_meta, indent=2) + "\n", encoding="utf-8")

    # 5. Compile wander bank + voice_ref.json
    #    Prefer zero-PyTorch native compilation via Glitter `/v1/live/encode_anchor` + Drama 3 `codes`!
    compiled = False
    bank_file = banks_dir / f"{slug}_wander_bank.safetensors"
    manifest_file = banks_dir / f"{slug}_wander_manifest.json"
    voice_ref_file = banks_dir / f"{slug}_voice_ref.json"
    compiler = _COMPILER

    if compile_bank:
        native_bank_ok = False
        if pack_tier == "minimal":
            _emit("anchor", "Encoding neural face anchor (LTX-VAE)…", 22)
            try:
                compile_minimal_bank_via_glitter(
                    base, slug, name.strip(), home_png, banks_dir, voice_ref_file=voice_ref_file.name
                )
                native_bank_ok = True
                for old in (pack_dir / "clips").glob("*.mp4"):
                    old.unlink()  # filmed for the bank this one replaces, which holds none of them
            except Exception as exc:
                warnings.append(f"native encode_anchor fallback: {exc}")

        native_voice_ok = False
        if effective_codes is not None:
            _write_voice_ref_json(
                voice_ref_file,
                entity=slug,
                transcript=effective_ref_text,
                codes=effective_codes,
            )
            native_voice_ok = True

        if native_bank_ok and native_voice_ok:
            compiled = True
        elif compiler.is_file():
            cmd = [
                sys.executable,
                str(compiler),
                "--pack",
                str(pack_dir),
                "--entity",
                slug,
                "--out-dir",
                str(banks_dir),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode == 0:
                compiled = True
            else:
                if native_bank_ok or native_voice_ok:
                    compiled = bank_file.is_file() and voice_ref_file.is_file()
                warnings.append(f"compile_entity_pack failed: {(proc.stderr or proc.stdout).strip()[-240:]}")
        else:
            compiled = bank_file.is_file() and voice_ref_file.is_file()

    # A voice with no face is not an avatar: never register or activate one on the live stage.
    if compile_bank and register_live and not bank_file.is_file():
        raise RuntimeError(
            "The engine could not encode this face, so the avatar was not registered. "
            + (warnings[0][:200] if warnings else "")
        )

    # 6. Hot-register with running Glitter engine (zero restart!)
    registered_live = False
    activated_live = False
    if register_live and (bank_file.is_file() or voice_ref_file.is_file()):
        _emit("register", "Registering avatar with Glitter live engine…", 36)
        try:
            reg_res = register_avatar_live(base, slug, banks_dir, switch_to=False if mint_registers else activate) or {}
            registered_live = bool(reg_res.get("ok"))
            if not mint_registers and activate and registered_live:
                activated_live = True
        except Exception as exc:
            warnings.append(f"live register skipped: {exc}")

    # 6b. A rolled voice reads its main line again, in the voice it now has (see `reread_main_voice`),
    #     and that take, at the level every clip is kept at, is the voice the moods are made from.
    #     A recording is someone's own voice: it stays as they said it.
    if registered_live and not recorded and effective_codes is not None:
        _emit("reread", "Giving the voice a natural read…", 39)
        first_wav = ref_wav.read_bytes()
        again = reread_main_voice(base, slug, first_wav)
        main_wav, main_codes = _levelled(base, *(again or (first_wav, effective_codes)))
        if main_codes != effective_codes:
            if again:
                effective_ref_text = pack_meta["voice"]["refText"] = DEFAULT_VOICE_SEED_TEXT
                (pack_dir / "manifest.json").write_text(json.dumps(pack_meta, indent=2) + "\n", encoding="utf-8")
            ref_wav.write_bytes(main_wav)
            effective_codes = main_codes
            _write_voice_ref_json(voice_ref_file, entity=slug, transcript=effective_ref_text, codes=effective_codes)
            try:
                register_avatar_live(base, slug, banks_dir, switch_to=False)
            except Exception as exc:
                warnings.append(f"live register of the re-read voice skipped: {exc}")

    # 7. Optional 6-register expressive voice bank minting (100% native via Drama 3 `return_codes`!)
    voice_registers = ["warm"]
    if mint_registers and registered_live:
        _emit("mint", "Minting 6 expressive emotional voice registers…", 42)
        try:
            mres = mint_expressive_voice_registers(
                base,
                slug,
                ref_wav,
                effective_ref_text,
                pack_dir / "voice" / "registers",
                seed_codes=effective_codes,
                on_register_done=lambda rn, idx, tot: _emit(
                    "mint", f"Minted '{rn}' register ({idx}/{tot})", 42 + int((idx / max(1, tot)) * 44)
                ),
            )
            regs_dict = mres.get("registers") or {}
            voice_registers = sorted(regs_dict.keys())
            warnings.extend(mres.get("warnings") or [])
            if effective_codes is not None and any(r.get("codes") for r in regs_dict.values()):
                _write_voice_ref_json(
                    voice_ref_file,
                    entity=slug,
                    transcript=effective_ref_text,
                    codes=effective_codes,
                    registers=regs_dict,
                )
            elif compile_bank and compiler.is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(compiler),
                        "--pack",
                        str(pack_dir),
                        "--entity",
                        slug,
                        "--out-dir",
                        str(banks_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
            register_avatar_live(base, slug, banks_dir, switch_to=activate)
            _emit("warm", "Warming Drama 3 prefix cache & live video…", 92)
            try:
                _http_json(f"{base}/v1/live/warm_voice_registers", {"entity": slug}, timeout=60.0)
            except Exception:
                pass
            if activate:
                activated_live = True
        except Exception as exc:
            warnings.append(f"voice register minting skipped: {exc}")
    elif activate and registered_live and not activated_live:
        _emit("activate", "Activating avatar on live stage…", 92)
        try:
            _http_json(f"{base}/v1/live/switch", {"entity": slug, "mood": "warm"}, timeout=15.0)
            activated_live = True
        except Exception as exc:
            warnings.append(f"activate skipped: {exc}")

    # 8. Optional local motion pack forging (prefers resident LTX-2.5 -> `.glitclip` + `clips/*.mp4`, falls back to Wan2.2)
    if generate_motion:
        _emit("motion", "Forging core idles & gestures with local LTX-2.5…", 94)
        try:
            mres = generate_local_motion_clips(
                base,
                home_png,
                pack_dir / "clips",
                slug=slug,
                wan_pack_path=wan_pack_path,
                packs_root=packs_root,
                banks_dir=banks_dir,
            )
            if mres.get("clips"):
                pack_tier = "core"
        except Exception as exc:
            warnings.append(f"local motion skipped: {exc}")

    _emit("done", f"{name.strip()} is live!", 100)

    return AvatarBuildResult(
        name=name.strip(),
        slug=slug,
        pack_dir=str(pack_dir),
        banks_dir=str(banks_dir),
        pack_tier=pack_tier,
        voice_registers=voice_registers,
        compiled=compiled,
        registered_live=registered_live,
        activated=activated_live,
        warnings=warnings,
    )


def filmed_clips_dir(slug: str) -> Path | None:
    """Where the engine keeps an avatar's clips as filmed, when this process can see the engine's files."""
    assets_dir = os.environ.get("SPARKLIVE_ASSETS_DIR", "").strip()
    return Path(assets_dir) / "scene_cache" / "dynamic_pack" / slug if assets_dir else None


def studio_made(pack_dir: Path, banks_dir: Path, slug: str) -> bool:
    """Whether the studio built or installed this avatar, and so may delete it or its clips: its folder
    carries its name and a studio tier, and so does its bank if it has one. A hand-made pack cannot be
    made again here, and a folder under another name is somebody's own arrangement."""
    try:
        meta = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        bool(slug)
        and pack_dir.name == f"{slug}-avatar"
        and isinstance(meta, dict)
        and meta.get("pack_tier") in STUDIO_TIERS
        and (not _bank_files(banks_dir, slug)[0].is_file() or _studio_bank_manifest(banks_dir, slug) is not None)
    )


def removed_avatars(packs_root: Path, banks_dir: Path) -> set[str]:
    """Avatars deleted here that a running engine may still hold: it cannot forget one, so until it
    restarts this box leaves them out of what it offers. One built again under the name is back."""
    try:
        removed = json.loads((packs_root / ".removed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(removed, list):
        return set()
    return {slug for slug in removed if isinstance(slug, str) and not _bank_files(banks_dir, slug)[0].is_file()}


def remove_avatar(packs_root: Path, banks_dir: Path, slug: str) -> None:
    """Delete what an avatar keeps on this box: its folder, its compiled bank and voice, and the clips
    the engine kept as filmed. Each file is named: another avatar's name may begin with this one's."""
    if not slug:
        raise ValueError("an avatar has a name")
    home = packs_root / f"{slug}-avatar"
    if home.is_symlink():
        home.unlink()  # a link to a folder kept elsewhere: the link goes, the folder is its owner's
    for folder in (home, filmed_clips_dir(slug)):
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
    for file in (*_bank_files(banks_dir, slug), banks_dir / f"{slug}_voice_ref.json"):
        file.unlink(missing_ok=True)
    removed = sorted(removed_avatars(packs_root, banks_dir) | {slug})
    tmp = packs_root / ".removed.json.tmp"
    tmp.write_text(json.dumps(removed), encoding="utf-8")
    os.replace(tmp, packs_root / ".removed.json")


def _published_checksums(pack: Path) -> dict[str, str]:
    """The checksum a published avatar lists for each of its files. The installer writes the list
    last, so a version that is still arriving has none, and neither has an avatar made here."""
    try:
        files = json.loads((pack / "sparkle.json").read_text(encoding="utf-8"))["files"]
        return {str(name): str(entry["sha256"]) for name, entry in files.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def adopt_shipped_avatars(packs_root: Path, banks_dir: Path) -> set[str]:
    """An avatar folder that arrived from elsewhere (the starter, or a copy from another box) carries its
    compiled files in `bank/` and its filmed gesture clips in `dynamic_pack/`. Put each where the engine
    reads it, unless a file of that name is already there: what was built or changed here wins.
    Only the folder's own files are taken: a link in it could point anywhere on the box.

    A published avatar lists its files' checksums, and the list last taken in is noted beside the
    avatars. When a newer version arrives and every copy here is still the file that was published,
    the copies are replaced. Returns those avatars: a running engine still holds their older files."""
    notes_file = packs_root / ".shipped.json"
    try:
        notes = json.loads(notes_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        notes = {}
    noted = dict(notes) if isinstance(notes, dict) else {}
    renewed: set[str] = set()
    for bank in packs_root.glob("*-avatar/bank"):
        pack, home = bank.parent, bank.parent.resolve()
        slug = slugify_avatar(pack.name.removesuffix("-avatar"))
        moves = [(src, banks_dir / src.name) for src in bank.glob(f"{slug}_*")]
        clips_home = filmed_clips_dir(slug)
        if clips_home:
            clips = pack / "dynamic_pack"
            moves += [(src, clips_home / src.relative_to(clips)) for src in clips.rglob("*")]
        moves = [(src, dst) for src, dst in moves if src.is_file() and home in src.resolve().parents]

        published = _published_checksums(pack)
        arrived = {src.relative_to(pack).as_posix(): dst for src, dst in moves}
        listing = {name: published[name] for name in arrived if name in published}
        replace: set[Path] = set()
        if listing and noted.get(slug) != listing:  # a version this box has not weighed yet
            was = noted[slug] if isinstance(noted.get(slug), dict) else {}
            here = {name: _sha256(arrived[name]) for name in listing if arrived[name].is_file()}
            # untouched: each copy is the file last taken in, or already the one that has arrived
            if all(checksum in (was.get(name), listing[name]) for name, checksum in here.items()):
                replace = {arrived[name] for name, checksum in here.items() if checksum != listing[name]}

        for src, dst in moves:
            if dst.exists() and dst not in replace:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            arriving = dst.with_name(f".{dst.name}.{os.getpid()}.part")  # never a half-written file under its name
            try:
                shutil.copyfile(src, arriving)
                os.replace(arriving, dst)
            finally:
                arriving.unlink(missing_ok=True)
        if replace:
            renewed.add(slug)
        if listing:
            noted[slug] = listing
    if noted != notes:
        tmp = packs_root / ".shipped.json.tmp"
        tmp.write_text(json.dumps(noted), encoding="utf-8")
        os.replace(tmp, notes_file)
    return renewed


def list_studio_avatars(packs_root: Path, banks_dir: Path) -> list[dict[str, Any]]:
    avatars: dict[str, dict[str, Any]] = {}
    if packs_root.is_dir():
        for child in sorted(packs_root.iterdir()):
            meta_file = child / "manifest.json" if (child / "manifest.json").is_file() else (child / "pack.json")
            if not child.is_dir() or not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            slug = slugify_avatar(meta.get("slug") or meta.get("name") or child.name)
            if not slug:
                continue
            reg_file = child / "voice" / "registers" / "registers.json"
            regs = ["warm"]
            if reg_file.is_file():
                try:
                    regs = sorted((json.loads(reg_file.read_text()).get("registers") or {}).keys())
                except Exception:
                    pass
            avatars[slug] = {
                "slug": slug,
                "name": str(meta.get("name") or slug),
                "pack_tier": str(meta.get("pack_tier") or "minimal"),
                "pack_dir": str(child),
                "has_portrait": (child / "identity" / "home.png").is_file(),
                "has_voice": (child / "voice" / "reference.wav").is_file(),
                "voice_registers": regs,
                "compiled": (banks_dir / f"{slug}_wander_bank.safetensors").is_file()
                and (banks_dir / f"{slug}_voice_ref.json").is_file(),
                "created_at": meta.get("created_at"),
                # one built here, or installed as a starter. A hand-made pack cannot be made again here.
                "removable": studio_made(child, banks_dir, slug),
            }
    if banks_dir.is_dir():
        for bank in sorted(banks_dir.glob("*_wander_bank.safetensors")):
            slug = bank.name[: -len("_wander_bank.safetensors")]
            if slug and slug not in avatars:
                avatars[slug] = {
                    "slug": slug,
                    "name": slug,
                    "pack_tier": "compiled",
                    "pack_dir": "",
                    "has_portrait": False,
                    "has_voice": (banks_dir / f"{slug}_voice_ref.json").is_file(),
                    "voice_registers": ["warm"],
                    "compiled": True,
                    "created_at": None,
                    "removable": False,  # somebody's own bank, with no avatar folder here
                }
    return list(avatars.values())
