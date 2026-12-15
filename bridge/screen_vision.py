# SPDX-License-Identifier: Apache-2.0
"""Zero-pip-dependency Local Screen-Text Perception Bridge for Apple Silicon MLX & Text Minds.

Gives text-only and audio-native local MLX models (`LocalMLXMind`, `MLXThinkerMind` 35B, Ollama, etc.)
compressed visual awareness (`[Live Screen Context ...]`) when `screen.frame` / `camera.frame` sharing
is active:
  - On macOS (`darwin`), compiles & caches a tiny native Apple `Vision` (`VNRecognizeTextRequest`,
    `.accurate`, `usesLanguageCorrection = false`) Mach-O helper on demand using `swiftc`.
  - Streams raw image bytes over `stdin` (zero temporary screenshot files ever written to disk).
  - Sorts recognized UI/code/terminal text in natural top-to-bottom, left-to-right reading order.
  - Scrubs secrets (`redact_secrets`) and local usernames (`scrub_local_paths`) automatically.
  - Memoizes digests in an in-memory SHA-256 LRU cache so repeated or pre-warmed frames cost `0.0 ms`.
  - Falls back cleanly without error when `swiftc` is absent, off-macOS, or on blank/tiny frames.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any

from .memory import redact_secrets, scrub_local_paths

_SWIFT_VISION_OCR_SOURCE = """\
import Foundation
import Vision
import ImageIO

let data = FileHandle.standardInput.readDataToEndOfFile()
guard !data.isEmpty,
      let src = CGImageSourceCreateWithData(data as CFData, nil),
      let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
    print("{\\"ok\\":false,\\"error\\":\\"invalid_image\\"}")
    exit(0)
}

var items: [(Double, Double, String)] = []
let req = VNRecognizeTextRequest { request, _ in
    guard let obs = request.results as? [VNRecognizedTextObservation] else { return }
    for o in obs {
        if let top = o.topCandidates(1).first {
            let s = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if !s.isEmpty {
                items.append((Double(o.boundingBox.midY), Double(o.boundingBox.minX), s))
            }
        }
    }
}
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false

let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
do {
    try handler.perform([req])
} catch {
    print("{\\"ok\\":false,\\"error\\":\\"vision_failed\\"}")
    exit(0)
}

items.sort { a, b in
    if abs(a.0 - b.0) > 0.018 { return a.0 > b.0 }
    return a.1 < b.1
}

let out: [String: Any] = [
    "ok": true,
    "width": cgImg.width,
    "height": cgImg.height,
    "lines": items.map { $0.2 }
]
if let j = try? JSONSerialization.data(withJSONObject: out),
   let s = String(data: j, encoding: .utf8) {
    print(s)
} else {
    print("{\\"ok\\":false,\\"error\\":\\"encode_failed\\"}")
}
"""

_COMPILE_LOCK = threading.Lock()
_COMPILED_BIN: Path | None = None
_COMPILE_FAILED = False

_CACHE_LOCK = threading.Lock()
_OCR_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_CACHE_ENTRIES = 24


def _decode_b64_image(snapshot_b64: str) -> bytes:
    raw = str(snapshot_b64 or "").strip()
    if not raw:
        return b""
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1].strip()
    try:
        return base64.b64decode(raw, validate=False)
    except Exception:
        return b""


def probe_image_dimensions(raw_bytes: bytes) -> tuple[int, int]:
    """Extract `(width, height)` from PNG or JPEG headers using stdlib only (with Pillow fallback)."""
    if len(raw_bytes) < 24:
        return (0, 0)
    # PNG signature + IHDR chunk
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" and raw_bytes[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw_bytes[16:24])
        return (int(w), int(h))
    # JPEG SOF markers
    if raw_bytes[:2] == b"\xff\xd8":
        idx = 2
        n = len(raw_bytes)
        sof_markers = {
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        }
        while idx + 4 < n:
            if raw_bytes[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and raw_bytes[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = raw_bytes[idx]
            idx += 1
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", raw_bytes[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > n:
                break
            if marker in sof_markers and idx + 7 <= n:
                h, w = struct.unpack(">HH", raw_bytes[idx + 3 : idx + 7])
                return (int(w), int(h))
            idx += seg_len
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            return (int(im.width), int(im.height))
    except Exception:
        return (0, 0)


def _vision_cache_dir() -> Path:
    override = os.environ.get("SPARKLIVE_VISION_CACHE_DIR", "").strip()
    candidates = [
        Path(override).expanduser() if override else (Path.home() / ".cache" / "sparklive" / "vision"),
        Path(tempfile.gettempdir()) / f"sparklive-vision-{os.getuid() if hasattr(os, 'getuid') else 'local'}",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            os.chmod(cand, 0o700)
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def ensure_macos_vision_binary(*, platform: str | None = None) -> Path | None:
    """Compile and cache the native Apple `Vision` OCR helper binary on demand (macOS only)."""
    global _COMPILED_BIN, _COMPILE_FAILED

    plat = platform or sys.platform
    if plat != "darwin":
        return None
    if os.environ.get("SPARKLIVE_DISABLE_VISION_OCR", "").strip().lower() in ("1", "true", "yes"):
        return None

    with _COMPILE_LOCK:
        if _COMPILED_BIN is not None and _COMPILED_BIN.is_file() and os.access(_COMPILED_BIN, os.X_OK):
            return _COMPILED_BIN
        if _COMPILE_FAILED:
            return None
        swiftc = shutil.which("swiftc")
        if not swiftc:
            _COMPILE_FAILED = True
            return None

        digest = hashlib.sha256(_SWIFT_VISION_OCR_SOURCE.encode("utf-8")).hexdigest()[:12]
        cdir = _vision_cache_dir()
        bin_path = cdir / f"sparklive_vision_ocr_{digest}"
        if bin_path.is_file() and os.access(bin_path, os.X_OK):
            _COMPILED_BIN = bin_path
            return bin_path

        pid = os.getpid()
        src_tmp = cdir / f".ocr_{digest}_{pid}.swift"
        bin_tmp = cdir / f".ocr_{digest}_{pid}.bin"
        try:
            src_tmp.write_text(_SWIFT_VISION_OCR_SOURCE, encoding="utf-8")
            res = subprocess.run(
                [swiftc, "-O", str(src_tmp), "-o", str(bin_tmp)],
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            if res.returncode != 0 or not bin_tmp.is_file():
                _COMPILE_FAILED = True
                return None
            os.chmod(bin_tmp, 0o700)
            os.replace(bin_tmp, bin_path)
            _COMPILED_BIN = bin_path
            return bin_path
        except Exception:
            _COMPILE_FAILED = True
            return None
        finally:
            for tmp in (src_tmp, bin_tmp):
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


def _clean_ocr_lines(raw_lines: list[Any], *, max_lines: int = 32, max_chars: int = 1050) -> list[str]:
    kept: list[str] = []
    used = 0
    prev_norm = ""
    for item in raw_lines:
        s = re.sub(r"\s+", " ", str(item or "")).strip()
        if len(s) < 2:
            continue
        s = scrub_local_paths(redact_secrets(s))
        norm = s.lower()
        if norm == prev_norm:
            continue
        prev_norm = norm
        if len(s) > 160:
            s = s[:159].rstrip() + "…"
        if kept and used + len(s) + 4 > max_chars:
            break
        kept.append(s)
        used += len(s) + 4
        if len(kept) >= max_lines:
            break
    return kept


def inspect_screen_frame_sync(
    snapshot_b64: str,
    *,
    timeout_sec: float = 2.5,
    platform: str | None = None,
) -> dict[str, Any]:
    """Inspect a base64 JPEG/PNG frame and return `{ok, width, height, lines, backend}` (cached by SHA-256)."""
    raw_bytes = _decode_b64_image(snapshot_b64)
    if not raw_bytes:
        return {"ok": False, "width": 0, "height": 0, "lines": [], "backend": "none"}

    fp = hashlib.sha256(raw_bytes).hexdigest()[:24]
    plat = platform or sys.platform
    cache_key = f"{plat}:{fp}"
    with _CACHE_LOCK:
        cached = _OCR_CACHE.get(cache_key)
        if cached is not None:
            _OCR_CACHE.move_to_end(cache_key)
            return dict(cached)

    width, height = probe_image_dimensions(raw_bytes)
    result: dict[str, Any] = {
        "ok": width > 0 and height > 0,
        "width": width,
        "height": height,
        "lines": [],
        "backend": "fallback",
    }

    # Tiny synthetic placeholder frames (<= 16x16, e.g. 1x1 test pixels) contain no legible text.
    if 0 < width <= 16 and 0 < height <= 16:
        result["backend"] = "tiny_frame"
    else:
        bin_path = ensure_macos_vision_binary(platform=plat)
        if bin_path is not None:
            try:
                proc = subprocess.run(
                    [str(bin_path)],
                    input=raw_bytes,
                    capture_output=True,
                    timeout=timeout_sec,
                )
                if proc.returncode == 0 and proc.stdout:
                    parsed = json.loads(proc.stdout.decode("utf-8", errors="replace").strip())
                    if isinstance(parsed, dict) and parsed.get("ok"):
                        result["ok"] = True
                        result["width"] = int(parsed.get("width") or width)
                        result["height"] = int(parsed.get("height") or height)
                        raw_lines = parsed.get("lines") if isinstance(parsed.get("lines"), list) else []
                        result["lines"] = _clean_ocr_lines(raw_lines)
                        result["backend"] = "macos_vision"
            except Exception:
                result["backend"] = "fallback"

    if result["ok"]:
        with _CACHE_LOCK:
            _OCR_CACHE[cache_key] = dict(result)
            while len(_OCR_CACHE) > _MAX_CACHE_ENTRIES:
                _OCR_CACHE.popitem(last=False)
    return result


def perceive_screen_b64_sync(
    snapshot_b64: str,
    *,
    max_lines: int = 30,
    max_chars: int = 1100,
    timeout_sec: float = 2.5,
    platform: str | None = None,
) -> str:
    """Format a Knowledge-Compressed `[Live Screen Context ...]` digest for local MLX / text models."""
    info = inspect_screen_frame_sync(snapshot_b64, timeout_sec=timeout_sec, platform=platform)
    if not info.get("ok"):
        return ""
    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    dims = f"{w}x{h}" if (w > 0 and h > 0) else "live"
    lines = _clean_ocr_lines(info.get("lines") or [], max_lines=max_lines, max_chars=max(200, max_chars - 90))
    if lines:
        header = f"[Live Screen Context ({dims}, macOS Vision OCR — visible screen text/UI):"
        body = "\n".join(f"- {ln}" for ln in lines)
        out = f"{header}\n{body}]"
        return out[:max_chars]
    return f"[Live Screen Context ({dims}): live screen/camera frame active; no legible text detected]"


async def perceive_screen_b64(
    snapshot_b64: str,
    *,
    max_lines: int = 30,
    max_chars: int = 1100,
    timeout_sec: float = 2.5,
    platform: str | None = None,
) -> str:
    """Async wrapper around `perceive_screen_b64_sync` running off the event loop."""
    if not snapshot_b64 or not str(snapshot_b64).strip():
        return ""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: perceive_screen_b64_sync(
            snapshot_b64,
            max_lines=max_lines,
            max_chars=max_chars,
            timeout_sec=timeout_sec,
            platform=platform,
        ),
    )


__all__ = [
    "ensure_macos_vision_binary",
    "inspect_screen_frame_sync",
    "perceive_screen_b64",
    "perceive_screen_b64_sync",
    "probe_image_dimensions",
]
