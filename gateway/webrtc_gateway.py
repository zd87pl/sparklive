#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Low-latency, stutter-free media gateway for SparkLive.

100% of neural inference (Drama 3 NVFP4, Fish DAC TRT, FlashHead 1.3B NVFP4/BF16,
Wav2Vec2 TRT, Causal LTX-VAE TRT, Bookended Wander Banks, and Director) runs
inside the native Glitter C++/CUDA Sparkles binary (`glitter serve-avatar` on :8791).

Key real-time hardening:
- Low idle queue depth (8 frames = 320 ms) + instant idle trim on speech onset
  eliminates the ~1.6-2.0 s idle-backlog latency before first word.
- Off-loop ThreadPoolExecutor JPEG pre-encoding so the 25 fps broadcast clock
  does ZERO blocking CPU work and never stalls behind HTTP proxy requests.
- Atomic paired A/V binary frames (`0x03` `[seq:u32][flags:u8][pcm_len:u32][pcm44][jpeg]`)
  for native Apple clients (`?paired=1`) guaranteeing 1:1 sample-locked playout
  with TCP_NODELAY, alongside backwards-compatible `0x01`/`0x02` for browsers.
- Optional GPL-free mode (`SPARKLIVE_ENABLE_WEBRTC=0` skips importing PyAV/libx264).
"""
import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import fractions
import hashlib
import logging
import mimetypes
import re
import io
import json
import os
from pathlib import Path
import signal
import socket
import ssl
import struct
import sys
import time
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
import numpy as np
from PIL import Image, ImageOps

ENABLE_WEBRTC = os.environ.get("SPARKLIVE_ENABLE_WEBRTC", "1") != "0"
if ENABLE_WEBRTC:
    try:
        import av
        from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        from aiortc.codecs import get_capabilities, h264 as aiortc_h264, vpx as aiortc_vpx

        aiortc_vpx.DEFAULT_BITRATE = 4_000_000
        aiortc_vpx.MIN_BITRATE = 2_000_000
        aiortc_vpx.MAX_BITRATE = 8_000_000
        aiortc_h264.DEFAULT_BITRATE = 4_000_000
        aiortc_h264.MIN_BITRATE = 2_000_000
        aiortc_h264.MAX_BITRATE = 8_000_000
    except Exception:
        ENABLE_WEBRTC = False

VIDEO_FPS = 25
VIDEO_W = 512
VIDEO_H = 512
CHUNK_FRAMES = 24
FRAME_BYTES = VIDEO_W * VIDEO_H * 3
OPUS_SR = 48000
OPUS_SAMPLES_PER_PKT = 960  # 20 ms @ 48 kHz
SRC_SR = 44100
PCM44_SAMPLES_PER_FRAME = 1764  # 40 ms @ 44.1 kHz (exact 1:1 with 25 fps)
IDLE_TARGET_FRAMES = 20  # 800 ms smooth idle cover (3-frame / 120 ms Glitter slices -> gives Inkling full 315 ms idle burst with 0 dry ticks!)
IDLE_REFILL_LOW_WATER = 19  # 760 ms cushion drains ~4f during 150ms Drama 3 prefill -> >=600ms left (<= Speech Chunk 0 ~700ms -> zero added onset latency!)
SPEAK_TARGET_FRAMES = 44  # 1.76 s speech cushion lets Glitter grant 240 ms FG Inkling bursts while keeping >= 32f (1.28 s) floor ahead of long Segment 2 prefills!
FIRST_BATCH_FRAMES = 3  # Encode & push first 3 frames (~6 ms) before the remaining frames!
WS_CLIENT_QUEUE_MAX = 48  # 1.92 s per-client write buffer; slow/backgrounded clients never stall broadcast clock
WS_SEND_TIMEOUT_SECS = 12.0
UNREACHABLE_PREFIXES = ("10.100.", "172.17.", "172.18.", "172.19.")


class _ResilientStdStream:
    """Wraps stdout/stderr so a closed or revoked controlling PTY (`EIO`/`EPIPE`/`ENXIO`)
    switches cleanly to an append log file (or `/dev/null`) instead of crashing HTTP/WebRTC handlers."""

    def __init__(self, stream, fallback_path: Path | None = None, std_fd: int | None = None):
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
        fallback_fh = None
        if self._fallback_path is not None:
            try:
                self._fallback_path.parent.mkdir(parents=True, exist_ok=True)
                fallback_fh = open(self._fallback_path, "a", encoding="utf-8", buffering=1)
            except OSError:
                fallback_fh = None
        if fallback_fh is None:
            fallback_fh = open(os.devnull, "a", encoding="utf-8")
        if orig_fd is not None:
            try:
                os.dup2(fallback_fh.fileno(), orig_fd)
            except OSError:
                pass
        self._stream = fallback_fh

    def write(self, data: str) -> int:
        try:
            return self._stream.write(data)
        except OSError:
            self._activate_fallback()
            try:
                return self._stream.write(data)
            except OSError:
                return len(data)

    def writelines(self, lines) -> None:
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

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def install_resilient_stdio(fallback_log_path: Path | None = None) -> None:
    """Protect `sys.stdout` and `sys.stderr` from revoked PTY (`EIO`), broken pipe (`EPIPE`), and `SIGHUP`."""
    if hasattr(signal, "SIGHUP"):
        try:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except Exception:
            pass
    orig_out, orig_err = sys.stdout, sys.stderr
    if orig_out is not None and not isinstance(orig_out, _ResilientStdStream):
        sys.stdout = _ResilientStdStream(orig_out, fallback_path=fallback_log_path, std_fd=1)
    if orig_err is not None and not isinstance(orig_err, _ResilientStdStream):
        sys.stderr = _ResilientStdStream(orig_err, fallback_path=fallback_log_path, std_fd=2)
    try:
        loggers = [logging.getLogger()] + [
            lg for lg in logging.Logger.manager.loggerDict.values() if isinstance(lg, logging.Logger)
        ]
        for lg in loggers:
            for h in getattr(lg, "handlers", ()):
                if isinstance(h, logging.StreamHandler):
                    if h.stream is orig_out:
                        h.stream = sys.stdout
                    elif h.stream is orig_err:
                        h.stream = sys.stderr
    except Exception:
        pass


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        pass


@dataclass(slots=True)
class PreparedFrame:
    rgb: np.ndarray | None
    jpeg: bytes
    pcm44: bytes  # empty when silent
    pcm48_pkts: tuple[np.ndarray, np.ndarray]
    is_speaking: bool
    transition_ms: int = 0
    clear_overlay_on_show: bool = False


@dataclass(slots=True)
class WsClient:
    ws: web.WebSocketResponse
    pcm_rate: int
    paired: bool
    send_q: asyncio.Queue
    writer_task: asyncio.Task | None = None

    def enqueue(self, is_bytes: bool, payload: bytes | str) -> None:
        if self.ws.closed:
            return
        if self.send_q.full():
            try:
                self.send_q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.send_q.put_nowait((is_bytes, payload))
        except asyncio.QueueFull:
            pass


def resample_i16_44k_to_48k(pcm_44k: np.ndarray) -> np.ndarray:
    if pcm_44k.size == 0:
        return np.zeros(0, dtype=np.int16)
    n_out = int(round(pcm_44k.size * OPUS_SR / SRC_SR))
    x_old = np.linspace(0.0, 1.0, pcm_44k.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    y = np.interp(x_new, x_old, pcm_44k.astype(np.float32))
    return np.clip(np.rint(y), -32768, 32767).astype(np.int16)


def encode_jpeg_rgb(arr: np.ndarray, quality: int = 93, subsampling: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


def decode_overlay_image(raw_bytes: bytes, fit: str = "contain") -> tuple[np.ndarray, bytes]:
    """Decode PNG/JPEG/WebP bytes to a 512x512 RGB array + pre-encoded crisp 4:4:4 JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if fit == "cover":
            canvas = ImageOps.fit(img, (VIDEO_W, VIDEO_H), method=Image.Resampling.LANCZOS)
        else:
            img.thumbnail((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), (13, 15, 20))
            ox = (VIDEO_W - img.width) // 2
            oy = (VIDEO_H - img.height) // 2
            canvas.paste(img, (ox, oy))
    rgb = np.asarray(canvas, dtype=np.uint8).copy()
    jpg = encode_jpeg_rgb(rgb, quality=93, subsampling=0)
    return rgb, jpg


def _fit_pil_frame(img: Image.Image, fit: str = "cover") -> np.ndarray:
    img = img.convert("RGB")
    if img.width == VIDEO_W and img.height == VIDEO_H:
        return np.asarray(img, dtype=np.uint8).copy()
    if fit == "cover":
        canvas = ImageOps.fit(img, (VIDEO_W, VIDEO_H), method=Image.Resampling.LANCZOS)
    else:
        img.thumbnail((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), (13, 15, 20))
        ox = (VIDEO_W - img.width) // 2
        oy = (VIDEO_H - img.height) // 2
        canvas.paste(img, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8).copy()


def _decode_jpeg_to_rgb(jpg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpg)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def decode_overlay_video(
    raw_bytes: bytes,
    fit: str = "cover",
    target_fps: int = VIDEO_FPS,
    include_audio: bool = True,
    max_frames: int = 1500,
) -> dict:
    """Decode MP4/WebM/MOV bytes into 25 fps 512x512 JPEGs + optional 44.1k/48k PCM per frame.

    Stores compact JPEGs (~25-40 KB/frame) instead of uncompressed RGB arrays so even 30-60 s
    in-call videos use < 50 MB RAM while playing at exact 25.0 fps over WS & WebRTC.
    """
    import av as _av

    frames_jpeg: list[bytes] = []
    pcm44_chunks: list[np.ndarray] = []

    with _av.open(io.BytesIO(raw_bytes)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise ValueError("Video file contains no video stream")
        vstream = v_streams[0]
        vstream.thread_type = "AUTO"
        tb = float(vstream.time_base) if vstream.time_base else (1.0 / float(target_fps))
        avg_fps = float(vstream.average_rate) if vstream.average_rate else float(target_fps)
        if avg_fps <= 0.1 or avg_fps > 240.0:
            avg_fps = float(target_fps)

        first_pts_s: float | None = None
        raw_jpegs_with_t: list[tuple[float, bytes]] = []
        frame_counter = 0
        for frame in container.decode(video=0):
            if frame.pts is not None:
                ts = float(frame.pts) * tb
            else:
                ts = frame_counter / avg_fps
            if first_pts_s is None:
                first_pts_s = ts
            rel_t = max(0.0, ts - first_pts_s)
            pil_img = frame.to_image()
            rgb = _fit_pil_frame(pil_img, fit=fit)
            raw_jpegs_with_t.append((rel_t, encode_jpeg_rgb(rgb, quality=91, subsampling=0)))
            frame_counter += 1
            if rel_t >= (max_frames / float(target_fps)) + 0.5 or len(raw_jpegs_with_t) >= max_frames * 3:
                break

        if not raw_jpegs_with_t:
            raise ValueError("Video stream produced zero decodable frames")

        # Resample timeline cleanly onto exact target_fps (25 Hz) grid
        last_t = raw_jpegs_with_t[-1][0]
        est_dur = max(last_t + (1.0 / avg_fps), len(raw_jpegs_with_t) / avg_fps)
        n_out = max(1, min(max_frames, int(round(est_dur * target_fps))))
        src_idx = 0
        n_src = len(raw_jpegs_with_t)
        for out_i in range(n_out):
            t_out = out_i / float(target_fps)
            while src_idx + 1 < n_src and raw_jpegs_with_t[src_idx + 1][0] <= t_out + 1e-6:
                src_idx += 1
            frames_jpeg.append(raw_jpegs_with_t[src_idx][1])

        if include_audio and any(s.type == "audio" for s in container.streams):
            try:
                container.seek(0)
                resampler = _av.AudioResampler(format="s16", layout="mono", rate=SRC_SR)
                for aframe in container.decode(audio=0):
                    out_frames = resampler.resample(aframe)
                    if not isinstance(out_frames, list):
                        out_frames = [out_frames] if out_frames is not None else []
                    for of in out_frames:
                        arr = of.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr.reshape(-1)
                        pcm44_chunks.append(arr.astype(np.int16, copy=False))
                # Flush resampler
                flushed = resampler.resample(None)
                if not isinstance(flushed, list):
                    flushed = [flushed] if flushed is not None else []
                for of in flushed:
                    arr = of.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr.reshape(-1)
                    pcm44_chunks.append(arr.astype(np.int16, copy=False))
            except Exception:
                pcm44_chunks = []

    n_frames = len(frames_jpeg)
    pcm44_frames: list[bytes] | None = None
    pcm48_frames: list[tuple[np.ndarray, np.ndarray]] | None = None
    has_audio = False
    if pcm44_chunks:
        full44 = np.concatenate(pcm44_chunks)
        if full44.size > 0 and np.any(full44):
            has_audio = True
            total_needed = n_frames * PCM44_SAMPLES_PER_FRAME
            if full44.size < total_needed:
                full44 = np.pad(full44, (0, total_needed - full44.size), mode="constant")
            else:
                full44 = full44[:total_needed]
            full48 = resample_i16_44k_to_48k(full44)
            zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
            pcm44_frames = []
            pcm48_frames = []
            for i in range(n_frames):
                s44 = i * PCM44_SAMPLES_PER_FRAME
                pcm44_frames.append(full44[s44 : s44 + PCM44_SAMPLES_PER_FRAME].tobytes())
                s48 = i * (2 * OPUS_SAMPLES_PER_PKT)
                p0 = full48[s48 : s48 + OPUS_SAMPLES_PER_PKT]
                p1 = full48[s48 + OPUS_SAMPLES_PER_PKT : s48 + 2 * OPUS_SAMPLES_PER_PKT]
                if p0.size < OPUS_SAMPLES_PER_PKT:
                    p0 = np.pad(p0, (0, OPUS_SAMPLES_PER_PKT - p0.size)) if p0.size else zero48
                if p1.size < OPUS_SAMPLES_PER_PKT:
                    p1 = np.pad(p1, (0, OPUS_SAMPLES_PER_PKT - p1.size)) if p1.size else zero48
                pcm48_frames.append((p0.copy(), p1.copy()))

    return {
        "frames_jpeg": frames_jpeg,
        "pcm44_frames": pcm44_frames,
        "pcm48_frames": pcm48_frames,
        "has_audio": has_audio,
        "frames": n_frames,
        "duration_s": round(n_frames / float(target_fps), 3),
    }


def _mix_pcm16_bytes(a: bytes, b: bytes) -> bytes:
    if not a:
        return b
    if not b:
        return a
    aa = np.frombuffer(a, dtype=np.int16).astype(np.int32)
    bb = np.frombuffer(b, dtype=np.int16).astype(np.int32)
    n = max(aa.size, bb.size)
    out = np.zeros(n, dtype=np.int32)
    out[: aa.size] += aa
    out[: bb.size] += bb
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def _mix_pcm16_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or not np.any(a):
        return b
    if b.size == 0 or not np.any(b):
        return a
    return np.clip(a.astype(np.int32) + b.astype(np.int32), -32768, 32767).astype(np.int16)


def prepare_frame_slice(
    frames_rgb: np.ndarray | None,
    p44: np.ndarray,
    p48_all: np.ndarray,
    start_idx: int,
    end_idx: int,
    is_speaking: bool,
    need_jpeg: bool,
    need_webrtc: bool,
    keep_rgb_until: int = 0,
) -> list[PreparedFrame]:
    """Runs in ThreadPoolExecutor — never blocks the asyncio broadcast clock!"""
    zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    out: list[PreparedFrame] = []
    for i in range(start_idx, end_idx):
        rgb = frames_rgb[i].copy() if (frames_rgb is not None and i < len(frames_rgb)) else None
        jpg = encode_jpeg_rgb(rgb, quality=93, subsampling=0) if (need_jpeg and rgb is not None) else b""
        s44 = i * PCM44_SAMPLES_PER_FRAME
        seg44 = p44[s44 : s44 + PCM44_SAMPLES_PER_FRAME]
        if seg44.size < PCM44_SAMPLES_PER_FRAME:
            seg44 = np.pad(seg44, (0, PCM44_SAMPLES_PER_FRAME - seg44.size))
        # Always send exact 40 ms PCM while speaking (even across brief stops) to keep 1:1 A/V lock
        pcm44_bytes = seg44.tobytes() if (is_speaking and p44.size > 0) else (seg44.tobytes() if np.any(seg44) else b"")

        if p48_all.size > 0:
            s48a = (i * 2) * OPUS_SAMPLES_PER_PKT
            s48b = s48a + OPUS_SAMPLES_PER_PKT
            pkt_a = p48_all[s48a : s48a + OPUS_SAMPLES_PER_PKT]
            pkt_b = p48_all[s48b : s48b + OPUS_SAMPLES_PER_PKT]
            if pkt_a.size < OPUS_SAMPLES_PER_PKT:
                pkt_a = np.pad(pkt_a, (0, OPUS_SAMPLES_PER_PKT - pkt_a.size))
            if pkt_b.size < OPUS_SAMPLES_PER_PKT:
                pkt_b = np.pad(pkt_b, (0, OPUS_SAMPLES_PER_PKT - pkt_b.size))
            pkts48 = (pkt_a, pkt_b)
        else:
            pkts48 = (zero48, zero48)

        out.append(
            PreparedFrame(
                rgb=rgb if (need_webrtc or i < keep_rgb_until) else None,
                jpeg=jpg,
                pcm44=pcm44_bytes,
                pcm48_pkts=pkts48,
                is_speaking=is_speaking,
            )
        )
    return out


def filter_answer_sdp(sdp: str) -> str:
    """Drop unreachable RoCE/Docker ICE candidates so browsers hit Tailscale/LAN first."""
    lines = sdp.splitlines()
    has_bundle = any(ln.startswith("a=group:BUNDLE ") for ln in lines)
    kept_ipv4: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith("a=candidate:"):
            parts = line.split()
            if len(parts) >= 6:
                ip, port = parts[4], parts[5]
                if ":" not in ip and not ip.startswith(UNREACHABLE_PREFIXES):
                    kept_ipv4.append((ip, port))
    if not kept_ipv4:
        return sdp
    primary = next((p for p in kept_ipv4 if p[0].startswith("100.")), None)
    if primary is None:
        primary = next((p for p in kept_ipv4 if p[0].startswith("192.168.")), kept_ipv4[0])
    pri_ip, pri_port = primary

    # Split into session header + per-media sections so non-BUNDLE sections keep their own
    # socket port unless that section's default c= address was on an unreachable interface.
    sections: list[list[str]] = [[]]
    for line in lines:
        if line.startswith("m="):
            sections.append([line])
        else:
            sections[-1].append(line)

    out: list[str] = []
    for idx, sec in enumerate(sections):
        if idx == 0:
            for line in sec:
                if line.startswith("c=IN IP4 ") and line.split()[-1].startswith(UNREACHABLE_PREFIXES):
                    line = f"c=IN IP4 {pri_ip}"
                out.append(line)
            continue
        sec_had_unreachable_c = any(
            ln.startswith("c=IN IP4 ") and ln.split()[-1].startswith(UNREACHABLE_PREFIXES) for ln in sec
        )
        sec_port = pri_port
        if not has_bundle and sec_had_unreachable_c:
            for ln in sec:
                if ln.startswith("a=candidate:"):
                    cparts = ln.split()
                    if len(cparts) >= 6 and ":" not in cparts[4] and not cparts[4].startswith(UNREACHABLE_PREFIXES):
                        sec_port = cparts[5]
                        break
        for line in sec:
            if line.startswith("a=candidate:"):
                parts = line.split()
                if len(parts) >= 6 and parts[4].startswith(UNREACHABLE_PREFIXES):
                    continue
            elif line.startswith("c=IN IP4 "):
                ip = line.split()[-1]
                if ip.startswith(UNREACHABLE_PREFIXES):
                    line = f"c=IN IP4 {pri_ip}"
            elif line.startswith(("m=video ", "m=audio ", "m=application ")):
                parts = line.split()
                if len(parts) >= 3 and parts[1].isdigit() and parts[1] != "0" and (has_bundle or sec_had_unreachable_c):
                    parts[1] = pri_port if has_bundle else sec_port
                    line = " ".join(parts)
            out.append(line)
    return "\r\n".join(out) + "\r\n"


class GlitterMediaHub:
    """Pulls sample-locked SAL1 chunks from Glitter (`glitter serve-avatar` on :8791),
    pre-encodes JPEGs off the event loop, and broadcasts lockstep A/V frames at steady 25 fps."""

    def __init__(self, engine_url: str):
        self.engine_url = engine_url.rstrip("/")
        self.atlas_url = self.engine_url  # backward-compatible attribute alias
        self.frame_q: deque[PreparedFrame] = deque(maxlen=180)
        self._active_chunk_frames: int = CHUNK_FRAMES
        self._live_world_mode: bool = False
        self._scene_gen: int = 0
        self._engine_scene_gen: int = 0
        self._trans_from_rgb: np.ndarray | None = None
        self._trans_waiting_new: bool = False
        self._trans_pending_cut: bool = False
        self._force_scene_pull: bool = False
        self._trans_start: float = 0.0
        self._trans_dur: float = 0.0
        self._drop_silent_on_next_speech: bool = False
        self._last_broadcast_was_speaking: bool = False
        self._used_idle_pingpong: bool = False
        self._idle_loop_frames: list[PreparedFrame] = []
        self._idle_ping_idx: int = 0
        self._idle_ping_dir: int = -1
        self.last_rgb = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self.frame_seq = 0
        self._barge_gen = 0
        self._flush_gen = 0
        self._speak_gen = 0
        self._pending_tail_frames = 0
        self._pending_async_scene = False
        self._last_trans_rgb: np.ndarray | None = None
        self.pull_chunks_total = 0
        self.telemetry: dict = {"ok": False, "state": "booting"}
        self.datachannels: set = set()
        self.pcs: set = set()
        self.video_subscribers: dict[int, deque[np.ndarray]] = {}
        self.audio_subscribers: dict[int, deque[np.ndarray]] = {}
        self.ws_clients: dict[web.WebSocketResponse, WsClient] = {}
        self._peer_seq = 0
        self._encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sal-jpeg")
        self._pull_wake = asyncio.Event()
        self._http: aiohttp.ClientSession | None = None
        self._task: asyncio.Task | None = None
        self._tel_task: asyncio.Task | None = None
        self._clock_task: asyncio.Task | None = None
        self._overlay_rgb: np.ndarray | None = None
        self._overlay_jpeg: bytes = b""
        self._overlay_video_jpeg: list[bytes] | None = None
        self._overlay_video_pcm44: list[bytes] | None = None
        self._overlay_video_pcm48: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._overlay_video_idx: int = 0
        self._overlay_video_loop: bool = False
        self._overlay_video_has_audio: bool = False
        self._overlay_caption: str = ""
        self._overlay_alpha: float = 0.0
        self._overlay_fade_from: float = 0.0
        self._overlay_fade_to: float = 0.0
        self._overlay_fade_start: float = 0.0
        self._overlay_fade_dur: float = 0.0
        self._overlay_auto_clear_at: float = 0.0
        self._overlay_auto_fade_dur: float = 0.45

    async def start(self):
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0))
        self._task = asyncio.create_task(self._pull_loop())
        self._clock_task = asyncio.create_task(self._broadcast_loop())
        self._tel_task = asyncio.create_task(self._telemetry_loop())

    async def stop(self):
        for t in (self._task, self._clock_task, self._tel_task):
            if t:
                t.cancel()
        for c in list(self.ws_clients.values()):
            if c.writer_task:
                c.writer_task.cancel()
        await asyncio.gather(*(pc.close() for pc in list(self.pcs)), return_exceptions=True)
        await asyncio.gather(*(ws.close() for ws in list(self.ws_clients)), return_exceptions=True)
        if self._http:
            await self._http.close()
        self._encode_pool.shutdown(wait=False)

    def has_active_viewers(self) -> bool:
        return bool(self.ws_clients) or bool(self.video_subscribers) or bool(self.audio_subscribers)

    def _speak_target_frames(self) -> int:
        # FlashHead renders 24f in ~0.27s (SPEAK_TARGET_FRAMES=44). Live LTX-2.5 renders 48-64f in
        # ~1.3-1.9s, so hold a full chunk+24 cushion so Chunk N+1 always lands before Chunk N drains!
        if self._active_chunk_frames > 32:
            return max(SPEAK_TARGET_FRAMES, self._active_chunk_frames + 24)
        return SPEAK_TARGET_FRAMES

    def _idle_target_frames(self) -> int:
        # Continuous live LTX-2.5 Dreams (both Dream(self) and pure-T2V worlds) generate fresh
        # 56f (~2.24s) chunks in ~1.94s instead of replaying a static cached loop: hold a full
        # chunk+20 cushion (~3.0s) so idle AND speech onset never drain frame_q dry!
        if self._active_chunk_frames >= 32:
            return max(IDLE_TARGET_FRAMES, self._active_chunk_frames + 20)
        return IDLE_TARGET_FRAMES

    def _idle_low_water(self) -> int:
        if self._active_chunk_frames >= 32:
            return max(IDLE_REFILL_LOW_WATER, self._active_chunk_frames + 4)
        return IDLE_REFILL_LOW_WATER

    def note_engine_chunk_frames(self, chunk_frames: int, *, live_world: bool | None = None) -> None:
        if 8 <= chunk_frames <= 96:
            self._active_chunk_frames = int(chunk_frames)
            if self._active_chunk_frames <= 24 and live_world is None:
                self._live_world_mode = False
        if live_world is not None:
            self._live_world_mode = bool(live_world)

    def _snapshot_current_rgb(self) -> np.ndarray | None:
        if self._last_trans_rgb is not None:
            return self._last_trans_rgb.copy()
        if self.has_live_rgb and self.last_rgb is not None:
            return self.last_rgb.copy()
        if self.last_jpeg:
            try:
                return _decode_jpeg_to_rgb(self.last_jpeg)
            except Exception:
                return None
        return None

    def _snapshot_displayed_rgb(self, now: float) -> np.ndarray | None:
        """Snapshot the exact currently displayed pixels (including any active image/video overlay)
        so a live scene transition dissolves directly from what the viewer actually sees right now."""
        base_rgb = self._snapshot_current_rgb()
        if not self._has_overlay_media():
            return base_rgb
        alpha = self._current_overlay_alpha(now)
        if alpha <= 0.005:
            return base_rgb
        ov_rgb: np.ndarray | None = None
        if self._overlay_video_jpeg:
            idx = min(self._overlay_video_idx, len(self._overlay_video_jpeg) - 1)
            try:
                ov_rgb = _decode_jpeg_to_rgb(self._overlay_video_jpeg[idx])
            except Exception:
                ov_rgb = None
        elif self._overlay_rgb is not None:
            ov_rgb = self._overlay_rgb
        if ov_rgb is None:
            return base_rgb
        if alpha >= 0.995 or base_rgb is None:
            return ov_rgb.copy()
        return (
            (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * ov_rgb.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

    def _arm_frame_transition(self, frame: PreparedFrame, now_tick: float) -> None:
        """Start a frame-accurate smoothstep crossfade at the exact broadcast tick `frame` pops,
        dissolving directly from any active overlay photo/video or the previous live frame."""
        if frame.transition_ms <= 0:
            return
        if frame.clear_overlay_on_show and self._has_overlay_media():
            snap_rgb = self._snapshot_displayed_rgb(now_tick)
            self._reset_overlay_media()
        else:
            snap_rgb = self._snapshot_current_rgb()
        if snap_rgb is not None:
            self._trans_from_rgb = snap_rgb
            self._trans_dur = max(0.08, min(1.5, float(frame.transition_ms) / 1000.0))
            self._trans_start = now_tick - (0.5 / VIDEO_FPS)
            self._trans_waiting_new = False

    def note_async_scene_staging(self) -> None:
        """Keep `_pull_loop` awake while Glitter stages an async 202 Dream/World in the background."""
        self._pending_async_scene = True
        self._pull_wake.set()

    def begin_scene_transition(
        self,
        fade_ms: int = 320,
        *,
        live_world: bool | None = None,
        engine_scene_gen: int = 0,
    ) -> None:
        """Arm a zero-freeze full-frame crossfade onto a new live scene/world. Keep playing
        already-buffered frames while Chunk 0 of the new scene pulls in the background, then cut
        and smoothstep-crossfade the instant the new scene's first frames pop in `_broadcast_loop`!"""
        self._pending_async_scene = False
        if live_world is not None:
            self._live_world_mode = bool(live_world)
        # If `_pull_loop` already pulled and transitioned onto this exact `scene_gen`, don't re-arm!
        if engine_scene_gen > 0 and self._engine_scene_gen >= engine_scene_gen:
            return
        self._scene_gen += 1
        self._trans_pending_cut = True
        self._force_scene_pull = True
        self._trans_dur = max(0.08, min(1.5, float(fade_ms) / 1000.0)) if fade_ms > 0 else 0.0
        self._trans_waiting_new = False
        self._pull_wake.set()

    def _standby_if_no_viewers(self) -> None:
        if self.has_active_viewers():
            return
        self._flush_gen += 1
        self.frame_q.clear()
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        self.clear_overlay(fade_ms=0)
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        # Ensure Glitter immediately exits speaking/settle and clears urgent_live_work
        # so background Presence LLM calls are never preempted while disconnected.
        if self._http is not None:
            async def _notify_standby():
                try:
                    await self._http.post(
                        f"{self.engine_url}/v1/live/barge_in",
                        json={"standby": True},
                        timeout=aiohttp.ClientTimeout(total=2.0),
                    )
                except Exception:
                    pass
            try:
                asyncio.get_running_loop().create_task(_notify_standby())
            except RuntimeError:
                pass

    def register_ws_client(self, ws: web.WebSocketResponse, pcm_rate: int, paired: bool) -> WsClient:
        was_idle = not self.has_active_viewers()
        client = WsClient(
            ws=ws,
            pcm_rate=pcm_rate,
            paired=paired,
            send_q=asyncio.Queue(maxsize=WS_CLIENT_QUEUE_MAX),
        )
        client.writer_task = asyncio.create_task(self._ws_writer_loop(client))
        self.ws_clients[ws] = client
        if was_idle:
            self._pull_wake.set()
        return client

    def unregister_ws_client(self, ws: web.WebSocketResponse) -> None:
        client = self.ws_clients.pop(ws, None)
        if client and client.writer_task and not client.writer_task.done():
            client.writer_task.cancel()
        self._standby_if_no_viewers()

    async def _ws_writer_loop(self, client: WsClient):
        """Single serialized writer per WebSocket so slow/backgrounded clients never stall `_broadcast_loop`."""
        try:
            while not client.ws.closed:
                is_bytes, payload = await client.send_q.get()
                if client.ws.closed:
                    break
                if is_bytes:
                    await asyncio.wait_for(client.ws.send_bytes(payload), timeout=WS_SEND_TIMEOUT_SECS)
                else:
                    await asyncio.wait_for(client.ws.send_str(payload), timeout=WS_SEND_TIMEOUT_SECS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _safe_print(f"[WS] writer closed client ({type(exc).__name__}: {exc})")
            try:
                await client.ws.close()
            except Exception:
                pass
        finally:
            self.ws_clients.pop(client.ws, None)
            self._standby_if_no_viewers()

    def begin_speech_prefill(self) -> bool:
        """Pause idle slice refills while cold Segment 1 Drama 3 prefill (~150 ms) runs so
        existing idle frames drain naturally instead of stacking another +160 ms idle slice."""
        if self.speaking_hint:
            return False
        self._speech_prefilling = True
        return True

    def end_speech_prefill(self) -> None:
        self._speech_prefilling = False
        self._pull_wake.set()

    def trim_idle_for_speech_onset(self):
        """Wake pull loop immediately for speech chunk 0. On FlashHead, keep strict FIFO because
        Glitter syncs the motion prefix to the last sent frame; on live LTX-2.5 / live worlds,
        keep smooth idle frames playing while Speech Chunk 0 renders (~1.8s), then drop any
        remaining unplayed silent frames the instant Speech Chunk 0 arrives (zero freeze + zero lag!)."""
        self._speak_gen += 1
        self._speech_prefilling = False
        self.speaking_hint = True
        self.force_speech_pulls = max(self.force_speech_pulls, 2)
        if self._active_chunk_frames >= 32:
            self._drop_silent_on_next_speech = True
        self._pull_wake.set()

    def trim_idle_for_gesture(self):
        """Wake pull loop immediately when a gesture or mood fires WITHOUT popping any buffered frames."""
        if self.speaking_hint:
            return
        self._pull_wake.set()

    def silence_audio_queues(self):
        """Immediately mute all buffered audio frames on barge-in while keeping video smooth."""
        self._barge_gen += 1
        z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        for f in self.frame_q:
            f.pcm44 = b""
            f.pcm48_pkts = (z48, z48)
            f.is_speaking = False
        for aq in list(self.audio_subscribers.values()):
            aq.clear()
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self._drop_silent_on_next_speech = False
        self._last_broadcast_was_speaking = False
        self._used_idle_pingpong = False
        self._idle_loop_frames.clear()
        self._idle_ping_idx = 0
        self._idle_ping_dir = -1
        self._pull_wake.set()

    def flush_media_queues(self):
        """Instant clean cut on entity switch."""
        self._flush_gen += 1
        self.frame_q.clear()
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        for q in list(self.video_subscribers.values()):
            q.clear()
        for aq in list(self.audio_subscribers.values()):
            aq.clear()
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self._drop_silent_on_next_speech = False
        self._last_broadcast_was_speaking = False
        self._used_idle_pingpong = False
        self._idle_loop_frames.clear()
        self._idle_ping_idx = 0
        self._idle_ping_dir = -1
        self._pull_wake.set()

    def _has_overlay_media(self) -> bool:
        return self._overlay_rgb is not None or bool(self._overlay_video_jpeg)

    def _reset_overlay_media(self) -> None:
        self._overlay_rgb = None
        self._overlay_jpeg = b""
        self._overlay_video_jpeg = None
        self._overlay_video_pcm44 = None
        self._overlay_video_pcm48 = None
        self._overlay_video_idx = 0
        self._overlay_video_loop = False
        self._overlay_video_has_audio = False
        self._overlay_caption = ""
        self._overlay_alpha = 0.0
        self._overlay_fade_from = 0.0
        self._overlay_fade_to = 0.0
        self._overlay_auto_clear_at = 0.0
        self._pull_wake.set()

    def set_overlay(
        self,
        rgb: np.ndarray,
        jpeg: bytes,
        caption: str = "",
        fade_ms: int = 450,
        duration_sec: float = 0.0,
    ) -> None:
        now = time.monotonic()
        cur = self._current_overlay_alpha(now) if self._has_overlay_media() else 0.0
        self._overlay_video_jpeg = None
        self._overlay_video_pcm44 = None
        self._overlay_video_pcm48 = None
        self._overlay_video_idx = 0
        self._overlay_video_loop = False
        self._overlay_video_has_audio = False
        self._overlay_rgb = rgb
        self._overlay_jpeg = jpeg
        self._overlay_caption = str(caption or "")[:200]
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_fade_from = cur if cur < 0.99 else 0.0
        self._overlay_fade_to = 1.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur
        self._overlay_auto_fade_dur = max(0.2, dur if dur > 0 else 0.45)
        self._overlay_auto_clear_at = (now + float(duration_sec)) if float(duration_sec or 0) > 0 else 0.0

    def set_video_overlay(
        self,
        frames_jpeg: list[bytes],
        pcm44_frames: list[bytes] | None = None,
        pcm48_frames: list[tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        caption: str = "",
        fade_ms: int = 350,
        loop: bool = False,
        duration_sec: float = 0.0,
        has_audio: bool = False,
    ) -> None:
        if not frames_jpeg:
            return
        now = time.monotonic()
        cur = self._current_overlay_alpha(now) if self._has_overlay_media() else 0.0
        self._overlay_rgb = None
        self._overlay_jpeg = b""
        self._overlay_video_jpeg = frames_jpeg
        self._overlay_video_pcm44 = pcm44_frames
        self._overlay_video_pcm48 = pcm48_frames
        self._overlay_video_idx = 0
        self._overlay_video_loop = bool(loop)
        self._overlay_video_has_audio = bool(has_audio)
        self._overlay_caption = str(caption or "")[:200]
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_fade_from = cur if cur < 0.99 else 0.0
        self._overlay_fade_to = 1.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur
        self._overlay_auto_fade_dur = max(0.2, dur if dur > 0 else 0.35)
        self._overlay_auto_clear_at = (now + float(duration_sec)) if float(duration_sec or 0) > 0 else 0.0

    def clear_overlay(self, fade_ms: int = 450) -> None:
        if not self._has_overlay_media():
            return
        self._pull_wake.set()
        now = time.monotonic()
        cur = self._current_overlay_alpha(now)
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_auto_clear_at = 0.0
        if dur <= 0.001 or cur <= 0.002:
            self._reset_overlay_media()
            return
        self._overlay_fade_from = cur
        self._overlay_fade_to = 0.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur

    def _current_overlay_alpha(self, now: float) -> float:
        if not self._has_overlay_media():
            return 0.0
        if self._overlay_fade_dur <= 0.001:
            return self._overlay_fade_to
        t = max(0.0, min(1.0, (now - self._overlay_fade_start) / self._overlay_fade_dur))
        eased = t * t * (3.0 - 2.0 * t)
        return self._overlay_fade_from + (self._overlay_fade_to - self._overlay_fade_from) * eased

    def is_overlay_pausing_idle_pulls(self, now: float) -> bool:
        """Pause FlashHead idle chunk pulls when an opaque fullscreen overlay covers the frame
        and Pixel isn't speaking, freeing 100% of GPU for LTX/LLM until ~1s before fade-back."""
        if not self._has_overlay_media():
            return False
        if self._force_scene_pull or self._trans_pending_cut or self._pending_async_scene:
            return False
        if self.speaking_hint or self._speech_prefilling or self.force_speech_pulls > 0:
            return False
        if self._overlay_fade_to < 0.995:
            return False
        if self._current_overlay_alpha(now) < 0.995:
            return False
        if self._overlay_auto_clear_at > 0.0 and (self._overlay_auto_clear_at - now) <= 1.0:
            return False
        if self._overlay_video_jpeg and not self._overlay_video_loop:
            remaining = len(self._overlay_video_jpeg) - self._overlay_video_idx
            if remaining <= VIDEO_FPS:
                return False
        return True

    def overlay_status(self) -> dict:
        now = time.monotonic()
        has_media = self._has_overlay_media()
        alpha = self._current_overlay_alpha(now) if has_media else 0.0
        is_vid = bool(self._overlay_video_jpeg)
        return {
            "active": has_media and (alpha > 0.002 or self._overlay_fade_to > 0.0),
            "kind": "video" if is_vid else ("image" if self._overlay_rgb is not None else "none"),
            "alpha": round(alpha, 3),
            "caption": self._overlay_caption if has_media else "",
            **(
                {
                    "frames": len(self._overlay_video_jpeg),
                    "frame_index": self._overlay_video_idx,
                    "loop": self._overlay_video_loop,
                    "has_audio": self._overlay_video_has_audio,
                }
                if is_vid
                else {}
            ),
        }

    def compose_output_frame(self, base_rgb: np.ndarray, base_jpeg: bytes, now: float) -> tuple[np.ndarray, bytes]:
        out_rgb, out_jpeg, _, _, _ = self.compose_output_tick(
            base_rgb, base_jpeg, b"", (np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16), np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)), False, now, advance_video=False
        )
        return out_rgb, out_jpeg

    def compose_output_tick(
        self,
        base_rgb: np.ndarray,
        base_jpeg: bytes,
        base_pcm44: bytes,
        base_pkts48: tuple[np.ndarray, np.ndarray],
        base_speaking: bool,
        now: float,
        *,
        advance_video: bool = True,
        need_rgb: bool = True,
    ) -> tuple[np.ndarray, bytes, bytes, tuple[np.ndarray, np.ndarray], bool]:
        if not self._has_overlay_media():
            return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking

        if self._overlay_auto_clear_at > 0.0 and now >= self._overlay_auto_clear_at and self._overlay_fade_to > 0.0:
            self.clear_overlay(fade_ms=int(round(self._overlay_auto_fade_dur * 1000)))

        out_pcm44 = base_pcm44
        out_pkts48 = base_pkts48
        out_speaking = base_speaking

        if self._overlay_video_jpeg:
            n_vid = len(self._overlay_video_jpeg)
            idx = min(self._overlay_video_idx, n_vid - 1)
            ov_jpeg = self._overlay_video_jpeg[idx]

            # Wake FlashHead pull loop 1s before video finishes so return-to-face is 100% seamless
            if advance_video and not self._overlay_video_loop:
                remaining = n_vid - 1 - idx
                if remaining == VIDEO_FPS:
                    self._pull_wake.set()
                fade_frames = max(2, int(round(self._overlay_auto_fade_dur * VIDEO_FPS)))
                if remaining <= fade_frames and self._overlay_fade_to > 0.0:
                    self.clear_overlay(fade_ms=int(round(self._overlay_auto_fade_dur * 1000)))

            alpha = self._current_overlay_alpha(now)
            self._overlay_alpha = alpha

            # Mix video audio while overlay is audible
            if self._overlay_video_has_audio and alpha > 0.15:
                if self._overlay_video_pcm44 and idx < len(self._overlay_video_pcm44):
                    out_pcm44 = _mix_pcm16_bytes(out_pcm44, self._overlay_video_pcm44[idx])
                    out_speaking = True
                if self._overlay_video_pcm48 and idx < len(self._overlay_video_pcm48):
                    vp0, vp1 = self._overlay_video_pcm48[idx]
                    out_pkts48 = (_mix_pcm16_arr(out_pkts48[0], vp0), _mix_pcm16_arr(out_pkts48[1], vp1))

            if advance_video:
                if self._overlay_video_loop:
                    self._overlay_video_idx = (idx + 1) % n_vid
                elif idx + 1 < n_vid:
                    self._overlay_video_idx = idx + 1

            if alpha <= 0.002 and self._overlay_fade_to == 0.0:
                self._reset_overlay_media()
                return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking

            if alpha >= 0.998:
                ov_rgb = _decode_jpeg_to_rgb(ov_jpeg) if need_rgb else base_rgb
                return ov_rgb, ov_jpeg, out_pcm44, out_pkts48, out_speaking

            ov_rgb = _decode_jpeg_to_rgb(ov_jpeg)
            blended = (
                (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * ov_rgb.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)
            return blended, encode_jpeg_rgb(blended, quality=91, subsampling=0), out_pcm44, out_pkts48, out_speaking

        # Static image overlay
        alpha = self._current_overlay_alpha(now)
        self._overlay_alpha = alpha
        if alpha <= 0.002 and self._overlay_fade_to == 0.0:
            self._reset_overlay_media()
            return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking
        if alpha >= 0.998:
            return self._overlay_rgb, self._overlay_jpeg, base_pcm44, base_pkts48, base_speaking
        blended = (
            (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * self._overlay_rgb.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)
        return blended, encode_jpeg_rgb(blended, quality=93, subsampling=0), base_pcm44, base_pkts48, base_speaking

    async def capture_live_snapshot(
        self,
        include_overlay: bool = False,
        pull_if_idle: bool = True,
    ) -> dict | None:
        """Capture a crisp JPEG of the avatar's live video frame (zero GPU cost while streaming,
        optional single-slice render when idle with no active viewers)."""
        loop = asyncio.get_running_loop()
        if self.has_active_viewers() and not self.has_live_frame:
            deadline = time.monotonic() + 0.45
            while self.has_active_viewers() and not self.has_live_frame and time.monotonic() < deadline:
                await asyncio.sleep(0.025)

        if self.has_live_frame and (self.last_jpeg or (self.has_live_rgb and self.last_rgb is not None)):
            if include_overlay:
                base_rgb = self.last_rgb
                if not self.has_live_rgb and self.last_jpeg and self._has_overlay_media():
                    def _decode_rgb(raw_jpg: bytes) -> np.ndarray:
                        with Image.open(io.BytesIO(raw_jpg)) as im:
                            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
                    base_rgb = await loop.run_in_executor(self._encode_pool, _decode_rgb, self.last_jpeg)
                rgb, jpg = self.compose_output_frame(base_rgb, self.last_jpeg, time.monotonic())
            else:
                rgb, jpg = self.last_rgb, self.last_jpeg
            if not jpg:
                rgb_copy = rgb.copy()
                jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb_copy, 93, 0)
            w = int(rgb.shape[1]) if (self.has_live_rgb and rgb is not None) else VIDEO_W
            h = int(rgb.shape[0]) if (self.has_live_rgb and rgb is not None) else VIDEO_H
            captured_iso = datetime.fromtimestamp(self.last_frame_at or time.time(), timezone.utc).isoformat().replace("+00:00", "Z")
            return {
                "jpeg": jpg,
                "width": w,
                "height": h,
                "source": "live_stream",
                "captured_at": captured_iso,
                "overlay_active": bool(self.overlay_status().get("active")),
            }

        if pull_if_idle and self._http is not None and not self.has_active_viewers():
            try:
                async with self._http.get(
                    f"{self.engine_url}/v1/live/next_chunk?buffered_frames=0",
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as resp:
                    if resp.status != 200:
                        return None
                    blob = await resp.read()
                if len(blob) < 16 or blob[:4] != b"SAL1":
                    return None
                _flags, rgb_len, _pcm_len = struct.unpack_from("<III", blob, 4)
                if rgb_len < FRAME_BYTES:
                    return None
                arr = np.frombuffer(blob, dtype=np.uint8, count=FRAME_BYTES, offset=16)
                rgb = arr.reshape(VIDEO_H, VIDEO_W, 3).copy()
                if include_overlay:
                    rgb, jpg = self.compose_output_frame(rgb, b"", time.monotonic())
                    if not jpg:
                        jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb, 93, 0)
                else:
                    jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb, 93, 0)
                captured_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                return {
                    "jpeg": jpg,
                    "width": VIDEO_W,
                    "height": VIDEO_H,
                    "source": "on_demand_render",
                    "captured_at": captured_iso,
                    "overlay_active": bool(self.overlay_status().get("active")),
                }
            except Exception:
                return None
        return None

    async def _broadcast_loop(self):
        t0 = time.monotonic()
        v_idx = 0
        zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        while True:
            if not self.has_active_viewers():
                await asyncio.sleep(0.08)
                t0 = time.monotonic() - v_idx / VIDEO_FPS
                continue
            target = t0 + v_idx / VIDEO_FPS
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.06:
                # Re-anchor clock after any stall so frames NEVER burst faster than 25 fps
                t0 = time.monotonic() - v_idx / VIDEO_FPS

            frame = self.frame_q.popleft() if self.frame_q else None
            wake_thresh = self._speak_target_frames() if self.speaking_hint else self._idle_target_frames()
            if len(self.frame_q) <= wake_thresh:
                self._pull_wake.set()

            now_tick = time.monotonic()
            if frame is not None:
                if frame.transition_ms > 0:
                    self._arm_frame_transition(frame, now_tick)
                if frame.rgb is not None:
                    self.last_rgb = frame.rgb
                    self.has_live_rgb = True
                    self.has_live_frame = True
                    self.last_frame_at = time.time()
                if frame.jpeg:
                    self.last_jpeg = frame.jpeg
                    self.has_live_frame = True
                    self.last_frame_at = time.time()
                pkts48 = frame.pcm48_pkts
                pcm44 = frame.pcm44
                is_spk = frame.is_speaking
                self._last_broadcast_was_speaking = is_spk
                self._used_idle_pingpong = False
                if not is_spk and frame.jpeg:
                    self._idle_loop_frames.append(frame)
                    if len(self._idle_loop_frames) > 48:
                        self._idle_loop_frames.pop(0)
                    self._idle_ping_idx = len(self._idle_loop_frames) - 1
                    self._idle_ping_dir = -1
            else:
                pkts48 = (zero48, zero48)
                pcm44 = b""
                is_spk = False
                # Hold cleanly on the latest broadcast frame if the queue momentarily empties
                # (never reverse/ping-pong frames backward like a rewinding tape).

            disp_rgb = self.last_rgb
            disp_jpeg = self.last_jpeg
            self._last_trans_rgb = None
            if self._trans_from_rgb is not None and not self._trans_waiting_new and disp_jpeg:
                if self._trans_start <= 0.0:
                    self._trans_start = now_tick
                t_tr = (now_tick - self._trans_start) / max(0.01, self._trans_dur)
                if t_tr >= 1.0:
                    self._trans_from_rgb = None
                    self._trans_start = 0.0
                else:
                    t_clamped = max(0.0, t_tr)
                    alpha_tr = t_clamped * t_clamped * (3.0 - 2.0 * t_clamped)
                    new_rgb = (
                        disp_rgb
                        if (self.has_live_rgb and disp_rgb is not None and frame is not None and frame.rgb is not None)
                        else _decode_jpeg_to_rgb(disp_jpeg)
                    )
                    disp_rgb = (
                        (1.0 - alpha_tr) * self._trans_from_rgb.astype(np.float32)
                        + alpha_tr * new_rgb.astype(np.float32)
                    ).clip(0, 255).astype(np.uint8)
                    self._last_trans_rgb = disp_rgb
                    disp_jpeg = encode_jpeg_rgb(disp_rgb, quality=91, subsampling=0)

            out_rgb, out_jpeg, pcm44, pkts48, is_spk = self.compose_output_tick(
                disp_rgb,
                disp_jpeg,
                pcm44,
                pkts48,
                is_spk,
                now_tick,
                advance_video=True,
                need_rgb=bool(self.video_subscribers),
            )
            for q in list(self.video_subscribers.values()):
                q.append(out_rgb)
            for aq in list(self.audio_subscribers.values()):
                aq.append(pkts48[0])
                aq.append(pkts48[1])

            if self.ws_clients and out_jpeg:
                self.frame_seq = (self.frame_seq + 1) & 0xFFFFFFFF
                jpg = out_jpeg
                legacy_jpg = b"\x01" + jpg
                legacy_pcm44 = (b"\x02" + pcm44) if pcm44 else None
                pcm48_cat = np.concatenate(pkts48)
                legacy_pcm48 = (b"\x02" + pcm48_cat.tobytes()) if np.any(pcm48_cat) else None
                paired_44 = struct.pack("<BIBI", 0x03, self.frame_seq, 1 if is_spk else 0, len(pcm44)) + pcm44 + jpg

                dead = []
                for ws, client in list(self.ws_clients.items()):
                    if ws.closed:
                        dead.append(ws)
                        continue
                    if client.paired:
                        client.enqueue(True, paired_44)
                    else:
                        client.enqueue(True, legacy_jpg)
                        p = legacy_pcm44 if client.pcm_rate == SRC_SR else legacy_pcm48
                        if p is not None:
                            client.enqueue(True, p)
                for ws in dead:
                    self.unregister_ws_client(ws)
            v_idx += 1

    async def _pull_loop(self):
        loop = asyncio.get_running_loop()
        assert self._http is not None
        tail_task: asyncio.Task | None = None
        zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)

        async def _finish_tail(
            frames_rgb, p44, p48_all, first_n, n_frames, is_speaking, need_jpeg, need_webrtc, barge_gen, flush_gen, scene_gen, keep_rgb_until
        ):
            try:
                tail = await loop.run_in_executor(
                    self._encode_pool,
                    prepare_frame_slice,
                    frames_rgb,
                    p44,
                    p48_all,
                    first_n,
                    n_frames,
                    is_speaking,
                    need_jpeg,
                    need_webrtc,
                    keep_rgb_until,
                )
                if self._flush_gen != flush_gen:
                    return
                if not is_speaking and self._scene_gen != scene_gen:
                    return
                if self._barge_gen != barge_gen:
                    for f in tail:
                        f.pcm44 = b""
                        f.pcm48_pkts = (zero48, zero48)
                        f.is_speaking = False
                self.frame_q.extend(tail)
            finally:
                self._pending_tail_frames = 0

        while True:
            try:
                if not self.has_active_viewers():
                    # Zero avatar video generation when no call / viewer is connected!
                    if tail_task is not None:
                        tail_task.cancel()
                        tail_task = None
                        self._pending_tail_frames = 0
                    self.frame_q.clear()
                    self.speaking_hint = False
                    self._speech_prefilling = False
                    self.force_speech_pulls = 0
                    self._pull_wake.clear()
                    try:
                        await asyncio.wait_for(self._pull_wake.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if self.is_overlay_pausing_idle_pulls(time.monotonic()):
                    self._pull_wake.clear()
                    try:
                        await asyncio.wait_for(self._pull_wake.wait(), timeout=0.05)
                    except asyncio.TimeoutError:
                        pass
                    continue
                eff_q = len(self.frame_q) + self._pending_tail_frames
                target_q = self._speak_target_frames() if self.speaking_hint else self._idle_target_frames()
                if self._force_scene_pull:
                    self._force_scene_pull = False
                elif self.force_speech_pulls > 0:
                    self.force_speech_pulls -= 1
                elif self._speech_prefilling and not self.speaking_hint and eff_q >= 17:
                    # Segment 1 Drama 3 prefill (~150 ms) is in flight: let existing idle frames
                    # drain cleanly instead of pulling another 3-frame idle slice on top!
                    self._pull_wake.clear()
                    try:
                        await asyncio.wait_for(self._pull_wake.wait(), timeout=0.02)
                    except asyncio.TimeoutError:
                        pass
                    continue
                elif not self.speaking_hint and eff_q >= self._idle_low_water():
                    # Idle hysteresis: don't hammer Glitter with idle pulls while cushion is healthy
                    self._pull_wake.clear()
                    try:
                        await asyncio.wait_for(self._pull_wake.wait(), timeout=0.04)
                    except asyncio.TimeoutError:
                        pass
                    continue
                elif eff_q >= target_q:
                    self._pull_wake.clear()
                    try:
                        await asyncio.wait_for(self._pull_wake.wait(), timeout=0.04)
                    except asyncio.TimeoutError:
                        pass
                    continue
                # Always report live buffer depth (excluding soon-to-be-dropped silent idle frames
                # during LTX speech onset) so Glitter gates adaptive steps & FG LLM yields safely!
                speak_gen = self._speak_gen
                scene_gen = self._scene_gen
                reported_buf_q = (
                    sum(1 for f in self.frame_q if f.is_speaking)
                    if self._drop_silent_on_next_speech
                    else eff_q
                )
                buf_qs = f"?buffered_frames={reported_buf_q}"
                async with self._http.get(f"{self.engine_url}/v1/live/next_chunk{buf_qs}") as resp:
                    if resp.status != 200:
                        await asyncio.sleep(0.10)
                        continue
                    hdr_scene_gen = int(resp.headers.get("x-sparklive-scene-gen", "0") or 0)
                    hdr_chunk_f = int(resp.headers.get("x-sparklive-chunk-frames", "0") or 0)
                    hdr_live_world = resp.headers.get("x-sparklive-live-world", "")
                    hdr_trans_ms = int(resp.headers.get("x-sparklive-transition-ms", "0") or 0)
                    blob = await resp.read()
                self.pull_chunks_total += 1
                if len(blob) < 16 or blob[:4] != b"SAL1":
                    await asyncio.sleep(0.05)
                    continue
                # Ensure previous chunk's pipelined tail finished and appended before pushing new head (strict FIFO!)
                if tail_task is not None:
                    await tail_task
                    tail_task = None
                scene_changed_on_engine = False
                if hdr_scene_gen > 0:
                    prev_eg = self._engine_scene_gen
                    self._engine_scene_gen = hdr_scene_gen
                    scene_changed_on_engine = (prev_eg > 0 and hdr_scene_gen != prev_eg)
                    if scene_changed_on_engine:
                        self._pending_async_scene = False
                    if hdr_chunk_f > 0:
                        lw_opt = (hdr_live_world == "1") if hdr_live_world in ("0", "1") else None
                        self.note_engine_chunk_frames(hdr_chunk_f, live_world=lw_opt)
                barge_gen = self._barge_gen
                flush_gen = self._flush_gen
                flags, rgb_len, pcm_len = struct.unpack_from("<III", blob, 4)
                is_speaking = bool(flags & 1)
                # Drop a stale silent chunk that was already in flight when a scene switch occurred
                if not is_speaking and scene_gen != self._scene_gen and not scene_changed_on_engine:
                    continue
                # Determine frame-accurate scene transition for THIS chunk's Frame 0 (`head[0]`):
                # Never arm `_trans_from_rgb` early while old speaking frames are still queued in
                # `frame_q` — instead attach `transition_ms` to `head[0]` so `_broadcast_loop`
                # snapshots and dissolves on the exact tick the new scene actually appears!
                cut_trans_ms = 0
                if scene_changed_on_engine:
                    self._trans_pending_cut = False
                    self._force_scene_pull = False
                    if hdr_trans_ms > 0:
                        cut_trans_ms = max(80, min(1500, hdr_trans_ms))
                elif self._trans_pending_cut and scene_gen == self._scene_gen:
                    if hdr_scene_gen == 0 or hdr_trans_ms > 0:
                        self._trans_pending_cut = False
                        self._force_scene_pull = False
                        if hdr_trans_ms > 0:
                            cut_trans_ms = max(80, min(1500, hdr_trans_ms))
                        elif self._trans_dur > 0.0:
                            cut_trans_ms = max(80, min(1500, int(round(self._trans_dur * 1000.0))))
                if cut_trans_ms > 0:
                    self._idle_loop_frames.clear()
                    self._idle_ping_idx = 0
                    self._idle_ping_dir = -1
                    if self.frame_q:
                        self.frame_q = deque((f for f in self.frame_q if f.is_speaking), maxlen=self.frame_q.maxlen)
                if is_speaking and self._drop_silent_on_next_speech:
                    self._drop_silent_on_next_speech = False
                    dropped_silent = 0
                    if self.frame_q:
                        before_len = len(self.frame_q)
                        self.frame_q = deque((f for f in self.frame_q if f.is_speaking), maxlen=self.frame_q.maxlen)
                        dropped_silent = before_len - len(self.frame_q)
                    if cut_trans_ms == 0 and (self._used_idle_pingpong or dropped_silent > 3):
                        cut_trans_ms = 120
                if is_speaking or self._speak_gen == speak_gen:
                    self.speaking_hint = is_speaking
                off = 16
                frames_rgb = None
                n_frames = CHUNK_FRAMES
                if rgb_len > 0 and rgb_len % FRAME_BYTES == 0:
                    n_frames = rgb_len // FRAME_BYTES
                    arr = np.frombuffer(blob, dtype=np.uint8, count=rgb_len, offset=off)
                    frames_rgb = arr.reshape(n_frames, VIDEO_H, VIDEO_W, 3)
                    if is_speaking and n_frames >= 24:
                        self.note_engine_chunk_frames(n_frames)
                off += rgb_len
                p44 = (
                    np.frombuffer(blob, dtype=np.int16, count=pcm_len // 2, offset=off).copy()
                    if pcm_len > 0
                    else np.zeros(0, dtype=np.int16)
                )
                need_jpeg = bool(self.ws_clients) or not self.last_jpeg
                need_webrtc = bool(self.video_subscribers)
                keep_rgb_until = min(n_frames, ((cut_trans_ms + 39) // 40) + 2) if cut_trans_ms > 0 else 0
                p48_all = (
                    await loop.run_in_executor(self._encode_pool, resample_i16_44k_to_48k, p44)
                    if (p44.size > 0 and (need_webrtc or any(not c.paired and c.pcm_rate != SRC_SR for c in self.ws_clients.values())))
                    else np.zeros(0, dtype=np.int16)
                )
                first_n = min(FIRST_BATCH_FRAMES, n_frames)
                # Micro-batch first 3 frames (~6 ms) so Frame 0 hits the wire immediately, then
                # overlap encoding the remaining frames IN PARALLEL with Glitter's next GPU chunk!
                head = await loop.run_in_executor(
                    self._encode_pool,
                    prepare_frame_slice,
                    frames_rgb,
                    p44,
                    p48_all,
                    0,
                    first_n,
                    is_speaking,
                    need_jpeg,
                    need_webrtc,
                    keep_rgb_until,
                )
                if cut_trans_ms > 0 and head:
                    head[0].transition_ms = cut_trans_ms
                    head[0].clear_overlay_on_show = True
                if self._flush_gen == flush_gen:
                    if self._barge_gen != barge_gen:
                        for f in head:
                            f.pcm44 = b""
                            f.pcm48_pkts = (zero48, zero48)
                            f.is_speaking = False
                    self.frame_q.extend(head)
                    if first_n < n_frames:
                        self._pending_tail_frames = n_frames - first_n
                        tail_task = asyncio.create_task(
                            _finish_tail(
                                frames_rgb,
                                p44,
                                p48_all,
                                first_n,
                                n_frames,
                                is_speaking,
                                need_jpeg,
                                need_webrtc,
                                barge_gen,
                                flush_gen,
                                scene_gen,
                                keep_rgb_until,
                            )
                        )
            except asyncio.CancelledError:
                if tail_task is not None:
                    tail_task.cancel()
                raise
            except Exception as exc:
                _safe_print(f"[Gateway] pull error: {exc}")
                await asyncio.sleep(0.20)

    async def _telemetry_loop(self):
        assert self._http is not None
        while True:
            try:
                async with self._http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=4.0)) as r:
                    if r.status == 200:
                        self.telemetry = await r.json()
                        self.telemetry["buf_frames"] = len(self.frame_q)
                        self.telemetry["webrtc_peers"] = len(self.pcs)
                        self.telemetry["ws_viewers"] = len(self.ws_clients)
                        self.telemetry["video_active"] = self.has_active_viewers()
                        self.telemetry["pull_chunks_total"] = self.pull_chunks_total
                        tel_cf = int(self.telemetry.get("chunk_frames") or 0)
                        if tel_cf > 0 and tel_cf != self._active_chunk_frames:
                            tel_lw = self.telemetry.get("live_world")
                            self.note_engine_chunk_frames(
                                tel_cf,
                                live_world=(bool(tel_lw) if tel_lw is not None else None),
                            )
                        tel_sg = int(self.telemetry.get("scene_gen") or 0)
                        if tel_sg > 0 and self._engine_scene_gen > 0 and tel_sg != self._engine_scene_gen:
                            self._force_scene_pull = True
                            self._pull_wake.set()
                        if self.telemetry.get("state") == "speaking":
                            self.speaking_hint = True
                        msg = json.dumps({"type": "telemetry", **self.telemetry})
                        for dc in list(self.datachannels):
                            if dc.readyState == "open":
                                try:
                                    dc.send(msg)
                                except Exception:
                                    pass
                        for ws, client in list(self.ws_clients.items()):
                            if not ws.closed:
                                client.enqueue(False, msg)
                            else:
                                self.unregister_ws_client(ws)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(0.5)


AtlasMediaHub = GlitterMediaHub  # backward-compatible alias


if ENABLE_WEBRTC:
    class GlitterVideoTrack(MediaStreamTrack):
        kind = "video"

        def __init__(self, hub: GlitterMediaHub):
            super().__init__()
            self.hub = hub
            self.q: deque[np.ndarray] = deque(maxlen=4)
            self.hub.video_subscribers[id(self.q)] = self.q
            self.hub._pull_wake.set()
            self._pts = 0
            self._t0 = time.monotonic()

        def stop(self):
            self.hub.video_subscribers.pop(id(self.q), None)
            self.hub._standby_if_no_viewers()
            super().stop()

        async def recv(self):
            target = self._t0 + self._pts / VIDEO_FPS
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            arr = self.q.popleft() if self.q else self.hub.last_rgb
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, VIDEO_FPS)
            self._pts += 1
            return frame

    class GlitterAudioTrack(MediaStreamTrack):
        kind = "audio"

        def __init__(self, hub: GlitterMediaHub):
            super().__init__()
            self.hub = hub
            self.q: deque[np.ndarray] = deque(maxlen=16)
            self.hub.audio_subscribers[id(self.q)] = self.q
            self._pts = 0
            self._t0 = time.monotonic()

        def stop(self):
            self.hub.audio_subscribers.pop(id(self.q), None)
            self.hub._standby_if_no_viewers()
            super().stop()

        async def recv(self):
            target = self._t0 + self._pts / OPUS_SR
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            pcm = self.q.popleft() if self.q else np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = OPUS_SR
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, OPUS_SR)
            self._pts += OPUS_SAMPLES_PER_PKT
            return frame


# --- Entity Portrait Endpoint Helpers ---
_PORTRAIT_CACHE: dict[str, tuple[str, int, int, bytes, str, str]] = {}


def _sanitize_entity_slug(raw: str | None) -> str:
    slug = re.sub(r"[^a-z0-9_-]", "", (raw or "").strip().lower())
    if slug.endswith("-rig"):
        slug = slug[:-4]
    return slug or "default"


def _portrait_search_roots(repo_root: Path) -> list[Path]:
    roots: list[Path] = []
    for env_key in ("SPARKLIVE_PACKS_DIR", "SPARKLIVE_ASSETS_DIR"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            roots.append(Path(raw))
    banks_raw = (os.environ.get("SPARKLIVE_BANKS_DIR") or "").strip()
    if banks_raw:
        roots.append(Path(banks_raw).parent)
    app_root = Path(__file__).resolve().parent.parent
    roots.append(app_root)
    roots.append(repo_root)
    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _find_entity_portrait_path(repo_root: Path, entity: str) -> Path | None:
    slug = _sanitize_entity_slug(entity)
    candidates: list[Path] = []
    for root in _portrait_search_roots(repo_root):
        base: list[Path] = [
            root / f"{slug}-avatar" / "identity" / "home.png",
            root / f"{slug}-avatar" / "identity" / "home.jpg",
            root / slug / "portrait.png",
            root / slug / "portrait.jpg",
            root / "sparklive" / "avatars" / f"{slug}-avatar" / "identity" / "home.png",
            root / "avatars" / f"{slug}-avatar" / "identity" / "home.png",
            root / f"{slug}_expr" / "home.png",
            root / f"{slug}_expr" / "home.jpg",
            root / "portraits" / f"{slug}_home_1080.png",
            root / "portraits" / f"{slug}_home.png",
            root / "portraits" / f"{slug}.png",
            root / "portraits" / f"{slug}.jpg",
            root / "portraits" / "moods" / f"{slug}_warm.png",
        ]
        portraits_dir = root / "portraits"
        if portraits_dir.is_dir():
            for p in sorted(portraits_dir.glob(f"{slug}_base_*.png")):
                base.insert(6, p)
            for p in sorted(portraits_dir.glob(f"{slug}_base_*.jpg")):
                base.insert(6, p)
        candidates.extend(base)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


def _load_entity_portrait(repo_root: Path, entity: str) -> tuple[bytes, str, str] | None:
    slug = _sanitize_entity_slug(entity)
    path = _find_entity_portrait_path(repo_root, slug)
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    cached = _PORTRAIT_CACHE.get(slug)
    if cached and cached[0] == str(path) and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
        return cached[3], cached[4], cached[5]
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    ctype = mimetypes.guess_type(path.name)[0] or "image/png"
    _PORTRAIT_CACHE[slug] = (str(path), st.st_mtime_ns, st.st_size, raw, ctype, sha256)
    return raw, ctype, sha256


HTTPS_KEY = web.AppKey("sparklive_https", dict) if hasattr(web, "AppKey") else "sparklive_https"


def https_context(tls_dir: Path) -> ssl.SSLContext:
    """The certificate the HTTPS port serves: `cert.pem` and `key.pem` in the state folder's `tls/`.

    Put your own pair there to use it. With none, a self-signed pair is made: a browser asks once before
    it trusts one, and then gives the page the microphone, which it never does over plain http from
    another computer."""
    cert, key = tls_dir / "cert.pem", tls_dir / "key.pem"
    if cert.exists() != key.exists():  # half of somebody's pair: never write over it
        raise FileNotFoundError(f"{tls_dir} holds only one of cert.pem and key.pem; put both there, or neither")
    if not cert.exists():
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        host = socket.gethostname() or "sparklive"
        private = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, host[:64])])
        names = [x509.DNSName(host), x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        now = datetime.now(timezone.utc)
        made = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(private.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .sign(private, hashes.SHA256())
        )
        tls_dir.mkdir(parents=True, exist_ok=True)
        pem = serialization.Encoding.PEM
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(private.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        cert.write_bytes(made.public_bytes(pem))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


async def serve(app: web.Application, host: str, port: int, https_port: int, tls_dir: Path) -> None:
    """Serve the gateway on its plain port and, when asked, on an HTTPS port as well.

    The plain port stays as it was for this box, native apps and the command line. If HTTPS cannot be
    offered the gateway still starts: calls work, and only the microphone from another computer is lost."""
    runner = web.AppRunner(app, handle_signals=True)
    await runner.setup()
    try:
        if https_port:  # first: once the plain port answers, /health already says whether HTTPS opened
            try:
                await web.TCPSite(runner, host, https_port, ssl_context=https_context(tls_dir)).start()
                app[HTTPS_KEY]["port"] = https_port
                _safe_print(f"[gateway] https://{host}:{https_port} (certificate in {tls_dir})")
            except Exception as exc:
                _safe_print(f"[gateway] no HTTPS on port {https_port}: {exc}")
        await web.TCPSite(runner, host, port).start()
        _safe_print(f"[gateway] http://{host}:{port}")
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def create_app(engine_url: str, web_root: Path) -> web.Application:
    hub = GlitterMediaHub(engine_url)
    engine_url = engine_url.rstrip("/")
    voice_bridge_key = None

    motion_manager_key = None
    avatar_restore_key: Any = "sparklive_avatar_restore"
    avatars_gone_key: Any = "sparklive_avatars_gone"

    async def _maybe_auto_forge(app_ref: web.Application, slug_hint: str = "") -> None:
        if motion_manager_key is None or motion_manager_key not in app_ref:
            return
        mgr = app_ref[motion_manager_key]
        if not mgr.auto_forge_enabled or hub.has_active_viewers():
            return
        try:
            assert hub._http is not None
            async with hub._http.get(f"{engine_url}/health", timeout=aiohttp.ClientTimeout(total=4.0)) as r:
                if r.status != 200:
                    return
                data = await r.json()
            caps = data.get("capabilities") or {}
            if not (caps.get("motion_forge") or caps.get("ltx_video")):
                return
            slug = _sanitize_entity_slug(slug_hint or str(data.get("entity") or ""))
            if slug:
                await mgr.ensure_standard_motions(slug, background=True)
        except Exception:
            pass

    async def on_startup(app_ref):
        await hub.start()
        asyncio.create_task(_maybe_auto_forge(app_ref), name="sparklive-startup-auto-forge")

    async def on_cleanup(app_ref):
        if motion_manager_key is not None and motion_manager_key in app_ref:
            app_ref[motion_manager_key].close()
        await hub.stop()

    async def index(_req):
        return web.FileResponse(
            web_root / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def offer(req):
        if not ENABLE_WEBRTC:
            return web.json_response({"ok": False, "error": "WebRTC disabled; use /ws/stream"}, status=503)
        try:
            params = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(params, dict):
            return web.json_response({"ok": False, "error": "offer payload must be a JSON object"}, status=400)
        raw_sdp = params.get("sdp")
        raw_type = params.get("type") or "offer"
        if not isinstance(raw_sdp, str) or not raw_sdp.strip() or "m=" not in raw_sdp:
            return web.json_response({"ok": False, "error": "valid SDP offer is required"}, status=400)
        if raw_type != "offer":
            return web.json_response({"ok": False, "error": "SDP type must be 'offer'"}, status=400)

        sdp_lines = [ln.strip() for ln in raw_sdp.splitlines()]
        offer_has_video = any(ln.startswith("m=video ") and not ln.startswith("m=video 0 ") for ln in sdp_lines)
        offer_has_audio = any(ln.startswith("m=audio ") and not ln.startswith("m=audio 0 ") for ln in sdp_lines)

        hub._peer_seq += 1
        pid = hub._peer_seq
        t0 = time.monotonic()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        hub.pcs.add(pc)
        v_track = GlitterVideoTrack(hub) if offer_has_video else None
        a_track = GlitterAudioTrack(hub) if offer_has_audio else None
        closed = False

        async def cleanup(reason: str):
            nonlocal closed
            if closed:
                return
            closed = True
            if v_track is not None:
                v_track.stop()
            if a_track is not None:
                a_track.stop()
            hub.pcs.discard(pc)
            try:
                await pc.close()
            except Exception:
                pass
            _safe_print(f"[WebRTC #{pid}] closed ({reason}); active_peers={len(hub.pcs)}")

        @pc.on("datachannel")
        def on_dc(dc):
            hub.datachannels.add(dc)

            @dc.on("message")
            def on_msg(raw):
                async def fwd():
                    try:
                        data = json.loads(raw)
                        if data.get("type") == "direct" and hub._http:
                            await hub._http.post(f"{engine_url}/v1/live/direct", json=data)
                    except Exception:
                        pass

                asyncio.create_task(fwd())

            @dc.on("close")
            def on_close():
                hub.datachannels.discard(dc)

        @pc.on("track")
        def on_track(track):
            if track.kind != "audio":
                return
            bridge_ref = app.get(voice_bridge_key) if voice_bridge_key is not None else None
            if bridge_ref is None:
                return

            async def _pump_mic():
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000) if ENABLE_WEBRTC else None
                try:
                    while not closed:
                        frame = await track.recv()
                        if resampler is not None:
                            for rf in resampler.resample(frame):
                                arr = rf.to_ndarray()
                                await bridge_ref.ingest_mic_pcm16k(arr.astype(np.int16, copy=False).tobytes())
                        else:
                            arr = frame.to_ndarray()
                            await bridge_ref.ingest_mic_pcm16k(arr.astype(np.int16, copy=False).tobytes())
                except Exception:
                    pass

            asyncio.create_task(_pump_mic())

        @pc.on("connectionstatechange")
        async def on_state():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await cleanup(f"conn={pc.connectionState}")

        @pc.on("iceconnectionstatechange")
        async def on_ice():
            if pc.iceConnectionState in ("failed", "closed"):
                await cleanup(f"ice={pc.iceConnectionState}")

        try:
            if v_track is not None:
                pc.addTrack(v_track)
            if a_track is not None:
                pc.addTrack(a_track)
            if v_track is not None:
                try:
                    v_caps = get_capabilities("video").codecs
                    h264_first = [c for c in v_caps if c.mimeType == "video/H264"] + [
                        c for c in v_caps if c.mimeType != "video/H264"
                    ]
                    for tr in pc.getTransceivers():
                        if tr.kind == "video" and h264_first:
                            tr.setCodecPreferences(h264_first)
                except Exception:
                    pass
            await pc.setRemoteDescription(RTCSessionDescription(sdp=raw_sdp, type=raw_type))
            ans = await pc.createAnswer()
            await pc.setLocalDescription(ans)
            clean_sdp = filter_answer_sdp(pc.localDescription.sdp)
        except ValueError as exc:
            await cleanup("bad_sdp")
            return web.json_response({"ok": False, "error": f"invalid_sdp: {exc}"}, status=400)
        except Exception as exc:
            await cleanup("offer_error")
            return web.json_response({"ok": False, "error": f"webrtc_offer_failed: {exc}"}, status=500)

        _safe_print(f"[WebRTC #{pid}] answered in {(time.monotonic()-t0)*1000:.1f} ms")
        return web.json_response({"sdp": clean_sdp, "type": pc.localDescription.type})

    async def restore_avatar(app_ref: web.Application, slug: str) -> dict | None:
        """The engine restarted and knows only its bundled avatars: put a studio-built one back."""
        if avatar_restore_key not in app_ref:
            return None
        try:
            return await asyncio.get_running_loop().run_in_executor(None, app_ref[avatar_restore_key], slug)
        except Exception:
            return None

    def now_on_stage(slug: str) -> None:
        """A switch took. The bridge reads who is on stage from the telemetry, which is next read from
        the engine up to half a second from now: a turn in that gap must not go to the avatar who left."""
        if slug:
            hub.telemetry["entity"] = slug
        hub.flush_media_queues()

    async def ws_switch(app_ref: web.Application, payload: dict) -> None:
        """A native client's switch, with the same care the web page's gets."""
        slug = str(payload.get("entity") or "")
        async with hub._http.post(f"{engine_url}/v1/live/switch", json=payload) as r:
            took = r.status == 200
        if not took:
            took = bool((await restore_avatar(app_ref, slug) or {}).get("ok"))
        if took:
            now_on_stage(slug)

    async def ws_stream(req):
        # No aiohttp PING/PONG heartbeat: 25 fps binary writes + WS_SEND_TIMEOUT_SECS
        # already detect dead peers without tripping URLSessionWebSocketTask's 7.5s PONG race.
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1024 * 1024)
        await ws.prepare(req)
        # Disable Nagle's algorithm so 40 ms paired A/V frames leave immediately
        try:
            sock = req.transport.get_extra_info("socket") if req.transport else None
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        req_rate = int(req.query.get("pcm_rate", str(OPUS_SR)))
        rate = SRC_SR if req_rate == SRC_SR else OPUS_SR
        paired = req.query.get("paired", "0") in ("1", "true", "yes")
        req_entity = req.query.get("entity", "").strip().lower()
        if req_entity and req_entity != str(hub.telemetry.get("entity", "")).lower() and hub._http:
            try:
                await ws_switch(req.app, {"entity": req_entity})
            except Exception:
                pass
        client = hub.register_ws_client(ws, pcm_rate=rate, paired=paired)
        _safe_print(
            f"[WS] viewer connected from {req.remote} (rate={rate}, paired={paired}, entity={req_entity or 'current'}); ws_viewers={len(hub.ws_clients)}"
        )
        try:
            if not req_entity and hub.last_jpeg:
                if paired:
                    pkt = struct.pack("<BIBI", 0x03, hub.frame_seq, 0, 0) + hub.last_jpeg
                    client.enqueue(True, pkt)
                else:
                    client.enqueue(True, b"\x01" + hub.last_jpeg)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT and hub._http:
                    try:
                        data = json.loads(msg.data)
                        mtype = data.get("type")
                        if mtype == "direct":
                            if data.get("gesture"):
                                hub.trim_idle_for_gesture()
                            await hub._http.post(f"{engine_url}/v1/live/direct", json=data)
                        elif mtype == "barge_in":
                            hub.silence_audio_queues()
                            await hub._http.post(f"{engine_url}/v1/live/barge_in")
                        elif mtype == "switch" and data.get("entity"):
                            await ws_switch(req.app, data)
                    except Exception:
                        pass
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            hub.unregister_ws_client(ws)
            _safe_print(
                f"[WS] viewer closed (code={ws.close_code}, err={ws.exception()}); ws_viewers={len(hub.ws_clients)}"
            )
        return ws

    ext_speak_parts: list[str] = []
    ext_speak_action_id: str = ""
    ext_speak_end_task: asyncio.Task | None = None

    def cancel_ext_speak_end() -> None:
        nonlocal ext_speak_end_task
        if ext_speak_end_task is not None and not ext_speak_end_task.done():
            ext_speak_end_task.cancel()
        ext_speak_end_task = None

    async def note_external_speak_segment(br_ref, sp_txt: str, *, is_queued: bool, source: str) -> None:
        nonlocal ext_speak_action_id, ext_speak_end_task
        from bridge.embodiment import strip_html_tags

        sp_txt = strip_html_tags(sp_txt, preserve_cues=False).strip()
        if not sp_txt:
            return
        cancel_ext_speak_end()
        is_mcp_call = source == "mcp" or (
            getattr(br_ref, "agent_ws", None) is not None
            and br_ref.agent_ws.connected
            and str(br_ref.agent_ws.agent_info.get("adapter") or "") == "mcp-agent"
        )
        if not is_queued or not ext_speak_parts:
            ext_speak_parts.clear()
            ext_speak_parts.append(sp_txt)
            ext_speak_action_id = f"ext_{os.urandom(5).hex()}" if is_mcp_call else ""
            await br_ref.broadcast({"type": "assistant.text_delta", "text": sp_txt})
        else:
            ext_speak_parts.append(sp_txt)
            if is_mcp_call and not ext_speak_action_id:
                ext_speak_action_id = f"ext_{os.urandom(5).hex()}"
            await br_ref.broadcast({"type": "assistant.text_delta", "text": f" {sp_txt}"})

        full_txt = " ".join(ext_speak_parts)
        seg_count = len(ext_speak_parts)
        if ext_speak_action_id and getattr(br_ref, "copilot", None) is not None:
            await br_ref.copilot.record_external_action(
                {
                    "id": ext_speak_action_id,
                    "tool_name": "avatar_speak",
                    "source": "cowork",
                    "risk": "read",
                    "headline": "Cowork · Speaking on stage",
                    "status": "ok",
                    "summary": full_txt[:96],
                    "detail": full_txt,
                }
            )

        async def _emit_turn_end(expected_txt: str, expected_segs: int) -> None:
            try:
                await asyncio.sleep(0.45)
                await br_ref.broadcast(
                    {
                        "type": "assistant.turn_end",
                        "text": expected_txt,
                        "segments": expected_segs,
                    }
                )
            except asyncio.CancelledError:
                pass

        ext_speak_end_task = asyncio.create_task(_emit_turn_end(full_txt, seg_count))

    async def proxy_post(req: web.Request, target_path: str):
        body = await req.read()
        if target_path == "/v1/live/barge_in":
            cancel_ext_speak_end()
            hub.silence_audio_queues()
            if not hub.has_active_viewers():
                body = b'{"standby":true}'
        qs = f"?{req.query_string}" if req.query_string else ""
        assert hub._http is not None
        fwd_headers = {"Content-Type": req.headers.get("Content-Type", "application/json")}
        for hk in (
            "x-lloom-request-class",
            "x-enntity-entity",
            "x-enntity-purpose",
            "x-client-name",
        ):
            hv = req.headers.get(hk)
            if hv:
                fwd_headers[hk] = hv
        sp_req_parsed: dict | None = None
        is_queued_speak = False
        if target_path == "/v1/live/speak" and body:
            try:
                maybe_sp = json.loads(body.decode("utf-8"))
                if isinstance(maybe_sp, dict):
                    sp_req_parsed = maybe_sp
                    if isinstance(maybe_sp.get("text"), str) and "<" in maybe_sp["text"]:
                        from bridge.embodiment import strip_html_tags

                        orig_txt = maybe_sp["text"]
                        cleaned_txt = strip_html_tags(orig_txt, preserve_cues=True).strip()
                        if orig_txt.strip() and not cleaned_txt:
                            return web.json_response({"ok": True, "duration_ms": 0.0, "backend": "empty"})
                        if cleaned_txt != orig_txt:
                            maybe_sp["text"] = cleaned_txt
                            body = json.dumps(maybe_sp).encode("utf-8")
                    is_queued_speak = bool(maybe_sp.get("queue"))
                    if is_queued_speak:
                        cancel_ext_speak_end()
            except Exception:
                sp_req_parsed = None
        is_speech_onset_post = (
            target_path in ("/v1/live/speak", "/v1/live/play_pcm", "/v1/live/preset", "/v1/presence/turn")
            and not is_queued_speak
        )
        prefill_marked = hub.begin_speech_prefill() if is_speech_onset_post else False
        try:
            async with hub._http.post(
                f"{engine_url}{target_path}{qs}",
                data=body,
                headers=fwd_headers,
            ) as r:
                if r.content_type == "text/event-stream":
                    sresp = web.StreamResponse(
                        status=r.status,
                        headers={
                            "Content-Type": "text/event-stream",
                            "Cache-Control": "no-cache",
                            "Access-Control-Allow-Origin": "*",
                        },
                    )
                    try:
                        await sresp.prepare(req)
                        async for chunk in r.content.iter_any():
                            if chunk:
                                await sresp.write(chunk)
                        await sresp.write_eof()
                    except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
                        pass
                    return sresp
                raw = await r.read()
                status = r.status
                if target_path in ("/v1/live/switch", "/v1/live/entity") and status != 200:
                    try:
                        wanted = str(json.loads(body.decode("utf-8")).get("entity") or "")
                    except Exception:
                        wanted = ""
                    restored = await restore_avatar(req.app, wanted)
                    if restored and restored.get("ok"):
                        raw, status = json.dumps(restored).encode("utf-8"), 200
                if target_path in ("/v1/live/switch", "/v1/live/entity", "/v1/live/register_entity") and status == 200:
                    try:
                        parsed_req = json.loads(body.decode("utf-8")) if body else {}
                        sw_ent = str(parsed_req.get("entity") or "")
                    except Exception:
                        sw_ent = ""
                    if target_path in ("/v1/live/switch", "/v1/live/entity"):
                        now_on_stage(sw_ent)
                    asyncio.create_task(_maybe_auto_forge(req.app, sw_ent))
                elif target_path == "/v1/live/direct" and r.status == 200 and (b'"gesture"' in body or b'"mood"' in body):
                    hub.trim_idle_for_gesture()
                elif target_path in ("/v1/scenes/compile", "/v1/live/scene", "/v1/live/world", "/v1/live/dream", "/v1/live/wake", "/v1/live/perform", "/v1/live/video_engine") and status == 202:
                    hub.note_async_scene_staging()
                elif target_path in ("/v1/scenes/compile", "/v1/live/scene", "/v1/live/world", "/v1/live/dream", "/v1/live/wake", "/v1/live/perform", "/v1/live/video_engine") and status == 200:
                    live_world_flag: bool | None = None
                    activated_now = True
                    resp_scene_gen = 0
                    is_seamless_fh_gesture = False
                    try:
                        parsed_resp = json.loads(raw.decode("utf-8")) if raw else {}
                        if "live_world" in parsed_resp:
                            live_world_flag = bool(parsed_resp.get("live_world"))
                        elif parsed_resp.get("active_video_engine") == "flashhead":
                            live_world_flag = False
                        if "activated" in parsed_resp:
                            activated_now = bool(parsed_resp.get("activated"))
                        elif "ready_now" in parsed_resp:
                            activated_now = bool(parsed_resp.get("ready_now"))
                        resp_scene_gen = int(parsed_resp.get("scene_gen") or 0)
                        if target_path == "/v1/live/perform" and resp_scene_gen == 0 and (
                            parsed_resp.get("seamless_flashhead") or parsed_resp.get("already_exists")
                        ):
                            is_seamless_fh_gesture = True
                        cf = int(parsed_resp.get("chunk_frames") or 0)
                        if cf > 0:
                            hub.note_engine_chunk_frames(cf, live_world=live_world_flag)
                    except Exception:
                        pass
                    if is_seamless_fh_gesture:
                        hub._pending_async_scene = False
                        hub.trim_idle_for_gesture()
                    elif activated_now:
                        # Do NOT prematurely fade an active overlay back to FlashHead — let
                        # `head[0].clear_overlay_on_show` dissolve directly from the overlay
                        # into Frame 0 of the new live scene!
                        hub.begin_scene_transition(
                            fade_ms=320,
                            live_world=live_world_flag,
                            engine_scene_gen=resp_scene_gen,
                        )
                    if target_path == "/v1/live/perform":
                        try:
                            perf_req = json.loads(body.decode("utf-8")) if body else {}
                            if perf_req.get("source") == "mcp":
                                br_ref = req.app.get(voice_bridge_key) if voice_bridge_key is not None else None
                                gest_lbl = str(perf_req.get("gesture") or perf_req.get("clip") or perf_req.get("mood") or "motion")
                                if br_ref is not None and getattr(br_ref, "copilot", None) is not None:
                                    await br_ref.copilot.record_external_action(
                                        {
                                            "tool_name": "avatar_perform",
                                            "source": "cowork",
                                            "risk": "read",
                                            "headline": f"Cowork · Perform {gest_lbl}",
                                            "status": "ok",
                                            "summary": f"Stage motion: {gest_lbl}",
                                        }
                                    )
                        except Exception:
                            pass
                elif (is_speech_onset_post or target_path == "/v1/live/speak") and r.status == 200:
                    if is_speech_onset_post:
                        prefill_marked = False
                        hub.trim_idle_for_speech_onset()
                    if target_path == "/v1/live/speak" and sp_req_parsed is not None:
                        try:
                            sp_txt = str(sp_req_parsed.get("text") or "").strip()
                            br_ref = req.app.get(voice_bridge_key) if voice_bridge_key is not None else None
                            if sp_txt and br_ref is not None:
                                await note_external_speak_segment(
                                    br_ref,
                                    sp_txt,
                                    is_queued=is_queued_speak,
                                    source=str(sp_req_parsed.get("source") or ""),
                                )
                        except Exception:
                            pass
                resp = web.Response(status=status, body=raw, content_type=r.content_type)
                for k in (
                    "x-sparklive-ms-per-frame",
                    "x-sparklive-rt-factor",
                    "x-sparklive-video-ms",
                    "x-glitter-chunk-ms",
                    "x-lloom-error-code",
                    "retry-after",
                    "retry-after-ms",
                ):
                    if k in r.headers:
                        resp.headers[k] = r.headers[k]
                return resp
        except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
            return web.Response(status=499)
        finally:
            if prefill_marked:
                hub.end_speech_prefill()

    portrait_repo_root = Path(__file__).resolve().parent.parent.parent

    async def live_overlay(req: web.Request):
        ctype = (req.content_type or "").lower()
        caption = ""
        fade_ms = 450
        duration_sec = 0.0
        fit = "contain"
        ov_source = ""
        if "application/json" in ctype:
            try:
                body = await req.json()
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            ov_source = str(body.get("source") or "").strip()
            if str(body.get("video_b64") or "").strip():
                return await _apply_video_overlay_json(body, req.app)
            b64 = str(body.get("image_b64") or "").strip()
            if not b64:
                return web.json_response({"ok": False, "error": "image_b64 or video_b64 is required"}, status=400)
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64, validate=False)
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_base64"}, status=400)
            caption = str(body.get("caption") or "").strip()
            fade_ms = int(body.get("fade_ms", 450))
            duration_sec = float(body.get("duration_sec", 0.0) or 0.0)
            fit = "cover" if str(body.get("fit") or "contain").lower() == "cover" else "contain"
        else:
            raw_bytes = await req.read()
            if not raw_bytes:
                return web.json_response({"ok": False, "error": "empty image body"}, status=400)
            caption = str(req.query.get("caption") or "").strip()
            fade_ms = int(req.query.get("fade_ms", "450"))
            duration_sec = float(req.query.get("duration_sec", "0") or 0.0)
            fit = "cover" if str(req.query.get("fit") or "contain").lower() == "cover" else "contain"
        try:
            loop = asyncio.get_running_loop()
            rgb, jpg = await loop.run_in_executor(hub._encode_pool, decode_overlay_image, raw_bytes, fit)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"invalid_image: {exc}"}, status=400)
        hub.set_overlay(rgb, jpg, caption=caption, fade_ms=fade_ms, duration_sec=duration_sec)
        if ov_source == "mcp":
            br_ref = req.app.get(voice_bridge_key) if voice_bridge_key is not None else None
            if br_ref is not None and getattr(br_ref, "copilot", None) is not None:
                try:
                    await br_ref.copilot.record_external_action(
                        {
                            "tool_name": "avatar_overlay",
                            "source": "cowork",
                            "risk": "read",
                            "headline": "Cowork · Stage visual overlay",
                            "status": "ok",
                            "summary": caption[:96] or "Projected visual onto live stage",
                        }
                    )
                except Exception:
                    pass
        return web.json_response({"ok": True, "overlay": hub.overlay_status(), "fade_ms": fade_ms, "duration_sec": duration_sec, "fit": fit})

    async def _apply_video_overlay_json(body: dict, app_ref: web.Application | None = None) -> web.Response:
        b64 = str(body.get("video_b64") or "").strip()
        if not b64:
            return web.json_response({"ok": False, "error": "video_b64 is required"}, status=400)
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64, validate=False)
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_base64"}, status=400)
        caption = str(body.get("caption") or "").strip()
        fade_ms = int(body.get("fade_ms", 350))
        duration_sec = float(body.get("duration_sec", 0.0) or 0.0)
        fit = "contain" if str(body.get("fit") or "cover").lower() == "contain" else "cover"
        loop_vid = bool(body.get("loop", False))
        include_audio = bool(body.get("audio", True))
        resp = await _decode_and_set_video_overlay(
            raw_bytes,
            caption=caption,
            fade_ms=fade_ms,
            duration_sec=duration_sec,
            fit=fit,
            loop_vid=loop_vid,
            include_audio=include_audio,
        )
        if resp.status == 200 and str(body.get("source") or "").strip() == "mcp" and app_ref is not None:
            br_ref = app_ref.get(voice_bridge_key) if voice_bridge_key is not None else None
            if br_ref is not None and getattr(br_ref, "copilot", None) is not None:
                try:
                    await br_ref.copilot.record_external_action(
                        {
                            "tool_name": "avatar_overlay",
                            "source": "cowork",
                            "risk": "read",
                            "headline": "Cowork · Stage video overlay",
                            "status": "ok",
                            "summary": caption[:96] or "Projected video onto live stage",
                        }
                    )
                except Exception:
                    pass
        return resp

    async def _decode_and_set_video_overlay(
        raw_bytes: bytes,
        *,
        caption: str,
        fade_ms: int,
        duration_sec: float,
        fit: str,
        loop_vid: bool,
        include_audio: bool,
    ) -> web.Response:
        try:
            loop = asyncio.get_running_loop()
            decoded = await loop.run_in_executor(
                hub._encode_pool,
                lambda: decode_overlay_video(raw_bytes, fit=fit, target_fps=VIDEO_FPS, include_audio=include_audio),
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"invalid_video: {exc}"}, status=400)
        hub.set_video_overlay(
            decoded["frames_jpeg"],
            decoded["pcm44_frames"],
            decoded["pcm48_frames"],
            caption=caption,
            fade_ms=fade_ms,
            loop=loop_vid,
            duration_sec=duration_sec,
            has_audio=decoded["has_audio"],
        )
        return web.json_response(
            {
                "ok": True,
                "overlay": hub.overlay_status(),
                "frames": decoded["frames"],
                "duration_s": decoded["duration_s"],
                "has_audio": decoded["has_audio"],
                "fade_ms": fade_ms,
                "fit": fit,
                "loop": loop_vid,
            }
        )

    async def live_overlay_video(req: web.Request):
        ctype = (req.content_type or "").lower()
        if "application/json" in ctype:
            try:
                body = await req.json()
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            return await _apply_video_overlay_json(body, req.app)
        raw_bytes = await req.read()
        if not raw_bytes:
            return web.json_response({"ok": False, "error": "empty video body"}, status=400)
        caption = str(req.query.get("caption") or "").strip()
        fade_ms = int(req.query.get("fade_ms", "350"))
        duration_sec = float(req.query.get("duration_sec", "0") or 0.0)
        fit = "contain" if str(req.query.get("fit") or "cover").lower() == "contain" else "cover"
        loop_vid = str(req.query.get("loop") or "0").lower() in ("1", "true", "yes")
        include_audio = str(req.query.get("audio") or "1").lower() not in ("0", "false", "no")
        return await _decode_and_set_video_overlay(
            raw_bytes,
            caption=caption,
            fade_ms=fade_ms,
            duration_sec=duration_sec,
            fit=fit,
            loop_vid=loop_vid,
            include_audio=include_audio,
        )

    async def live_overlay_clear(req: web.Request):
        fade_ms = 450
        if req.method == "POST" and "application/json" in (req.content_type or "").lower():
            try:
                body = await req.json()
                fade_ms = int(body.get("fade_ms", 450))
            except Exception:
                pass
        elif req.query.get("fade_ms"):
            try:
                fade_ms = int(req.query.get("fade_ms", "450"))
            except Exception:
                pass
        hub.clear_overlay(fade_ms=fade_ms)
        return web.json_response({"ok": True, "overlay": hub.overlay_status(), "fade_ms": fade_ms})

    async def live_portrait(req: web.Request):
        entity = _sanitize_entity_slug(req.query.get("entity") or str(hub.telemetry.get("entity") or "default"))
        loaded = _load_entity_portrait(portrait_repo_root, entity)
        if loaded is None:
            return web.json_response({"ok": False, "error": f"portrait not found for {entity}"}, status=404)
        raw, ctype, sha256 = loaded
        etag = f'"{sha256}"'
        inm = (req.headers.get("If-None-Match") or "").strip()
        inm_clean = inm[2:].strip() if inm.startswith("W/") else inm
        inm_clean = inm_clean.strip('"')
        cache_ctrl = "public, max-age=31536000, immutable" if req.query.get("v") else "public, max-age=300, must-revalidate"
        headers = {
            "ETag": etag,
            "X-Portrait-Sha256": sha256,
            "X-Portrait-Entity": entity,
            "Cache-Control": cache_ctrl,
            "Access-Control-Allow-Origin": "*",
        }
        if inm_clean and (inm_clean == sha256 or inm_clean == sha256[:12]):
            return web.Response(status=304, headers=headers)
        return web.Response(status=200, body=raw, content_type=ctype, headers=headers)

    async def live_snapshot(req: web.Request):
        inc_ov = str(req.query.get("include_overlay", "0")).strip().lower() in ("1", "true", "yes")
        pull_idle = str(req.query.get("pull_if_idle", "1")).strip().lower() not in ("0", "false", "no")
        fmt = str(req.query.get("format", "json")).strip().lower()
        snap = await hub.capture_live_snapshot(include_overlay=inc_ov, pull_if_idle=pull_idle)
        if snap is None or not snap.get("jpeg"):
            return web.json_response(
                {"ok": False, "camera_off": True, "error": "no live camera frame available"},
                status=404,
            )
        if fmt in ("jpeg", "jpg", "image"):
            return web.Response(
                status=200,
                body=snap["jpeg"],
                content_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store",
                    "X-Snapshot-Source": snap["source"],
                    "X-Snapshot-Captured-At": snap["captured_at"],
                    "Access-Control-Allow-Origin": "*",
                },
            )
        return web.json_response(
            {
                "ok": True,
                "mime_type": "image/jpeg",
                "width": snap["width"],
                "height": snap["height"],
                "captured_at": snap["captured_at"],
                "source": snap["source"],
                "entity": str(hub.telemetry.get("entity") or "default"),
                "mood": str(hub.telemetry.get("mood") or ""),
                "overlay_active": snap["overlay_active"],
                "jpeg_base64": base64.b64encode(snap["jpeg"]).decode("ascii"),
            }
        )

    async def health(req: web.Request):
        try:
            assert hub._http is not None
            async with hub._http.get(f"{engine_url}/health", timeout=aiohttp.ClientTimeout(total=3.0)) as r:
                data = await r.json()
                data["buf_frames"] = len(hub.frame_q)
                data["webrtc_peers"] = len(hub.pcs)
                data["ws_viewers"] = len(hub.ws_clients)
                data["video_active"] = hub.has_active_viewers()
                data["overlay"] = hub.overlay_status()
                data["pull_chunks_total"] = hub.pull_chunks_total
                data["webrtc_enabled"] = ENABLE_WEBRTC
                data["https_port"] = req.app[HTTPS_KEY]["port"]  # where a page on plain http can find the microphone
                gone = req.app[avatars_gone_key]() if avatars_gone_key in req.app else ()
                if gone:  # deleted in the studio; the engine holds an avatar until it restarts
                    data["available_entities"] = [e for e in data.get("available_entities") or [] if e not in gone]
                active_ent = _sanitize_entity_slug(req.query.get("entity") or str(data.get("entity") or "default"))
                portraits_map = {}
                for cand_ent in list(data.get("available_entities") or []) + [active_ent]:
                    slug = _sanitize_entity_slug(str(cand_ent))
                    if slug in portraits_map:
                        continue
                    loaded = _load_entity_portrait(portrait_repo_root, slug)
                    if loaded is not None:
                        _, _, sha = loaded
                        portraits_map[slug] = {
                            "url": f"/v1/live/portrait?entity={slug}&v={sha[:12]}",
                            "sha256": sha,
                        }
                if portraits_map:
                    data["portraits"] = portraits_map
                if active_ent in portraits_map:
                    data["portrait_url"] = portraits_map[active_ent]["url"]
                    data["portrait_sha256"] = portraits_map[active_ent]["sha256"]
                return web.json_response(data)
        except Exception:
            # the gateway is up before the engine: `sparklive up` reads the HTTPS port from this answer
            return web.json_response({"ok": False, "state": "booting", "https_port": req.app[HTTPS_KEY]["port"]}, status=503)

    async def proxy_get(req: web.Request, target_path: str):
        qs = f"?{req.query_string}" if req.query_string else ""
        assert hub._http is not None
        async with hub._http.get(f"{engine_url}{target_path}{qs}") as r:
            raw = await r.read()
            return web.Response(status=r.status, body=raw, content_type=r.content_type)

    @web.middleware
    async def cors_middleware(req: web.Request, handler):
        # Minds, keys and avatars are changed by this box's own page, never by a page from another site
        # that a browser on this network happens to have open. Apps that are not browsers send no such header.
        # Over plain http a browser says only where the page came from: `Origin`, on every request that
        # changes something.
        site, origin = req.headers.get("Sec-Fetch-Site"), req.headers.get("Origin")
        elsewhere = site == "cross-site" or (site is None and origin is not None and urlsplit(origin).netloc != req.host)
        if elsewhere:
            if req.path.startswith(("/v1/copilot/", "/v1/memory")):
                return web.json_response({"ok": False, "error": "Only this box's own page may access Co-Pilot or local memory."}, status=403)
            if req.method not in ("GET", "HEAD") and req.path.startswith(("/v1/mind/", "/v1/studio/")):
                return web.json_response({"ok": False, "error": "Only this box's own page may change it."}, status=403)
        if req.method == "OPTIONS":
            return web.Response(
                status=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, Authorization",
                },
            )
        resp = await handler(req)
        if not isinstance(resp, web.WebSocketResponse):
            resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        return resp

    def _strip_data_uri_b64(val: str) -> str:
        s = str(val or "").strip()
        if s.startswith("data:") and "," in s:
            return s.split(",", 1)[1].strip()
        return s

    async def proxy_images(req: web.Request, default_dst: str):
        """OpenAI-compatible /v1/images/generations & /v1/images/edits adapter for Glitter Qwen-Image.

        Supports:
          - Standard JSON text-to-image (/v1/images/generations)
          - Inline JSON single/multi-reference edits (`image` / `images` data URIs or base64)
          - Standard OpenAI multipart/form-data edits (`image` / `image[]` uploads)
        """
        assert hub._http is not None
        ctype = (req.content_type or "").lower()
        dst = default_dst
        payload: dict = {}
        if ctype.startswith("multipart/"):
            reader = await req.multipart()
            imgs_b64: list[str] = []
            while True:
                part = await reader.next()
                if part is None:
                    break
                name = str(part.name or "").strip()
                if name in ("image", "image[]", "images", "images[]"):
                    raw = await part.read(decode=False)
                    if raw:
                        imgs_b64.append(base64.b64encode(raw).decode("ascii"))
                else:
                    val = (await part.text()).strip()
                    if not val:
                        continue
                    if name in ("width", "height", "steps", "seed", "resolution"):
                        try:
                            payload[name] = int(val)
                        except ValueError:
                            pass
                    else:
                        payload[name] = val
            if len(imgs_b64) == 1:
                payload["image_b64"] = imgs_b64[0]
            elif len(imgs_b64) > 1:
                payload["images_b64"] = imgs_b64
            dst = "/v1/images/edits" if imgs_b64 else "/v1/images/generations"
        else:
            raw_body = await req.read()
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            inline_imgs: list[str] = []
            if isinstance(payload.get("images"), list):
                inline_imgs.extend(_strip_data_uri_b64(x) for x in payload.pop("images") if str(x or "").strip())
            if isinstance(payload.get("image"), str) and payload.get("image").strip():
                inline_imgs.insert(0, _strip_data_uri_b64(payload.pop("image")))
            if inline_imgs:
                if len(inline_imgs) == 1 and not payload.get("images_b64"):
                    payload["image_b64"] = inline_imgs[0]
                else:
                    existing = list(payload.get("images_b64") or [])
                    payload["images_b64"] = inline_imgs + [_strip_data_uri_b64(x) for x in existing]
                dst = "/v1/images/edits"
            elif payload.get("image_b64") or payload.get("images_b64"):
                if payload.get("image_b64"):
                    payload["image_b64"] = _strip_data_uri_b64(payload["image_b64"])
                if isinstance(payload.get("images_b64"), list):
                    payload["images_b64"] = [_strip_data_uri_b64(x) for x in payload["images_b64"] if str(x or "").strip()]
                dst = "/v1/images/edits"
        try:
            async with hub._http.post(
                f"{engine_url}{dst}",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300.0),
            ) as r:
                raw = await r.read()
                return web.Response(
                    status=r.status,
                    body=raw,
                    content_type=r.content_type or "application/json",
                )
        except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
            return web.Response(status=499)

    app = web.Application(client_max_size=64 * 1024 * 1024, middlewares=[cors_middleware])
    app[HTTPS_KEY] = {"port": 0}  # set by serve() once the HTTPS port is up
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/live/portrait", live_portrait)
    app.router.add_get("/v1/live/snapshot", live_snapshot)
    app.router.add_post("/v1/live/overlay", live_overlay)
    app.router.add_post("/v1/live/overlay_video", live_overlay_video)
    app.router.add_post("/v1/live/overlay/clear", live_overlay_clear)
    app.router.add_delete("/v1/live/overlay", live_overlay_clear)
    app.router.add_get("/ws/stream", ws_stream)
    app.router.add_post("/offer", offer)
    def _make_proxy_get(dst: str):
        async def _handler(req: web.Request):
            return await proxy_get(req, dst)
        return _handler

    def _make_proxy_post(dst: str):
        async def _handler(req: web.Request):
            return await proxy_post(req, dst)
        return _handler

    def _make_proxy_images(dst: str):
        async def _handler(req: web.Request):
            return await proxy_images(req, dst)
        return _handler

    for gpath in (
        "/v1/models",
        "/v1/limits",
        "/v1/sparkles",
        "/v1/live/state",
        "/v1/live/entities",
        "/v1/live/presets",
        "/v1/live/dynamic_pack",
        "/v1/live/motion_clips",
        "/v1/live/ltx_prompts",
    ):
        app.router.add_get(gpath, _make_proxy_get(gpath))
    routes = [
        ("/api/speak", "/v1/live/speak"),
        ("/api/preset", "/v1/live/preset"),
        ("/api/switch", "/v1/live/switch"),
        ("/api/mode", "/v1/live/mode"),
        ("/api/barge-in", "/v1/live/barge_in"),
        ("/v1/live/direct", "/v1/live/direct"),
        ("/v1/live/gesture", "/v1/live/gesture"),
        ("/v1/live/register_entity", "/v1/live/register_entity"),
        ("/v1/live/encode_anchor", "/v1/live/encode_anchor"),
        ("/v1/live/warm_voice_registers", "/v1/live/warm_voice_registers"),
        ("/v1/live/video_engine", "/v1/live/video_engine"),
        ("/v1/live/forge_gesture", "/v1/live/forge_gesture"),
        ("/v1/live/perform", "/v1/live/perform"),
        ("/v1/live/scene", "/v1/live/scene"),
        ("/v1/live/world", "/v1/live/world"),
        ("/v1/live/dream", "/v1/live/dream"),
        ("/v1/live/wake", "/v1/live/wake"),
        ("/v1/live/encode_prompt", "/v1/live/encode_prompt"),
        ("/v1/live/ltx_prompts", "/v1/live/ltx_prompts"),
        ("/v1/live/render_avatar_video", "/v1/live/render_avatar_video"),
        ("/v1/scenes/compile", "/v1/scenes/compile"),
        ("/v1/sparkles/load", "/v1/sparkles/load"),
        ("/v1/sparkles/unload", "/v1/sparkles/unload"),
        ("/v1/sparkles/prefetch", "/v1/sparkles/prefetch"),
        ("/v1/systemone", "/v1/systemone"),
        ("/v1/score", "/v1/score"),
        ("/v1/embeddings", "/v1/embeddings"),
        ("/v1/chat/warm", "/v1/chat/warm"),
        ("/v1/chat/interrupt", "/v1/chat/interrupt"),
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/v1/videos/generations", "/v1/videos/generations"),
        ("/v1/presence/turn", "/v1/presence/turn"),
        ("/v1/audio/speech", "/v1/audio/speech"),
        ("/v1/audio/transcriptions", "/v1/audio/transcriptions"),
        ("/v1/audio/encode", "/v1/audio/encode"),
        ("/v1/live/video_chunk", "/v1/live/video_chunk"),
        ("/v1/live/speak", "/v1/live/speak"),
        ("/v1/live/play_pcm", "/v1/live/play_pcm"),
        ("/v1/live/barge_in", "/v1/live/barge_in"),
        ("/v1/live/interrupt", "/v1/live/interrupt"),
        ("/v1/live/switch", "/v1/live/switch"),
        ("/v1/live/entity", "/v1/live/entity"),
        ("/v1/live/mode", "/v1/live/mode"),
    ]
    for src, dst in routes:
        app.router.add_post(src, _make_proxy_post(dst))
    app.router.add_post("/v1/images/generations", _make_proxy_images("/v1/images/generations"))
    app.router.add_post("/v1/images/edits", _make_proxy_images("/v1/images/edits"))

    # Serve embeddable zero-dep browser SDK (`/sdk/web/spark-live.js`)
    repo_root_path = Path(__file__).resolve().parent.parent
    sdk_web_dir = repo_root_path / "sdk" / "web"
    if sdk_web_dir.is_dir():
        app.router.add_static("/sdk/web", sdk_web_dir)

    # Mount Avatar Studio (`/studio`, `/v1/studio/*`) and Voice-Call Bridge (`/ws/call`, `/ws/agent`, `/v1/bridge/*`)
    repo_root_str = str(repo_root_path)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    try:
        from studio.api import AVATAR_RESTORE_KEY, AVATARS_GONE_KEY, MOTION_MANAGER_KEY, mount_studio_routes

        motion_manager_key = MOTION_MANAGER_KEY
        avatar_restore_key, avatars_gone_key = AVATAR_RESTORE_KEY, AVATARS_GONE_KEY
        mount_studio_routes(
            app,
            engine_url=engine_url,
            web_root=Path(web_root),
            is_live_active=hub.has_active_viewers,
        )
    except Exception as exc:
        _safe_print(f"[gateway] studio routes skipped: {exc}")
    try:
        from bridge.call_session import VOICE_BRIDGE_KEY, mount_bridge_routes

        voice_bridge_key = VOICE_BRIDGE_KEY
        bridge = mount_bridge_routes(app, engine_url=engine_url, hub=hub)
        from bridge.minds import MindStore, mount_mind_routes

        state_dir = Path(os.environ.get("SPARKLIVE_STATE_DIR") or (repo_root_path / "state"))
        mount_mind_routes(app, bridge=bridge, store=MindStore(state_dir))
        from bridge.memory import MemoryStore, mount_memory_routes
        from bridge.copilot import CopilotRuntime, mount_copilot_routes

        mem_store = mount_memory_routes(
            app,
            store=MemoryStore(state_dir, workspace_dir=repo_root_path),
            bridge=bridge,
        )
        copilot_rt = CopilotRuntime(
            state_dir=state_dir,
            memory=mem_store,
            broadcast_fn=bridge.broadcast,
            speak_prompt_fn=bridge.speak_approval_prompt,
            screen_status_fn=bridge.screen_status,
            default_workspace=repo_root_path,
        )
        mount_copilot_routes(app, copilot=copilot_rt, bridge=bridge, repo_root=repo_root_path)
        if motion_manager_key is not None and motion_manager_key in app:
            bridge.motions_for = app[motion_manager_key].inspect_entity_motions
    except Exception as exc:
        _safe_print(f"[gateway] bridge routes skipped: {exc}")

    return app


def main():
    default_web_root = str(Path(__file__).resolve().parent.parent / "web")
    ap = argparse.ArgumentParser(description="SparkLive WebRTC/WS media gateway (Glitter Sparkles)")
    ap.add_argument(
        "--engine-url",
        "--glitter-url",
        "--atlas-url",
        dest="engine_url",
        default="http://127.0.0.1:8791",
        help="Upstream Glitter `glitter serve-avatar` HTTP base URL",
    )
    ap.add_argument("--web-root", default=default_web_root)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument(
        "--https-port",
        type=lambda port: int(port) if port.strip().isdigit() else 0,  # "off", or left empty: no HTTPS
        default=os.environ.get("SPARKLIVE_HTTPS_PORT") or "0",
        help="Also serve HTTPS here, so browsers on other computers allow the microphone (0: off)",
    )
    args = ap.parse_args()
    state_dir = Path(os.environ.get("SPARKLIVE_STATE_DIR") or (Path(__file__).resolve().parent.parent / "state"))
    install_resilient_stdio(state_dir / "logs" / "gateway.log")
    tls_dir = state_dir / "tls"
    try:
        asyncio.run(serve(create_app(args.engine_url, Path(args.web_root)), args.host, args.port, args.https_port, tls_dir))
    except (web.GracefulExit, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
