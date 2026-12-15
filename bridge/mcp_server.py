#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency stdio MCP Server for SparkLive live two-way embodiment & ambient presence.

Runs cleanly with pure Python stdlib (zero pip dependencies required!) so Claude Desktop,
Google Antigravity, Claude Code, Codex, and Cursor can always launch it even outside a venv.

Capabilities:
  - Ambient & expressive stage control (`avatar_speak`, `avatar_direct`, `avatar_perform`,
    `avatar_overlay`, `avatar_clear_overlay`, `avatar_list`, `avatar_switch`, `avatar_status`)
  - Live two-way voice & webcam conversation over `/ws/agent` (`avatar_listen`, `avatar_converse`),
    keeping a persistent background `/ws/agent` connection open so the Studio Mind panel turns green
    and Claude Desktop / Antigravity can hold continuous voice calls with live webcam vision.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import hashlib
import json
import os
from pathlib import Path
import ssl
import struct
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

try:
    from .embodiment import EmbodimentDirector, StreamingSentenceSplitter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bridge.embodiment import EmbodimentDirector, StreamingSentenceSplitter

AVATAR_URL = os.environ.get("SPARKLIVE_URL", "http://127.0.0.1:8790").rstrip("/")
DEFAULT_ENTITY = os.environ.get("SPARKLIVE_ENTITY", "")

_director = EmbodimentDirector()

DEFAULT_LISTEN_TIMEOUT_SEC = 45.0
MAX_LISTEN_TIMEOUT_SEC = 120.0
MIN_LISTEN_TIMEOUT_SEC = 0.05
MCP_AGENT_NAME = "Claude Desktop / MCP"
MCP_AGENT_ADAPTER = "mcp-agent"


def _base_url() -> str:
    return (AVATAR_URL or os.environ.get("SPARKLIVE_URL", "http://127.0.0.1:8790")).rstrip("/")


def _is_insecure_tls() -> bool:
    return os.environ.get("SPARKLIVE_INSECURE_TLS", "").strip().lower() in ("1", "true", "yes")


def _agent_auth_headers() -> dict[str, str]:
    tok = os.environ.get("SPARKLIVE_AGENT_TOKEN", "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _clean_b64_jpeg(val: str) -> str:
    clean = str(val or "").strip()
    if clean.startswith("data:") and "," in clean:
        clean = clean.split(",", 1)[1].strip()
    return clean


def _clamp_timeout(raw: Any, default: float = DEFAULT_LISTEN_TIMEOUT_SEC) -> float:
    try:
        val = float(raw) if raw is not None else default
    except (TypeError, ValueError):
        val = default
    return max(MIN_LISTEN_TIMEOUT_SEC, min(MAX_LISTEN_TIMEOUT_SEC, val))


def _http_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    url = f"{_base_url()}{path}"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    ctx = ssl._create_unverified_context() if (url.startswith("https://") and _is_insecure_tls()) else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if body.strip():
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    parsed.setdefault("ok", False)
                    parsed.setdefault("status", exc.code)
                    return parsed
            except json.JSONDecodeError:
                pass
        raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {body.strip() or exc.reason}") from exc


class _McpStdlibWebSocket:
    """Minimal zero-dependency RFC 6455 asyncio WebSocket client (`ws://` and `wss://`)."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._r = reader
        self._w = writer
        self._write_lock = asyncio.Lock()
        self.closed = False

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        insecure: bool = False,
        timeout: float = 10.0,
    ) -> "_McpStdlibWebSocket":
        parsed = urllib.parse.urlsplit(url)
        use_tls = parsed.scheme in ("wss", "https")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_ctx: ssl.SSLContext | None = None
        if use_tls:
            ssl_ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None),
            timeout=timeout,
        )
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in (headers or {}).items():
            req_lines.append(f"{k}: {v}")
        req_lines.append("")
        req_lines.append("")
        writer.write("\r\n".join(req_lines).encode("ascii"))
        await writer.drain()

        status_line = (await asyncio.wait_for(reader.readline(), timeout=timeout)).decode("latin-1", errors="replace").strip()
        if " 101 " not in status_line:
            writer.close()
            raise RuntimeError(f"WebSocket handshake failed: {status_line}")

        resp_headers: dict[str, str] = {}
        while True:
            hline = (await asyncio.wait_for(reader.readline(), timeout=timeout)).decode("latin-1", errors="replace")
            if hline in ("", "\r\n", "\n"):
                break
            if ":" in hline:
                k, v = hline.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if resp_headers.get("sec-websocket-accept") != expected_accept:
            writer.close()
            raise RuntimeError("Invalid Sec-WebSocket-Accept from server")
        return cls(reader, writer)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed:
            return
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            self._w.write(bytes(hdr) + masked)
            await self._w.drain()

    async def send_json(self, obj: dict[str, Any]) -> None:
        await self._send_frame(0x1, json.dumps(obj).encode("utf-8"))

    async def recv_text(self) -> str | None:
        chunks: list[bytes] = []
        while True:
            try:
                hdr = await self._r.readexactly(2)
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                self.closed = True
                return None
            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            try:
                if length == 126:
                    length = struct.unpack("!H", await self._r.readexactly(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", await self._r.readexactly(8))[0]
                mask = await self._r.readexactly(4) if masked else b""
                payload = await self._r.readexactly(length) if length > 0 else b""
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                self.closed = True
                return None
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:  # close
                self.closed = True
                return None
            if opcode == 0x9:  # ping -> pong
                try:
                    await self._send_frame(0xA, payload)
                except Exception:
                    self.closed = True
                    return None
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x0):
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")

    async def close(self) -> None:
        if not self.closed:
            try:
                await self._send_frame(0x8, b"")
            except Exception:
                pass
            self.closed = True
        try:
            self._w.close()
            await self._w.wait_closed()
        except Exception:
            pass


def _http_to_ws_agent_url(base_url: str, agent_name: str = MCP_AGENT_NAME) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.startswith("https://"):
        clean = "wss://" + clean[len("https://") :]
    elif clean.startswith("http://"):
        clean = "ws://" + clean[len("http://") :]
    if "/ws/agent" not in clean:
        clean = f"{clean}/ws/agent"
    sep = "&" if "?" in clean else "?"
    return f"{clean}{sep}name={urllib.parse.quote(agent_name)}"


class _AgentWSSession:
    """Persistent background `/ws/agent` session keeping SparkLive connected across MCP tool turns."""

    def __init__(self) -> None:
        self._thread_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

        # Owned exclusively by self._loop
        self._connect_lock: asyncio.Lock | None = None
        self._ws: _McpStdlibWebSocket | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._turn_queue: asyncio.Queue[dict[str, Any]] | None = None
        self._connected_base_url: str = ""
        self._connected_entity: str = ""
        self._pending_turn_id: str = ""

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._thread_lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            ready = threading.Event()
            holder: list[asyncio.AbstractEventLoop] = []

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._connect_lock = asyncio.Lock()
                self._turn_queue = asyncio.Queue()
                holder.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            t = threading.Thread(target=_runner, name="sparklive-mcp-ws-agent", daemon=True)
            t.start()
            ready.wait(timeout=5.0)
            self._loop = holder[0]
            self._thread = t
            return self._loop

    def _maybe_enable_bridge_agent_ws(self, base_url: str, entity: str) -> None:
        """Ensure VoiceCallBridge routes turns to `/ws/agent` if it isn't already using `agent-ws`."""
        if not base_url.startswith(("http://", "https://")):
            return
        headers = _agent_auth_headers()
        ctx = ssl._create_unverified_context() if (base_url.startswith("https://") and _is_insecure_tls()) else None
        try:
            get_req = urllib.request.Request(
                f"{base_url}/v1/bridge/config",
                headers={"Accept": "application/json", **headers},
                method="GET",
            )
            with urllib.request.urlopen(get_req, timeout=2.5, context=ctx) as resp:
                cur = json.loads(resp.read().decode("utf-8"))
                cfg = cur.get("config") if isinstance(cur, dict) else {}
                if isinstance(cfg, dict) and (
                    cfg.get("active_adapter") == "agent-ws" or cfg.get("kind") == "agent-ws"
                ):
                    return
        except Exception:
            # Server may be a standalone `/ws/agent` harness without `/v1/bridge/config`
            return

        patch: dict[str, Any] = {"kind": "agent-ws"}
        if entity:
            patch["entity"] = entity
        try:
            post_req = urllib.request.Request(
                f"{base_url}/v1/bridge/config",
                data=json.dumps(patch).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json", **headers},
                method="POST",
            )
            with urllib.request.urlopen(post_req, timeout=3.0, context=ctx):
                pass
        except Exception:
            pass

    async def _close_current_async(self) -> None:
        task, self._reader_task = self._reader_task, None
        ws, self._ws = self._ws, None
        self._connected_base_url = ""
        self._connected_entity = ""
        self._pending_turn_id = ""
        if ws is not None:
            await ws.close()
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        if self._turn_queue is not None:
            while not self._turn_queue.empty():
                try:
                    self._turn_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

    async def _read_loop(self, ws: _McpStdlibWebSocket) -> None:
        assert self._turn_queue is not None
        while not ws.closed:
            raw = await ws.recv_text()
            if raw is None:
                break
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            mtype = str(msg.get("type") or "")
            if mtype == "user.speech_start":
                # Barge-in invalidated any unanswered previous turn
                self._pending_turn_id = ""
            elif mtype in ("user.turn", "user_turn"):
                text = str(msg.get("text") or "").strip()
                if not text:
                    continue
                item = dict(msg)
                item["_received_at"] = time.monotonic()
                while self._turn_queue.qsize() >= 16:
                    try:
                        self._turn_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                self._turn_queue.put_nowait(item)

    async def _ensure_connected_async(self, base_url: str, entity: str) -> None:
        assert self._connect_lock is not None
        async with self._connect_lock:
            if (
                self._ws is not None
                and not self._ws.closed
                and self._connected_base_url == base_url
                and self._reader_task is not None
                and not self._reader_task.done()
            ):
                if entity and entity != self._connected_entity:
                    await self._ws.send_json(
                        {
                            "type": "agent.hello",
                            "name": MCP_AGENT_NAME,
                            "adapter": MCP_AGENT_ADAPTER,
                            "entity": entity,
                        }
                    )
                    self._connected_entity = entity
                return

            await self._close_current_async()
            await asyncio.to_thread(self._maybe_enable_bridge_agent_ws, base_url, entity)
            ws_url = _http_to_ws_agent_url(base_url, MCP_AGENT_NAME)
            ws = await _McpStdlibWebSocket.connect(
                ws_url,
                headers=_agent_auth_headers(),
                insecure=_is_insecure_tls(),
                timeout=10.0,
            )
            hello_payload: dict[str, Any] = {
                "type": "agent.hello",
                "name": MCP_AGENT_NAME,
                "adapter": MCP_AGENT_ADAPTER,
                "entity": entity,
            }
            await ws.send_json(hello_payload)
            self._ws = ws
            self._connected_base_url = base_url
            self._connected_entity = entity
            self._reader_task = asyncio.create_task(self._read_loop(ws))

    async def _set_listening_async(
        self,
        *,
        active: bool,
        entity: str = "",
        timeout_sec: float = 0.0,
    ) -> None:
        ws = self._ws
        if ws is None or ws.closed:
            return
        payload: dict[str, Any] = {"type": "agent.listening", "active": bool(active)}
        if entity:
            payload["entity"] = entity
        if active and timeout_sec > 0:
            payload["timeout_sec"] = round(float(timeout_sec), 2)
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    async def _wait_for_turn_async(self, base_url: str, entity: str, timeout_sec: float) -> dict[str, Any]:
        await self._ensure_connected_async(base_url, entity)
        assert self._turn_queue is not None
        deadline = time.monotonic() + timeout_sec
        await self._set_listening_async(active=True, entity=entity, timeout_sec=timeout_sec)
        try:
            while True:
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    return {"timed_out": True}
                try:
                    item = await asyncio.wait_for(self._turn_queue.get(), timeout=min(0.25, remaining))
                except asyncio.TimeoutError:
                    if self._ws is None or self._ws.closed:
                        if time.monotonic() < deadline:
                            await self._ensure_connected_async(base_url, entity)
                            await self._set_listening_async(
                                active=True,
                                entity=entity,
                                timeout_sec=max(1.0, deadline - time.monotonic()),
                            )
                    continue
                # Drop stale turns queued long before the current listen window
                if (time.monotonic() - float(item.get("_received_at") or now)) > 45.0:
                    continue
                tid = str(item.get("turn_id") or "")
                self._pending_turn_id = tid
                return item
        finally:
            await self._set_listening_async(active=False, entity=entity)

    async def _reply_if_pending_async(
        self,
        base_url: str,
        text: str,
        *,
        tone: str = "",
        mood: str = "",
        gesture: str = "",
        explicit_turn_id: str = "",
    ) -> str | None:
        tid = explicit_turn_id or self._pending_turn_id
        if not tid:
            return None
        if self._ws is None or self._ws.closed or self._connected_base_url != base_url:
            self._pending_turn_id = ""
            return None
        if tid == self._pending_turn_id:
            self._pending_turn_id = ""
        try:
            await self._ws.send_json(
                {
                    "type": "assistant.action",
                    "turn_id": tid,
                    "action": {
                        "tool_name": "avatar_converse",
                        "source": "cowork",
                        "risk": "read",
                        "headline": "Cowork · Live reply",
                        "status": "ok",
                        "summary": text[:96],
                        "detail": text,
                    },
                }
            )
            if mood or gesture:
                direct_msg: dict[str, Any] = {"type": "assistant.direct", "turn_id": tid}
                if mood:
                    direct_msg["mood"] = mood
                if gesture:
                    direct_msg["gesture"] = gesture
                await self._ws.send_json(direct_msg)
            delta_msg: dict[str, Any] = {"type": "assistant.text_delta", "turn_id": tid, "text": text}
            if tone:
                delta_msg["tone"] = tone
            await self._ws.send_json(delta_msg)
            await self._ws.send_json({"type": "assistant.turn_end", "turn_id": tid})
            return tid
        except Exception:
            await self._close_current_async()
            return None

    def ensure_connected(self, base_url: str, entity: str = "") -> None:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(self._ensure_connected_async(base_url, entity), loop)
        fut.result(timeout=12.0)

    def wait_for_turn(self, base_url: str, *, entity: str = "", timeout_sec: float = DEFAULT_LISTEN_TIMEOUT_SEC) -> dict[str, Any]:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(self._wait_for_turn_async(base_url, entity, timeout_sec), loop)
        return fut.result(timeout=timeout_sec + 15.0)

    def reply_if_pending(
        self,
        base_url: str,
        text: str,
        *,
        tone: str = "",
        mood: str = "",
        gesture: str = "",
        explicit_turn_id: str = "",
    ) -> str | None:
        if self._loop is None or self._thread is None or not self._thread.is_alive():
            return None
        fut = asyncio.run_coroutine_threadsafe(
            self._reply_if_pending_async(
                base_url,
                text,
                tone=tone,
                mood=mood,
                gesture=gesture,
                explicit_turn_id=explicit_turn_id,
            ),
            self._loop,
        )
        return fut.result(timeout=10.0)

    def close(self) -> None:
        with self._thread_lock:
            loop = self._loop
            thread = self._thread
            if loop is None or thread is None or not thread.is_alive():
                self._loop = None
                self._thread = None
                return
            try:
                fut = asyncio.run_coroutine_threadsafe(self._close_current_async(), loop)
                fut.result(timeout=3.0)
            except Exception:
                pass
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2.0)
            self._loop = None
            self._thread = None


_agent_session = _AgentWSSession()
atexit.register(_agent_session.close)


def close_agent_session() -> None:
    """Close any open background `/ws/agent` connection (useful for clean shutdown in tests)."""
    _agent_session.close()


TOOLS: list[dict[str, Any]] = [
    {
        "name": "avatar_speak",
        "description": (
            "Speak aloud through the live SparkLive avatar (Drama 3 / Kokoro MLX voice + 25 fps FlashHead lip-sync). "
            "Automatically chunks long text into natural clauses and picks expressive voice registers."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Spoken text (optional inline cues: [laughs], [sighs], [whispering]). A tone cue holds until another one or [normal].",
                },
                "tone": {
                    "type": "string",
                    "enum": ["warm", "curious", "playful", "excited", "soft", "thoughtful", "whisper", "neutral"],
                    "description": "Optional explicit delivery tone.",
                },
                "interrupt": {"type": "boolean", "description": "Stop any currently playing speech first."},
                "entity": {"type": "string", "description": "Optional avatar slug override."},
            },
        },
    },
    {
        "name": "avatar_direct",
        "description": "Set the avatar's facial mood or trigger a subtle physical gesture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mood": {"type": "string", "description": "Mood name (e.g. warm, smile, curious, think, surprised, frown)."},
                "gesture": {"type": "string", "description": "Gesture name (e.g. nod, wave, laugh, shrug, thumbs-up, head-shake)."},
            },
        },
    },
    {
        "name": "avatar_perform",
        "description": (
            "Trigger a seamless filmed 25 fps gesture/performance clip on the live avatar stage "
            "(or list available motion clips when list_only=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "gesture": {
                    "type": "string",
                    "description": "Gesture or filmed motion clip id to perform (e.g. nod, wave, laugh, thoughtful, or clip id from list_only=true).",
                },
                "clip": {"type": "string", "description": "Optional alias for gesture / motion clip id."},
                "mood": {"type": "string", "description": "Optional mood to adopt alongside the performance."},
                "entity": {"type": "string", "description": "Optional avatar slug when listing clips."},
                "list_only": {
                    "type": "boolean",
                    "description": "If true, list available motion clips via GET /v1/live/motion_clips without triggering playback.",
                },
            },
        },
    },
    {
        "name": "avatar_list",
        "description": "List all available avatars, the active avatar on stage, their configured minds, and ready filmed motion clips.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_motions": {
                    "type": "boolean",
                    "description": "Include ready motion clips inventory for the active avatar (default true).",
                },
            },
        },
    },
    {
        "name": "avatar_switch",
        "description": "Switch the active avatar on the live 25 fps stage.",
        "inputSchema": {
            "type": "object",
            "required": ["entity"],
            "properties": {
                "entity": {"type": "string", "description": "Avatar slug to switch onto stage (e.g. 'mira')."},
                "mood": {"type": "string", "description": "Optional initial mood (e.g. 'warm', 'curious', 'playful')."},
            },
        },
    },
    {
        "name": "avatar_listen",
        "description": (
            "Connect to SparkLive's live `/ws/agent` voice bridge and wait for the next spoken turn from the human caller on stage. "
            "Keeps the `/ws/agent` link open in the background (turning the Studio Mind indicator green) and optionally includes "
            "the caller's live webcam JPEG frame as an image block."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_sec": {
                    "type": "number",
                    "description": "Maximum seconds to wait for the human caller to speak (default 45, max 120).",
                },
                "include_camera": {
                    "type": "boolean",
                    "description": "If true (default), include the caller's live screen-share or webcam JPEG snapshot as an MCP image content block when present.",
                },
                "entity": {"type": "string", "description": "Optional avatar slug context."},
            },
        },
    },
    {
        "name": "avatar_converse",
        "description": (
            "Hold a natural two-way live voice conversation turn in a single tool call: speaks `text` aloud through the 25 fps avatar "
            "(answering any pending `/ws/agent` turn or initiating speech) and optionally waits for and returns the human caller's "
            "next spoken reply plus their webcam snapshot."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Spoken text to say aloud right now (supports inline cues like [laughs], [sighs], [whispering]).",
                },
                "tone": {
                    "type": "string",
                    "enum": ["warm", "curious", "playful", "excited", "soft", "thoughtful", "whisper", "neutral"],
                    "description": "Optional expressive voice register.",
                },
                "mood": {"type": "string", "description": "Optional facial mood while speaking."},
                "gesture": {"type": "string", "description": "Optional gesture to perform while speaking."},
                "interrupt": {"type": "boolean", "description": "Stop any currently playing speech first."},
                "wait_for_reply": {
                    "type": "boolean",
                    "description": "If true (default), wait for and return the human caller's spoken response over `/ws/agent`.",
                },
                "timeout_sec": {
                    "type": "number",
                    "description": "Maximum seconds to wait for the human caller's reply when wait_for_reply=true (default 45, max 120).",
                },
                "include_camera": {
                    "type": "boolean",
                    "description": "If true (default), attach the caller's live screen-share or webcam JPEG snapshot as an MCP image block when available.",
                },
                "turn_id": {
                    "type": "string",
                    "description": "Optional explicit `/ws/agent` turn_id being answered.",
                },
                "entity": {"type": "string", "description": "Optional avatar slug override."},
            },
        },
    },
    {
        "name": "avatar_overlay",
        "description": "Display a local image file (screenshot, chart, diagram) as a smooth fade-in overlay on the avatar video stream.",
        "inputSchema": {
            "type": "object",
            "required": ["image_path"],
            "properties": {
                "image_path": {"type": "string", "description": "Absolute path to a PNG/JPEG/WebP image file."},
                "caption": {"type": "string", "description": "Optional short caption."},
                "duration_sec": {"type": "number", "description": "Auto-fade duration in seconds (0 = stay until cleared)."},
            },
        },
    },
    {
        "name": "avatar_clear_overlay",
        "description": "Fade the video stream back from an active overlay to the live avatar face.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "avatar_status",
        "description": "Check SparkLive health, loaded avatars, active mode, and live capabilities.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _resolve_entity(explicit: str = "") -> str:
    if explicit:
        return explicit
    if DEFAULT_ENTITY:
        return DEFAULT_ENTITY
    try:
        h = _http_json("GET", "/health", timeout=3.0)
        return str(h.get("entity") or "default")
    except Exception:
        return "default"


def _speak_via_http(
    text: str,
    *,
    tone: str = "",
    interrupt: bool = False,
    entity: str = "",
) -> dict[str, Any]:
    if interrupt:
        try:
            _http_json("POST", "/v1/live/barge_in", {}, timeout=3.0)
        except Exception:
            pass
    eff_entity = _resolve_entity(entity)
    splitter = StreamingSentenceSplitter()
    segs = splitter.push(text) + splitter.flush()
    sent = 0
    plan = None
    for seg in segs:
        plan = _director.plan_segment(seg, explicit_tone=tone, previous=plan)
        if not plan.text:
            continue
        speak_payload = plan.to_speak_payload(eff_entity, queue=(sent > 0))
        speak_payload["source"] = "mcp"
        _http_json("POST", "/v1/live/speak", speak_payload)
        sent += 1
    return {"ok": True, "entity": eff_entity, "segments": sent}


def _format_user_turn_result(
    turn_msg: dict[str, Any],
    *,
    fallback_entity: str,
    include_camera: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if turn_msg.get("timed_out"):
        return (
            {
                "ok": True,
                "timed_out": True,
                "turn_id": None,
                "text": "",
                "entity": fallback_entity,
                "has_camera_snapshot": False,
            },
            [],
        )
    turn_id = str(turn_msg.get("turn_id") or "")
    user_text = str(turn_msg.get("text") or "").strip()
    turn_entity = str(turn_msg.get("avatar") or turn_msg.get("entity") or fallback_entity)
    social_hint = str(turn_msg.get("social_hint") or "").strip()
    snap_b64 = _clean_b64_jpeg(str(turn_msg.get("snapshot_b64") or ""))
    has_snap = bool(snap_b64)

    out: dict[str, Any] = {
        "ok": True,
        "turn_id": turn_id,
        "text": user_text,
        "entity": turn_entity,
        "has_camera_snapshot": has_snap,
    }
    if social_hint:
        out["social_hint"] = social_hint

    extra_blocks: list[dict[str, Any]] = []
    if include_camera and has_snap:
        extra_blocks.append({"type": "image", "data": snap_b64, "mimeType": "image/jpeg"})
    return out, extra_blocks


def _execute_tool(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if name == "avatar_speak":
        text = str(args.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "text is required"}, []
        tone = str(args.get("tone") or "")
        interrupt = bool(args.get("interrupt"))
        entity = _resolve_entity(str(args.get("entity") or ""))
        if not interrupt:
            answered_tid = _agent_session.reply_if_pending(_base_url(), text, tone=tone)
            if answered_tid is not None:
                splitter = StreamingSentenceSplitter()
                segs = [s for s in (splitter.push(text) + splitter.flush()) if s.strip()]
                return {"ok": True, "entity": entity, "segments": max(1, len(segs)), "turn_id": answered_tid}, []
        return _speak_via_http(text, tone=tone, interrupt=interrupt, entity=entity), []

    if name == "avatar_direct":
        payload: dict[str, Any] = {"source": "mcp"}
        if args.get("mood"):
            payload["mood"] = str(args["mood"])
        if args.get("gesture"):
            payload["gesture"] = str(args["gesture"])
        return _http_json("POST", "/v1/live/direct", payload, timeout=5.0), []

    if name == "avatar_perform":
        if bool(args.get("list_only")):
            ent = str(args.get("entity") or "").strip()
            qs = f"?entity={urllib.parse.quote(ent)}" if ent else ""
            inv = _http_json("GET", f"/v1/live/motion_clips{qs}", timeout=8.0)
            if isinstance(inv, dict) and "ok" not in inv:
                inv = {"ok": True, **inv}
            return inv, []
        clip_or_gesture = str(args.get("gesture") or args.get("clip") or args.get("action") or "").strip()
        mood = str(args.get("mood") or "").strip()
        if not clip_or_gesture and not mood:
            return {"ok": False, "error": "gesture (or clip/mood) is required unless list_only=True"}, []
        payload = {"source": "mcp"}
        if clip_or_gesture:
            payload["gesture"] = clip_or_gesture
            payload["clip"] = clip_or_gesture
        if mood:
            payload["mood"] = mood
        return _http_json("POST", "/v1/live/perform", payload, timeout=10.0), []

    if name == "avatar_list":
        state: dict[str, Any] = {}
        studio: dict[str, Any] = {}
        got_any = False
        try:
            s_resp = _http_json("GET", "/v1/live/state", timeout=5.0)
            if isinstance(s_resp, dict) and s_resp.get("ok", True):
                state = s_resp
                got_any = True
        except Exception:
            pass
        if not state:
            try:
                h_resp = _http_json("GET", "/health", timeout=5.0)
                if isinstance(h_resp, dict) and h_resp.get("ok", True):
                    state = h_resp
                    got_any = True
            except Exception:
                pass
        try:
            st_resp = _http_json("GET", "/v1/studio/avatars", timeout=8.0)
            if isinstance(st_resp, dict) and st_resp.get("ok", True):
                studio = st_resp
                got_any = True
        except Exception:
            pass

        if not got_any:
            return {"ok": False, "error": f"Unable to reach SparkLive gateway at {_base_url()}"}, []

        active_entity = str(state.get("entity") or state.get("active_entity") or DEFAULT_ENTITY or "")
        avail = list(state.get("available_entities") or state.get("entities") or [])
        raw_avatars = studio.get("avatars") if isinstance(studio.get("avatars"), list) else []

        avatars_out: list[dict[str, Any]] = []
        seen_slugs: set[str] = set()
        for item in raw_avatars:
            if not isinstance(item, dict):
                continue
            slug = str(item.get("slug") or item.get("entity") or "").strip()
            if not slug:
                continue
            seen_slugs.add(slug)
            entry = dict(item)
            entry["on_stage"] = slug == active_entity
            if "mind" not in entry:
                try:
                    m_resp = _http_json("GET", f"/v1/mind/{urllib.parse.quote(slug)}", timeout=2.0)
                    if isinstance(m_resp, dict) and m_resp.get("ok"):
                        entry["mind"] = m_resp.get("mind")
                        entry["needs"] = m_resp.get("needs", "")
                except Exception:
                    pass
            avatars_out.append(entry)

        for slug in avail:
            s = str(slug).strip()
            if not s or s in seen_slugs:
                continue
            seen_slugs.add(s)
            entry = {"slug": s, "name": s.title(), "on_stage": s == active_entity}
            try:
                m_resp = _http_json("GET", f"/v1/mind/{urllib.parse.quote(s)}", timeout=2.0)
                if isinstance(m_resp, dict) and m_resp.get("ok"):
                    entry["mind"] = m_resp.get("mind")
                    entry["needs"] = m_resp.get("needs", "")
            except Exception:
                pass
            avatars_out.append(entry)

        ready_clips: list[dict[str, Any]] = []
        if bool(args.get("include_motions", True)):
            try:
                qs = f"?entity={urllib.parse.quote(active_entity)}" if active_entity else ""
                m_inv = _http_json("GET", f"/v1/live/motion_clips{qs}", timeout=5.0)
                if isinstance(m_inv, dict):
                    std_list = m_inv.get("standard") or m_inv.get("clips") or []
                    if isinstance(std_list, list):
                        ready_clips = [
                            c for c in std_list if isinstance(c, dict) and c.get("ready", True) is not False
                        ]
            except Exception:
                pass
            if not ready_clips and isinstance(studio.get("motion_clips"), list):
                ready_clips = [c for c in studio["motion_clips"] if isinstance(c, dict)]

        if not avail and seen_slugs:
            avail = sorted(seen_slugs)

        return (
            {
                "ok": True,
                "active_entity": active_entity,
                "mood": state.get("mood", ""),
                "speaking": bool(state.get("speaking", False)),
                "active_clip": state.get("active_clip"),
                "available_entities": avail,
                "avatars": avatars_out,
                "ready_motion_clips": ready_clips,
            },
            [],
        )

    if name == "avatar_switch":
        slug = str(args.get("entity") or "").strip().lower()
        if not slug:
            return {"ok": False, "error": "entity is required"}, []
        payload = {"entity": slug}
        if args.get("mood"):
            payload["mood"] = str(args["mood"]).strip()
        return _http_json("POST", "/v1/live/switch", payload, timeout=15.0), []

    if name == "avatar_listen":
        timeout_sec = _clamp_timeout(args.get("timeout_sec"), DEFAULT_LISTEN_TIMEOUT_SEC)
        include_camera = bool(args.get("include_camera", True))
        entity = _resolve_entity(str(args.get("entity") or ""))
        try:
            turn_msg = _agent_session.wait_for_turn(_base_url(), entity=entity, timeout_sec=timeout_sec)
        except Exception as exc:
            return {"ok": False, "error": f"Failed to listen on /ws/agent: {exc}"}, []
        return _format_user_turn_result(turn_msg, fallback_entity=entity, include_camera=include_camera)

    if name == "avatar_converse":
        text = str(args.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "text is required"}, []
        tone = str(args.get("tone") or "")
        mood = str(args.get("mood") or "")
        gesture = str(args.get("gesture") or "")
        interrupt = bool(args.get("interrupt", False))
        wait_for_reply = bool(args.get("wait_for_reply", True))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"), DEFAULT_LISTEN_TIMEOUT_SEC)
        include_camera = bool(args.get("include_camera", True))
        explicit_turn_id = str(args.get("turn_id") or "").strip()
        entity = _resolve_entity(str(args.get("entity") or ""))
        base = _base_url()

        if wait_for_reply:
            try:
                _agent_session.ensure_connected(base, entity=entity)
            except Exception as exc:
                return {"ok": False, "error": f"Failed to connect to /ws/agent: {exc}"}, []

        answered_tid = None
        if not interrupt:
            answered_tid = _agent_session.reply_if_pending(
                base,
                text,
                tone=tone,
                mood=mood,
                gesture=gesture,
                explicit_turn_id=explicit_turn_id,
            )

        if answered_tid is not None:
            delivered_via = "agent_ws"
        else:
            if mood or gesture:
                direct_payload: dict[str, Any] = {"source": "mcp"}
                if mood:
                    direct_payload["mood"] = mood
                if gesture:
                    direct_payload["gesture"] = gesture
                try:
                    _http_json("POST", "/v1/live/direct", direct_payload, timeout=5.0)
                except Exception:
                    pass
            _speak_via_http(text, tone=tone, interrupt=interrupt, entity=entity)
            delivered_via = "live_speak"

        if not wait_for_reply:
            return (
                {
                    "ok": True,
                    "spoke": text,
                    "delivered_via": delivered_via,
                    "answered_turn_id": answered_tid,
                    "entity": entity,
                    "waited_for_reply": False,
                },
                [],
            )

        try:
            turn_msg = _agent_session.wait_for_turn(base, entity=entity, timeout_sec=timeout_sec)
        except Exception as exc:
            return {"ok": False, "error": f"Spoke turn, but failed waiting on /ws/agent: {exc}"}, []

        turn_out, extra_blocks = _format_user_turn_result(turn_msg, fallback_entity=entity, include_camera=include_camera)
        merged: dict[str, Any] = {
            "ok": True,
            "spoke": text,
            "delivered_via": delivered_via,
            "answered_turn_id": answered_tid,
            **turn_out,
        }
        return merged, extra_blocks

    if name == "avatar_overlay":
        p = Path(str(args.get("image_path") or "")).expanduser()
        if not p.is_file():
            return {"ok": False, "error": f"file not found: {p}"}, []
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return (
            _http_json(
                "POST",
                "/v1/live/overlay",
                {
                    "image_b64": b64,
                    "caption": str(args.get("caption") or ""),
                    "duration_sec": float(args.get("duration_sec") or 0.0),
                    "source": "mcp",
                },
                timeout=10.0,
            ),
            [],
        )

    if name == "avatar_clear_overlay":
        return _http_json("POST", "/v1/live/overlay/clear", {}, timeout=5.0), []

    if name == "avatar_status":
        return _http_json("GET", "/health", timeout=5.0), []

    return {"ok": False, "error": f"unknown tool: {name}"}, []


def handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a tool by name and return its JSON dictionary result."""
    out, _ = _execute_tool(name, args)
    return out


def call_tool_mcp(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a tool and format the full MCP `tools/call` response (including optional image blocks)."""
    try:
        out, extra_blocks = _execute_tool(name, args)
        content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(out)}]
        content.extend(extra_blocks)
        return {"content": content, "isError": not bool(out.get("ok", True))}
    except Exception as exc:
        return {
            "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
            "isError": True,
        }


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    rid = req.get("id")
    has_id = "id" in req and rid is not None
    method = str(req.get("method") or "")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    if method == "initialize":
        requested_proto = str(params.get("protocolVersion") or "")
        negotiated_proto = "2025-03-26" if requested_proto == "2025-03-26" else "2024-11-05"
        res: dict[str, Any] = {
            "protocolVersion": negotiated_proto,
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {},
            },
            "serverInfo": {"name": "sparklive-mcp", "version": "0.5.0"},
        }
    elif method == "notifications/initialized" or method.startswith("notifications/"):
        return None
    elif method == "ping":
        res = {}
    elif method == "resources/list":
        res = {"resources": []}
    elif method == "resources/templates/list":
        res = {"resourceTemplates": []}
    elif method == "prompts/list":
        res = {"prompts": []}
    elif method == "tools/list":
        res = {"tools": TOOLS}
    elif method == "tools/call":
        res = call_tool_mcp(str(params.get("name") or ""), dict(params.get("arguments") or {}))
    else:
        if not has_id:
            return None
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if not has_id:
        return None
    return {"jsonrpc": "2.0", "id": rid, "result": res}


def serve_stdio(stdin: Any = None, stdout: Any = None) -> None:
    """Run the stdio JSON-RPC loop supporting newline-delimited MCP JSON-RPC (and Content-Length framing)."""
    in_stream = stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
    out_stream = stdout if stdout is not None else getattr(sys.stdout, "buffer", sys.stdout)
    is_binary_in = hasattr(in_stream, "read1") or isinstance(getattr(in_stream, "peek", None), object) and "b" in getattr(in_stream, "mode", "rb")

    def _write_response(resp_obj: dict[str, Any], framed: bool) -> None:
        payload_str = json.dumps(resp_obj)
        if framed:
            payload_bytes = payload_str.encode("utf-8")
            header = f"Content-Length: {len(payload_bytes)}\r\n\r\n".encode("ascii")
            if hasattr(out_stream, "write") and isinstance(out_stream, (os.PathLike,)) is False:
                try:
                    out_stream.write(header + payload_bytes)
                except TypeError:
                    out_stream.write((header + payload_bytes).decode("utf-8"))
        else:
            line_str = payload_str + "\n"
            try:
                out_stream.write(line_str.encode("utf-8"))
            except TypeError:
                out_stream.write(line_str)
        out_stream.flush()

    while True:
        raw_line = in_stream.readline()
        if not raw_line:
            break
        if isinstance(raw_line, bytes):
            line_str = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line_str = str(raw_line).strip()
        if not line_str:
            continue

        framed = False
        if line_str.lower().startswith("content-length:"):
            framed = True
            try:
                content_len = int(line_str.split(":", 1)[1].strip())
            except ValueError:
                continue
            while True:
                hdr_line = in_stream.readline()
                if not hdr_line:
                    return
                hdr_str = hdr_line.decode("utf-8", errors="replace") if isinstance(hdr_line, bytes) else str(hdr_line)
                if hdr_str in ("\r\n", "\n", ""):
                    break
            body = in_stream.read(content_len)
            if not body:
                break
            body_str = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else str(body)
        else:
            body_str = line_str
            _ = is_binary_in

        try:
            req = json.loads(body_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(req, dict):
            continue
        resp = handle_rpc_request(req)
        if resp is not None:
            _write_response(resp, framed=framed)


def main() -> None:
    serve_stdio()


if __name__ == "__main__":
    main()
