#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency laptop-to-SparkLive bot bridge (`sparklive attach`).

Runs on your Mac / Linux laptop (with ZERO `pip install` needed!) and bridges your
local Claude Code, Codex CLI, Google Antigravity, xAI Grok, Google Gemini, Hermes,
or any local/remote OpenAI/Anthropic-compatible bot (OpenClaw, Ollama, vLLM, etc.)
into a remote SparkLive server's `/ws/agent` bidirectional WebSocket with streaming
tokens, `<think>` suppression, webcam snapshots, and instant barge-in cancellation.

Examples:
    ./bin/sparklive attach --url https://my-spark.example.net:8790 claude
    ./bin/sparklive attach --url https://my-spark.example.net:8790 codex
    ./bin/sparklive attach --url https://my-spark.example.net:8790 grok --live-search
    ./bin/sparklive attach --url https://my-spark.example.net:8790 antigravity --live-search
    ./bin/sparklive attach --url https://my-spark.example.net:8790 hermes
    ./bin/sparklive attach --url https://my-spark.example.net:8790 openai \\
        --bot-url http://127.0.0.1:11434/v1 --model qwen3
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import ssl
import struct
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, AsyncIterator

try:
    from .adapters import (
        AnthropicSSEAdapter,
        BotAdapter,
        BotEvent,
        ClaudeCodeAdapter,
        CodexAdapter,
        DEFAULT_VOICE_SYSTEM_PROMPT,
        EchoAdapter,
    )
except ImportError:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from bridge.adapters import (
            AnthropicSSEAdapter,
            BotAdapter,
            BotEvent,
            ClaudeCodeAdapter,
            CodexAdapter,
            DEFAULT_VOICE_SYSTEM_PROMPT,
            EchoAdapter,
        )
    except ImportError:  # pragma: no cover - standalone single-file fallback
        DEFAULT_VOICE_SYSTEM_PROMPT = (
            "You are speaking live face-to-face in a real-time voice and video conversation. "
            "Keep replies natural, warm, concise, and spoken (usually 1-3 short sentences, no markdown, "
            "bullet lists, or code blocks unless asked)."
        )

        @dataclass
        class BotEvent:  # type: ignore[no-redef]
            kind: str
            text: str = ""
            tone: str = ""
            mood: str = ""
            gesture: str = ""
            image_b64: str = ""
            caption: str = ""
            error: str = ""
            meta: dict[str, Any] = field(default_factory=dict)

        class BotAdapter:  # type: ignore[no-redef]
            name: str = "base"
            hears_audio: bool = False

            async def stream_turn(
                self,
                user_text: str,
                *,
                system_hint: str = "",
                history: list[dict[str, str]] | None = None,
                snapshot_b64: str | None = None,
                cancel_event: asyncio.Event | None = None,
            ) -> AsyncIterator[BotEvent]:
                raise NotImplementedError
                yield

            async def notify_barge_in(self) -> None:
                return None

            async def close(self) -> None:
                return None

        class EchoAdapter(BotAdapter):  # type: ignore[no-redef]
            name = "echo"

            async def stream_turn(
                self,
                user_text: str,
                *,
                system_hint: str = "",
                history: list[dict[str, str]] | None = None,
                snapshot_b64: str | None = None,
                cancel_event: asyncio.Event | None = None,
            ) -> AsyncIterator[BotEvent]:
                for tok in f"I heard you say: {user_text}".split(" "):
                    if cancel_event and cancel_event.is_set():
                        return
                    yield BotEvent(kind="text_delta", text=tok + " ")
                    await asyncio.sleep(0.01)
                yield BotEvent(kind="turn_end")

        AnthropicSSEAdapter = None  # type: ignore[assignment,misc]
        ClaudeCodeAdapter = None  # type: ignore[assignment,misc]
        CodexAdapter = None  # type: ignore[assignment,misc]


def _env_truthy(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _extract_image_data(snapshot_b64: str) -> tuple[str, str]:
    """Normalize a raw base64 string or `data:image/...;base64,...` URL into `(mime_type, raw_b64)`."""
    snap = snapshot_b64.strip()
    if snap.startswith("data:") and "," in snap:
        header, b64 = snap.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip() or "image/jpeg"
        return mime, b64.strip()
    return "image/jpeg", snap


def _as_data_url(snapshot_b64: str) -> str:
    mime, raw = _extract_image_data(snapshot_b64)
    return f"data:{mime};base64,{raw}"


class _ThinkBlockFilter:
    """Streaming filter that suppresses `<think>...</think>` and `<tool_call>...</tool_call>` blocks.

    Passes normal spoken text immediately while holding back only a trailing prefix that could be the
    opening or closing of a hidden reasoning/tool block split across token chunks.
    """

    _BLOCKS = (("<think>", "</think>"), ("<tool_call>", "</tool_call>"))

    def __init__(self) -> None:
        self._buf = ""
        self._closer = ""
        self._trim = False

    def push(self, piece: str) -> str:
        if not piece:
            return ""
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._closer:
                end = self._buf.find(self._closer)
                if end < 0:
                    keep = len(self._closer) - 1
                    self._buf = self._buf[-keep:] if keep > 0 else ""
                    break
                self._buf = self._buf[end + len(self._closer) :]
                self._closer = ""
                self._trim = True
                continue
            if self._trim:
                self._buf = self._buf.lstrip()
                if not self._buf:
                    break
                self._trim = False
            lt = self._buf.find("<")
            if lt < 0:
                out.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                out.append(self._buf[:lt])
                self._buf = self._buf[lt:]
            opened = next((pair for pair in self._BLOCKS if self._buf.startswith(pair[0])), None)
            if opened:
                self._buf = self._buf[len(opened[0]) :]
                self._closer = opened[1]
            elif any(open_tag.startswith(self._buf) for open_tag, _ in self._BLOCKS):
                break
            else:
                out.append("<")
                self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        tail = "" if self._closer else self._buf
        self._buf = ""
        return tail


class _StdlibOpenAISSEAdapter(BotAdapter):
    """Zero-dependency stdlib OpenAI-compatible SSE adapter for laptops without aiohttp."""

    name = "openai-sse-stdlib"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 256,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        adapter_name: str = "openai-sse-stdlib",
        insecure: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body else None
        self.extra_headers = dict(extra_headers or {})
        self.name = adapter_name
        self.insecure = insecure

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith(("/v1", "/openai")):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _build_payload(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        sys_txt = self.system_prompt
        if system_hint:
            sys_txt = f"{sys_txt}\n\n{system_hint}"
        messages.append({"role": "system", "content": sys_txt})
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        if snapshot_b64:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": _as_data_url(snapshot_b64)}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.extra_body:
            payload.update(self.extra_body)
        return payload

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        payload = self._build_payload(
            user_text,
            system_hint=system_hint,
            history=history,
            snapshot_b64=snapshot_b64,
        )
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        endpoint = self._endpoint()
        ssl_ctx = ssl._create_unverified_context() if (self.insecure and endpoint.startswith("https://")) else None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[BotEvent | None] = asyncio.Queue()
        stop_flag = threading.Event()
        think_filter = _ThinkBlockFilter()

        def _worker() -> None:
            try:
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                open_kwargs: dict[str, Any] = {"timeout": 90.0}
                if ssl_ctx is not None:
                    open_kwargs["context"] = ssl_ctx
                with urllib.request.urlopen(req, **open_kwargs) as resp:
                    resp_headers = getattr(resp, "headers", None)
                    ctype = str(resp_headers.get("Content-Type") or "").lower() if resp_headers else ""
                    if ctype and "json" in ctype and "event-stream" not in ctype:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                        msg_content = (((body.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                        cleaned = think_filter.push(str(msg_content)) + think_filter.flush()
                        if cleaned:
                            loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=cleaned))
                    else:
                        for raw_line in resp:
                            if stop_flag.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                obj = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            choices = obj.get("choices") or []
                            if not choices:
                                continue
                            delta = (choices[0].get("delta") or {}).get("content")
                            if delta:
                                cleaned = think_filter.push(str(delta))
                                if cleaned:
                                    loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=cleaned))
                        tail = think_filter.flush()
                        if tail:
                            loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=tail))
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="turn_end"))
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    detail = str(exc)
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="error", error=f"HTTP {exc.code}: {detail}"))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="error", error=str(exc)))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    stop_flag.set()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.15)
                except asyncio.TimeoutError:
                    continue
                if ev is None:
                    return
                yield ev
                if ev.kind in ("turn_end", "error"):
                    return
        finally:
            stop_flag.set()


class _StdlibGeminiNativeSSEAdapter(BotAdapter):
    """Zero-dependency Gemini native `streamGenerateContent` SSE adapter with Google Search grounding + vision."""

    name = "antigravity"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 320,
        enable_search: bool = True,
        adapter_name: str = "antigravity",
        insecure: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_search = enable_search
        self.name = adapter_name
        self.insecure = insecure

    def _endpoint(self) -> str:
        if ":streamGenerateContent" in self.base_url:
            return self.base_url
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        return f"{self.base_url}/{model_path}:streamGenerateContent?alt=sse"

    def _build_payload(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
    ) -> dict[str, Any]:
        sys_txt = f"{self.system_prompt}\n\n{system_hint}" if system_hint else self.system_prompt
        contents: list[dict[str, Any]] = []
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                gem_role = "model" if role == "assistant" else "user"
                contents.append({"role": gem_role, "parts": [{"text": content}]})

        user_parts: list[dict[str, Any]] = []
        if snapshot_b64:
            mime, raw_b64 = _extract_image_data(snapshot_b64)
            user_parts.append({"inlineData": {"mimeType": mime, "data": raw_b64}})
        user_parts.append({"text": user_text})
        contents.append({"role": "user", "parts": user_parts})

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": sys_txt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        if self.enable_search:
            payload["tools"] = [{"google_search": {}}]
        return payload

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        payload = self._build_payload(
            user_text,
            system_hint=system_hint,
            history=history,
            snapshot_b64=snapshot_b64,
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-goog-api-key": self.api_key,
        }
        endpoint = self._endpoint()
        ssl_ctx = ssl._create_unverified_context() if (self.insecure and endpoint.startswith("https://")) else None
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[BotEvent | None] = asyncio.Queue()
        stop_flag = threading.Event()
        think_filter = _ThinkBlockFilter()

        def _emit_chunk_obj(obj: Any) -> None:
            if not isinstance(obj, dict):
                return
            candidates = obj.get("candidates") or []
            if not candidates:
                return
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            for part in parts:
                if not isinstance(part, dict) or part.get("thought"):
                    continue
                txt = part.get("text")
                if txt:
                    cleaned = think_filter.push(str(txt))
                    if cleaned:
                        loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=cleaned))

        def _worker() -> None:
            try:
                req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                open_kwargs: dict[str, Any] = {"timeout": 90.0}
                if ssl_ctx is not None:
                    open_kwargs["context"] = ssl_ctx
                with urllib.request.urlopen(req, **open_kwargs) as resp:
                    resp_headers = getattr(resp, "headers", None)
                    ctype = str(resp_headers.get("Content-Type") or "").lower() if resp_headers else ""
                    if ctype and "json" in ctype and "event-stream" not in ctype:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                        for item in body if isinstance(body, list) else [body]:
                            _emit_chunk_obj(item)
                    else:
                        for raw_line in resp:
                            if stop_flag.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            try:
                                obj = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            _emit_chunk_obj(obj)
                    tail = think_filter.flush()
                    if tail:
                        loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=tail))
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="turn_end"))
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    detail = str(exc)
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="error", error=f"Gemini HTTP {exc.code}: {detail}"))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="error", error=str(exc)))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    stop_flag.set()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.15)
                except asyncio.TimeoutError:
                    continue
                if ev is None:
                    return
                yield ev
                if ev.kind in ("turn_end", "error"):
                    return
        finally:
            stop_flag.set()


class _StdlibAgyCLIAdapter(BotAdapter):
    """Google Antigravity `agy` CLI subprocess adapter with `<think>` stripping and barge-in termination."""

    name = "antigravity"

    def __init__(
        self,
        *,
        binary: str = "agy",
        cwd: str | None = None,
        extra_args: list[str] | None = None,
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
    ) -> None:
        self.binary = binary
        self.cwd = cwd
        self.extra_args = list(extra_args or [])
        self.system_prompt = system_prompt
        self._active_proc: asyncio.subprocess.Process | None = None

    async def notify_barge_in(self) -> None:
        proc = self._active_proc
        if proc is not None and proc.returncode is None:
            proc.terminate()

    async def close(self) -> None:
        await self.notify_barge_in()

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        ctx_lines = [self.system_prompt]
        if system_hint:
            ctx_lines.append(system_hint)
        for turn in (history or [])[-6:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            ctx_lines.append(f"{role}: {turn.get('content', '')}")
        ctx_lines.append(f"User: {user_text}")
        prompt = "\n".join(ctx_lines)

        cmd = [self.binary, *self.extra_args, prompt] if self.extra_args else [self.binary, "-p", prompt]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            limit=4 * 1024 * 1024,
        )
        self._active_proc = proc
        assert proc.stdout is not None
        think_filter = _ThinkBlockFilter()
        emitted = False
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.2)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        break
                    continue
                if not raw:
                    break
                text_line = raw.decode("utf-8", errors="replace")
                stripped = text_line.strip()
                piece = text_line
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        evt = json.loads(stripped)
                        if isinstance(evt, dict):
                            if evt.get("type") in ("error", "turn.failed"):
                                yield BotEvent(kind="error", error=str(evt.get("error") or "agy_cli_error"))
                                return
                            piece = str(evt.get("delta") or evt.get("text") or evt.get("result") or "")
                    except json.JSONDecodeError:
                        piece = text_line
                cleaned = think_filter.push(piece)
                if cleaned:
                    emitted = True
                    yield BotEvent(kind="text_delta", text=cleaned)
            tail = think_filter.flush()
            if tail:
                emitted = True
                yield BotEvent(kind="text_delta", text=tail)
            rc = await proc.wait()
            if rc and not emitted:
                err_txt = ""
                if proc.stderr is not None:
                    err_txt = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()[:300]
                yield BotEvent(kind="error", error=err_txt or f"agy exited with status {rc}")
                return
            yield BotEvent(kind="turn_end")
        finally:
            if self._active_proc is proc:
                self._active_proc = None
            if proc.returncode is None:
                proc.terminate()


class _AntigravitySDKAdapter(BotAdapter):
    """Streaming adapter backed by the `google-antigravity` Python SDK (`google.antigravity.Agent`)."""

    name = "antigravity"

    def __init__(self, *, system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT, cwd: str | None = None) -> None:
        self.system_prompt = system_prompt
        self.cwd = cwd

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig  # type: ignore[import-not-found]

        sys_txt = f"{self.system_prompt}\n\n{system_hint}" if system_hint else self.system_prompt
        config = LocalAgentConfig(system_instructions=sys_txt, capabilities=CapabilitiesConfig())
        ctx_lines: list[str] = []
        for turn in (history or [])[-6:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            ctx_lines.append(f"{role}: {turn.get('content', '')}")
        ctx_lines.append(user_text if not ctx_lines else f"User: {user_text}")
        prompt = "\n".join(ctx_lines)
        think_filter = _ThinkBlockFilter()
        try:
            async with Agent(config) as agent:
                response = await agent.chat(prompt)
                async for token in response:
                    if cancel_event and cancel_event.is_set():
                        return
                    cleaned = think_filter.push(str(token))
                    if cleaned:
                        yield BotEvent(kind="text_delta", text=cleaned)
                tail = think_filter.flush()
                if tail:
                    yield BotEvent(kind="text_delta", text=tail)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))


class _StdlibWebSocket:
    """Minimal zero-dependency RFC 6455 asyncio WebSocket client (`ws://` and `wss://`)."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._r = reader
        self._w = writer
        self._write_lock = asyncio.Lock()
        self.closed = False

    @classmethod
    async def connect(cls, url: str, *, headers: dict[str, str] | None = None, insecure: bool = False) -> "_StdlibWebSocket":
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

        reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None)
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

        status_line = (await reader.readline()).decode("latin-1", errors="replace").strip()
        if " 101 " not in status_line:
            writer.close()
            raise RuntimeError(f"WebSocket handshake failed: {status_line}")

        resp_headers: dict[str, str] = {}
        while True:
            hline = (await reader.readline()).decode("latin-1", errors="replace")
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
            except (asyncio.IncompleteReadError, ConnectionError):
                self.closed = True
                return None
            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self._r.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._r.readexactly(8))[0]
            mask = await self._r.readexactly(4) if masked else b""
            payload = await self._r.readexactly(length) if length > 0 else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:  # close
                self.closed = True
                return None
            if opcode == 0x9:  # ping -> pong
                await self._send_frame(0xA, payload)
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
        except Exception:
            pass


_NON_CHAT_MODEL_RE = re.compile(r"image|embed|rerank|moderation|whisper|tts|audio", re.I)


def _resolve_grok_model(base_url: str, api_key: str, requested_model: str, *, insecure: bool = False) -> str:
    default_model = os.environ.get("SPARKLIVE_GROK_MODEL", "grok-3-fast").strip() or "grok-3-fast"
    clean = requested_model.strip()
    if not clean:
        return default_model
    if clean.lower() != "auto":
        return clean

    root = base_url.rstrip("/")
    if root.endswith("/chat/completions"):
        root = root[: -len("/chat/completions")]
    models_url = f"{root}/models" if root.endswith("/v1") else f"{root}/v1/models"
    req = urllib.request.Request(
        models_url,
        headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    ssl_ctx = ssl._create_unverified_context() if (insecure and models_url.startswith("https://")) else None
    try:
        open_kwargs: dict[str, Any] = {"timeout": 6.0}
        if ssl_ctx is not None:
            open_kwargs["context"] = ssl_ctx
        with urllib.request.urlopen(req, **open_kwargs) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        rows = data.get("data") if isinstance(data, dict) else data
        ids = [
            str(item.get("id") or "")
            for item in (rows or [])
            if isinstance(item, dict) and item.get("id") and not _NON_CHAT_MODEL_RE.search(str(item.get("id")))
        ]
        if ids:
            fast = [m for m in ids if any(tok in m.lower() for tok in ("fast", "mini", "lite"))]
            return fast[0] if fast else ids[0]
    except Exception:
        pass
    return default_model


def _has_antigravity_sdk() -> bool:
    if "google.antigravity" in sys.modules:
        return sys.modules["google.antigravity"] is not None
    try:
        return importlib.util.find_spec("google.antigravity") is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _default_agent_name(bot_kind: str) -> str:
    kind = bot_kind.strip().lower()
    if kind in ("cowork", "coworker", "claude-cowork", "claude_cowork"):
        return "Claude Cowork"
    if kind in ("antigravity", "agy"):
        return "Google Antigravity"
    if kind in ("grok", "xai"):
        return "xAI Grok"
    if kind == "hermes":
        return "Hermes Agent"
    if kind == "gemini":
        return "Google Gemini"
    return f"laptop-{bot_kind}"


def _build_local_adapter(
    bot_kind: str,
    *,
    bot_url: str = "",
    model: str = "",
    api_key: str = "",
    binary: str = "",
    cwd: str = "",
    extra_args: str = "",
    system_prompt: str = "",
    live_search: bool = False,
    insecure: bool = False,
) -> BotAdapter:
    kind = bot_kind.strip().lower()
    sys_prompt = system_prompt.strip() or DEFAULT_VOICE_SYSTEM_PROMPT
    extra = shlex.split(extra_args) if extra_args.strip() else []

    if kind in ("claude", "claude-code", "claude_code", "cowork", "coworker", "claude-cowork", "claude_cowork"):
        if ClaudeCodeAdapter is None:  # pragma: no cover
            raise RuntimeError("ClaudeCodeAdapter requires bridge.adapters")
        is_cowork = kind in ("cowork", "coworker", "claude-cowork", "claude_cowork")
        return ClaudeCodeAdapter(
            binary=binary or "claude",
            cwd=cwd or os.getcwd(),
            extra_args=extra,
            system_prompt=sys_prompt,
            cowork_mode=is_cowork,
            permission_prompt_stdio=is_cowork,
        )

    if kind == "codex":
        if CodexAdapter is None:  # pragma: no cover
            raise RuntimeError("CodexAdapter requires bridge.adapters")
        return CodexAdapter(
            binary=binary or "codex",
            cwd=cwd or os.getcwd(),
            extra_args=extra,
            system_prompt=sys_prompt,
        )

    if kind in ("grok", "xai"):
        key = (api_key or os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "Missing xAI Grok API key. Set `export XAI_API_KEY=...` (or `GROK_API_KEY`, or pass `--api-key`), "
                "or paste your key once under 'xAI (Grok)' in the SparkLive Studio Mind panel."
            )
        url = (bot_url or os.environ.get("XAI_API_URL") or "https://api.x.ai/v1").strip()
        mdl = _resolve_grok_model(url, key, model, insecure=insecure)
        use_search = bool(live_search) or _env_truthy("SPARKLIVE_GROK_LIVE_SEARCH")
        extra_body = {"search_parameters": {"mode": "auto"}} if use_search else None
        return _StdlibOpenAISSEAdapter(
            base_url=url,
            model=mdl,
            api_key=key,
            system_prompt=sys_prompt,
            extra_body=extra_body,
            adapter_name="grok",
            insecure=insecure,
        )

    if kind in ("antigravity", "agy"):
        # Priority 1: OpenAI-compatible local/LiteRT/proxy endpoint (--bot-url or ANTIGRAVITY_OPENAI_URL)
        openai_url = (bot_url or os.environ.get("ANTIGRAVITY_OPENAI_URL") or "").strip()
        if openai_url:
            key = (
                api_key
                or os.environ.get("ANTIGRAVITY_API_KEY")
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            ).strip()
            mdl = (
                model
                or os.environ.get("ANTIGRAVITY_MODEL")
                or os.environ.get("SPARKLIVE_ANTIGRAVITY_MODEL")
                or "gemini-2.5-flash"
            ).strip()
            return _StdlibOpenAISSEAdapter(
                base_url=openai_url,
                model=mdl,
                api_key=key,
                system_prompt=sys_prompt,
                adapter_name="antigravity",
                insecure=insecure,
            )

        # Priority 2: `agy` CLI (--binary or `agy` on PATH) when --bot-url is not set
        agy_bin = binary.strip() or (shutil.which("agy") or "")
        if agy_bin:
            return _StdlibAgyCLIAdapter(
                binary=agy_bin,
                cwd=cwd or os.getcwd(),
                extra_args=extra,
                system_prompt=sys_prompt,
            )

        # Priority 3: Gemini native streamGenerateContent (with Google Search grounding + vision) or google-antigravity SDK
        gemini_key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if gemini_key:
            enable_grounding = bool(live_search) or _env_truthy("SPARKLIVE_GEMINI_GROUNDING", default=True)
            gem_url = (
                os.environ.get("SPARKLIVE_GEMINI_API_URL") or "https://generativelanguage.googleapis.com/v1beta"
            ).strip()
            mdl = (model or os.environ.get("SPARKLIVE_GEMINI_MODEL") or "gemini-2.5-flash").strip()
            return _StdlibGeminiNativeSSEAdapter(
                api_key=gemini_key,
                model=mdl,
                base_url=gem_url,
                system_prompt=sys_prompt,
                enable_search=enable_grounding,
                adapter_name="antigravity",
                insecure=insecure,
            )

        if _has_antigravity_sdk():
            return _AntigravitySDKAdapter(system_prompt=sys_prompt, cwd=cwd or os.getcwd())

        raise ValueError(
            "Google Antigravity attach needs one of the following configured:\n"
            "  1. Live Gemini + Google Search grounding:  export GEMINI_API_KEY=<your-key>\n"
            "  2. Local/proxy Antigravity OpenAI URL:     export ANTIGRAVITY_OPENAI_URL=http://127.0.0.1:8080/v1\n"
            "  3. Antigravity CLI (`agy`) or SDK:         install `agy` on PATH or `pip install google-antigravity`\n"
            "  4. Or register SparkLive's MCP tools inside Antigravity:\n"
            "       ./bin/sparklive mcp --install antigravity"
        )

    if kind == "gemini":
        key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        mdl = (model or os.environ.get("SPARKLIVE_GEMINI_MODEL") or "gemini-2.5-flash").strip()
        if not key and not bot_url:
            raise ValueError(
                "Missing Gemini API key. Set `export GEMINI_API_KEY=...` (or pass `--api-key`), "
                "or add your key under 'Google Gemini' in the SparkLive Studio Mind panel."
            )
        if live_search and not bot_url:
            gem_url = (
                os.environ.get("SPARKLIVE_GEMINI_API_URL") or "https://generativelanguage.googleapis.com/v1beta"
            ).strip()
            return _StdlibGeminiNativeSSEAdapter(
                api_key=key,
                model=mdl,
                base_url=gem_url,
                system_prompt=sys_prompt,
                enable_search=True,
                adapter_name="gemini",
                insecure=insecure,
            )
        url = (bot_url or "https://generativelanguage.googleapis.com/v1beta/openai").strip()
        return _StdlibOpenAISSEAdapter(
            base_url=url,
            model=mdl,
            api_key=key,
            system_prompt=sys_prompt,
            adapter_name="gemini",
            insecure=insecure,
        )

    if kind == "hermes":
        key = (api_key or os.environ.get("HERMES_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
        url = (
            bot_url
            or os.environ.get("HERMES_API_URL")
            or os.environ.get("SPARKLIVE_BOT_URL")
            or "http://127.0.0.1:11434/v1"
        ).strip()
        mdl = (model or os.environ.get("HERMES_MODEL") or os.environ.get("SPARKLIVE_BOT_MODEL") or "gpt-4o-mini").strip()
        return _StdlibOpenAISSEAdapter(
            base_url=url,
            model=mdl,
            api_key=key,
            system_prompt=sys_prompt,
            adapter_name="hermes",
            insecure=insecure,
        )

    if kind in ("openai", "openai-sse", "openclaw", "ollama", "vllm", "neon"):
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        url = bot_url or os.environ.get("SPARKLIVE_BOT_URL", "http://127.0.0.1:11434/v1")
        mdl = model or os.environ.get("SPARKLIVE_BOT_MODEL", "gpt-4o-mini")
        return _StdlibOpenAISSEAdapter(
            base_url=url,
            model=mdl,
            api_key=key,
            system_prompt=sys_prompt,
            insecure=insecure,
        )

    if kind in ("anthropic", "claude-api"):
        if AnthropicSSEAdapter is None:  # pragma: no cover
            raise RuntimeError("AnthropicSSEAdapter requires bridge.adapters")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        return AnthropicSSEAdapter(
            api_key=key,
            model=model or "claude-haiku-5-5",
            base_url=bot_url or "https://api.anthropic.com",
            system_prompt=sys_prompt,
        )

    if kind == "echo":
        return EchoAdapter()

    raise ValueError(f"Unsupported attach bot kind: {bot_kind}")


def _configure_remote_bridge(
    http_url: str, *, entity: str = "", bot_kind: str = "", token: str = "", insecure: bool = False
) -> None:
    _ = bot_kind
    patch: dict[str, Any] = {"kind": "agent-ws"}
    if entity:
        patch["entity"] = entity
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    base = http_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/v1/bridge/config",
        data=json.dumps(patch).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ctx = ssl._create_unverified_context() if (insecure and http_url.startswith("https://")) else None
    open_kwargs: dict[str, Any] = {"timeout": 15.0}
    if ctx is not None:
        open_kwargs["context"] = ctx
    with urllib.request.urlopen(req, **open_kwargs) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"Remote bridge config rejected: {data}")


def _http_to_ws_agent_url(url: str, name: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.startswith("https://"):
        clean = "wss://" + clean[len("https://") :]
    elif clean.startswith("http://"):
        clean = "ws://" + clean[len("http://") :]
    if "/ws/agent" not in clean:
        clean = f"{clean}/ws/agent"
    sep = "&" if "?" in clean else "?"
    return f"{clean}{sep}name={urllib.parse.quote(name)}"


async def run_attach_loop(
    *,
    sparklive_url: str,
    bot_kind: str,
    name: str = "",
    entity: str = "",
    token: str = "",
    bot_url: str = "",
    model: str = "",
    api_key: str = "",
    binary: str = "",
    cwd: str = "",
    extra_args: str = "",
    system_prompt: str = "",
    auto_config: bool = True,
    insecure: bool = False,
    live_search: bool = False,
) -> None:
    agent_name = name or _default_agent_name(bot_kind)
    adapter = _build_local_adapter(
        bot_kind,
        bot_url=bot_url,
        model=model,
        api_key=api_key,
        binary=binary,
        cwd=cwd,
        extra_args=extra_args,
        system_prompt=system_prompt,
        live_search=live_search,
        insecure=insecure,
    )
    ws_url = _http_to_ws_agent_url(sparklive_url, agent_name)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    history: list[dict[str, str]] = []

    print(f"[sparklive-attach] adapter={adapter.name} -> {ws_url}", flush=True)
    if auto_config and sparklive_url.startswith(("http://", "https://")):
        try:
            await asyncio.to_thread(
                _configure_remote_bridge,
                sparklive_url,
                entity=entity,
                bot_kind=bot_kind,
                token=token,
                insecure=insecure,
            )
            print(f"[sparklive-attach] configured remote bridge kind=agent-ws on {sparklive_url}", flush=True)
        except Exception as exc:
            print(f"[sparklive-attach] warning: auto-config skipped ({exc})", flush=True)

    active_task: asyncio.Task[None] | None = None
    active_cancel: asyncio.Event | None = None
    current_ws_holder: list[_StdlibWebSocket | None] = [None]
    approval_waiters: dict[str, asyncio.Future[tuple[bool, str]]] = {}

    if hasattr(adapter, "approval_handler") and getattr(adapter, "permission_prompt_stdio", False):
        src_label = "cowork" if getattr(adapter, "cowork_mode", False) else "claude"

        async def _ws_approval_bridge(
            tool_name: str,
            tool_input: dict[str, Any],
            cancel_ev: asyncio.Event | None,
        ) -> tuple[bool, str]:
            ws_now = current_ws_holder[0]
            if ws_now is None or ws_now.closed:
                return False, "Disconnected from SparkLive gateway"
            req_id = f"apr_ws_{uuid.uuid4().hex[:10]}"
            fut: asyncio.Future[tuple[bool, str]] = asyncio.get_running_loop().create_future()
            approval_waiters[req_id] = fut
            try:
                await ws_now.send_json(
                    {
                        "type": "assistant.approval_request",
                        "request_id": req_id,
                        "tool_name": tool_name,
                        "arguments": tool_input,
                        "source": src_label,
                    }
                )
                wait_tasks: list[asyncio.Task[Any]] = [asyncio.ensure_future(fut)]
                c_task = asyncio.ensure_future(cancel_ev.wait()) if cancel_ev is not None else None
                if c_task is not None:
                    wait_tasks.append(c_task)
                done, _ = await asyncio.wait(wait_tasks, timeout=92.0, return_when=asyncio.FIRST_COMPLETED)
                if c_task is not None and not c_task.done():
                    c_task.cancel()
                if fut in done:
                    return fut.result()
                return False, "Cancelled or timed out waiting for approval"
            finally:
                approval_waiters.pop(req_id, None)

        adapter.approval_handler = _ws_approval_bridge

    async def _cancel_active() -> None:
        nonlocal active_task, active_cancel
        if active_cancel is not None:
            active_cancel.set()
        for fut in list(approval_waiters.values()):
            if not fut.done():
                fut.set_result((False, "Interrupted by user"))
        await adapter.notify_barge_in()
        if active_task is not None and not active_task.done():
            active_task.cancel()
            try:
                await active_task
            except (asyncio.CancelledError, Exception):
                pass
        active_task = None
        active_cancel = None

    async def _handle_turn(
        ws: _StdlibWebSocket,
        turn_id: str,
        text: str,
        social_hint: str,
        snap_b64: str,
        cancel_ev: asyncio.Event,
    ) -> None:
        print(f"\n[You] {text}", flush=True)
        parts: list[str] = []
        think_filter = _ThinkBlockFilter()
        try:
            async for ev in adapter.stream_turn(
                text,
                system_hint=social_hint,
                history=history,
                snapshot_b64=snap_b64 or None,
                cancel_event=cancel_ev,
            ):
                if cancel_ev.is_set():
                    return
                if ev.kind == "text_delta" and ev.text:
                    spoken = think_filter.push(ev.text)
                    if not spoken:
                        continue
                    parts.append(spoken)
                    sys.stdout.write(spoken)
                    sys.stdout.flush()
                    await ws.send_json(
                        {"type": "assistant.text_delta", "turn_id": turn_id, "text": spoken, "tone": ev.tone}
                    )
                elif ev.kind == "direct":
                    await ws.send_json(
                        {"type": "assistant.direct", "turn_id": turn_id, "mood": ev.mood, "gesture": ev.gesture}
                    )
                elif ev.kind == "action" and ev.meta:
                    await ws.send_json({"type": "assistant.action", "turn_id": turn_id, "action": ev.meta})
                elif ev.kind == "error":
                    print(f"\n[Error] {ev.error}", flush=True)
                    await ws.send_json({"type": "assistant.error", "turn_id": turn_id, "error": ev.error})
                    return
                elif ev.kind == "turn_end":
                    break
            if not cancel_ev.is_set():
                tail = think_filter.flush()
                if tail:
                    parts.append(tail)
                    sys.stdout.write(tail)
                    sys.stdout.flush()
                    await ws.send_json(
                        {"type": "assistant.text_delta", "turn_id": turn_id, "text": tail, "tone": ""}
                    )
                reply = "".join(parts).strip()
                if reply:
                    print("", flush=True)
                    history.append({"role": "user", "content": text})
                    history.append({"role": "assistant", "content": reply})
                    if len(history) > 20:
                        del history[:-20]
                await ws.send_json({"type": "assistant.turn_end", "turn_id": turn_id})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"\n[Error] {exc}", flush=True)
            try:
                await ws.send_json({"type": "assistant.error", "turn_id": turn_id, "error": str(exc)})
            except Exception:
                pass

    try:
        while True:
            ws: _StdlibWebSocket | None = None
            try:
                ws = await _StdlibWebSocket.connect(ws_url, headers=headers, insecure=insecure)
                current_ws_holder[0] = ws
                hello_msg: dict[str, Any] = {
                    "type": "agent.hello",
                    "name": agent_name,
                    "adapter": adapter.name,
                    "takeover": bool(auto_config),
                }
                if entity:
                    hello_msg["entity"] = entity
                await ws.send_json(hello_msg)
                print("[sparklive-attach] connected! Talk to your avatar in the browser or SparkLiveMac.", flush=True)
                while True:
                    raw = await ws.recv_text()
                    if raw is None:
                        break
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    mtype = msg.get("type")
                    if mtype == "user.speech_start":
                        print("\n[Barge-in]", flush=True)
                        await _cancel_active()
                    elif mtype == "user.approval_response":
                        rid = str(msg.get("request_id") or "")
                        fut = approval_waiters.get(rid)
                        if fut is not None and not fut.done():
                            fut.set_result((bool(msg.get("allowed")), str(msg.get("reason") or "")))
                    elif mtype == "user.turn":
                        await _cancel_active()
                        turn_id = str(msg.get("turn_id") or "")
                        user_text = str(msg.get("text") or "").strip()
                        social_hint = str(msg.get("social_hint") or "")
                        snap_b64 = str(msg.get("snapshot_b64") or "")
                        if not user_text:
                            continue
                        active_cancel = asyncio.Event()
                        active_task = asyncio.create_task(
                            _handle_turn(ws, turn_id, user_text, social_hint, snap_b64, active_cancel)
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[sparklive-attach] disconnected ({exc}); reconnecting in 2s...", flush=True)
                await asyncio.sleep(2.0)
            finally:
                current_ws_holder[0] = None
                await _cancel_active()
                if ws is not None:
                    await ws.close()
    finally:
        await adapter.close()
