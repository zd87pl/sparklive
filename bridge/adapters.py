# SPDX-License-Identifier: Apache-2.0
"""Streaming Bot Adapters for SparkLive Voice-Call Bridge.

Every adapter supports true token-by-token streaming AND instant mid-turn cancellation
(`cancel_event`) so barge-in stops generation and speech in <30 ms:
  - `OpenAISSEAdapter` / `GrokSSEAdapter`: OpenAI-compatible `/v1/chat/completions` SSE
    (xAI Grok with optional Web/X Live Search, Hermes, OpenClaw, Ollama, vLLM, LiteLLM, OpenAI, or Glitter's local LLM)
  - `AntigravityAdapter`: Google Antigravity live voice adapter (OpenAI/Gemini SSE, Gemini Native Google Search grounding,
    `google-antigravity` SDK, or `agy` CLI subprocess with `<think>` suppression)
  - `AnthropicSSEAdapter`: Direct Anthropic `/v1/messages` SSE
  - `FishThinkerAdapter`: Fish Audio Realtime1-Mini Thinker, a speech-in, text-out model that is sent
    the caller's own voice (`input_audio` WAV parts) in place of a transcript
  - `ClaudeCodeAdapter`: Persistent bidirectional `claude --input-format stream-json --output-format stream-json`
  - `CodexAdapter`: Streaming `codex exec --json` adapter with instant subprocess cancel
  - `AgentWSAdapter`: Thin 5-event bidirectional WebSocket hub (`/ws/agent`) for custom personal bots
  - `EchoAdapter`: Zero-dependency local demo/test adapter
"""

from __future__ import annotations

import asyncio
import base64
import codecs
from dataclasses import dataclass, field
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
import urllib.parse
import uuid
from typing import Any, AsyncIterator
import wave

try:
    import aiohttp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows zero-dep stdlib usage of embodiment & MCP server
    aiohttp = None  # type: ignore[assignment]

DEFAULT_VOICE_SYSTEM_PROMPT = (
    "You are speaking live face-to-face in a real-time voice and video conversation. "
    "Keep replies natural, warm, concise, and spoken (usually 1-3 short sentences, no markdown, "
    "bullet lists, or code blocks unless asked). You may occasionally use subtle inline speech cues "
    "like [laughs], [sighs], or [whispering] when they genuinely fit the moment. A tone cue such as "
    "[whispering] or [excited] holds until you write another one; [normal] returns to your usual voice."
)


@dataclass
class BotEvent:
    kind: str  # "text_delta" | "direct" | "overlay" | "clear_overlay" | "turn_end" | "error"
    text: str = ""
    tone: str = ""
    mood: str = ""
    gesture: str = ""
    image_b64: str = ""
    caption: str = ""
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class BotAdapter:
    name: str = "base"
    # True for a model that listens: `stream_turn` then also takes `audio_wav`, the caller's utterance
    # as a WAV, and the bridge sends it that in place of waiting for a transcript.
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
        yield  # pragma: no cover

    async def notify_barge_in(self) -> None:
        return None

    async def close(self) -> None:
        return None


class EchoAdapter(BotAdapter):
    """Zero-LLM loopback adapter for offline pipeline verification."""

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
        reply = f"I heard you say: {user_text}"
        for tok in reply.split(" "):
            if cancel_event and cancel_event.is_set():
                return
            yield BotEvent(kind="text_delta", text=tok + " ")
            await asyncio.sleep(0.01)
        yield BotEvent(kind="turn_end")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _as_optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if not s:
        return None
    return s in ("1", "true", "yes", "on")


def _is_xai_base_url(base_url: str) -> bool:
    if not base_url:
        return False
    parsed = urllib.parse.urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if host == "api.x.ai" or host.endswith(".x.ai"):
        return True
    return "/api.x.ai/" in f"{parsed.path.lower()}/"


def _openai_chat_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith(("/v1", "/openai")):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


class OpenAISSEAdapter(BotAdapter):
    """Streaming OpenAI-compatible `/v1/chat/completions` SSE backend."""

    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 256,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        live_search: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})
        self.live_search = live_search
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _endpoint(self) -> str:
        return _openai_chat_endpoint(self.base_url)

    def _wants_grok_live_search(self) -> bool:
        if self.live_search is True:
            return True
        if self.live_search is False:
            return False
        return _is_xai_base_url(self.base_url) and _env_flag("SPARKLIVE_GROK_LIVE_SEARCH", False)

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self._wants_grok_live_search():
            payload["search_parameters"] = {"mode": "auto"}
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
        sys_text = self.system_prompt
        if system_hint:
            sys_text = f"{sys_text}\n\n{system_hint}"
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        if snapshot_b64:
            url = snapshot_b64 if snapshot_b64.startswith("data:") else f"data:image/jpeg;base64,{snapshot_b64}"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = self._build_payload(messages)
        http = await self._http()
        try:
            resp = await http.post(self._endpoint(), json=payload, headers=headers)
            if resp.status in (400, 422) and snapshot_b64:
                # Text-only OpenAI-compatible server (e.g. Ollama / vLLM text model) rejected `image_url`:
                # fall back cleanly to compressed local screen-text OCR digest in the system prompt.
                await resp.release()
                try:
                    from .screen_vision import perceive_screen_b64

                    digest = await perceive_screen_b64(snapshot_b64)
                except Exception:
                    digest = ""
                if digest and digest not in messages[0]["content"]:
                    messages[0] = {"role": "system", "content": f"{messages[0]['content']}\n\n{digest}"}
                messages[-1] = {"role": "user", "content": user_text or "Look at my screen and help me."}
                payload = self._build_payload(messages)
                resp = await http.post(self._endpoint(), json=payload, headers=headers)
            async with resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"upstream HTTP {resp.status}: {err_body}")
                    return
                ctype = (resp.content_type or "").lower()
                if "event-stream" not in ctype:
                    # Graceful fallback for non-streaming endpoints
                    data = await resp.json()
                    txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                    if txt:
                        yield BotEvent(kind="text_delta", text=txt)
                    yield BotEvent(kind="turn_end")
                    return
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        yield BotEvent(kind="text_delta", text=content)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))


class GrokSSEAdapter(OpenAISSEAdapter):
    """Streaming xAI Grok `/v1/chat/completions` SSE adapter with optional live Web & X search."""

    name = "grok"

    def __init__(
        self,
        base_url: str = "https://api.x.ai/v1",
        model: str = "grok-3-fast",
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 256,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        live_search: bool | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=extra_headers,
            extra_body=extra_body,
            live_search=live_search,
        )

    def _wants_grok_live_search(self) -> bool:
        if self.live_search is not None:
            return self.live_search
        return _env_flag("SPARKLIVE_GROK_LIVE_SEARCH", False)


THINKER_MODEL = "fishaudio/realtime1-mini-thinker"
THINKER_URL = "http://127.0.0.1:8003/v1"  # where SGLang-Omni's cookbook serves the Thinker
THINKER_TEMPERATURE = 0.6  # the model card's setting for live calls
THINKER_THINKING_TOKENS = 1024
THINKER_MAX_TOKENS = 2048  # the reference service's ceiling for one reply  # room to reason in, over the reply's own, when thinking is on
THINKER_RATE = 16000  # what its audio frontend takes


def wav_as_16k_mono(wav: bytes) -> bytes:
    """A WAV as the Thinker's frontend takes it: 16 kHz, mono, 16-bit. The bridge's own utterances
    already are, and pass untouched; a recording posted by a client may not be."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as src:
            channels, width, rate = src.getnchannels(), src.getsampwidth(), src.getframerate()
            frames = src.readframes(src.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a PCM WAV recording: {exc}") from None
    if (channels, width, rate) == (1, 2, THINKER_RATE):
        return wav
    if width not in (1, 2, 4) or channels < 1 or rate <= 0:
        raise ValueError(f"unsupported WAV: {width * 8}-bit, {channels} channels, {rate} Hz")
    import numpy as np  # the gateway's own dependency; only an odd recording comes this far

    if width == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        pcm = np.frombuffer(frames, dtype="<i2" if width == 2 else "<i4").astype(np.float64) / float(1 << (width * 8 - 1))
    pcm = pcm[: len(pcm) - len(pcm) % channels].reshape(-1, channels).mean(axis=1)
    if rate != THINKER_RATE and len(pcm):
        if rate > THINKER_RATE:  # a windowed-sinc low-pass first, so nothing above 8 kHz folds back
            taps = 8 * int(round(rate / THINKER_RATE)) * 2 + 1
            n = np.arange(taps) - (taps - 1) / 2
            kernel = np.sinc(n * THINKER_RATE / rate) * np.hamming(taps)
            pcm = np.convolve(pcm, kernel / kernel.sum(), mode="same")
        out_len = max(1, int(round(len(pcm) * THINKER_RATE / rate)))
        pcm = np.interp(np.arange(out_len) * (rate / THINKER_RATE), np.arange(len(pcm)), pcm)
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(THINKER_RATE)
        dst.writeframes((np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return out.getvalue()


class SpokenTextFilter:
    """What of a Thinker's output is said aloud: not `<think>…</think>`, not `<tool_call>…</tool_call>`.

    Text is passed on as it arrives; only a tail that could be the start of a tag is held back.
    `thinking=True` is for a turn asked to reason: its chat template then opens the `<think>` block
    itself, so the output begins inside one, and nothing is said until `</think>` closes it.
    """

    _BLOCKS = (("<think>", "</think>"), ("<tool_call>", "</tool_call>"))

    def __init__(self, *, thinking: bool = False) -> None:
        self._buf = ""
        self._closer = "</think>" if thinking else ""
        self._opened_by_template = thinking
        self._trim = True  # no space before the first word, or after a block
        self.thought = False  # a `<think>` block was seen through to its end
        self.tool_calls = 0

    @property
    def waiting_to_speak(self) -> bool:
        """Still inside the reasoning the template opened: nothing heard yet is known to be the reply."""
        return self._opened_by_template

    def reasoning_is_apart(self) -> str:
        """The server sends reasoning on its own channel, so what was held as thought is the reply."""
        if not self._opened_by_template:
            return ""
        self._closer, self._opened_by_template = "", False
        return self.push("")

    def push(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._closer:
                end = self._buf.find(self._closer)
                if end < 0:
                    keep = len(self._closer) - 1  # the closing tag may arrive split across pieces
                    self._buf = self._buf[-keep:] if keep else ""
                    break
                if self._closer == "</think>":
                    self.thought = True
                else:
                    self.tool_calls += 1
                self._buf = self._buf[end + len(self._closer):]
                self._closer, self._opened_by_template, self._trim = "", False, True
                continue
            if self._trim:
                self._buf = self._buf.lstrip()
                if not self._buf:
                    break
            lt = self._buf.find("<")
            if lt < 0:
                out.append(self._buf)
                self._buf, self._trim = "", False
                break
            if lt:
                out.append(self._buf[:lt])
                self._buf, self._trim = self._buf[lt:], False
            opened = next((pair for pair in self._BLOCKS if self._buf.startswith(pair[0])), None)
            if opened:
                self._buf, self._closer = self._buf[len(opened[0]):], opened[1]
            elif any(tag.startswith(self._buf) for tag, _ in self._BLOCKS):
                break  # could yet be a tag: wait for the rest
            else:
                out.append("<")
                self._buf, self._trim = self._buf[1:], False
        return "".join(out)

    def flush(self) -> str:
        """The end of the stream: a held tail that never became a tag was text. An unclosed block is not."""
        tail, self._buf = ("" if self._closer else self._buf), ""
        return tail


class FishThinkerAdapter(OpenAISSEAdapter):
    """Fish Audio Realtime1-Mini Thinker: speech in, text out.

    The caller's utterance goes to the model as it was spoken, a whole-utterance `input_audio` WAV
    part on `/v1/chat/completions` (how SGLang-Omni serves the Thinker), so it hears tone and
    hesitation that a transcript drops. Its words come back as text, for the avatar's own voice.
    Earlier turns are sent as text.

    The request is the one the reference service accepts and nothing more: `model`, `messages`,
    `max_tokens`, `temperature`, `stream`. That service refuses any other field, answers whole replies
    only, and decides at start-up whether the model reasons first; `thinking` here says that it does,
    so the turn is given room for the reasoning and a streamed reply is read as starting inside it.
    """

    name = "fish-thinker"
    hears_audio = True

    def __init__(
        self,
        base_url: str = THINKER_URL,
        model: str = THINKER_MODEL,
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = THINKER_TEMPERATURE,
        max_tokens: int = 256,
        thinking: bool = False,
    ) -> None:
        super().__init__(base_url=base_url, model=model, api_key=api_key, system_prompt=system_prompt,
                         temperature=temperature, max_tokens=max_tokens)
        self.thinking = bool(thinking)
        self._streams = True  # until the server says it answers whole replies only

    def _payload(self, messages: list[dict[str, Any]], *, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": max(0.0, min(2.0, self.temperature)),
            "max_tokens": max(1, min(THINKER_MAX_TOKENS, self.max_tokens + (THINKER_THINKING_TOKENS if self.thinking else 0))),
            "stream": stream,
        }

    @staticmethod
    def _plain(text: str) -> str:
        """Text the model may be given: the service refuses a turn in which text spells a control token."""
        return str(text).replace("<|", "< |")

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
        audio_wav: bytes | None = None,
    ) -> AsyncIterator[BotEvent]:
        sys_parts = [self.system_prompt]
        if system_hint:
            sys_parts.append(system_hint)
        if snapshot_b64:
            try:
                from .screen_vision import perceive_screen_b64

                screen_digest = await perceive_screen_b64(snapshot_b64)
                if screen_digest:
                    sys_parts.append(screen_digest)
            except Exception:
                pass
        sys_text = "\n\n".join(p for p in sys_parts if p)
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._plain(sys_text)}]
        for turn in (history or [])[-12:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": self._plain(turn["content"])})
        if audio_wav:
            try:
                wav = wav_as_16k_mono(audio_wav)
            except ValueError as exc:
                yield BotEvent(kind="error", error=str(exc))
                return
            messages.append({"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode("ascii"), "format": "wav"}},
            ]})
        elif user_text.strip():
            messages.append({"role": "user", "content": self._plain(user_text)})
        else:
            yield BotEvent(kind="turn_end")
            return

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        spoken = SpokenTextFilter(thinking=self.thinking)
        said = False
        cut_short = False
        http = await self._http()
        try:
            resp = await http.post(self._endpoint(), json=self._payload(messages, stream=self._streams), headers=headers)
            if self._streams and resp.status in (400, 422):
                # The reference service answers whole replies only and refuses `stream`; a server that
                # refuses the turn itself refuses it again, and that second answer is the one reported.
                resp.release()
                resp = await http.post(self._endpoint(), json=self._payload(messages, stream=False), headers=headers)
                self._streams = resp.status != 200
            async with resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"upstream HTTP {resp.status}: {err_body}")
                    return
                if "event-stream" not in (resp.content_type or "").lower():
                    data = await resp.json(content_type=None)
                    choice = (data.get("choices") or [{}])[0] if isinstance(data, dict) else {}
                    message = choice.get("message") or {}
                    content = message.get("content")
                    content = content if isinstance(content, str) else ""
                    # A whole reply shows whether the server left the reasoning in: the reference service does not.
                    head = content.partition("</think>")
                    spoken = SpokenTextFilter(thinking=bool(head[1]) and "<think>" not in head[0] and not message.get("reasoning_content"))
                    text = (spoken.push(content) + spoken.flush()).strip()
                    cut_short = choice.get("finish_reason") == "length"
                    if text:
                        said = True
                        yield BotEvent(kind="text_delta", text=text)
                else:
                    async for raw_line in resp.content:
                        if cancel_event and cancel_event.is_set():
                            return
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if chunk.get("error"):
                            err = chunk["error"]
                            yield BotEvent(kind="error", error=str(err.get("message") if isinstance(err, dict) else err))
                            return
                        choice = (chunk.get("choices") or [{}])[0]
                        delta = choice.get("delta") or {}
                        cut_short = cut_short or choice.get("finish_reason") == "length"
                        text = spoken.reasoning_is_apart() if delta.get("reasoning_content") else ""
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            text += spoken.push(content)
                        if text:
                            said = True
                            yield BotEvent(kind="text_delta", text=text)
                    tail = spoken.flush()
                    if tail.strip():
                        said = True
                        yield BotEvent(kind="text_delta", text=tail)
            if not said and (spoken.waiting_to_speak or cut_short):
                yield BotEvent(kind="error", error="The Thinker ran out of room before it said anything. Give it more tokens, or turn its thinking off.")
                return
            yield BotEvent(kind="turn_end", meta={"thought": spoken.thought, "tool_calls": spoken.tool_calls})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc) or exc.__class__.__name__)


class AnthropicSSEAdapter(BotAdapter):
    """Direct Anthropic `/v1/messages` SSE streaming adapter."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        base_url: str = "https://api.anthropic.com",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        max_tokens: int = 320,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _spoken_reply_settings(self) -> dict[str, Any]:
        """Current Claude models think before they answer unless told not to, and thinking is paid for out
        of max_tokens: the first word comes late and a short cap can cut the reply off. Turn it off the way
        each family accepts; where it cannot be turned off, ask for the least and leave it room."""
        if not self.model.startswith("claude-"):
            return {}
        if self.model.startswith(("claude-fable", "claude-mythos", "claude-opus-5-5")):
            return {"output_config": {"effort": "low"}, "max_tokens": self.max_tokens + 1024}
        if self.model.startswith("claude-sonnet-5-5"):
            return {"thinking": {"type": "between_tools"}}
        return {"thinking": {"type": "disabled"}}

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        sys_text = self.system_prompt
        if system_hint:
            sys_text = f"{sys_text}\n\n{system_hint}"
        messages: list[dict[str, Any]] = []
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        if snapshot_b64:
            raw_b64 = snapshot_b64.split(",", 1)[1] if snapshot_b64.startswith("data:") and "," in snapshot_b64 else snapshot_b64
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": raw_b64}},
                        {"type": "text", "text": user_text},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model,
            "system": sys_text,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": True,
            **self._spoken_reply_settings(),
        }
        http = await self._http()
        try:
            async with http.post(f"{self.base_url}/v1/messages", json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"anthropic HTTP {resp.status}: {err_body}")
                    return
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        evt = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if evt.get("type") == "content_block_delta":
                        delta = evt.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield BotEvent(kind="text_delta", text=str(delta["text"]))
                    elif evt.get("type") == "message_stop":
                        break
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))


def resolve_claude_binary(explicit: str = "", *, prefer_desktop_cowork: bool = False) -> str:
    """Resolve the best available `claude` CLI binary (preferring Claude Desktop's Cowork engine when requested)."""
    clean = str(explicit or "").strip()
    if clean and clean != "claude":
        return clean
    if sys.platform == "darwin":
        desktop_cowork = (
            Path.home()
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude-code-fixed"
            / "a"
            / "claude.app"
            / "Contents"
            / "MacOS"
            / "claude"
        )
        if prefer_desktop_cowork and desktop_cowork.is_file() and os.access(desktop_cowork, os.X_OK):
            return str(desktop_cowork)
        on_path = shutil.which("claude")
        if on_path:
            return on_path
        if desktop_cowork.is_file() and os.access(desktop_cowork, os.X_OK):
            return str(desktop_cowork)
    return shutil.which("claude") or (clean or "claude")


def discover_cowork_user_files_dir(home: Path | None = None) -> str:
    """Return Claude Desktop's configured `coworkUserFilesPath` (e.g. `~/Claude`) when present on disk."""
    base_home = Path(home).expanduser() if home is not None else Path.home()
    cfg_path = base_home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    try:
        if cfg_path.is_file():
            doc = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            raw = str((doc if isinstance(doc, dict) else {}).get("coworkUserFilesPath") or "").strip()
            if raw:
                p = Path(raw).expanduser()
                if p.is_dir():
                    return str(p)
    except (OSError, ValueError):
        pass
    fallback = base_home / "Claude"
    return str(fallback) if fallback.is_dir() else ""


def _summarize_claude_tool_card(
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    source: str = "cowork",
) -> dict[str, Any]:
    raw = str(tool_name or "tool").strip()
    low = raw.lower()
    risk = "write"
    summary = ""
    if low == "read":
        risk = "read"
        fp = Path(str(tool_input.get("file_path") or tool_input.get("path") or "file")).name
        headline = f"Reading {fp}"
    elif low in ("glob", "grep", "ls"):
        risk = "read"
        pat = str(tool_input.get("pattern") or tool_input.get("query") or tool_input.get("path") or "")[:44]
        headline = f"Searching {pat or 'workspace'}"
    elif low in ("edit", "write", "multiedit", "notebookedit"):
        risk = "write"
        fp = Path(str(tool_input.get("file_path") or tool_input.get("path") or "file")).name
        headline = f"Editing {fp}"
    elif low == "bash":
        risk = "exec"
        cmd = str(tool_input.get("command") or "").strip()
        headline = f"Running `{cmd[:56]}`" if cmd else "Running terminal command"
        summary = str(tool_input.get("description") or "")[:80]
    elif low in ("websearch", "webfetch"):
        risk = "read"
        q = str(tool_input.get("query") or tool_input.get("url") or "")[:48]
        headline = f"Searching web: {q}" if q else f"Cowork · {raw}"
    else:
        risk = "read" if low.startswith(("get", "list", "read", "search")) else "write"
        pretty = raw.removeprefix("mcp__").replace("__", " · ")
        headline = pretty[:64]
    return {
        "id": tool_id or f"cw_{uuid.uuid4().hex[:8]}",
        "tool_name": raw,
        "source": source,
        "risk": risk,
        "headline": headline,
        "status": "running",
        "summary": summary or "Running…",
        "detail": json.dumps(tool_input, ensure_ascii=False)[:600] if tool_input else "",
        "at": time.time(),
    }


_COWORK_DISALLOWED_MCP_VOICE_TOOLS = (
    "mcp__sparklive__avatar_speak,mcp__sparklive__avatar_converse,mcp__sparklive__avatar_listen"
)


class ClaudeCodeAdapter(BotAdapter):
    """Persistent streaming Claude Code / Cowork CLI session (`claude --input-format stream-json --output-format stream-json`)."""

    name = "claude-code"

    def __init__(
        self,
        binary: str = "claude",
        cwd: str | None = None,
        extra_args: list[str] | None = None,
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        *,
        cowork_mode: bool = False,
        permission_prompt_stdio: bool = False,
        approval_handler: Any = None,
    ) -> None:
        self.cowork_mode = bool(cowork_mode)
        self.binary = resolve_claude_binary(binary, prefer_desktop_cowork=self.cowork_mode) if self.cowork_mode else binary
        self.cwd = cwd
        self.extra_args = list(extra_args or [])
        self.system_prompt = system_prompt
        self.permission_prompt_stdio = bool(permission_prompt_stdio or cowork_mode or approval_handler is not None)
        self.approval_handler = approval_handler
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._replying = False  # a message went in and its closing `result` has not come out yet

    async def _ensure_proc(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        self._replying = False
        extra = list(self.extra_args)
        joined_flags = " ".join(extra)
        if self.permission_prompt_stdio:
            if "--permission-prompt-tool" not in joined_flags:
                extra.extend(["--permission-prompt-tool", "stdio"])
            if "--permission-mode" not in joined_flags and "--dangerously-skip-permissions" not in joined_flags:
                extra.extend(["--permission-mode", "manual"])
        if self.cowork_mode:
            if "--disallowedTools" not in joined_flags and "--disallowed-tools" not in joined_flags:
                extra.extend(["--disallowedTools", _COWORK_DISALLOWED_MCP_VOICE_TOOLS])
            cowork_dir = discover_cowork_user_files_dir()
            if cowork_dir and "--add-dir" not in joined_flags:
                extra.extend(["--add-dir", cowork_dir])
        cmd = [
            self.binary,
            "--print",
            "--verbose",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--include-partial-messages",
            "--append-system-prompt",
            self.system_prompt,
            *extra,
        ]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self.cwd,
            limit=8 * 1024 * 1024,
        )
        return self._proc

    async def notify_barge_in(self) -> None:
        """Stop the reply in progress. The session, and what it remembers of the call, stays.

        An interrupt signal would end the whole session, so the stop is asked for on its input.
        """
        if self._replying and self._proc is not None:
            await self._ask_to_stop(self._proc)

    @staticmethod
    async def _send(proc: asyncio.subprocess.Process, line: dict[str, Any]) -> bool:
        """Write one line to the session. False when the session is no longer there to read it."""
        if proc.returncode is not None or proc.stdin is None:
            return False
        try:
            proc.stdin.write((json.dumps(line) + "\n").encode("utf-8"))
            await proc.stdin.drain()
        except (ConnectionError, RuntimeError):
            return False
        return True

    async def _ask_to_stop(self, proc: asyncio.subprocess.Process) -> None:
        stop = {"type": "control_request", "request_id": uuid.uuid4().hex, "request": {"subtype": "interrupt"}}
        await self._send(proc, stop)

    async def _answer_permission_request(
        self,
        proc: asyncio.subprocess.Process,
        evt: dict[str, Any],
        cancel_event: asyncio.Event | None,
    ) -> None:
        req_id = str(evt.get("request_id") or "")
        req_obj = evt.get("request") if isinstance(evt.get("request"), dict) else {}
        if not req_id or req_obj.get("subtype") != "can_use_tool":
            return
        tool_name = str(req_obj.get("tool_name") or "tool")
        tool_input = req_obj.get("input") if isinstance(req_obj.get("input"), dict) else {}
        allowed = True
        reason = "Allowed"
        if self.approval_handler is not None:
            try:
                res = self.approval_handler(tool_name, tool_input, cancel_event)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, tuple):
                    allowed, reason = bool(res[0]), str(res[1] or "")
                else:
                    allowed = bool(res)
            except Exception as exc:
                allowed, reason = False, f"Permission check failed: {exc}"
        else:
            # Without a live UI approval bridge, refuse high-hazard shell commands and allow normal work
            try:
                from .copilot import check_command_hazard

                if tool_name.lower() == "bash":
                    hz, hz_why = check_command_hazard("workspace_run_command", {"command": str(tool_input.get("command") or "")})
                    if hz:
                        allowed, reason = False, f"High-impact command blocked ({hz_why})"
            except Exception:
                pass

        inner_resp: dict[str, Any] = (
            {"behavior": "allow", "updatedInput": tool_input}
            if allowed
            else {"behavior": "deny", "message": reason or "User denied permission for this action."}
        )
        await self._send(
            proc,
            {
                "type": "control_response",
                "response": {
                    "subtype": "success",
                    "request_id": req_id,
                    "response": inner_resp,
                },
            },
        )

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None
        self._replying = False

    async def _finish_last_reply(self, proc: asyncio.subprocess.Process) -> asyncio.subprocess.Process:
        """A reply that was cut short may still be running, and its tail is in the pipe.

        Stop it (a second request is harmless), read past it, or failing that start a new session.
        """
        await self._ask_to_stop(proc)

        async def tail_read() -> bool:
            assert proc.stdout is not None
            while raw := await proc.stdout.readline():
                try:
                    if json.loads(raw).get("type") == "result":
                        return True
                except json.JSONDecodeError:
                    continue
            return False

        try:
            if await asyncio.wait_for(tail_read(), timeout=5.0):
                self._replying = False
                return proc
        except asyncio.TimeoutError:
            pass
        await self.close()
        return await self._ensure_proc()

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        async with self._lock:
            proc = await self._ensure_proc()
            if self._replying:
                proc = await self._finish_last_reply(proc)
            assert proc.stdout is not None
            prompt = f"{system_hint}\n\n{user_text}" if system_hint else user_text
            content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            if snapshot_b64:
                raw_snap = snapshot_b64.strip()
                mime = "image/jpeg"
                if raw_snap.startswith("data:") and "," in raw_snap:
                    hdr, raw_snap = raw_snap.split(",", 1)
                    mime = hdr[5:].split(";", 1)[0].strip() or "image/jpeg"
                if raw_snap:
                    content_blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": mime, "data": raw_snap.strip()},
                        }
                    )
            msg = {
                "type": "user",
                "message": {"role": "user", "content": content_blocks},
            }
            self._replying = True  # before the write: a stop that arrives while it drains still counts
            if not await self._send(proc, msg):
                await self.close()  # the next turn starts a new session
                yield BotEvent(kind="error", error="claude exited")
                return

            msg_emitted = ""
            total_emitted_ends_ws = True
            has_any_emitted = False
            current_msg_id = ""
            active_cards: dict[str, dict[str, Any]] = {}
            hud_source = "cowork" if self.cowork_mode else "claude"

            while True:
                if cancel_event and cancel_event.is_set():
                    await self.notify_barge_in()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.25)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        yield BotEvent(kind="error", error=f"claude exited ({proc.returncode})")
                        return
                    continue
                if not raw:
                    await self.close()  # the session ended; the next turn starts a new one
                    yield BotEvent(kind="error", error="claude exited")
                    return
                try:
                    evt = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                etype = evt.get("type")
                if etype == "control_request":
                    await self._answer_permission_request(proc, evt, cancel_event)
                    continue
                if etype == "stream_event":
                    inner = evt.get("event") or {}
                    itype = inner.get("type")
                    if itype == "message_start":
                        mid = str((inner.get("message") or {}).get("id") or "")
                        if mid and mid != current_msg_id:
                            current_msg_id = mid
                            msg_emitted = ""
                    elif itype == "content_block_delta":
                        delta = inner.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            chunk = str(delta["text"])
                            if has_any_emitted and not msg_emitted and not total_emitted_ends_ws and not chunk[0].isspace():
                                chunk = " " + chunk
                            msg_emitted += str(delta["text"])
                            has_any_emitted = True
                            total_emitted_ends_ws = chunk[-1].isspace()
                            yield BotEvent(kind="text_delta", text=chunk)
                elif etype == "assistant":
                    m_obj = evt.get("message") or {}
                    mid = str(m_obj.get("id") or "")
                    if mid and mid != current_msg_id:
                        current_msg_id = mid
                        msg_emitted = ""
                    content = m_obj.get("content") or []
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") == "tool_use":
                            tid = str(blk.get("id") or "")
                            if tid and tid not in active_cards:
                                card = _summarize_claude_tool_card(
                                    tid,
                                    str(blk.get("name") or "tool"),
                                    blk.get("input") if isinstance(blk.get("input"), dict) else {},
                                    source=hud_source,
                                )
                                active_cards[tid] = card
                                yield BotEvent(kind="action", meta=card)
                    # Non-partial fallback if CLI emits complete assistant message
                    full = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
                    if full and full.startswith(msg_emitted) and len(full) > len(msg_emitted):
                        diff = full[len(msg_emitted) :]
                        if has_any_emitted and not msg_emitted and not total_emitted_ends_ws and not diff[0].isspace():
                            diff = " " + diff
                        msg_emitted = full
                        has_any_emitted = True
                        total_emitted_ends_ws = diff[-1].isspace()
                        yield BotEvent(kind="text_delta", text=diff)
                elif etype == "user":
                    u_content = ((evt.get("message") or {}).get("content")) or []
                    for blk in u_content:
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            tid = str(blk.get("tool_use_id") or "")
                            base_card = active_cards.get(tid)
                            if base_card is not None:
                                is_err = bool(blk.get("is_error"))
                                raw_res = blk.get("content")
                                if isinstance(raw_res, list):
                                    res_txt = "\n".join(
                                        str(x.get("text") or "") for x in raw_res if isinstance(x, dict) and x.get("text")
                                    )
                                else:
                                    res_txt = str(raw_res or "")
                                first_line = next((ln.strip() for ln in res_txt.splitlines() if ln.strip()), "")
                                done_card = {
                                    **base_card,
                                    "status": "error" if is_err else "ok",
                                    "summary": (first_line[:72] if first_line else ("Failed" if is_err else "Completed")),
                                    "detail": res_txt[:1500] if res_txt else base_card.get("detail", ""),
                                    "at": time.time(),
                                }
                                active_cards[tid] = done_card
                                yield BotEvent(kind="action", meta=done_card)
                elif etype == "result":
                    self._replying = False
                    if evt.get("is_error"):
                        yield BotEvent(kind="error", error=str(evt.get("result") or "claude_error"))
                        return
                    yield BotEvent(kind="turn_end")
                    return


class CodexAdapter(BotAdapter):
    """Streaming Codex CLI adapter (`codex exec --json`) with instant cancellation on barge-in."""

    name = "codex"

    def __init__(
        self,
        binary: str = "codex",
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

        cmd = [self.binary, "exec", "--json", "--skip-git-repo-check", *self.extra_args, prompt]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self.cwd,
            limit=4 * 1024 * 1024,
        )
        self._active_proc = proc
        assert proc.stdout is not None
        emitted_any_delta = False
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.25)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        break
                    continue
                if not raw:
                    break
                try:
                    evt = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                etype = str(evt.get("type") or "")
                if etype in ("item.agent_message.delta", "agent_message_delta"):
                    delta = str(evt.get("delta") or evt.get("text") or "")
                    if delta:
                        emitted_any_delta = True
                        yield BotEvent(kind="text_delta", text=delta)
                elif etype == "item.completed":
                    item = evt.get("item") or {}
                    if item.get("type") == "agent_message" and item.get("text") and not emitted_any_delta:
                        yield BotEvent(kind="text_delta", text=str(item["text"]))
                elif etype == "turn.failed":
                    yield BotEvent(kind="error", error=str(evt.get("error") or "codex_turn_failed"))
                    return
            await proc.wait()
            yield BotEvent(kind="turn_end")
        finally:
            if self._active_proc is proc:
                self._active_proc = None
            if proc.returncode is None:
                proc.terminate()


GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ANTIGRAVITY_MODEL = "gemini-2.5-flash"


def _load_antigravity_sdk() -> Any | None:
    """Dynamically load `google.antigravity` if installed (never bare stdlib `antigravity`)."""
    mod = sys.modules.get("google.antigravity")
    if mod is not None:
        return mod
    try:
        spec = importlib.util.find_spec("google.antigravity")
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    try:
        return importlib.import_module("google.antigravity")
    except Exception:
        return None


def _split_snapshot_data_url(snapshot_b64: str) -> tuple[str, str]:
    if snapshot_b64.startswith("data:") and "," in snapshot_b64:
        header, raw = snapshot_b64.split(",", 1)
        mime = header[5:].split(";", 1)[0].strip() or "image/jpeg"
        return mime, raw
    return "image/jpeg", snapshot_b64


class AntigravityAdapter(BotAdapter):
    """Streaming Google Antigravity live voice adapter with outside-world tools & search grounding.

    Supports four execution backends:
      1. Explicit or installed `agy` CLI subprocess (`binary` or `shutil.which("agy")`).
      2. OpenAI-compatible SSE endpoint (`base_url` / `ANTIGRAVITY_OPENAI_URL` / `ANTIGRAVITY_API_URL`,
         e.g. LiteRT, Ollama, or local Antigravity proxy, or Gemini OpenAI endpoint with `GEMINI_API_KEY`).
      3. Gemini Native `streamGenerateContent?alt=sse` with Google Search grounding (`tools=[{"google_search": {}}]`)
         when `enable_search=True` or `SPARKLIVE_GEMINI_GROUNDING=1`.
      4. `google-antigravity` Python SDK (`google.antigravity.Agent`) when installed.
    """

    name = "antigravity"

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str | None = None,
        model: str = "",
        binary: str = "",
        cwd: str | None = None,
        extra_args: list[str] | None = None,
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 320,
        enable_search: bool | None = None,
        use_sdk: bool | None = None,
    ) -> None:
        resolved_url = (
            str(base_url).strip()
            if base_url
            else (
                os.environ.get("ANTIGRAVITY_OPENAI_URL", "").strip()
                or os.environ.get("ANTIGRAVITY_API_URL", "").strip()
            )
        )
        self.base_url = resolved_url.rstrip("/")
        if api_key is not None:
            self.api_key = str(api_key)
        else:
            self.api_key = (
                os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GOOGLE_API_KEY", "").strip()
            )
        raw_model = str(model or os.environ.get("SPARKLIVE_ANTIGRAVITY_MODEL", "")).strip()
        self.model = raw_model if raw_model not in ("", "default") else DEFAULT_ANTIGRAVITY_MODEL
        self.binary = str(binary or "").strip()
        self.cwd = cwd
        self.extra_args = list(extra_args or [])
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_search = (
            bool(enable_search)
            if enable_search is not None
            else _env_flag("SPARKLIVE_GEMINI_GROUNDING", False)
        )
        self.use_sdk = use_sdk
        self._session: aiohttp.ClientSession | None = None
        self._active_proc: asyncio.subprocess.Process | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def notify_barge_in(self) -> None:
        proc = self._active_proc
        if proc is not None and proc.returncode is None:
            proc.terminate()

    async def close(self) -> None:
        await self.notify_barge_in()
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _resolve_cli_binary(self, *, auto_discover: bool = True) -> str:
        if self.binary:
            if os.path.sep in self.binary or (os.path.altsep and os.path.altsep in self.binary):
                return self.binary if (os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)) else ""
            return shutil.which(self.binary) or ""
        if auto_discover:
            return shutil.which("agy") or ""
        return ""

    def _gemini_native_base(self) -> str:
        if not self.base_url:
            return GEMINI_NATIVE_BASE_URL
        clean = self.base_url.rstrip("/")
        for suffix in ("/openai/chat/completions", "/openai"):
            if clean.endswith(suffix):
                return clean[: -len(suffix)]
        return clean

    def _uses_gemini_native_for_url(self) -> bool:
        if not self.enable_search:
            return False
        low = self.base_url.lower()
        if "generativelanguage.googleapis.com" in low:
            return True
        return "/v1beta" in low and not low.endswith(("/openai", "/chat/completions"))

    @staticmethod
    def _extract_gemini_text(obj: Any) -> str:
        if not isinstance(obj, dict):
            return ""
        pieces: list[str] = []
        for cand in obj.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content") or {}
            if not isinstance(content, dict):
                continue
            for part in content.get("parts") or []:
                if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
                    pieces.append(part["text"])
        return "".join(pieces)

    async def _stream_openai_sse(
        self,
        target_url: str,
        user_text: str,
        *,
        sys_text: str,
        history: list[dict[str, str]] | None,
        snapshot_b64: str | None,
        cancel_event: asyncio.Event | None,
    ) -> AsyncIterator[BotEvent]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        if snapshot_b64:
            url = snapshot_b64 if snapshot_b64.startswith("data:") else f"data:image/jpeg;base64,{snapshot_b64}"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        spoken = SpokenTextFilter()
        http = await self._http()
        try:
            async with http.post(_openai_chat_endpoint(target_url), json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"antigravity HTTP {resp.status}: {err_body}")
                    return
                ctype = (resp.content_type or "").lower()
                if "event-stream" not in ctype:
                    data = await resp.json(content_type=None)
                    raw_txt = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
                    out = spoken.push(str(raw_txt)) + spoken.flush()
                    if out:
                        yield BotEvent(kind="text_delta", text=out)
                    yield BotEvent(kind="turn_end")
                    return
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("error"):
                        err = chunk["error"]
                        yield BotEvent(kind="error", error=str(err.get("message") if isinstance(err, dict) else err))
                        return
                    choices = chunk.get("choices") or [] if isinstance(chunk, dict) else []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        out = spoken.push(content)
                        if out:
                            yield BotEvent(kind="text_delta", text=out)
                tail = spoken.flush()
                if tail:
                    yield BotEvent(kind="text_delta", text=tail)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))

    async def _stream_gemini_native(
        self,
        user_text: str,
        *,
        sys_text: str,
        history: list[dict[str, str]] | None,
        snapshot_b64: str | None,
        cancel_event: asyncio.Event | None,
    ) -> AsyncIterator[BotEvent]:
        contents: list[dict[str, Any]] = []
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                g_role = "model" if role == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": content}]})

        user_parts: list[dict[str, Any]] = []
        if snapshot_b64:
            mime_type, raw_b64 = _split_snapshot_data_url(snapshot_b64)
            user_parts.append({"inline_data": {"mime_type": mime_type, "data": raw_b64}})
        user_parts.append({"text": user_text})
        contents.append({"role": "user", "parts": user_parts})

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": sys_text}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        if self.enable_search:
            payload["tools"] = [{"google_search": {}}]

        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        endpoint = f"{self._gemini_native_base()}/{model_path}:streamGenerateContent?alt=sse"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        spoken = SpokenTextFilter()
        http = await self._http()
        try:
            async with http.post(endpoint, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"gemini HTTP {resp.status}: {err_body}")
                    return
                ctype = (resp.content_type or "").lower()
                if "event-stream" not in ctype:
                    data = await resp.json(content_type=None)
                    items = data if isinstance(data, list) else [data]
                    raw_txt = "".join(self._extract_gemini_text(it) for it in items)
                    out = spoken.push(raw_txt) + spoken.flush()
                    if out:
                        yield BotEvent(kind="text_delta", text=out)
                    yield BotEvent(kind="turn_end")
                    return
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("error"):
                        err = chunk["error"]
                        yield BotEvent(kind="error", error=str(err.get("message") if isinstance(err, dict) else err))
                        return
                    piece = self._extract_gemini_text(chunk)
                    if piece:
                        out = spoken.push(piece)
                        if out:
                            yield BotEvent(kind="text_delta", text=out)
                tail = spoken.flush()
                if tail:
                    yield BotEvent(kind="text_delta", text=tail)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))

    async def _stream_cli(
        self,
        exe: str,
        user_text: str,
        *,
        sys_text: str,
        history: list[dict[str, str]] | None,
        snapshot_b64: str | None,
        cancel_event: asyncio.Event | None,
    ) -> AsyncIterator[BotEvent]:
        ctx_lines = [sys_text]
        for turn in (history or [])[-6:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                role_label = "User" if turn["role"] == "user" else "Assistant"
                ctx_lines.append(f"{role_label}: {turn['content']}")
        if snapshot_b64:
            ctx_lines.append("[Camera snapshot attached by caller]")
        ctx_lines.append(f"User: {user_text}")
        prompt = "\n".join(ctx_lines)

        cmd = [exe, *self.extra_args, prompt] if self.extra_args else [exe, "-p", prompt]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.cwd,
            limit=4 * 1024 * 1024,
        )
        self._active_proc = proc
        assert proc.stdout is not None
        spoken = SpokenTextFilter()
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        stream_mode: str | None = None
        line_buf = ""
        emitted = False
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.read(256), timeout=0.15)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        break
                    continue
                if not raw:
                    break
                piece = decoder.decode(raw, final=False)
                if stream_mode is None:
                    line_buf += piece
                    stripped = line_buf.lstrip()
                    if not stripped:
                        continue
                    stream_mode = "jsonl" if stripped.startswith("{") else "text"
                    if stream_mode == "text":
                        out = spoken.push(line_buf)
                        line_buf = ""
                        if out:
                            emitted = True
                            yield BotEvent(kind="text_delta", text=out)
                        continue
                elif stream_mode == "text":
                    out = spoken.push(piece)
                    if out:
                        emitted = True
                        yield BotEvent(kind="text_delta", text=out)
                    continue
                else:
                    line_buf += piece

                if stream_mode == "jsonl":
                    while "\n" in line_buf:
                        one_line, line_buf = line_buf.split("\n", 1)
                        one_line = one_line.strip()
                        if not one_line:
                            continue
                        try:
                            evt = json.loads(one_line)
                        except json.JSONDecodeError:
                            out = spoken.push(one_line + "\n")
                            if out:
                                emitted = True
                                yield BotEvent(kind="text_delta", text=out)
                            continue
                        if isinstance(evt, dict):
                            if evt.get("error"):
                                yield BotEvent(kind="error", error=str(evt["error"]))
                                return
                            txt = evt.get("delta") or evt.get("text") or evt.get("content") or ""
                            if isinstance(txt, str) and txt:
                                out = spoken.push(txt)
                                if out:
                                    emitted = True
                                    yield BotEvent(kind="text_delta", text=out)

            rem = decoder.decode(b"", final=True)
            if stream_mode == "jsonl":
                final_line = (line_buf + rem).strip()
                if final_line:
                    try:
                        evt = json.loads(final_line)
                        if isinstance(evt, dict) and evt.get("error"):
                            yield BotEvent(kind="error", error=str(evt["error"]))
                            return
                        txt = (evt.get("delta") or evt.get("text") or evt.get("content") or "") if isinstance(evt, dict) else ""
                        if isinstance(txt, str) and txt:
                            out = spoken.push(txt)
                            if out:
                                emitted = True
                                yield BotEvent(kind="text_delta", text=out)
                    except json.JSONDecodeError:
                        out = spoken.push(final_line)
                        if out:
                            emitted = True
                            yield BotEvent(kind="text_delta", text=out)
            elif rem:
                out = spoken.push(rem)
                if out:
                    emitted = True
                    yield BotEvent(kind="text_delta", text=out)

            tail = spoken.flush()
            if tail:
                emitted = True
                yield BotEvent(kind="text_delta", text=tail)

            rc = await proc.wait()
            if rc not in (0, None) and not emitted:
                err_txt = ""
                if proc.stderr is not None:
                    err_txt = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()[:300]
                yield BotEvent(kind="error", error=err_txt or f"agy exited ({rc})")
                return
            yield BotEvent(kind="turn_end")
        finally:
            if self._active_proc is proc:
                self._active_proc = None
            if proc.returncode is None:
                proc.terminate()

    async def _stream_sdk(
        self,
        sdk: Any,
        user_text: str,
        *,
        sys_text: str,
        history: list[dict[str, str]] | None,
        snapshot_b64: str | None,
        cancel_event: asyncio.Event | None,
    ) -> AsyncIterator[BotEvent]:
        agent_cls = getattr(sdk, "Agent", None)
        config_cls = getattr(sdk, "LocalAgentConfig", None)
        if agent_cls is None:
            yield BotEvent(kind="error", error="google.antigravity SDK does not expose Agent")
            return
        ctx_parts: list[str] = []
        for turn in (history or [])[-6:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                role_label = "User" if turn["role"] == "user" else "Assistant"
                ctx_parts.append(f"{role_label}: {turn['content']}")
        if snapshot_b64:
            ctx_parts.append("[Camera snapshot attached by caller]")
        ctx_parts.append(user_text)
        prompt = "\n".join(ctx_parts)

        spoken = SpokenTextFilter()
        try:
            cfg = config_cls(system_instructions=sys_text) if callable(config_cls) else None
            mgr = agent_cls(cfg) if cfg is not None else agent_cls()
            async with mgr as agent:
                response = await agent.chat(prompt)
                async for token in response:
                    if cancel_event and cancel_event.is_set():
                        return
                    if token:
                        out = spoken.push(str(token))
                        if out:
                            yield BotEvent(kind="text_delta", text=out)
            tail = spoken.flush()
            if tail:
                yield BotEvent(kind="text_delta", text=tail)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        if cancel_event and cancel_event.is_set():
            return
        sys_text = f"{self.system_prompt}\n\n{system_hint}" if system_hint else self.system_prompt

        # 1. Explicit CLI binary requested by caller
        if self.binary:
            exe = self._resolve_cli_binary(auto_discover=False)
            if not exe:
                yield BotEvent(
                    kind="error",
                    error=f"Antigravity CLI binary not found or not executable: {self.binary}",
                )
                return
            async for ev in self._stream_cli(
                exe, user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
            ):
                yield ev
            return

        # 2. Explicit base_url / ANTIGRAVITY_OPENAI_URL / ANTIGRAVITY_API_URL
        if self.base_url:
            if self._uses_gemini_native_for_url():
                async for ev in self._stream_gemini_native(
                    user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
                ):
                    yield ev
            else:
                async for ev in self._stream_openai_sse(
                    self.base_url,
                    user_text,
                    sys_text=sys_text,
                    history=history,
                    snapshot_b64=snapshot_b64,
                    cancel_event=cancel_event,
                ):
                    yield ev
            return

        # 3. Explicit SDK preference
        if self.use_sdk is True:
            sdk = _load_antigravity_sdk()
            if sdk is not None:
                async for ev in self._stream_sdk(
                    sdk, user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
                ):
                    yield ev
                return

        # 4. GEMINI_API_KEY / GOOGLE_API_KEY (OpenAI SSE or Gemini Native with Google Search grounding)
        if self.api_key:
            if self.enable_search:
                async for ev in self._stream_gemini_native(
                    user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
                ):
                    yield ev
            else:
                async for ev in self._stream_openai_sse(
                    GEMINI_OPENAI_URL,
                    user_text,
                    sys_text=sys_text,
                    history=history,
                    snapshot_b64=snapshot_b64,
                    cancel_event=cancel_event,
                ):
                    yield ev
            return

        # 5. Auto-detected `google.antigravity` Python SDK
        if self.use_sdk is not False:
            sdk = _load_antigravity_sdk()
            if sdk is not None:
                async for ev in self._stream_sdk(
                    sdk, user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
                ):
                    yield ev
                return

        # 6. Auto-detected `agy` CLI on PATH
        exe = self._resolve_cli_binary(auto_discover=True)
        if exe:
            async for ev in self._stream_cli(
                exe, user_text, sys_text=sys_text, history=history, snapshot_b64=snapshot_b64, cancel_event=cancel_event
            ):
                yield ev
            return

        # 7. Clean setup error when nothing is configured
        yield BotEvent(
            kind="error",
            error=(
                "Google Antigravity is not configured: set GEMINI_API_KEY or ANTIGRAVITY_OPENAI_URL, "
                "install the agy CLI / google-antigravity SDK, or connect Antigravity via MCP "
                "(./bin/sparklive mcp --install antigravity)."
            ),
        )


class AgentWSAdapter(BotAdapter):
    """Thin 5-event bidirectional WebSocket adapter for custom personal bots & daemons.

    External bots connect to `ws://<host>:8790/ws/agent` (optional `?token=...`) and speak:
      Bridge -> Bot:
        {"type": "user.speech_start"}
        {"type": "user.turn", "turn_id": "...", "text": "...", "social_hint": "...", "snapshot_b64": "...", "avatar": "..."}
      Bot -> Bridge:
        {"type": "assistant.text_delta", "turn_id": "...", "text": "...", "tone": "..."}
        {"type": "assistant.direct", "mood": "smile", "gesture": "nod"}
        {"type": "assistant.overlay", "image_b64": "...", "caption": "..."}
        {"type": "assistant.clear_overlay"}
        {"type": "assistant.turn_end", "turn_id": "..."}
    """

    name = "agent-ws"

    def __init__(self) -> None:
        self._ws: Any = None
        self._turn_queues: dict[str, asyncio.Queue[BotEvent]] = {}
        self._connected_evt = asyncio.Event()
        self.agent_info: dict[str, Any] = {}
        self.avatar: str = ""  # the avatar on the call, told to the bot with each turn
        self._listening_until: float = 0.0
        self._listening_explicit: bool = False
        self._uses_explicit_listening: bool = False
        self._listening_entity: str = ""
        self._takeover: bool = False
        self.approval_handler: Any = None

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    def is_actively_listening(self, entity: str = "") -> bool:
        """True while an external MCP client (`avatar_listen` / `avatar_converse`) or `sparklive attach` takeover session is active."""
        if not self.connected:
            return False
        if not self._takeover and time.monotonic() >= self._listening_until:
            return False
        if self._listening_entity and entity and self._listening_entity != entity:
            return False
        return True

    def consume_implicit_listen(self) -> None:
        if not self._listening_explicit and not self._takeover:
            self._listening_until = 0.0

    def _schedule_implicit_expiry(self, ws: Any) -> None:
        """If a legacy MCP `/ws/agent` client (one without `agent.listening`) stays idle past its
        listen window with no turn in flight, close the socket so a future `avatar_listen` /
        `avatar_converse` reconnects and re-announces `agent.hello`."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _expire_when_idle() -> None:
            while self._ws is ws and ws is not None and not ws.closed:
                if self._uses_explicit_listening or self._takeover:
                    return
                rem = self._listening_until - time.monotonic()
                if rem <= 0:
                    if not self._turn_queues:
                        await self.close_implicit_mcp_socket()
                        return
                    await asyncio.sleep(1.0)
                else:
                    await asyncio.sleep(min(rem + 0.1, 5.0))

        loop.create_task(_expire_when_idle())

    async def close_implicit_mcp_socket(self) -> None:
        """Close a legacy MCP `/ws/agent` socket (one that never sent `agent.listening`) after a
        preempted turn finishes. If the legacy MCP server is inside `avatar_converse(wait_for_reply=True)`,
        its 250 ms wait loop immediately reconnects and re-announces `agent.hello` for the next turn;
        if `wait_for_reply=False`, it stays closed so the avatar's configured Mind resumes immediately."""
        ws = self._ws
        if ws is None or self._uses_explicit_listening or self._takeover:
            return
        if str(self.agent_info.get("adapter") or "") != "mcp-agent":
            return
        self.detach(ws)
        try:
            await ws.close()
        except Exception:
            pass

    def attach(self, ws: Any, info: dict[str, Any] | None = None) -> None:
        self._ws = ws
        self.agent_info = dict(info or {})
        self._listening_until = 0.0
        self._listening_explicit = False
        self._uses_explicit_listening = False
        self._listening_entity = ""
        self._takeover = False
        self._connected_evt.set()

    def detach(self, ws: Any) -> None:
        if self._ws is ws:
            self._ws = None
            self._listening_until = 0.0
            self._listening_explicit = False
            self._uses_explicit_listening = False
            self._listening_entity = ""
            self._takeover = False
            self._connected_evt.clear()
            for q in list(self._turn_queues.values()):
                q.put_nowait(BotEvent(kind="error", error="external agent disconnected"))

    def handle_incoming(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        turn_id = str(msg.get("turn_id") or "")
        if mtype == "agent.hello":
            self.agent_info.update({k: v for k, v in msg.items() if k != "type"})
            self._takeover = bool(msg.get("takeover"))
            if self._takeover:
                self._listening_entity = str(msg.get("entity") or "")
            # Backward-compatibility with already-spawned mcp_server.py processes: `mcp_server.py`
            # only connects to `/ws/agent` when `avatar_listen` or `avatar_converse` is called.
            elif str(msg.get("adapter") or "") == "mcp-agent" and not self._uses_explicit_listening:
                self._listening_entity = str(msg.get("entity") or "")
                self._listening_until = max(self._listening_until, time.monotonic() + 125.0)
                self._schedule_implicit_expiry(self._ws)
            return
        if mtype == "agent.listening":
            self._uses_explicit_listening = True
            if bool(msg.get("active")):
                dur = max(1.0, min(180.0, float(msg.get("timeout_sec") or 60.0)))
                self._listening_explicit = True
                self._listening_entity = str(msg.get("entity") or "")
                self._listening_until = time.monotonic() + dur + 5.0
            else:
                self._listening_until = 0.0
                self._listening_explicit = False
                self._listening_entity = ""
            return
        if mtype == "assistant.approval_request":
            req_id = str(msg.get("request_id") or "")
            if req_id and self._ws is not None and not self._ws.closed:
                asyncio.create_task(self._handle_ws_approval_request(req_id, msg))
            return
        target_q = self._turn_queues.get(turn_id)
        if target_q is None and self._turn_queues:
            # Allow simple bots that omit turn_id to stream into the active turn
            target_q = next(iter(self._turn_queues.values()))
        if target_q is None:
            return
        if mtype == "assistant.text_delta":
            target_q.put_nowait(BotEvent(kind="text_delta", text=str(msg.get("text") or ""), tone=str(msg.get("tone") or "")))
        elif mtype == "assistant.direct":
            target_q.put_nowait(BotEvent(kind="direct", mood=str(msg.get("mood") or ""), gesture=str(msg.get("gesture") or "")))
        elif mtype == "assistant.action":
            act = msg.get("action") if isinstance(msg.get("action"), dict) else {}
            target_q.put_nowait(BotEvent(kind="action", meta=dict(act)))
        elif mtype == "assistant.overlay":
            target_q.put_nowait(BotEvent(kind="overlay", image_b64=str(msg.get("image_b64") or ""), caption=str(msg.get("caption") or "")))
        elif mtype == "assistant.clear_overlay":
            target_q.put_nowait(BotEvent(kind="clear_overlay"))
        elif mtype == "assistant.turn_end":
            if target_q is not None:
                target_q.put_nowait(BotEvent(kind="turn_end"))
            return
        elif mtype == "assistant.error":
            target_q.put_nowait(BotEvent(kind="error", error=str(msg.get("error") or "agent_error")))

    async def _handle_ws_approval_request(self, req_id: str, msg: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None or ws.closed:
            return
        allowed = True
        reason = "auto_allowed"
        if self.approval_handler is not None:
            try:
                res = self.approval_handler(
                    str(msg.get("tool_name") or "tool"),
                    msg.get("arguments") if isinstance(msg.get("arguments"), dict) else {},
                    str(msg.get("source") or "cowork"),
                )
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, tuple):
                    allowed, reason = bool(res[0]), str(res[1] or "")
                else:
                    allowed = bool(res)
            except Exception as exc:
                allowed, reason = False, str(exc)
        try:
            if not ws.closed:
                await ws.send_json(
                    {
                        "type": "user.approval_response",
                        "request_id": req_id,
                        "allowed": allowed,
                        "reason": reason,
                    }
                )
        except Exception:
            pass

    async def notify_barge_in(self) -> None:
        if self.connected:
            try:
                await self._ws.send_json({"type": "user.speech_start"})
            except Exception:
                pass

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        if not self.connected:
            yield BotEvent(kind="error", error="No external bot connected to /ws/agent")
            return
        turn_id = uuid.uuid4().hex[:12]
        q: asyncio.Queue[BotEvent] = asyncio.Queue()
        self._turn_queues[turn_id] = q
        try:
            await self._ws.send_json(
                {
                    "type": "user.turn",
                    "turn_id": turn_id,
                    "text": user_text,
                    "social_hint": system_hint,
                    "snapshot_b64": snapshot_b64 or "",
                    "avatar": self.avatar,
                }
            )
            while True:
                if cancel_event and cancel_event.is_set():
                    await self.notify_barge_in()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if not self.connected:
                        yield BotEvent(kind="error", error="external agent disconnected")
                        return
                    continue
                yield ev
                if ev.kind in ("turn_end", "error"):
                    return
        finally:
            self._turn_queues.pop(turn_id, None)


def _configured_key(cfg: dict[str, Any], usual_env: str, fallback_envs: tuple[str, ...] = ()) -> str:
    """The key a config asks for. One that names its key, even an empty one, is never given the
    environment's: where it points may be a caller's choice, and that key is the box owner's."""
    if "api_key" in cfg:
        return str(cfg.get("api_key") or "")
    if cfg.get("api_key_env"):
        return os.environ.get(str(cfg["api_key_env"]), "")
    for env_name in (usual_env, *fallback_envs):
        val = os.environ.get(env_name, "")
        if val:
            return val
    return ""


THINKER_KINDS = ("fish-thinker", "fish_thinker", "thinker", "realtime1-mini-thinker")
LOCAL_KINDS = ("local", "local-glitter", "local_glitter", "glitter")  # the language model on this box


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def create_adapter_from_config(cfg: dict[str, Any], *, engine_url: str = "http://127.0.0.1:8791", agent_ws: AgentWSAdapter | None = None,
                               local_hears: bool = False) -> BotAdapter:
    """The bot for `cfg`. `local_hears`: the engine's own model takes speech (its `capabilities.llm_hears_audio`)."""
    kind = str(cfg.get("kind") or "local-glitter").strip().lower()
    sys_prompt = str(cfg.get("system_prompt") or DEFAULT_VOICE_SYSTEM_PROMPT)
    if kind in LOCAL_KINDS and local_hears:
        # The engine runs the Thinker in-process: it strips the reasoning itself, and streams.
        return FishThinkerAdapter(
            base_url=engine_url,
            model=str(cfg.get("model") or "default"),
            system_prompt=sys_prompt,
            # 0.7 is what a text model on this box is given when nobody chose; the Thinker's own is 0.6
            temperature=float(cfg["temperature"]) if _is_number(cfg.get("temperature")) and float(cfg["temperature"]) != 0.7 else THINKER_TEMPERATURE,
            max_tokens=int(cfg.get("max_tokens", 256)),
        )
    if kind in LOCAL_KINDS:
        return OpenAISSEAdapter(
            base_url=engine_url,
            model=str(cfg.get("model") or "default"),
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 256)),
        )
    if kind in ("grok", "xai"):
        api_key = _configured_key(cfg, "XAI_API_KEY", ("GROK_API_KEY",))
        return GrokSSEAdapter(
            base_url=str(cfg.get("base_url") or "https://api.x.ai/v1"),
            model=str(cfg.get("model") or "grok-3-fast"),
            api_key=api_key,
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            extra_body=cfg.get("extra_body") if isinstance(cfg.get("extra_body"), dict) else None,
            live_search=_as_optional_bool(cfg.get("live_search")),
        )
    if kind in ("openai", "openai-sse", "openai_sse", "hermes", "openclaw", "ollama", "vllm"):
        base_url = str(cfg.get("base_url") or "https://api.openai.com/v1")
        is_xai = _is_xai_base_url(base_url)
        api_key = _configured_key(cfg, "XAI_API_KEY" if is_xai else "OPENAI_API_KEY", ("GROK_API_KEY",) if is_xai else ())
        default_model = "grok-3-fast" if is_xai else "gpt-4o-mini"
        return OpenAISSEAdapter(
            base_url=base_url,
            model=str(cfg.get("model") or default_model),
            api_key=api_key,
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            extra_body=cfg.get("extra_body") if isinstance(cfg.get("extra_body"), dict) else None,
            live_search=_as_optional_bool(cfg.get("live_search")),
        )
    if kind in THINKER_KINDS:
        thinking = cfg["thinking"] if "thinking" in cfg else os.environ.get("SPARKLIVE_THINKER_THINKING", "")
        model = str(cfg.get("model") or "").strip()
        return FishThinkerAdapter(
            base_url=str(cfg.get("base_url") or THINKER_URL),
            model=model if model not in ("", "default") else THINKER_MODEL,  # "default" is the bridge's own unset
            # its own key or none: the bridge's usual `api_key_env` names another provider's
            api_key=str(cfg["api_key"] or "") if "api_key" in cfg else os.environ.get("FISH_THINKER_API_KEY", ""),
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", THINKER_TEMPERATURE)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            thinking=str(thinking).strip().lower() in ("1", "true", "yes", "on"),
        )
    if kind in ("anthropic", "claude", "claude-api", "claude_api"):
        api_key = _configured_key(cfg, "ANTHROPIC_API_KEY")
        return AnthropicSSEAdapter(
            api_key=api_key,
            model=str(cfg.get("model") or "claude-haiku-5-5"),
            base_url=str(cfg.get("base_url") or "https://api.anthropic.com"),
            system_prompt=sys_prompt,
            max_tokens=int(cfg.get("max_tokens", 320)),
        )
    if kind in ("claude-code", "claude_code", "cowork", "coworker", "claude-cowork", "claude_cowork"):
        extra = cfg.get("extra_args")
        if isinstance(extra, str):
            extra = shlex.split(extra)
        is_cowork = kind in ("cowork", "coworker", "claude-cowork", "claude_cowork")
        return ClaudeCodeAdapter(
            binary=str(cfg.get("binary") or "claude"),
            cwd=cfg.get("cwd") or None,
            extra_args=list(extra or []),
            system_prompt=sys_prompt,
            cowork_mode=is_cowork,
            permission_prompt_stdio=is_cowork,
        )
    if kind in ("antigravity", "agy", "google-antigravity", "google_antigravity"):
        extra = cfg.get("extra_args")
        if isinstance(extra, str):
            extra = shlex.split(extra)
        api_key = _configured_key(cfg, "GEMINI_API_KEY", ("GOOGLE_API_KEY",))
        enable_search = _as_optional_bool(cfg.get("enable_search") if "enable_search" in cfg else cfg.get("live_search"))
        return AntigravityAdapter(
            base_url=str(cfg.get("base_url") or ""),
            api_key=api_key,
            model=str(cfg.get("model") or ""),
            binary=str(cfg.get("binary") or ""),
            cwd=cfg.get("cwd") or None,
            extra_args=list(extra or []),
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 320)),
            enable_search=enable_search,
        )
    if kind == "codex":
        extra = cfg.get("extra_args")
        if isinstance(extra, str):
            extra = shlex.split(extra)
        return CodexAdapter(
            binary=str(cfg.get("binary") or "codex"),
            cwd=cfg.get("cwd") or None,
            extra_args=list(extra or []),
            system_prompt=sys_prompt,
        )
    if kind in ("agent-ws", "agent_ws", "agent", "ws"):
        return agent_ws if agent_ws is not None else AgentWSAdapter()
    if kind in ("enntity-runtime", "enntity_runtime", "enntity"):
        from .enntity_runtime import TOKEN_ENV, EnntityRuntimeAdapter, runtime_command_from_env

        return EnntityRuntimeAdapter(
            command=runtime_command_from_env(),
            url=str(cfg.get("runtime_url") or ""),
            # the environment's token is for the local Runtime only, never an address a caller supplies
            token=str(cfg.get("api_key") or ("" if cfg.get("runtime_url") else os.environ.get(TOKEN_ENV, ""))),
            presentation=cfg.get("presentation") or None,
        )
    if kind == "echo":
        return EchoAdapter()
    raise ValueError(f"Unsupported bot adapter kind: {kind}")
