# SPDX-License-Identifier: Apache-2.0
"""In-process Native Apple Silicon Local Mind (`mlx-lm` on Metal GPU).

Provides zero-key, low-latency (<200 ms first token on M5 Max) OpenAI-compatible
chat generation for `/v1/chat/completions` and `/v1/models`, supporting both
`text/event-stream` SSE token streaming (`data: {...}\\n\\n` + `data: [DONE]\\n\\n`)
and non-streaming JSON completions, with <30 ms barge-in cancellation.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid
from typing import Any, AsyncIterator

from . import detect_apple_silicon

DEFAULT_LOCAL_LLM_MODEL = os.environ.get(
    "SPARKLIVE_MLX_LLM_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit"
)
DEFAULT_LLM_MODEL = DEFAULT_LOCAL_LLM_MODEL

FALLBACK_CACHED_MODELS: tuple[str, ...] = (
    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
    "mlx-community/Qwen3-8B-4bit",
    "mlx-community/Qwen2.5-72B-Instruct-4bit",
    "mlx-community/Qwen3-0.6B-4bit",
)

DEFAULT_SPOKEN_SYSTEM_PROMPT = (
    "Your name is Mira. You are speaking live face-to-face in a real-time voice and video "
    "conversation. Keep replies natural, warm, concise, and spoken (1-3 short sentences, "
    "no markdown, bullet lists, or code blocks unless asked). You may occasionally use "
    "subtle inline speech cues like [laughs], [sighs], or [whispering] when they fit naturally."
)

_NON_CHAT_REPO_RE = re.compile(
    r"parakeet|kokoro|whisper|transcri|tts|flashhead|smoldocling|embed|bge|e5-|gguf|image|vae|dac|codec",
    re.IGNORECASE,
)
_MODEL_ALIASES = frozenset({"", "default", "local", "local-mlx", "local-glitter", "sparklive-mlx"})


def _hf_hub_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def discover_cached_mlx_chat_models() -> list[str]:
    """Inspect local Hugging Face Hub cache for ready-to-run MLX chat LLM repositories."""
    hub = _hf_hub_cache_dir()
    if not hub.is_dir():
        return []
    found: list[str] = []
    for entry in sorted(hub.glob("models--*")):
        if not entry.is_dir():
            continue
        parts = entry.name.split("--")
        if len(parts) < 3:
            continue
        repo_id = f"{parts[1]}/{ '--'.join(parts[2:]) }"
        if _NON_CHAT_REPO_RE.search(repo_id):
            continue
        snaps_dir = entry / "snapshots"
        if not snaps_dir.is_dir():
            continue
        for snap in snaps_dir.iterdir():
            if not snap.is_dir():
                continue
            has_cfg = (snap / "config.json").is_file()
            has_tok = (snap / "tokenizer.json").is_file() or (snap / "tokenizer_config.json").is_file()
            has_weights = any(snap.glob("*.safetensors"))
            if has_cfg and has_tok and has_weights:
                found.append(repo_id)
                break
    return found


def _resolve_local_snapshot_or_id(model_id: str) -> str:
    """Resolve `model_id` to its local HF cache snapshot directory if already downloaded."""
    p = Path(model_id).expanduser()
    if p.exists():
        return str(p)
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id=model_id, local_files_only=True))
        if (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
            return str(snap)
    except Exception:
        pass
    return model_id


def normalize_chat_messages(
    raw_messages: Any,
    *,
    default_system_prompt: str = DEFAULT_SPOKEN_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Normalize OpenAI chat messages (including multimodal `content` lists) into clean text turns."""
    out: list[dict[str, str]] = []
    has_system = False

    if isinstance(raw_messages, list):
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user").strip().lower()
            if role not in ("system", "user", "assistant"):
                if role == "developer":
                    role = "system"
                else:
                    continue
            content = item.get("content")
            text = ""
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                # Extract text parts and convert attached `image_url` frames into compressed screen-text digests
                pieces: list[str] = []
                for block in content:
                    if isinstance(block, str) and block.strip():
                        pieces.append(block.strip())
                    elif isinstance(block, dict):
                        btype = str(block.get("type") or "").lower()
                        if btype in ("text", "input_text") and block.get("text"):
                            pieces.append(str(block["text"]).strip())
                        elif btype in ("image_url", "input_image", "image"):
                            img_val = block.get("image_url")
                            url = img_val.get("url", "") if isinstance(img_val, dict) else str(img_val or block.get("data") or "")
                            if url.startswith("data:") or (url and not url.startswith(("http://", "https://"))):
                                try:
                                    from bridge.screen_vision import perceive_screen_b64_sync

                                    digest = perceive_screen_b64_sync(url)
                                    if digest:
                                        pieces.append(digest)
                                except Exception:
                                    pass
                text = "\n".join(p for p in pieces if p).strip()
            if not text:
                continue
            if role == "system":
                has_system = True
            out.append({"role": role, "content": text})

    if not out:
        out = [{"role": "user", "content": "Hello!"}]
    if not has_system and default_system_prompt:
        out.insert(0, {"role": "system", "content": default_system_prompt})
    return out


class _ThinkingTagFilter:
    """Suppress `<think>...</think>` prefix blocks if a hybrid reasoning model emits them."""

    def __init__(self) -> None:
        self._state = "init"  # "init" | "in_think" | "passthrough"
        self._buf = ""

    def push(self, piece: str) -> str:
        if not piece:
            return ""
        if self._state == "passthrough":
            return piece

        self._buf += piece
        if self._state == "init":
            stripped = self._buf.lstrip()
            if not stripped:
                return ""
            if "<think>".startswith(stripped) and len(stripped) < len("<think>"):
                return ""
            if stripped.startswith("<think>"):
                self._buf = stripped[len("<think>") :]
                self._state = "in_think"
            else:
                out = self._buf
                self._buf = ""
                self._state = "passthrough"
                return out

        if self._state == "in_think":
            end_idx = self._buf.find("</think>")
            if end_idx == -1:
                # Keep only a short tail in case `</think>` spans two tokens
                if len(self._buf) > 16:
                    self._buf = self._buf[-16:]
                return ""
            after = self._buf[end_idx + len("</think>") :].lstrip()
            self._buf = ""
            if after:
                self._state = "passthrough"
                return after
            # Stay ready to strip leading whitespace on the very next token after `</think>`
            self._state = "post_think_trim"
            return ""

        if self._state == "post_think_trim":
            trimmed = self._buf.lstrip()
            self._buf = ""
            if not trimmed:
                return ""
            self._state = "passthrough"
            return trimmed

        return ""

    def flush(self) -> str:
        if self._state == "init" and self._buf:
            out = self._buf
            self._buf = ""
            self._state = "passthrough"
            return out
        self._buf = ""
        return ""


class LocalMLXMind:
    """Thread-safe, barge-in-cancellable local MLX LLM serving OpenAI `/v1/chat/completions`."""

    def __init__(
        self,
        model_id: str = "",
        *,
        default_system_prompt: str = DEFAULT_SPOKEN_SYSTEM_PROMPT,
        default_max_tokens: int = 220,
        allow_model_hotswap: bool = True,
    ) -> None:
        self.model_id = (model_id or DEFAULT_LOCAL_LLM_MODEL).strip()
        if self.model_id.lower() in _MODEL_ALIASES:
            self.model_id = DEFAULT_LOCAL_LLM_MODEL
        self.default_system_prompt = default_system_prompt
        self.default_max_tokens = default_max_tokens
        self.allow_model_hotswap = allow_model_hotswap

        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_model_id: str = ""
        self._stream: Any = None
        self._gen_lock = threading.Lock()
        self._abort_lock = threading.Lock()
        self._active_aborts: set[threading.Event] = set()
        self._interrupt_epoch: int = 0
        self._last_error: str = ""
        self.last_first_token_ms: float = 0.0
        self.last_tokens_per_sec: float = 0.0

    @property
    def available(self) -> bool:
        try:
            return (
                importlib.util.find_spec("mlx_lm") is not None
                and bool(detect_apple_silicon().get("metal_available"))
            )
        except Exception:
            return False

    @property
    def loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def active_model(self) -> str:
        return self._loaded_model_id or self.model_id

    @property
    def last_error(self) -> str:
        return self._last_error

    def _select_loadable_model_id(self, requested: str | None = None) -> str:
        req = (requested or "").strip()
        if req and req.lower() not in _MODEL_ALIASES:
            return req
        if self._loaded_model_id:
            return self._loaded_model_id
        if self.model_id and self.model_id.lower() not in _MODEL_ALIASES:
            return self.model_id
        cached = discover_cached_mlx_chat_models()
        for pref in FALLBACK_CACHED_MODELS:
            if pref in cached:
                return pref
        return cached[0] if cached else DEFAULT_LOCAL_LLM_MODEL

    def _ensure_loaded_sync(self, target_model_id: str | None = None) -> tuple[Any, Any, str]:
        """Load `(model, TokenizerWrapper, resolved_id)`. Caller MUST hold `self._gen_lock`."""
        if not detect_apple_silicon().get("metal_available"):
            self._last_error = "Apple Silicon Metal GPU unavailable in this session"
            raise RuntimeError(self._last_error)
        desired = self._select_loadable_model_id(target_model_id)
        if (
            self._model is not None
            and self._tokenizer is not None
            and (desired == self._loaded_model_id or not self.allow_model_hotswap)
        ):
            return self._model, self._tokenizer, self._loaded_model_id

        import mlx.core as mx
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        if self._stream is None:
            self._stream = mx.new_thread_local_stream(mx.default_device())

        # Release previous model weights cleanly before loading another checkpoint
        if self._model is not None and desired != self._loaded_model_id:
            self._model = None
            self._tokenizer = None
            self._loaded_model_id = ""
            mx.clear_cache()

        candidates = [desired]
        for fb in (*FALLBACK_CACHED_MODELS, *discover_cached_mlx_chat_models()):
            if fb not in candidates:
                candidates.append(fb)

        last_exc: Exception | None = None
        for cand in candidates:
            try:
                model, tok = self._load_weights(cand)
                if not isinstance(tok, TokenizerWrapper):
                    tok = TokenizerWrapper(tok)
                mx.eval(model.parameters())
                self._model = model
                self._tokenizer = tok
                self._loaded_model_id = cand
                self.model_id = cand
                self._last_error = ""
                return self._model, self._tokenizer, self._loaded_model_id
            except Exception as exc:
                last_exc = exc
                # If caller explicitly asked for a specific non-default model, don't silently swap
                if target_model_id and target_model_id.strip().lower() not in _MODEL_ALIASES:
                    break

        self._last_error = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "Failed to load MLX LLM"
        raise RuntimeError(f"Unable to load local MLX Mind model '{desired}': {self._last_error}")

    # ---- what a mind of another kind changes (engine_mlx.thinker) ------------------------------

    hears_audio = False  # True for a model that takes `input_audio` parts on /v1/chat/completions

    def _load_weights(self, model_id: str) -> tuple[Any, Any]:
        from mlx_lm import load

        return load(_resolve_local_snapshot_or_id(model_id))

    def _sampling(self, payload: dict[str, Any]) -> dict[str, Any]:
        temp = max(0.0, min(2.0, float(payload.get("temperature", 0.7))))
        raw_max = payload.get("max_tokens") or payload.get("max_completion_tokens") or self.default_max_tokens
        return {
            "temperature": temp,
            "top_p": max(0.05, min(1.0, float(payload.get("top_p", 0.9)))),
            "max_tokens": max(1, min(2048, int(raw_max))),
            "repetition_penalty": float(payload.get("repetition_penalty", 1.05 if temp > 0 else 1.0)),
        }

    def _prepare_prompt(self, model: Any, tok: Any, payload: dict[str, Any], messages: list[dict[str, str]]) -> tuple[list[int], Any]:
        """The turn's token ids, and embeddings to give the model in their place (None: the ids are enough)."""
        return self._build_prompt_ids(tok, messages), None

    def _reply_filter(self) -> Any:
        return _ThinkingTagFilter()

    def _warm_messages(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": "Reply in one word."}, {"role": "user", "content": "Hi"}]

    def preload(self, model_id: str | None = None) -> bool:
        """Load LLM weights onto Metal GPU and compile top-p sampler + transformer kernels."""
        try:
            with self._gen_lock:
                import mlx.core as mx
                from mlx_lm.generate import generate_step
                from mlx_lm.sample_utils import make_logits_processors, make_sampler

                model, tok, _ = self._ensure_loaded_sync(model_id)
                warm = {"messages": self._warm_messages()}
                prompt_ids, embeds = self._prepare_prompt(model, tok, warm, self._warm_messages())
                sampler = make_sampler(temp=0.7, top_p=0.9)
                processors = make_logits_processors(repetition_penalty=1.05)
                for idx, (tok_id, _) in enumerate(
                    generate_step(
                        mx.array(prompt_ids),
                        model,
                        self._stream,
                        max_tokens=2,
                        sampler=sampler,
                        logits_processors=processors,
                        **({"input_embeddings": embeds} if embeds is not None else {}),
                    )
                ):
                    if idx >= 1 or tok_id in tok.eos_token_ids:
                        break
                mx.synchronize(self._stream)
                mx.clear_cache()
            return True
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            return False

    def list_models(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible model entries (`default`, active model, and locally cached MLX chat models)."""
        created = 1740000000
        seen: set[str] = set()
        models: list[dict[str, Any]] = []

        def _add(mid: str, owner: str) -> None:
            if not mid or mid in seen:
                return
            seen.add(mid)
            models.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": created,
                    "owned_by": owner,
                }
            )

        _add("default", "sparklive-mlx")
        _add(self.active_model, "local-mlx")
        for cached_id in discover_cached_mlx_chat_models():
            _add(cached_id, "local-mlx")
        return models

    def models_response(self) -> dict[str, Any]:
        return {"object": "list", "data": self.list_models()}

    def interrupt(self) -> int:
        """Immediately signal any in-flight generation to stop (<30 ms barge-in latency)."""
        with self._abort_lock:
            self._interrupt_epoch += 1
            count = len(self._active_aborts)
            for evt in self._active_aborts:
                evt.set()
            return count

    cancel = interrupt
    barge_in = interrupt

    @staticmethod
    def _build_prompt_ids(tok: Any, messages: list[dict[str, str]]) -> list[int]:
        raw_tok = getattr(tok, "_tokenizer", tok)
        if hasattr(raw_tok, "apply_chat_template") and getattr(raw_tok, "chat_template", None):
            try:
                rendered = raw_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = raw_tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            lines = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
            lines.append("<|im_start|>assistant\n")
            rendered = "\n".join(lines)

        bos = getattr(tok, "bos_token", None)
        add_special = bos is None or not str(rendered).startswith(str(bos))
        return list(tok.encode(str(rendered), add_special_tokens=add_special))

    def _run_generation_worker(
        self,
        payload: dict[str, Any],
        abort_evt: threading.Event,
        start_epoch: int,
        loop: asyncio.AbstractEventLoop,
        out_q: asyncio.Queue[tuple[str, Any]],
    ) -> None:
        """Synchronous Metal token generator pushing deltas onto `out_q` via `call_soon_threadsafe`."""
        def _put(kind: str, data: Any) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(out_q.put_nowait, (kind, data))

        if abort_evt.is_set() or self._interrupt_epoch != start_epoch:
            _put("cancelled", None)
            return

        req_model = str(payload.get("model") or "").strip()
        messages = normalize_chat_messages(
            payload.get("messages"), default_system_prompt=self.default_system_prompt
        )
        how = self._sampling(payload)
        temp, top_p, max_tokens, rep_penalty = how["temperature"], how["top_p"], how["max_tokens"], how["repetition_penalty"]

        raw_stop = payload.get("stop")
        stop_seqs: list[str] = []
        if isinstance(raw_stop, str) and raw_stop:
            stop_seqs = [raw_stop]
        elif isinstance(raw_stop, list):
            stop_seqs = [str(s) for s in raw_stop if isinstance(s, str) and s]

        try:
            with self._gen_lock:
                if abort_evt.is_set() or self._interrupt_epoch != start_epoch:
                    _put("cancelled", None)
                    return

                import mlx.core as mx
                from mlx_lm.generate import generate_step
                from mlx_lm.sample_utils import make_logits_processors, make_sampler

                model, tok, active_model_id = self._ensure_loaded_sync(req_model)
                prompt_ids, embeds = self._prepare_prompt(model, tok, payload, messages)
                prompt_len = len(prompt_ids)
                detok = tok.detokenizer
                detok.reset()
                think_filter = self._reply_filter()

                sampler = make_sampler(temp=temp, top_p=top_p if temp > 0 else 0.0)
                processors = (
                    make_logits_processors(repetition_penalty=rep_penalty)
                    if rep_penalty and rep_penalty != 1.0
                    else None
                )

                _put("meta", {"model": active_model_id, "prompt_tokens": prompt_len})

                t_start = time.perf_counter()
                t_first: float | None = None
                gen_tokens = 0
                finish_reason = "length"
                emitted_so_far = ""

                gen_iter = generate_step(
                    mx.array(prompt_ids),
                    model,
                    self._stream,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=processors,
                    **({"input_embeddings": embeds} if embeds is not None else {}),
                )
                try:
                    for tok_id, _ in gen_iter:
                        if abort_evt.is_set() or self._interrupt_epoch != start_epoch:
                            finish_reason = "stop"
                            break
                        if tok_id in tok.eos_token_ids:
                            finish_reason = "stop"
                            break

                        gen_tokens += 1
                        detok.add_token(tok_id)
                        piece = think_filter.push(detok.last_segment)
                        if piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                                self.last_first_token_ms = round((t_first - t_start) * 1000.0, 2)
                            combined = emitted_so_far + piece
                            hit_stop = False
                            for s_seq in stop_seqs:
                                idx = combined.find(s_seq)
                                if idx != -1:
                                    allowed = combined[:idx]
                                    delta_trim = allowed[len(emitted_so_far) :]
                                    if delta_trim:
                                        emitted_so_far += delta_trim
                                        _put("delta", delta_trim)
                                    finish_reason = "stop"
                                    hit_stop = True
                                    break
                            if hit_stop:
                                break
                            emitted_so_far = combined
                            _put("delta", piece)

                        if gen_tokens >= max_tokens:
                            finish_reason = "length"
                            break
                finally:
                    gen_iter.close()

                if not (abort_evt.is_set() or self._interrupt_epoch != start_epoch):
                    detok.finalize()
                    tail = think_filter.push(detok.last_segment) + think_filter.flush()
                    if tail:
                        if t_first is None:
                            t_first = time.perf_counter()
                            self.last_first_token_ms = round((t_first - t_start) * 1000.0, 2)
                        _put("delta", tail)

                mx.synchronize(self._stream)
                mx.clear_cache()

                elapsed = max(1e-4, time.perf_counter() - (t_first or t_start))
                if gen_tokens > 1:
                    self.last_tokens_per_sec = round(gen_tokens / elapsed, 1)

                _put(
                    "done",
                    {
                        "model": active_model_id,
                        "prompt_tokens": prompt_len,
                        "completion_tokens": gen_tokens,
                        "finish_reason": finish_reason,
                        "aborted": abort_evt.is_set() or self._interrupt_epoch != start_epoch,
                    },
                )
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            _put("error", self._last_error)

    async def stream_chunks(
        self,
        payload: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield OpenAI `chat.completion.chunk` dicts with instant barge-in cancellation."""
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        abort_evt = threading.Event()
        with self._abort_lock:
            start_epoch = self._interrupt_epoch
            self._active_aborts.add(abort_evt)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_label = str(payload.get("model") or "").strip()
        if not model_label or model_label.lower() in _MODEL_ALIASES:
            model_label = self.active_model

        worker = threading.Thread(
            target=self._run_generation_worker,
            args=(payload, abort_evt, start_epoch, loop, out_q),
            daemon=True,
            name="sparklive-mlx-mind",
        )
        worker.start()

        sent_role = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    abort_evt.set()
                    return
                try:
                    kind, data = await asyncio.wait_for(out_q.get(), timeout=0.02)
                except asyncio.TimeoutError:
                    if not worker.is_alive() and out_q.empty():
                        break
                    continue

                if kind == "meta":
                    model_label = data.get("model") or model_label
                    if not sent_role:
                        sent_role = True
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_label,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                            ],
                        }
                elif kind == "delta":
                    if not sent_role:
                        sent_role = True
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_label,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_label,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": str(data)},
                                "finish_reason": None,
                            }
                        ],
                    }
                elif kind == "done":
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": data.get("model") or model_label,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": data.get("finish_reason") or "stop",
                            }
                        ],
                    }
                    break
                elif kind == "cancelled":
                    return
                elif kind == "error":
                    raise RuntimeError(str(data))
        finally:
            abort_evt.set()
            with self._abort_lock:
                self._active_aborts.discard(abort_evt)

    async def stream_sse(
        self,
        payload: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        """Yield OpenAI SSE bytes (`data: {...}\\n\\n` + `data: [DONE]\\n\\n`) for `/v1/chat/completions`."""
        async for chunk in self.stream_chunks(payload, cancel_event=cancel_event):
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    async def complete(
        self,
        payload: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Generate a complete non-streaming OpenAI `chat.completion` JSON response."""
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        abort_evt = threading.Event()
        with self._abort_lock:
            start_epoch = self._interrupt_epoch
            self._active_aborts.add(abort_evt)

        worker = threading.Thread(
            target=self._run_generation_worker,
            args=(payload, abort_evt, start_epoch, loop, out_q),
            daemon=True,
            name="sparklive-mlx-mind",
        )
        worker.start()

        pieces: list[str] = []
        model_label = self.active_model
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    abort_evt.set()
                    break
                try:
                    kind, data = await asyncio.wait_for(out_q.get(), timeout=0.02)
                except asyncio.TimeoutError:
                    if not worker.is_alive() and out_q.empty():
                        break
                    continue

                if kind == "meta":
                    model_label = data.get("model") or model_label
                    prompt_tokens = int(data.get("prompt_tokens") or 0)
                elif kind == "delta":
                    pieces.append(str(data))
                elif kind == "done":
                    model_label = data.get("model") or model_label
                    prompt_tokens = int(data.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(data.get("completion_tokens") or 0)
                    finish_reason = str(data.get("finish_reason") or "stop")
                    break
                elif kind == "cancelled":
                    break
                elif kind == "error":
                    raise RuntimeError(str(data))
        finally:
            abort_evt.set()
            with self._abort_lock:
                self._active_aborts.discard(abort_evt)

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_label,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "".join(pieces).strip(),
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def handle_chat_completions(self, req: Any) -> Any:
        """Turnkey `aiohttp.web` handler for `POST /v1/chat/completions`."""
        from aiohttp import web

        try:
            payload = await req.json() if req.can_read_body else {}
        except Exception:
            return web.json_response(
                {"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
                status=400,
            )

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
                async for sse_bytes in self.stream_sse(payload):
                    await sresp.write(sse_bytes)
                await sresp.write_eof()
            except (ConnectionResetError, asyncio.CancelledError):
                raise
            except Exception as exc:
                err_chunk = {
                    "error": {"message": str(exc), "type": "server_error"},
                }
                await sresp.write(f"data: {json.dumps(err_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                await sresp.write_eof()
            return sresp

        try:
            result = await self.complete(payload)
            return web.json_response(result)
        except Exception as exc:
            return web.json_response(
                {"error": {"message": str(exc), "type": "server_error"}},
                status=500,
            )
