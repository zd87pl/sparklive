# SPDX-License-Identifier: Apache-2.0
"""Per-avatar minds: who an avatar is (name, persona) and what it thinks with.

A mind is either:
  - "direct": one streaming call per turn to any OpenAI-compatible or Anthropic endpoint
    (cloud or local). The avatar knows its name and manner and nothing else. One provider listens:
    Fish Audio's Realtime1-Mini Thinker is sent the caller's voice itself, not a transcript. An agent of your own
    (Claude Code, Codex) is chosen the same way: it is attached on `/ws/agent` from where it is
    signed in (`sparklive attach`), told the avatar's name and manner, and keeps all else it has.
  - "runtime": turns are handed to an Enntity Runtime connected on `/ws/agent`, which brings
    its own identity, memory and embodiment direction.

Avatars with no saved mind leave the Voice-Call Bridge exactly as it was configured.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Any

from aiohttp import web

from .adapters import (
    DEFAULT_VOICE_SYSTEM_PROMPT,
    LOCAL_KINDS,
    THINKER_KINDS,
    THINKER_MODEL,
    THINKER_TEMPERATURE,
    THINKER_URL,
    create_adapter_from_config,
)
from .enntity_runtime import TOKEN_ENV, runtime_command_from_env

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

AGENT_KIND = "agent-ws"  # answered by whichever program is attached on /ws/agent
AGENT_TEST_SECONDS = 60.0  # an agent with many tools can take a while over its first reply

# Agents of your own. `attach` is the bot `sparklive attach` is given; the id is the name it reports back.
_ATTACHED_AGENTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "claude-code",
        "Claude Code",
        "claude",
        "Attach Claude Code or Claude Cowork (`./bin/sparklive attach cowork`) with live screen-share vision, "
        "workspace + Cowork files, and voice/click permission gating.",
    ),
    ("codex", "Codex", "codex", ""),
    ("antigravity", "Google Antigravity", "antigravity", ""),
    ("hermes", "Hermes Agent", "hermes", ""),
    (
        "mcp-agent",
        "Claude Desktop / MCP Live",
        "mcp",
        "Claude Desktop, Claude Cowork, or Google Antigravity connected via SparkLive's MCP server "
        "(./bin/sparklive mcp --install all) can speak, gesture, show overlays, and listen to live voice turns.",
    ),
)

# Presets. A blank `default_model` means "pick one from the endpoint's own list" (`/v1/mind/models`).
PROVIDERS: list[dict[str, Any]] = [
    {"id": "local", "label": "This Spark", "kind": "local-glitter", "base_url": "", "key_env": "", "needs_key": False,
     "default_model": "default", "note": "The model served by Glitter on this box. Nothing leaves the machine."},
    {"id": "anthropic", "label": "Anthropic (Claude)", "kind": "anthropic", "base_url": "https://api.anthropic.com",
     "key_env": "ANTHROPIC_API_KEY", "needs_key": True, "default_model": "claude-haiku-5-5", "note": ""},
    {"id": "openai", "label": "OpenAI", "kind": "openai", "base_url": "https://api.openai.com/v1",
     "key_env": "OPENAI_API_KEY", "needs_key": True, "default_model": "", "note": ""},
    {"id": "grok", "label": "xAI (Grok)", "kind": "openai", "base_url": "https://api.x.ai/v1",
     "key_env": "XAI_API_KEY", "needs_key": True, "default_model": "",
     "note": "Grok 4 and Grok 3 models from xAI (text, webcam vision, and optional live web/X search)."},
    {"id": "gemini", "label": "Google Gemini", "kind": "openai",
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     "key_env": "GEMINI_API_KEY", "needs_key": True, "default_model": "", "note": ""},
    {"id": "groq", "label": "Groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
     "key_env": "GROQ_API_KEY", "needs_key": True, "default_model": "", "note": ""},
    {"id": "openrouter", "label": "OpenRouter", "kind": "openai", "base_url": "https://openrouter.ai/api/v1",
     "key_env": "OPENROUTER_API_KEY", "needs_key": True, "default_model": "", "note": ""},
    {"id": "deepseek", "label": "DeepSeek", "kind": "openai", "base_url": "https://api.deepseek.com/v1",
     "key_env": "DEEPSEEK_API_KEY", "needs_key": True, "default_model": "", "note": ""},
    {"id": "ollama", "label": "Ollama", "kind": "openai", "base_url": "http://127.0.0.1:11434/v1",
     "key_env": "", "needs_key": False, "default_model": "", "note": "A model served by Ollama on this box."},
    {"id": "custom", "label": "Any OpenAI-compatible endpoint", "kind": "openai", "base_url": "",
     "key_env": "SPARKLIVE_BOT_API_KEY", "needs_key": False, "default_model": "",
     "note": "vLLM, LLooM, LiteLLM, Hermes, OpenClaw or your own server."},
    # A model that listens: it is sent the caller's voice itself, and the avatar speaks its words.
    {"id": "fish-thinker", "label": "Fish Audio Realtime1-Mini Thinker", "kind": "fish-thinker", "base_url": THINKER_URL,
     "key_env": "FISH_THINKER_API_KEY", "needs_key": False, "default_model": THINKER_MODEL, "temperature": THINKER_TEMPERATURE,
     "endpoint": True, "listens": True,
     "note": "Hears your voice itself, not a transcript of it. You serve the model (SGLang-Omni, 35B, its own GPU) and "
             "give its address here. Fish Audio Community License: non-commercial, or commercial under USD 500,000 a year; "
             "a hosted service needs Fish Audio's written license."},
    # Agents of your own. `attach` is the bot `sparklive attach` is given; the id is the name it reports back.
    *({"id": bot_id, "label": label, "kind": AGENT_KIND, "attach": bot, "base_url": "", "key_env": "", "needs_key": False,
       "default_model": "", "note": custom_note or (
           f"It answers as itself, with everything it has where it runs: tools, connectors and "
           f"your instructions. The first reply waits for those to load. Stop the command and {label} leaves the call."
       )}
      for bot_id, label, bot, custom_note in _ATTACHED_AGENTS),
]
_PROVIDER_BY_ID = {p["id"]: p for p in PROVIDERS}
MODES = ("direct", "runtime")
MOODS = ("warm", "curious", "playful", "excited", "soft", "thoughtful")  # the registers every built avatar has
RUNTIME_KEY = "runtime"  # the secrets slot for an Enntity Runtime token
_KEY_ENV = {**{p["id"]: p["key_env"] for p in PROVIDERS}, RUNTIME_KEY: TOKEN_ENV}
_FALLBACK_KEY_ENV: dict[str, tuple[str, ...]] = {"grok": ("GROK_API_KEY",)}

_NO_PAST = (
    "You do not remember earlier calls: what you know about this person is only what is said in this "
    "conversation, so never invent shared history. If asked what you are, say plainly that you are an "
    "AI avatar."
)


_ROUTE_WORDS = frozenset({"providers", "models"})  # GET /v1/mind/<these> is a list, so no avatar can be read there


def slugify(value: str) -> str:
    """An avatar's slug, by the rule the studio names avatars with (`studio.builder.slugify_avatar`)."""
    return re.sub(r"[^a-z0-9_-]+", "-", str(value or "").strip().lower()).strip("-_")[:40]


def identity_of(mind: dict[str, Any]) -> str:
    """Who an avatar is, as it is told: its name and manner."""
    name = str(mind.get("name") or "").strip()
    return " ".join(part for part in (f"Your name is {name}." if name else "", str(mind.get("persona") or "").strip()) if part)


def compose_system_prompt(mind: dict[str, Any]) -> str:
    """The whole of a direct-model avatar's identity: name, manner, and the rules of speaking live."""
    return " ".join(part for part in (identity_of(mind), DEFAULT_VOICE_SYSTEM_PROMPT, _NO_PAST) if part)


def _clean_url(value: Any, *, schemes: str = "https?", field: str = "base_url") -> str:
    url = str(value or "").strip().rstrip("/")
    if url and not re.fullmatch(rf"({schemes})://[^\s/?#]+[^\s?#]*", url):
        raise ValueError(f"{field} must be a {schemes.replace('?', '(s)')} URL")
    return url


_MODEL_LIST_BYTES = 8 << 20  # the most of an endpoint's model list that is read; the long ones run to a megabyte


_NOT_CHAT = re.compile(r"embed|rerank|moderation|whisper|transcri|tts|dall-e|realtime", re.I)  # listed beside the chat models


def _talks(row: dict[str, Any]) -> bool:
    """A listed model that answers in words alone, where the list says what a model puts out."""
    arch = row.get("architecture")
    out = arch.get("output_modalities") if isinstance(arch, dict) else None
    return out == ["text"] if isinstance(out, list) else True


def _address(preset: dict[str, Any], base_url: str) -> str:
    """Where a provider is reached. One that needs a key has one address, so its key cannot be sent elsewhere."""
    return preset["base_url"] if preset["needs_key"] else (base_url or preset["base_url"])


def _api_root(base_url: str) -> str:
    """Where an OpenAI-compatible endpoint keeps `/chat/completions` and `/models`."""
    if base_url.endswith("/chat/completions"):
        return base_url[: -len("/chat/completions")]
    return base_url if base_url.endswith("/v1") else f"{base_url}/v1"


def _same_number(value: Any, other: float) -> bool:
    try:
        return abs(float(value) - other) < 1e-9
    except (TypeError, ValueError):
        return False


class MindStore:
    """Minds in `<state>/minds.json`; provider keys apart in `<state>/secrets.json` (owner-only)."""

    def __init__(self, state_dir: Path | str) -> None:
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._minds_file = self.dir / "minds.json"
        self._secrets_file = self.dir / "secrets.json"
        self._minds: dict[str, dict[str, Any]] = self._read(self._minds_file)
        self._keys: dict[str, str] = self._read(self._secrets_file)
        self.keys_version = 0

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _write(path: Path, data: dict[str, Any], *, private: bool = False) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
        if private:
            os.chmod(path, 0o600)

    # ---- minds -------------------------------------------------------------------------------

    def normalize(self, slug: str, patch: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
        """Merge `patch` over `base` (or defaults) and validate. Saves nothing."""
        slug = slugify(slug)
        if not slug:
            raise ValueError("an avatar slug is required")
        if slug in _ROUTE_WORDS:
            raise ValueError(f"'{slug}' cannot be an avatar's name here")
        if not isinstance(patch, dict):
            raise ValueError("mind must be an object")
        mind = json.loads(json.dumps(base)) if base else {"slug": slug, "name": "", "persona": "", "brain": {}}
        mind["slug"] = slug
        if "name" in patch:
            mind["name"] = str(patch["name"] or "").strip()[:80]
        if "persona" in patch:
            mind["persona"] = str(patch["persona"] or "").strip()[:4000]
        brain = dict(mind.get("brain") or {})
        incoming = patch.get("brain") or {}
        if not isinstance(incoming, dict):
            raise ValueError("brain must be an object")
        provider_before = str(brain.get("provider") or "local").strip().lower()
        provider_changed = "provider" in incoming and incoming["provider"] != brain.get("provider")
        brain.update({k: v for k, v in incoming.items() if v is not None})
        mode = str(brain.get("mode") or "direct").strip().lower()
        if mode not in MODES:
            raise ValueError(f"brain.mode must be one of {', '.join(MODES)}")
        provider = str(brain.get("provider") or "local").strip().lower()
        preset = _PROVIDER_BY_ID.get(provider)
        if preset is None:
            raise ValueError(f"unknown provider: {provider}")
        if provider_changed and "model" not in incoming:
            brain["model"] = ""
        if provider_changed and "base_url" not in incoming:
            brain["base_url"] = ""
        # A temperature nobody chose follows the provider: one left at the last provider's usual moves to this one's.
        usual_before = (_PROVIDER_BY_ID.get(provider_before) or {}).get("temperature", 0.7)
        if "temperature" not in brain or (provider_changed and _same_number(brain["temperature"], usual_before)):
            brain["temperature"] = preset.get("temperature", 0.7)
        attached = preset["kind"] == AGENT_KIND  # an agent has no address or model here: it calls in
        clean: dict[str, Any] = {
            "mode": mode,
            "provider": provider,
            "base_url": "" if preset["needs_key"] or attached else _clean_url(brain.get("base_url")),
            "model": "" if attached else str(brain.get("model") or "").strip()[:200] or preset["default_model"],
            "temperature": max(0.0, min(2.0, float(brain.get("temperature", 0.7)))),
            "max_tokens": max(16, min(4096, int(brain.get("max_tokens", 220)))),
            "runtime_url": _clean_url(brain.get("runtime_url"), schemes="wss?", field="runtime_url"),
        }
        if not attached and bool(brain.get("live_search")):
            clean["live_search"] = True
        if mode == "direct" and provider == "custom" and not clean["base_url"]:
            raise ValueError("a custom endpoint needs a base_url")
        mind["brain"] = clean
        return mind

    def get(self, slug: str) -> dict[str, Any] | None:
        mind = self._minds.get(slugify(slug))
        return json.loads(json.dumps(mind)) if mind else None

    def put(self, slug: str, patch: dict[str, Any]) -> dict[str, Any]:
        mind = self.normalize(slug, patch, base=self.get(slug))
        mind["updated_at"] = time.time()
        self._minds[mind["slug"]] = mind
        self._write(self._minds_file, self._minds)
        return self.get(mind["slug"])  # type: ignore[return-value]

    def delete(self, slug: str) -> bool:
        if self._minds.pop(slugify(slug), None) is None:
            return False
        self._write(self._minds_file, self._minds)
        return True

    def public(self, slug: str) -> dict[str, Any] | None:
        mind = self.get(slug)
        if mind:
            mind["brain"]["has_key"] = self.has_key(mind["brain"]["provider"], mind["brain"]["base_url"])
        return mind

    # ---- keys --------------------------------------------------------------------------------

    def set_key(self, provider: str, api_key: str, base_url: str = "") -> None:
        provider = str(provider or "").strip().lower()
        if provider not in _KEY_ENV:
            raise ValueError(f"unknown provider: {provider}")
        api_key = str(api_key or "").strip()
        if api_key:
            self._keys[provider] = api_key
            self._keys[f"{provider}@"] = _clean_url(base_url, schemes="https?|wss?")
        else:
            self._keys.pop(provider, None)
            self._keys.pop(f"{provider}@", None)
        self._write(self._secrets_file, self._keys, private=True)
        self.keys_version += 1

    def key_for(self, provider: str, base_url: str = "") -> str:
        """A key saved here wins; otherwise the provider's usual environment variable.

        Where the caller chooses the address (a custom endpoint, a remote Runtime), a key goes only to the
        address it was saved for, and the environment's key only to the environment's own address.
        """
        provider = str(provider or "").strip().lower()
        saved = self._keys.get(provider, "")
        from_env = os.environ.get(_KEY_ENV.get(provider) or "", "")
        if not from_env:
            for alt_env in _FALLBACK_KEY_ENV.get(provider, ()):
                from_env = os.environ.get(alt_env, "")
                if from_env:
                    break
        preset = _PROVIDER_BY_ID.get(provider)
        if preset and preset["needs_key"]:
            return saved or from_env
        if saved and base_url == self._keys.get(f"{provider}@", ""):
            return saved
        # the environment's address: SPARKLIVE_BOT_URL for a model, the local Runtime command (no address) otherwise
        return from_env if base_url == (os.environ.get("SPARKLIVE_BOT_URL", "").rstrip("/") if preset else "") else ""

    def has_key(self, provider: str, base_url: str = "") -> bool:
        return bool(self.key_for(provider, base_url or self._keys.get(f"{provider}@", "")))


def presentation_for(mind: dict[str, Any], motions: dict[str, Any] | None = None) -> dict[str, Any]:
    """What this avatar can show, in the shape an Enntity Runtime reads (`enntity/presentation`)."""
    clips = [c for c in [*(motions or {}).get("standard", []), *(motions or {}).get("custom", [])] if c.get("status") == "ready"]
    return {
        "version": 1,
        "client": "sparklive",
        "surface": "voice_chat",
        "avatar": {
            "packId": mind["slug"],
            "displayName": mind.get("name") or mind["slug"],
            "continuousPresence": True,
            "idleMoods": list(MOODS),
            "talkMoods": list(MOODS),
            "audioEmotions": list(MOODS),
            "emotions": [c["id"] for c in clips if c.get("category") == "emotion"],
            "gestures": [c["id"] for c in clips if c.get("category") == "gesture"],
        },
    }


def adapter_config_for(mind: dict[str, Any], store: MindStore, motions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Translate a mind into the Voice-Call Bridge's adapter config."""
    brain = mind.get("brain") or {}
    if brain.get("mode") == "runtime":
        # Reach out to a Runtime when told where one is; otherwise wait for one to call in on /ws/agent.
        if brain.get("runtime_url") or runtime_command_from_env():
            return {"kind": "enntity-runtime", "runtime_url": brain.get("runtime_url") or "",
                    "api_key": store.key_for(RUNTIME_KEY, brain.get("runtime_url") or ""),
                    "presentation": presentation_for(mind, motions)}
        return {"kind": AGENT_KIND, "identity": ""}  # a Runtime knows who it is
    preset = _PROVIDER_BY_ID[brain.get("provider") or "local"]
    if preset["kind"] == AGENT_KIND:
        return {"kind": AGENT_KIND, "identity": identity_of(mind)}
    cfg: dict[str, Any] = {
        "kind": preset["kind"],
        "base_url": _address(preset, brain.get("base_url") or ""),
        "model": brain.get("model") or preset["default_model"],
        "api_key": store.key_for(preset["id"], brain.get("base_url") or ""),
        "system_prompt": compose_system_prompt(mind),
        "temperature": brain.get("temperature", preset.get("temperature", 0.7)),
        "max_tokens": brain.get("max_tokens", 220),
    }
    if brain.get("live_search"):
        cfg["live_search"] = True
    return cfg


def needs_before_a_call(
    mind: dict[str, Any] | None, store: MindStore, *, local_model: bool, bridge_kind: str, agent: str | None = None
) -> str:
    """What an avatar still lacks before it can answer: "" (nothing), "key", "agent" (its own agent is not
    attached), or "mind" (nothing to think with). `agent` is the attached agent's name for itself, None with none.

    An avatar with no mind of its own is answered by whatever the bridge is set to."""
    brain = (mind or {}).get("brain") or {}
    if brain.get("mode") == "runtime":
        return ""
    preset = _PROVIDER_BY_ID[brain.get("provider") or "local"]
    kind = preset["kind"] if mind else bridge_kind
    if mind and kind == AGENT_KIND:  # an agent that does not say what it is passes for any
        return "" if agent is not None and agent in ("", preset["id"]) else "agent"
    if kind in LOCAL_KINDS:
        return "" if local_model else "mind"
    return "key" if mind and preset["needs_key"] and not store.has_key(preset["id"], brain.get("base_url") or "") else ""


async def _first_word(cfg: dict[str, Any], *, engine_url: str, prompt: str, agent_ws: Any = None) -> dict[str, Any]:
    """One short streamed turn straight to the model, or to the attached agent. Never touches the avatar."""
    adapter = create_adapter_from_config(cfg, engine_url=engine_url, agent_ws=agent_ws)
    t0 = time.monotonic()
    first_ms = 0.0
    parts: list[str] = []
    try:
        async for ev in adapter.stream_turn(prompt, system_hint=cfg.get("identity") or ""):
            if ev.kind == "text_delta" and ev.text:
                if not first_ms:
                    first_ms = (time.monotonic() - t0) * 1000
                parts.append(ev.text)
            elif ev.kind == "error":
                return {"ok": False, "error": ev.error}
            elif ev.kind == "turn_end":
                break
    finally:
        if adapter is not agent_ws:  # the attached agent is the bridge's, and stays
            await adapter.close()
    reply = "".join(parts).strip()
    if not reply:
        return {"ok": False, "error": "the model returned no text"}
    return {
        "ok": True,
        "reply": reply,
        "first_token_ms": round(max(first_ms, 0.1), 1),
        "total_ms": round(max((time.monotonic() - t0) * 1000, first_ms, 0.1), 1),
        "model": cfg.get("model"),
    }


def _object(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("the request body must be an object")
    return body


def mount_mind_routes(app: web.Application, *, bridge: Any, store: MindStore) -> MindStore:
    bridge.minds = store

    def _runtime_status() -> dict[str, Any]:
        own = getattr(bridge.adapter, "runtime_status", None)
        info = own() if own else ({**bridge.agent_ws.agent_info, "connected": True} if bridge.agent_ws.connected else {})
        return {
            "connected": bool(info.get("connected")),
            "name": info.get("name", ""),
            "runtime": info.get("runtime", ""),
            "entity": info.get("entity", ""),
            "features": info.get("features", []),
            "has_token": store.has_key(RUNTIME_KEY),
            "command_configured": bool(runtime_command_from_env()),
            "connect_path": "/ws/agent",
        }

    def _agent_status() -> dict[str, Any]:
        """The program attached on /ws/agent, for the page's light: who it says it is, and whether it must show a token."""
        info = bridge.agent_ws.agent_info if bridge.agent_ws.connected else {}
        return {"connected": bool(info), "name": str(info.get("name") or ""), "adapter": str(info.get("adapter") or ""),
                "since": info.get("connected_at") or 0, "needs_token": bool(os.environ.get("SPARKLIVE_AGENT_TOKEN", "").strip())}

    async def providers(_req: web.Request) -> web.Response:
        listing = [{**p, "has_key": store.has_key(p["id"])} for p in PROVIDERS]
        return web.json_response({"ok": True, "providers": listing, "moods": list(MOODS), "runtime": _runtime_status(),
                                  "agent": _agent_status()})

    async def get_mind(req: web.Request) -> web.Response:
        mind = store.public(req.match_info["slug"])
        needs = needs_before_a_call(
            mind, store, local_model=await bridge.has_local_model(), bridge_kind=bridge.kind_without_mind(),
            agent=_agent_status()["adapter"] if bridge.agent_ws.connected else None,
        )
        return web.json_response({"ok": True, "mind": mind, "needs": needs, "runtime": _runtime_status()})

    async def put_mind(req: web.Request) -> web.Response:
        try:
            store.put(req.match_info["slug"], await req.json())
        except (ValueError, TypeError, OverflowError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, "mind": store.public(req.match_info["slug"])})

    async def delete_mind(req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "deleted": store.delete(req.match_info["slug"])})

    async def set_key(req: web.Request) -> web.Response:
        try:
            body = _object(await req.json())
            store.set_key(body.get("provider"), body.get("api_key"), body.get("base_url") or "")
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        provider = str(body.get("provider")).strip().lower()
        return web.json_response({"ok": True, "provider": provider, "has_key": store.has_key(provider)})

    async def test_mind(req: web.Request) -> web.Response:
        try:
            body = _object(await req.json())
            mind = store.normalize(body.get("slug") or "avatar", body)
        except (ValueError, TypeError, OverflowError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        if mind["brain"]["mode"] == "runtime":
            status = _runtime_status()
            return web.json_response({"ok": status["connected"], "runtime": status,
                                      "error": "" if status["connected"] else "no Enntity Runtime is connected"})
        cfg = adapter_config_for(mind, store)
        if body.get("api_key"):
            cfg["api_key"] = str(body["api_key"]).strip()
        prompt = str(body.get("text") or "Say hello and tell me your name in one short sentence.")
        try:
            if cfg["kind"] == AGENT_KIND:  # attached is not yet answering: the program behind it may be missing or signed out
                asked = await bridge.check_agent(
                    lambda: _first_word(cfg, engine_url=bridge.engine_url, prompt=prompt, agent_ws=bridge.agent_ws), AGENT_TEST_SECONDS
                )
                result = {**asked, "agent": _agent_status()}
            else:
                result = await _first_word(cfg, engine_url=bridge.engine_url, prompt=prompt)
        except Exception as exc:  # a bad endpoint must read as a result, not a crash
            result = {"ok": False, "error": str(exc) or exc.__class__.__name__}
        return web.json_response(result)

    async def list_models(req: web.Request) -> web.Response:
        provider = str(req.query.get("provider") or "local").strip().lower()
        preset = _PROVIDER_BY_ID.get(provider)
        if preset is None:
            return web.json_response({"ok": False, "error": f"unknown provider: {provider}"}, status=400)
        try:
            asked = _clean_url(req.query.get("base_url"))
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        base, key = _address(preset, asked), store.key_for(provider, asked)
        if preset["kind"] == "anthropic":
            url, headers = f"{base}/v1/models", {"x-api-key": key, "anthropic-version": "2023-06-01"}
        elif preset["kind"] == "local-glitter":
            url, headers = f"{bridge.engine_url}/v1/models", {}
        elif not base:
            return web.json_response({"ok": False, "error": "a base_url is required"}, status=400)
        else:
            url, headers = f"{_api_root(base)}/models", ({"Authorization": f"Bearer {key}"} if key else {})
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as http:
                async with http.get(url, headers=headers) as r:
                    if r.status != 200:  # providers answer a missing or wrong key with 400, 401, 403 or 404
                        if not key and (preset["needs_key"] or r.status in (401, 403)):
                            why = "Add a key to see the models."
                        elif key and r.status in (400, 401, 403):
                            why = "The provider did not accept that key."
                        else:
                            why = f"HTTP {r.status} from the endpoint"
                        return web.json_response({"ok": False, "error": why, "models": []})
                    blob = bytearray()
                    async for piece in r.content.iter_chunked(1 << 16):  # a list arrives in pieces
                        blob += piece
                        if len(blob) > _MODEL_LIST_BYTES:
                            return web.json_response({"ok": False, "error": "That model list is too long to read.", "models": []})
                    data = json.loads(bytes(blob))
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc) or exc.__class__.__name__, "models": []})
        rows = data.get("data") if isinstance(data, dict) else data
        ids = [str(m.get("id") or m.get("name") or "") for m in (rows or []) if isinstance(m, dict) and _talks(m)]
        # a Thinker's server lists the Thinker, whose own name ("realtime1") reads like a model that does not chat
        chats = (lambda i: True) if preset["kind"] in THINKER_KINDS else (lambda i: not _NOT_CHAT.search(i))
        return web.json_response({"ok": True, "models": [i for i in ids if i and chats(i)]})

    app.router.add_get("/v1/mind/providers", providers)
    app.router.add_get("/v1/mind/models", list_models)
    app.router.add_post("/v1/mind/keys", set_key)
    app.router.add_post("/v1/mind/test", test_mind)
    app.router.add_get("/v1/mind/{slug}", get_mind)
    app.router.add_put("/v1/mind/{slug}", put_mind)
    app.router.add_delete("/v1/mind/{slug}", delete_mind)
    return store


__all__ = [
    "MindStore",
    "PROVIDERS",
    "adapter_config_for",
    "compose_system_prompt",
    "mount_mind_routes",
]
