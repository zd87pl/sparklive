# SPDX-License-Identifier: Apache-2.0
"""Open-Source Skydive Co-Pilot Engine for SparkLive.

Brings collaborative real-time voice + screen + autonomous tool execution to SparkLive
across Local Apple Silicon MLX (`LocalMLXMind`, `FishThinker`) and cloud/local providers:
  - `CopilotStore`: owner-only persistent settings (`<state_dir>/copilot.json`, `0o600`)
  - `BuiltinToolExecutor`: workspace-confined file/search/edit/command, desktop context, and local memory tools
  - `PermissionGate`: human-in-the-loop control (`supervised`, `strict`, `autonomous`) with destructive
    command guardrails, session/permanent tool allowlists, UI 1-click approval, AND natural spoken voice approval
  - `CopilotOrchestrator`: multi-step streaming tool loop supporting OpenAI native `tool_calls`,
    Anthropic `tool_use`, AND `<tool_call>{...}</tool_call>` tags (for Local MLX Qwen3 / Thinker / Ollama),
    emitting knowledge-compressed live Action Cards over `/ws/call`
  - `/v1/copilot/*` HTTP routes including Avatar-Led Assisted Setup (`/v1/copilot/setup`)
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass, field
import difflib
import io
import json
import os
from pathlib import Path
import platform as py_platform
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any, AsyncIterator, Callable
import uuid

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]
from aiohttp import web

from .adapters import (
    BotEvent,
    LOCAL_KINDS,
    THINKER_KINDS,
    THINKER_MAX_TOKENS,
    THINKER_MODEL,
    THINKER_TEMPERATURE,
    THINKER_THINKING_TOKENS,
    _configured_key,
    _is_xai_base_url,
    _openai_chat_endpoint,
    wav_as_16k_mono,
)
from .mcp_client import MCPToolHub
from .mcp_installer import configure_mcp
from .memory import MemoryStore, redact_secrets, sanitize_display_path, scrub_local_paths
from .screen_vision import perceive_screen_b64

PERMISSION_MODES: tuple[str, ...] = ("supervised", "strict", "autonomous")

# Files that Co-Pilot built-in tools must never read or overwrite.
_PROTECTED_FILENAMES = frozenset(
    {
        "secrets.json",
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "claude_desktop_config.json",
        "mcp_config.json",
        ".claude.json",
    }
)
_PROTECTED_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".sparklive.bak")

_SKIP_SEARCH_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "packs",
        "banks",
    }
)

# High-hazard shell patterns ALWAYS require single-use human confirmation, even in `autonomous` mode.
_HAZARD_CMD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|\s|;|&&|\|\|)sudo\b"), "uses elevated sudo privileges"),
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b"), "recursively force-deletes files"),
    (re.compile(r"\bgit\s+push\b[^\n]*(?:--force|-f\b)"), "force-pushes git history"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "discards uncommitted git changes"),
    (re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f"), "deletes untracked files"),
    (re.compile(r"\b(?:mkfs|fdisk|diskutil\s+erase|dd\s+if=)\b"), "modifies disk volumes"),
    (re.compile(r"\b(?:curl|wget)\b[^\n]*\|\s*(?:ba)?sh\b"), "pipes remote script straight to shell"),
    (re.compile(r"\bchmod\s+(?:-R\s+)?777\b"), "opens world-writable permissions"),
    (re.compile(r"\b(?:shutdown|reboot|halt|killall)\b"), "affects system processes"),
)

_VOICE_NEGATION_WORDS = frozenset(
    {"no", "nope", "nah", "not", "dont", "don't", "never", "stop", "cancel", "deny", "wait", "hold", "instead", "but", "skip", "abort"}
)
_VOICE_ALLOW_SESSION_PHRASES = (
    "always allow",
    "allow for session",
    "allow session",
    "yes always",
    "approve for session",
    "trust this tool",
    "always approve",
)
_VOICE_ALLOW_ONCE_SET = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "allow",
        "allow it",
        "allow once",
        "approve",
        "approved",
        "go ahead",
        "yes go ahead",
        "yeah go ahead",
        "sure go ahead",
        "ok go ahead",
        "okay go ahead",
        "do it",
        "yes do it",
        "yeah do it",
        "sure do it",
        "run it",
        "yes run it",
        "please do",
        "yes please",
        "proceed",
        "confirm",
        "confirmed",
    }
)
_VOICE_DENY_SET = frozenset(
    {
        "no",
        "nope",
        "nah",
        "deny",
        "denied",
        "cancel",
        "stop",
        "abort",
        "skip",
        "skip it",
        "skip that",
        "dont",
        "don't",
        "do not",
        "no thanks",
        "no thank you",
        "not now",
        "never mind",
        "nevermind",
        "hold on",
        "wait",
    }
)

COPILOT_VOICE_INSTRUCTIONS = (
    "[SparkLive Co-Pilot Mode — Knowledge Compression & Control]\n"
    "You are an embodied real-time developer Co-Pilot speaking face-to-face while collaborating on the user's computer.\n"
    "- Speak in 1-3 crisp, high-signal spoken sentences (no markdown walls, no reading raw JSON or long file paths aloud).\n"
    "- An on-stage visual HUD already shows your exact tool calls, file paths, and command outputs—compress your spoken words to the insight, decision, or outcome.\n"
    "- Use your available tools proactively when the user asks to inspect, search, build, fix, test, or remember something.\n"
    "- If a live screen or camera frame is attached, use what you see directly."
)


def classify_voice_approval(utterance: str) -> str | None:
    """Classify a short spoken or typed reply to a pending permission card.

    Returns `'allow_once'`, `'allow_session'`, `'deny'`, or `None` (if the user gave a new instruction).
    """
    raw = str(utterance or "").strip().lower()
    if not raw:
        return None
    cleaned = re.sub(r"[^\w\s']", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split()
    if not words or len(words) > 10:
        return None

    if cleaned in _VOICE_DENY_SET:
        return "deny"
    if words[0] in ("no", "nope", "nah", "deny", "cancel", "stop", "abort", "dont", "don't") and len(words) <= 5:
        return "deny"

    if any(w in _VOICE_NEGATION_WORDS for w in words):
        return None

    for phrase in _VOICE_ALLOW_SESSION_PHRASES:
        if phrase in cleaned:
            return "allow_session"

    if cleaned in _VOICE_ALLOW_ONCE_SET:
        return "allow_once"
    return None


@dataclass
class ToolInvocation:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class PendingApproval:
    approval_id: str
    tool_name: str
    source: str
    risk: str
    high_hazard: bool
    hazard_reason: str
    headline: str
    preview: str
    spoken_question: str
    arguments: dict[str, Any]
    created_at: float
    future: asyncio.Future[str]

    def public(self) -> dict[str, Any]:
        safe_args = json.loads(redact_secrets(json.dumps(self.arguments, default=str)))
        return {
            "approval_id": self.approval_id,
            "tool_name": self.tool_name,
            "source": self.source,
            "risk": self.risk,
            "high_hazard": self.high_hazard,
            "hazard_reason": self.hazard_reason,
            "headline": self.headline,
            "preview": redact_secrets(self.preview)[:260],
            "spoken_question": self.spoken_question,
            "arguments": safe_args,
            "allow_session_permitted": not self.high_hazard,
            "created_at": self.created_at,
        }


class _StreamingTagAndToolParser:
    """Separates live spoken text from `<think>...</think>`, `<copilot_call>...</copilot_call>`, and `<tool_call>...</tool_call>` blocks."""

    _TAGS = (
        ("<think>", "</think>"),
        ("<copilot_call>", "</copilot_call>"),
        ("<tool_call>", "</tool_call>"),
    )

    def __init__(self) -> None:
        self._buf = ""
        self._active_open = ""
        self._active_close = ""
        self._block_buf = ""
        self._trim_leading = False
        self.tool_calls: list[ToolInvocation] = []

    def push(self, piece: str) -> str:
        if not piece:
            return ""
        self._buf += piece
        out: list[str] = []
        while self._buf:
            if self._active_close:
                end = self._buf.find(self._active_close)
                if end < 0:
                    keep = len(self._active_close) - 1
                    if len(self._buf) > keep:
                        self._block_buf += self._buf[:-keep] if keep else self._buf
                        self._buf = self._buf[-keep:] if keep else ""
                    break
                self._block_buf += self._buf[:end]
                self._buf = self._buf[end + len(self._active_close) :]
                if self._active_open in ("<tool_call>", "<copilot_call>"):
                    parsed = _parse_tool_call_block(self._block_buf)
                    if parsed is not None:
                        self.tool_calls.append(parsed)
                self._active_open = ""
                self._active_close = ""
                self._block_buf = ""
                self._trim_leading = True
                continue

            if self._trim_leading:
                self._buf = self._buf.lstrip()
                if not self._buf:
                    break
                self._trim_leading = False

            lt = self._buf.find("<")
            if lt < 0:
                out.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                out.append(self._buf[:lt])
                self._buf = self._buf[lt:]

            matched = next((pair for pair in self._TAGS if self._buf.startswith(pair[0])), None)
            if matched is not None:
                self._active_open, self._active_close = matched
                self._block_buf = ""
                self._buf = self._buf[len(matched[0]) :]
                continue
            if any(open_tag.startswith(self._buf) for open_tag, _ in self._TAGS):
                break
            out.append("<")
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._active_close:
            if self._active_open in ("<tool_call>", "<copilot_call>") and self._block_buf.strip():
                parsed = _parse_tool_call_block(self._block_buf + self._buf)
                if parsed is not None:
                    self.tool_calls.append(parsed)
            self._buf = ""
            self._block_buf = ""
            self._active_open = ""
            self._active_close = ""
            return ""
        tail, self._buf = self._buf, ""
        return tail


def _parse_tool_call_block(raw: str) -> ToolInvocation | None:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        # Try extracting first JSON object inside block
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or obj.get("tool") or "").strip()
    if not name:
        return None
    args = obj.get("arguments") if "arguments" in obj else obj.get("parameters", {})
    if isinstance(args, str):
        try:
            parsed_args = json.loads(args)
            args = parsed_args if isinstance(parsed_args, dict) else {}
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return ToolInvocation(call_id=f"call_{uuid.uuid4().hex[:10]}", name=name, arguments=args)


class CopilotStore:
    """Owner-only persistent Co-Pilot settings (`<state_dir>/copilot.json`, `0o600`)."""

    def __init__(self, state_dir: Path | str, *, default_workspace: Path | str | None = None) -> None:
        self.dir = Path(state_dir).expanduser().resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._file = self.dir / "copilot.json"
        default_ws = Path(
            default_workspace
            or os.environ.get("SPARKLIVE_WORKSPACE_DIR")
            or Path(__file__).resolve().parent.parent
        ).expanduser().resolve()
        self._default_ws = default_ws
        self.config: dict[str, Any] = self._defaults()
        loaded = self._read()
        if loaded:
            self._apply_patch(loaded, validate_workspace=False)

    def _defaults(self) -> dict[str, Any]:
        return {
            "enabled": False,
            "permission_mode": "supervised",
            "workspace_dir": str(self._default_ws),
            "enabled_mcp_servers": [],
            "builtin_workspace": True,
            "builtin_shell": True,
            "builtin_desktop": True,
            "builtin_memory": True,
            "always_allow_tools": [],
            "auto_remember": True,
            "stage_project_diffs": False,
            "cowork_enabled": False,
            "setup_completed": False,
            "max_steps": 6,
        }

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self) -> None:
        tmp = self._file.with_suffix(".json.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.config, fh, indent=2, sort_keys=True)
        os.replace(tmp, self._file)
        try:
            os.chmod(self._file, 0o600)
        except OSError:
            pass

    def _apply_patch(self, patch: dict[str, Any], *, validate_workspace: bool = True) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("config patch must be an object")
        nxt = dict(self.config)
        if "enabled" in patch:
            nxt["enabled"] = bool(patch["enabled"])
        if "permission_mode" in patch:
            mode = str(patch["permission_mode"] or "").strip().lower()
            if mode not in PERMISSION_MODES:
                raise ValueError(f"permission_mode must be one of {', '.join(PERMISSION_MODES)}")
            nxt["permission_mode"] = mode
        if "workspace_dir" in patch and patch["workspace_dir"] is not None:
            raw_ws = str(patch["workspace_dir"]).strip()
            if raw_ws:
                p = Path(raw_ws).expanduser().resolve()
                if validate_workspace and not p.is_dir():
                    raise ValueError(f"workspace_dir does not exist or is not a directory: {sanitize_display_path(p)}")
                if p.is_dir() or not validate_workspace:
                    nxt["workspace_dir"] = str(p)
        if "enabled_mcp_servers" in patch:
            if not isinstance(patch["enabled_mcp_servers"], list):
                raise ValueError("enabled_mcp_servers must be a list")
            nxt["enabled_mcp_servers"] = sorted(
                {str(s).strip().lower() for s in patch["enabled_mcp_servers"] if str(s).strip()}
            )
        for flag in (
            "builtin_workspace",
            "builtin_shell",
            "builtin_desktop",
            "builtin_memory",
            "auto_remember",
            "stage_project_diffs",
            "cowork_enabled",
            "setup_completed",
        ):
            if flag in patch:
                nxt[flag] = bool(patch[flag])
        if "always_allow_tools" in patch:
            if not isinstance(patch["always_allow_tools"], list):
                raise ValueError("always_allow_tools must be a list")
            nxt["always_allow_tools"] = sorted(
                {str(t).strip() for t in patch["always_allow_tools"] if str(t).strip()}
            )
        if "max_steps" in patch:
            nxt["max_steps"] = max(1, min(12, int(patch["max_steps"])))
        self.config = nxt
        return nxt

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        self._apply_patch(patch, validate_workspace=True)
        self._write()
        return self.public()

    def workspace_path(self) -> Path:
        p = Path(self.config.get("workspace_dir") or self._default_ws).expanduser().resolve()
        return p if p.is_dir() else self._default_ws

    def public(self) -> dict[str, Any]:
        ws = self.workspace_path()
        out = dict(self.config)
        out["workspace_display"] = sanitize_display_path(ws)
        out["workspace_name"] = ws.name
        # Never expose raw `/Users/<username>/...` in public API payloads; keep tilde-sanitized path
        out["workspace_dir"] = sanitize_display_path(ws)
        return out


BUILTIN_TOOL_DEFS: tuple[dict[str, Any], ...] = (
    {
        "fn_name": "workspace_overview",
        "group": "builtin_workspace",
        "source": "workspace",
        "risk": "read",
        "description": "Get a compressed overview of the active developer workspace (git branch, dirty files, recent commits, top folders, detected stack).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "fn_name": "workspace_read_file",
        "group": "builtin_workspace",
        "source": "workspace",
        "risk": "read",
        "description": "Read a line range (up to 200 lines) of a file inside the active workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path"},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default 120)"},
            },
            "required": ["path"],
        },
    },
    {
        "fn_name": "workspace_search",
        "group": "builtin_workspace",
        "source": "workspace",
        "risk": "read",
        "description": "Search code and text files in the workspace for a regex or phrase.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Regex or text pattern to search for"},
                "path": {"type": "string", "description": "Optional workspace subfolder or file to narrow search"},
                "max_results": {"type": "integer", "description": "Max matches to return (default 20)"},
            },
            "required": ["query"],
        },
    },
    {
        "fn_name": "workspace_write_file",
        "group": "builtin_workspace",
        "source": "workspace",
        "risk": "write",
        "description": "Create or edit a file inside the workspace. Pass `old_text` + `new_text` for a targeted replacement, or `content` to write the full file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path"},
                "old_text": {"type": "string", "description": "Exact existing text to replace (preferred for edits)"},
                "new_text": {"type": "string", "description": "Replacement text when using old_text"},
                "content": {"type": "string", "description": "Full file content when creating/overwriting"},
            },
            "required": ["path"],
        },
    },
    {
        "fn_name": "workspace_run_command",
        "group": "builtin_shell",
        "source": "terminal",
        "risk": "exec",
        "description": "Execute a shell command (such as pytest, git, npm, cargo, swift, or linters) inside the active workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run in workspace"},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (1-60, default 30)"},
            },
            "required": ["command"],
        },
    },
    {
        "fn_name": "memory_remember",
        "group": "builtin_memory",
        "source": "memory",
        "risk": "read",
        "description": "Save an important fact, user preference, architectural decision, or note to SparkLive's local memory vault.",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Concise fact, preference, or decision to remember"},
                "title": {"type": "string", "description": "Short 3-7 word title"},
                "kind": {"type": "string", "enum": ["fact", "preference", "project", "decision"]},
                "pinned": {"type": "boolean", "description": "Pin so it is always recalled on future calls"},
            },
            "required": ["content"],
        },
    },
    {
        "fn_name": "memory_recall",
        "group": "builtin_memory",
        "source": "memory",
        "risk": "read",
        "description": "Search local memories and imported Claude Code / Antigravity / Codex / Workspace notes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords or topic to recall"},
                "limit": {"type": "integer", "description": "Max items (default 6)"},
            },
            "required": ["query"],
        },
    },
    {
        "fn_name": "desktop_inspect",
        "group": "builtin_desktop",
        "source": "desktop",
        "risk": "read",
        "description": "Inspect the user's live desktop context (frontmost macOS app, live screen-share status, hardware/MLX runtime).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "fn_name": "desktop_open",
        "group": "builtin_desktop",
        "source": "desktop",
        "risk": "exec",
        "description": "Open an http(s) URL or a workspace file on the user's computer.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "https:// URL or workspace-relative file path"}
            },
            "required": ["target"],
        },
    },
)


def _check_protected_path(target: Path) -> None:
    name_low = target.name.lower()
    if name_low in _PROTECTED_FILENAMES or any(name_low.endswith(suf) for suf in _PROTECTED_SUFFIXES):
        raise PermissionError(f"Access to sensitive file '{target.name}' is blocked by Co-Pilot guardrails")
    for part in target.parts:
        if part in (".ssh", ".aws", ".gnupg"):
            raise PermissionError(f"Access to sensitive directory '{part}' is blocked by Co-Pilot guardrails")


def _resolve_workspace_path(workspace_dir: Path, raw_path: str) -> Path:
    ws_root = workspace_dir.resolve()
    candidate_str = str(raw_path or "").strip()
    if not candidate_str:
        raise ValueError("path is required")
    p = Path(candidate_str)
    resolved = (p.expanduser().resolve() if p.is_absolute() else (ws_root / p).resolve())
    try:
        resolved.relative_to(ws_root)
    except ValueError as exc:
        raise PermissionError(f"Path '{candidate_str}' escapes the active workspace") from exc
    _check_protected_path(resolved)
    return resolved


_SHELL_META_CHARS = frozenset(";&|<>`$\n\r\x00()")
_READONLY_GIT_SUBCOMMANDS = frozenset({"status", "diff", "log", "show", "branch"})
_FORBIDDEN_GIT_ARG_PREFIXES = (
    "-o",
    "--output",
    "--no-index",
    "--ext-diff",
    "--textconv",
    "--exec",
    "--git-dir",
    "--work-tree",
)
_READONLY_GIT_BRANCH_FLAGS = frozenset(
    {
        "-a",
        "--all",
        "-r",
        "--remotes",
        "-v",
        "-vv",
        "-av",
        "-va",
        "-rv",
        "-vr",
        "--verbose",
        "--list",
        "-l",
        "--show-current",
        "--merged",
        "--no-merged",
        "--color",
        "--no-color",
        "--abbrev",
        "--no-abbrev",
    }
)


def _references_protected_git_path(token: str) -> bool:
    """Return True if a git path or `<rev>:<path>` spec references a protected secret/key file."""
    candidates = [token]
    if ":" in token:
        candidates.append(token.split(":", 1)[1])
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            _check_protected_path(Path(cand))
        except PermissionError:
            return True
    return False


def is_readonly_git_command(command: str) -> bool:
    """Return True iff `command` is a single, strictly read-only git inspection with zero shell chaining."""
    raw = str(command or "").strip()
    if not raw or any(ch in _SHELL_META_CHARS for ch in raw):
        return False
    if check_command_hazard("workspace_run_command", {"command": raw})[0]:
        return False
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError:
        return False
    if len(tokens) < 2 or tokens[0] != "git":
        return False
    subcmd = tokens[1]
    if subcmd not in _READONLY_GIT_SUBCOMMANDS:
        return False

    args = tokens[2:]
    if subcmd == "branch":
        return all(tok in _READONLY_GIT_BRANCH_FLAGS for tok in args)

    for tok in args:
        low = tok.lower()
        if any(low == pref or low.startswith(f"{pref}=") for pref in _FORBIDDEN_GIT_ARG_PREFIXES):
            return False
        if low.startswith("-o") and len(low) > 2:
            return False
        # Block `-o` bundled inside short flag clusters (e.g. `-po`, `-wo`, `-bo`, `-so`)
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1 and "o" in low[1:]:
            return False
        if tok == "--" or tok.startswith("-"):
            continue
        if tok.startswith("/") or tok == "~" or tok.startswith("~/"):
            return False
        if tok == ".." or tok.startswith("../") or "/../" in tok or tok.endswith("/.."):
            return False
        if _references_protected_git_path(tok):
            return False
    return True


def is_readonly_workspace_command(arguments: dict[str, Any]) -> bool:
    """Return True iff `workspace_run_command` arguments represent a safe read-only inspection."""
    return is_readonly_git_command(str((arguments or {}).get("command") or ""))


def check_command_hazard(tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """Return `(is_high_hazard, reason)` for destructive commands or external actions."""
    if tool_name == "workspace_run_command":
        cmd = str(arguments.get("command") or "")
        for pat, reason in _HAZARD_CMD_PATTERNS:
            if pat.search(cmd):
                return True, reason
        cmd_low = cmd.lower()
        for prot in (*_PROTECTED_FILENAMES, ".ssh", ".aws", ".gnupg"):
            if re.search(rf"(?:^|[/\s\"'=:]){re.escape(prot)}(?:$|[/\s\"'])", cmd_low):
                return True, f"references sensitive path '{prot}'"
        for suf in _PROTECTED_SUFFIXES:
            if re.search(rf"[a-z0-9_.\-]{re.escape(suf)}(?:$|[/\s\"'])", cmd_low):
                return True, f"references sensitive key/certificate '{suf}'"
    elif tool_name == "desktop_open":
        target = str(arguments.get("target") or "").strip()
        if target.startswith(("http://", "https://")) and not re.match(
            r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?(?:/|$)", target
        ):
            return True, "opens an external URL outside localhost"
    return False, ""


def summarize_tool_intent(tool_meta: dict[str, Any], arguments: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(headline, preview, spoken_question)` in compressed plain English."""
    name = tool_meta["fn_name"]
    if name == "workspace_overview":
        return "Inspecting workspace overview", "", "May I inspect your workspace overview?"
    if name == "workspace_read_file":
        p = str(arguments.get("path") or "")
        s = arguments.get("start_line") or 1
        e = arguments.get("end_line") or 120
        return f"Reading {p}", f"lines {s}–{e}", f"May I read {Path(p).name or p}?"
    if name == "workspace_search":
        q = str(arguments.get("query") or "")
        return f"Searching workspace for “{q[:48]}”", str(arguments.get("path") or "."), f"May I search your workspace for {q[:40]}?"
    if name == "workspace_write_file":
        p = str(arguments.get("path") or "")
        mode = "patch" if arguments.get("old_text") is not None else "write"
        return f"Editing {p}", f"{mode} file in workspace", f"May I update {Path(p).name or p}?"
    if name == "workspace_run_command":
        cmd = str(arguments.get("command") or "").strip()
        short_cmd = cmd.split()[0] if cmd.split() else "a command"
        return f"Running `{cmd[:64]}`", cmd[:200], f"May I run {short_cmd} in your workspace?"
    if name == "memory_remember":
        t = str(arguments.get("title") or arguments.get("content") or "")[:54]
        return f"Remembering: {t}", str(arguments.get("content") or "")[:160], "May I save that to local memory?"
    if name == "memory_recall":
        q = str(arguments.get("query") or "")[:48]
        return f"Recalling memory: “{q}”", "", f"May I search local memory for {q}?"
    if name == "desktop_inspect":
        return "Inspecting live desktop context", "", "May I check your active desktop context?"
    if name == "desktop_open":
        tgt = str(arguments.get("target") or "")[:64]
        return f"Opening {tgt}", tgt, f"May I open {tgt} on your computer?"

    # External MCP tool
    srv = tool_meta.get("server_name") or tool_meta.get("source") or "MCP"
    orig = tool_meta.get("tool_name") or name
    preview = json.dumps(arguments, ensure_ascii=False)[:180] if arguments else ""
    spoken_tool = orig.replace("_", " ").replace("-", " ")
    return f"{srv} · {orig}", preview, f"May I run {spoken_tool} via {srv}?"


def _compress_text(text: str, *, max_chars: int = 2100) -> str:
    cleaned = redact_secrets(str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head = max_chars * 3 // 5
    tail = max_chars - head - 64
    omitted = len(cleaned) - head - tail
    return f"{cleaned[:head].rstrip()}\n… [{omitted} chars compressed] …\n{cleaned[-tail:].lstrip()}"


def render_action_overlay_png(
    card: dict[str, Any],
    *,
    home: Path | None = None,
    workspace: Path | None = None,
    size: tuple[int, int] = (512, 512),
) -> bytes:
    """Render a clean 512x512 developer diff/output visual review card as PNG bytes for `/v1/live/overlay`."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = size
    canvas = Image.new("RGB", (w, h), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)

    def _load_font(px: int, *, mono: bool = True) -> Any:
        candidates = (
            (
                "/System/Library/Fonts/Menlo.ttc",
                "/System/Library/Fonts/SFNSMono.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            )
            if mono
            else (
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Menlo.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            )
        )
        for fp in candidates:
            if os.path.isfile(fp):
                try:
                    return ImageFont.truetype(fp, px)
                except Exception:
                    continue
        try:
            return ImageFont.load_default(size=px)
        except TypeError:  # pragma: no cover
            return ImageFont.load_default()

    font_title = _load_font(16, mono=False)
    font_sub = _load_font(12, mono=False)
    font_tag = _load_font(11, mono=True)
    font_code = _load_font(12, mono=True)

    def _clean(val: Any) -> str:
        return scrub_local_paths(redact_secrets(str(val or "")), home=home, workspace=workspace).strip()

    status = str(card.get("status") or "ok").lower()
    accent = {
        "ok": (52, 211, 153),
        "running": (34, 211, 238),
        "denied": (251, 191, 36),
        "cancelled": (251, 191, 36),
    }.get(status, (244, 63, 94))

    pad = 18
    draw.rounded_rectangle(
        (pad, pad, w - pad, h - pad),
        radius=18,
        fill=(18, 23, 37),
        outline=(54, 68, 96),
        width=2,
    )
    # Top accent bar
    draw.rounded_rectangle((pad + 14, pad + 14, pad + 24, pad + 24), radius=5, fill=accent)

    headline = _clean(card.get("headline") or card.get("tool_name") or "Co-Pilot Action")[:42]
    source = _clean(card.get("source") or "copilot").upper()[:12]
    summary = _clean(card.get("summary") or "")[:64]

    # Source tag pill
    tag_w = max(48, len(source) * 8 + 16)
    draw.rounded_rectangle(
        (w - pad - 14 - tag_w, pad + 10, w - pad - 14, pad + 30),
        radius=7,
        fill=(32, 41, 62),
        outline=(68, 84, 118),
    )
    draw.text((w - pad - 6 - tag_w, pad + 14), source, fill=(190, 205, 230), font=font_tag)

    draw.text((pad + 34, pad + 10), headline, fill=(248, 250, 252), font=font_title)
    if summary:
        draw.text((pad + 34, pad + 34), summary, fill=(148, 163, 184), font=font_sub)

    y_div = pad + 56
    draw.line((pad + 12, y_div, w - pad - 12, y_div), fill=(42, 53, 78), width=1)

    detail_raw = _clean(card.get("detail") or card.get("summary") or "(no output)")
    wrapped_lines: list[str] = []
    max_cols = 52
    for raw_ln in detail_raw.splitlines():
        ln = raw_ln.replace("\t", "  ")
        if not ln:
            wrapped_lines.append("")
            continue
        while len(ln) > max_cols:
            wrapped_lines.append(ln[:max_cols])
            ln = "  " + ln[max_cols:]
            if len(wrapped_lines) >= 22:
                break
        wrapped_lines.append(ln)
        if len(wrapped_lines) >= 22:
            break

    y = y_div + 10
    row_h = 20
    max_y = h - pad - 18
    for ln in wrapped_lines:
        if y + row_h > max_y:
            draw.text((pad + 16, max_y - 14), "…", fill=(148, 163, 184), font=font_code)
            break
        row_bg = None
        fg = (226, 232, 240)
        if ln.startswith("+") and not ln.startswith("+++"):
            row_bg = (17, 58, 42)
            fg = (134, 239, 172)
        elif ln.startswith("-") and not ln.startswith("---"):
            row_bg = (66, 24, 36)
            fg = (253, 164, 175)
        elif ln.startswith("@@"):
            fg = (103, 232, 249)
        elif ln.startswith(("---", "+++")):
            fg = (148, 163, 184)
        if row_bg is not None:
            draw.rounded_rectangle((pad + 10, y - 1, w - pad - 10, y + row_h - 3), radius=4, fill=row_bg)
        draw.text((pad + 16, y + 1), ln, fill=fg, font=font_code)
        y += row_h

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


class BuiltinToolExecutor:
    """Executes built-in workspace, terminal, memory, and desktop tools safely."""

    def __init__(
        self,
        *,
        store: CopilotStore,
        memory: MemoryStore,
        screen_status_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.store = store
        self.memory = memory
        self._screen_status_fn = screen_status_fn
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def abort_active_commands(self) -> int:
        """Immediately terminate any active workspace shell/git process groups (with SIGKILL escalation)."""
        aborted = 0
        doomed: list[asyncio.subprocess.Process] = []
        for proc in list(self._active_procs):
            if proc.returncode is not None:
                continue
            aborted += 1
            doomed.append(proc)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if doomed:
            try:
                loop = asyncio.get_running_loop()

                def _force_kill_survivors() -> None:
                    for p in doomed:
                        if p.returncode is None:
                            try:
                                os.killpg(p.pid, signal.SIGKILL)
                            except Exception:
                                try:
                                    p.kill()
                                except Exception:
                                    pass

                loop.call_later(0.3, _force_kill_survivors)
            except RuntimeError:
                pass
        return aborted

    async def execute(
        self,
        fn_name: str,
        arguments: dict[str, Any],
        *,
        entity: str = "",
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bool, str, str]:
        """Execute `fn_name` and return `(ok, compressed_llm_text, one_line_hud_summary)`."""
        ws = self.store.workspace_path()
        try:
            if fn_name == "workspace_overview":
                return await asyncio.get_running_loop().run_in_executor(None, self._overview_sync, ws)
            if fn_name == "workspace_read_file":
                return await asyncio.get_running_loop().run_in_executor(None, self._read_file_sync, ws, arguments)
            if fn_name == "workspace_search":
                return await asyncio.get_running_loop().run_in_executor(None, self._search_sync, ws, arguments)
            if fn_name == "workspace_write_file":
                return await asyncio.get_running_loop().run_in_executor(None, self._write_file_sync, ws, arguments)
            if fn_name == "workspace_run_command":
                return await self._run_command_async(ws, arguments, cancel_event=cancel_event)
            if fn_name == "memory_remember":
                item = self.memory.add(
                    str(arguments.get("content") or ""),
                    title=str(arguments.get("title") or ""),
                    kind=str(arguments.get("kind") or "fact"),
                    scope=entity or "global",
                    source="copilot",
                    pinned=bool(arguments.get("pinned", False)),
                    importance=0.85,
                )
                return True, f"Saved memory [{item['id']}]: {item['title']} — {item['content']}", f"Saved “{item['title'][:44]}”"
            if fn_name == "memory_recall":
                q = str(arguments.get("query") or "")
                lim = max(1, min(15, int(arguments.get("limit") or 6)))
                hits = self.memory.search(q, scope=entity or "", limit=lim)
                if not hits:
                    return True, f"No local memories matched '{q}'.", "0 matching memories"
                lines = [f"- [{h['source']}] {h['title']}: {h['content']}" for h in hits]
                return True, _compress_text("\n".join(lines)), f"Recalled {len(hits)} memories"
            if fn_name == "desktop_inspect":
                return await asyncio.get_running_loop().run_in_executor(None, self._desktop_inspect_sync, ws)
            if fn_name == "desktop_open":
                return await asyncio.get_running_loop().run_in_executor(None, self._desktop_open_sync, ws, arguments)
            return False, f"Unknown built-in tool: {fn_name}", "Unknown tool"
        except PermissionError as exc:
            return False, f"Blocked by Co-Pilot guardrails: {exc}", f"Blocked: {exc}"
        except Exception as exc:
            msg = redact_secrets(str(exc))[:260]
            return False, f"Tool error: {msg}", f"Error: {msg[:72]}"

    def _overview_sync(self, ws: Path) -> tuple[bool, str, str]:
        entries = []
        for item in sorted(ws.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:35]:
            if item.name.startswith(".") and item.name not in (".github",):
                continue
            entries.append(f"{item.name}/" if item.is_dir() else item.name)
        manifests = [
            m
            for m in ("pyproject.toml", "package.json", "Cargo.toml", "Package.swift", "go.mod", "Makefile", "AGENTS.md", "README.md")
            if (ws / m).is_file()
        ]
        git_branch = ""
        git_dirty = []
        git_recent = []
        if (ws / ".git").exists():
            try:
                st = subprocess.run(
                    ["git", "status", "--short", "--branch"],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if st.returncode == 0 and st.stdout.strip():
                    glines = st.stdout.strip().splitlines()
                    git_branch = glines[0].removeprefix("## ").strip()
                    git_dirty = glines[1:16]
                lg = subprocess.run(
                    ["git", "log", "-n", "5", "--oneline"],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if lg.returncode == 0:
                    git_recent = lg.stdout.strip().splitlines()[:5]
            except Exception:
                pass
        lines = [
            f"Workspace: {sanitize_display_path(ws)}",
            f"Detected manifests: {', '.join(manifests) if manifests else 'none'}",
            f"Top entries ({len(entries)}): {', '.join(entries)}",
        ]
        if git_branch:
            lines.append(f"Git branch: {git_branch} ({len(git_dirty)} modified/untracked shown)")
            if git_dirty:
                lines.append("Dirty files:\n" + "\n".join(f"  {d}" for d in git_dirty))
        if git_recent:
            lines.append("Recent commits:\n" + "\n".join(f"  {c}" for c in git_recent))
        hud = f"{ws.name} · {git_branch.split('...')[0] if git_branch else f'{len(entries)} items'}"
        return True, _compress_text("\n".join(lines)), hud

    def _read_file_sync(self, ws: Path, args: dict[str, Any]) -> tuple[bool, str, str]:
        target = _resolve_workspace_path(ws, str(args.get("path") or ""))
        if not target.is_file():
            return False, f"File not found: {args.get('path')}", "File not found"
        if target.stat().st_size > 2_000_000:
            return False, "File is larger than 2 MB; use workspace_search instead.", "File > 2 MB"
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        start = max(1, int(args.get("start_line") or 1))
        end = min(total, max(start, int(args.get("end_line") or (start + 119))))
        if end - start + 1 > 200:
            end = start + 199
        rel = target.relative_to(ws.resolve()).as_posix()
        numbered = [f"{ln:4d}: { redact_secrets(all_lines[ln - 1]) }" for ln in range(start, end + 1)]
        header = f"{rel} (lines {start}-{end} of {total})"
        return True, _compress_text(header + "\n" + "\n".join(numbered), max_chars=3200), f"{rel} ({end - start + 1} lines)"

    def _search_sync(self, ws: Path, args: dict[str, Any]) -> tuple[bool, str, str]:
        query = str(args.get("query") or "").strip()
        if not query:
            return False, "query is required", "Empty query"
        sub_raw = str(args.get("path") or "").strip()
        root = _resolve_workspace_path(ws, sub_raw) if sub_raw else ws.resolve()
        max_hits = max(1, min(50, int(args.get("max_results") or 20)))
        try:
            regex = re.compile(query, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(query), re.IGNORECASE)

        hits: list[str] = []
        ws_root = ws.resolve()

        def _scan_file(fp: Path) -> None:
            if len(hits) >= max_hits:
                return
            try:
                _check_protected_path(fp)
                st = fp.stat()
                if st.st_size <= 0 or st.st_size > 800_000:
                    return
                with fp.open("rb") as bh:
                    sample = bh.read(2048)
                    if b"\x00" in sample:
                        return
                text = fp.read_text(encoding="utf-8", errors="replace")
            except (OSError, PermissionError):
                return
            rel = fp.relative_to(ws_root).as_posix()
            for idx, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    hits.append(f"{rel}:{idx}: {redact_secrets(line.strip())[:160]}")
                    if len(hits) >= max_hits:
                        return

        if root.is_file():
            _scan_file(root)
        elif root.is_dir():
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_SEARCH_DIRS and not d.startswith(".git"))
                for fn in sorted(filenames):
                    _scan_file(Path(dirpath) / fn)
                    if len(hits) >= max_hits:
                        break
                if len(hits) >= max_hits:
                    break

        if not hits:
            return True, f"No matches for '{query}'.", "0 matches"
        return True, _compress_text("\n".join(hits)), f"{len(hits)} match{'es' if len(hits) != 1 else ''}"

    def _write_file_sync(self, ws: Path, args: dict[str, Any]) -> tuple[bool, str, str]:
        target = _resolve_workspace_path(ws, str(args.get("path") or ""))
        rel = target.relative_to(ws.resolve()).as_posix()
        existed = target.is_file()
        before = target.read_text(encoding="utf-8", errors="replace") if existed else ""

        if args.get("old_text") is not None:
            if not existed:
                return False, f"Cannot patch non-existent file '{rel}' with old_text; pass content instead.", "File not found"
            old_text = str(args["old_text"])
            new_text = str(args.get("new_text") or "")
            if not old_text or old_text not in before:
                return False, f"old_text was not found in '{rel}'. Read the file first to get exact context.", "old_text mismatch"
            after = before.replace(old_text, new_text, 1)
        elif args.get("content") is not None:
            after = str(args["content"])
        else:
            return False, "Provide either (old_text and new_text) or content.", "Missing content"

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.copilot.tmp")
        tmp.write_text(after, encoding="utf-8")
        os.replace(tmp, target)

        diff_lines = list(
            difflib.unified_diff(before.splitlines(), after.splitlines(), fromfile=rel, tofile=rel, lineterm="", n=1)
        )
        added = sum(1 for d in diff_lines if d.startswith("+") and not d.startswith("+++"))
        removed = sum(1 for d in diff_lines if d.startswith("-") and not d.startswith("---"))
        action_word = "Updated" if existed else "Created"
        hud = f"{action_word} {rel} (+{added} / -{removed})"
        preview = "\n".join(diff_lines[:36])
        return True, _compress_text(f"{hud}\n{preview}"), hud

    async def _run_command_async(
        self,
        ws: Path,
        args: dict[str, Any],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bool, str, str]:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return False, "command is required", "Empty command"
        timeout_sec = max(1, min(60, int(args.get("timeout_sec") or 30)))
        t0 = time.monotonic()
        cmd_env = {**os.environ, "GIT_PAGER": "cat", "PAGER": "cat"}
        if is_readonly_git_command(cmd):
            git_tokens = shlex.split(cmd, posix=True)
            cmd_env["GIT_OPTIONAL_LOCKS"] = "0"
            proc = await asyncio.create_subprocess_exec(
                "git",
                "--no-pager",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "diff.external=",
                *git_tokens[1:],
                cwd=str(ws),
                env=cmd_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=str(ws),
                env=cmd_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        self._active_procs.add(proc)

        def _kill_group() -> None:
            if proc.returncode is not None:
                return
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

        def _force_kill_group() -> None:
            if proc.returncode is not None:
                return
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        cancel_watch: asyncio.Task[None] | None = None
        if cancel_event is not None:
            async def _watch() -> None:
                await cancel_event.wait()
                _kill_group()
                await asyncio.sleep(0.3)
                _force_kill_group()

            cancel_watch = asyncio.create_task(_watch())

        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=float(timeout_sec))
        except asyncio.TimeoutError:
            _kill_group()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                _force_kill_group()
            return False, f"Command timed out after {timeout_sec}s: {cmd}", f"Timed out ({timeout_sec}s)"
        except asyncio.CancelledError:
            _kill_group()
            try:
                asyncio.get_running_loop().call_later(0.3, _force_kill_group)
            except RuntimeError:
                _force_kill_group()
            raise
        finally:
            self._active_procs.discard(proc)
            if cancel_watch is not None and not cancel_watch.done():
                cancel_watch.cancel()

        if cancel_event is not None and cancel_event.is_set():
            return False, "Command cancelled by user interrupt.", "Cancelled"

        elapsed_s = time.monotonic() - t0
        rc = int(proc.returncode or 0)
        text_out = redact_secrets(raw_out.decode("utf-8", errors="replace")).strip()
        ok = rc == 0
        last_nonempty = next((ln.strip() for ln in reversed(text_out.splitlines()) if ln.strip()), "")
        hud_tail = f" · {last_nonempty[:48]}" if last_nonempty else ""
        hud = f"Exit {rc} ({elapsed_s:.1f}s){hud_tail}"
        summary = f"Command: {cmd}\nExit code: {rc} ({elapsed_s:.2f}s)\nOutput:\n{text_out or '(no output)'}"
        return ok, _compress_text(summary, max_chars=2300), hud

    def _desktop_inspect_sync(self, ws: Path) -> tuple[bool, str, str]:
        screen = self._screen_status_fn() if self._screen_status_fn else {}
        front_app = ""
        if sys.platform == "darwin":
            try:
                res = subprocess.run(
                    ["lsappinfo", "info", "-only", "name", "-app", "front"],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                )
                m = re.search(r'"LSDisplayName"\s*=\s*"([^"]+)"', res.stdout or "")
                if m:
                    front_app = m.group(1)
            except Exception:
                pass
        mlx_info: dict[str, Any] = {}
        try:
            from engine_mlx import detect_apple_silicon

            mlx_info = detect_apple_silicon()
        except Exception:
            pass
        info = {
            "platform": sys.platform,
            "machine": py_platform.machine(),
            "apple_silicon_metal": bool(mlx_info.get("metal_available")),
            "chip": mlx_info.get("chip", ""),
            "frontmost_app": front_app,
            "workspace": sanitize_display_path(ws),
            "screen_share_active": bool(screen.get("screen_active")),
            "camera_active": bool(screen.get("camera_active")),
        }
        hud_parts = [p for p in (front_app or sys.platform, "Screen live" if info["screen_share_active"] else "") if p]
        return True, json.dumps(info, indent=2), " · ".join(hud_parts) or "Desktop inspected"

    def _desktop_open_sync(self, ws: Path, args: dict[str, Any]) -> tuple[bool, str, str]:
        raw = str(args.get("target") or "").strip()
        if not raw:
            return False, "target is required", "Missing target"
        if raw.startswith(("http://", "https://")):
            open_arg = raw
            label = raw[:56]
        else:
            resolved = _resolve_workspace_path(ws, raw)
            if not resolved.exists():
                return False, f"Path does not exist in workspace: {raw}", "Not found"
            open_arg = str(resolved)
            label = resolved.relative_to(ws.resolve()).as_posix()
        opener = "open" if sys.platform == "darwin" else ("start" if sys.platform == "win32" else "xdg-open")
        subprocess.Popen([opener, open_arg], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, f"Opened {label}", f"Opened {label}"


class CopilotRuntime:
    """Owns Co-Pilot configuration, MCP federation, Permission Gate, Action Log, and multi-step streaming."""

    def __init__(
        self,
        *,
        state_dir: Path | str,
        memory: MemoryStore,
        mcp_hub: MCPToolHub | None = None,
        broadcast_fn: Callable[[dict[str, Any]], Any] | None = None,
        speak_prompt_fn: Callable[[str], Any] | None = None,
        screen_status_fn: Callable[[], dict[str, Any]] | None = None,
        stop_turn_fn: Callable[[str], Any] | None = None,
        overlay_fn: Callable[[bytes, str, float, int], Any] | None = None,
        clear_overlay_fn: Callable[[int], Any] | None = None,
        default_workspace: Path | str | None = None,
    ) -> None:
        self.store = CopilotStore(state_dir, default_workspace=default_workspace)
        self.audit_path = self.store.dir / "copilot_audit.jsonl"
        self._audit_lock = threading.Lock()
        self.memory = memory
        self.memory.workspace_dir = self.store.workspace_path()
        self.mcp_hub = mcp_hub or MCPToolHub()
        self._broadcast_fn = broadcast_fn
        self._speak_prompt_fn = speak_prompt_fn
        self._screen_status_fn = screen_status_fn
        self._stop_turn_fn = stop_turn_fn
        self._overlay_fn = overlay_fn
        self._clear_overlay_fn = clear_overlay_fn
        self.builtin = BuiltinToolExecutor(
            store=self.store,
            memory=self.memory,
            screen_status_fn=screen_status_fn,
        )
        self.session_allow_tools: set[str] = set()
        self._pending_approvals: dict[str, PendingApproval] = {}
        self._active_cancel_events: set[asyncio.Event] = set()
        self._active_tool_tasks: set[asyncio.Task[Any]] = set()
        self.recent_actions: deque[dict[str, Any]] = deque(maxlen=30)
        self._http: aiohttp.ClientSession | None = None
        self._cowork_adapter: Any = None
        self._cowork_adapter_key: tuple[str, str] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.store.config.get("enabled", False))

    @property
    def cowork_enabled(self) -> bool:
        return bool(self.store.config.get("cowork_enabled", False))

    def cowork_environment_info(self) -> dict[str, Any]:
        from .adapters import discover_cowork_user_files_dir, resolve_claude_binary

        ws = self.store.workspace_path()
        home = self.memory.home_dir
        bin_path = resolve_claude_binary(prefer_desktop_cowork=True)
        bin_exists = bool(
            bin_path
            and (os.path.isfile(bin_path) and os.access(bin_path, os.X_OK) or shutil.which(bin_path))
        )
        is_desktop_engine = "claude-code-fixed" in str(bin_path) or "Claude" in str(bin_path)
        user_files = discover_cowork_user_files_dir(home=home)
        return {
            "available": bin_exists,
            "active": bool(self.enabled and self.cowork_enabled and bin_exists),
            "desktop_engine": bool(bin_exists and is_desktop_engine),
            "binary_display": scrub_local_paths(str(bin_path), home=home, workspace=ws) if bin_exists else "",
            "user_files_display": scrub_local_paths(user_files, home=home, workspace=ws) if user_files else "",
        }

    async def _close_cowork_adapter(self) -> None:
        ad, self._cowork_adapter = self._cowork_adapter, None
        self._cowork_adapter_key = None
        if ad is not None:
            try:
                await ad.close()
            except Exception:
                pass

    async def notify_cowork_barge_in(self) -> None:
        if self._cowork_adapter is not None:
            try:
                await self._cowork_adapter.notify_barge_in()
            except Exception:
                pass

    def get_cowork_adapter(self, system_prompt: str) -> Any:
        from .adapters import ClaudeCodeAdapter

        ws_str = str(self.store.workspace_path())
        key = (ws_str, system_prompt)
        if self._cowork_adapter is not None and self._cowork_adapter_key == key:
            return self._cowork_adapter
        if self._cowork_adapter is not None:
            old = self._cowork_adapter
            self._cowork_adapter = None
            try:
                asyncio.get_running_loop().create_task(old.close())
            except RuntimeError:
                pass

        async def _gate(tool_name: str, tool_input: dict[str, Any], cancel_ev: asyncio.Event | None) -> tuple[bool, str]:
            return await self.request_external_approval(
                tool_name,
                tool_input,
                source="cowork",
                cancel_event=cancel_ev,
            )

        self._cowork_adapter = ClaudeCodeAdapter(
            cwd=ws_str,
            system_prompt=system_prompt,
            cowork_mode=True,
            permission_prompt_stdio=True,
            approval_handler=_gate,
        )
        self._cowork_adapter_key = key
        return self._cowork_adapter

    def has_pending_approval(self) -> bool:
        return any(not p.future.done() for p in self._pending_approvals.values())

    def pending_approvals_public(self) -> list[dict[str, Any]]:
        return [p.public() for p in self._pending_approvals.values() if not p.future.done()]

    async def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._http

    async def close(self) -> None:
        self.cancel_all_approvals(reason="shutdown")
        await self._close_cowork_adapter()
        await self.mcp_hub.close()
        if self._http is not None and not self._http.closed:
            await self._http.close()
            self._http = None

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        if self._broadcast_fn is not None:
            res = self._broadcast_fn(payload)
            if asyncio.iscoroutine(res):
                await res

    def _sanitize_audit_value(self, value: Any, *, depth: int = 0) -> Any:
        ws = self.store.workspace_path()
        home = self.memory.home_dir
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            scrubbed = scrub_local_paths(redact_secrets(value), home=home, workspace=ws)
            return scrubbed[:600]
        if depth >= 4:
            return scrub_local_paths(redact_secrets(str(value)), home=home, workspace=ws)[:300]
        if isinstance(value, dict):
            return {
                scrub_local_paths(redact_secrets(str(k)), home=home, workspace=ws)[:80]: self._sanitize_audit_value(
                    v, depth=depth + 1
                )
                for k, v in list(value.items())[:30]
            }
        if isinstance(value, (list, tuple)):
            return [self._sanitize_audit_value(v, depth=depth + 1) for v in list(value)[:30]]
        return scrub_local_paths(redact_secrets(str(value)), home=home, workspace=ws)[:300]

    def _append_audit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Persist a secret- and path-redacted append-only record to `<state_dir>/copilot_audit.jsonl` (`0o600`)."""
        entry: dict[str, Any] = {"ts": round(time.time(), 3), "event": str(event)}
        for k, v in fields.items():
            entry[str(k)] = self._sanitize_audit_value(v)
        line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        with self._audit_lock:
            try:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.audit_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    os.write(fd, line)
                finally:
                    os.close(fd)
                os.chmod(self.audit_path, 0o600)
            except OSError:
                pass
        return entry

    def read_audit_log(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Read the most recent `limit` entries from `<state_dir>/copilot_audit.jsonl` in chronological order."""
        clamped = max(1, min(500, int(limit or 50)))
        with self._audit_lock:
            if not self.audit_path.is_file():
                return []
            try:
                lines = self.audit_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return []
        entries: list[dict[str, Any]] = []
        for raw in lines[-clamped:]:
            raw_s = raw.strip()
            if not raw_s:
                continue
            try:
                parsed = json.loads(raw_s)
                if isinstance(parsed, dict):
                    entries.append(parsed)
            except json.JSONDecodeError:
                continue
        return entries

    def cancel_all_approvals(self, *, reason: str = "cancelled") -> int:
        _ = reason
        cancelled = 0
        for aid, pending in list(self._pending_approvals.items()):
            if not pending.future.done():
                pending.future.set_result("cancel")
                cancelled += 1
            self._pending_approvals.pop(aid, None)
        return cancelled

    async def emergency_stop(self, *, reason: str = "user_emergency_stop") -> dict[str, Any]:
        """Immediately abort active tool executions, pending approvals, and live speech, recording an audit event."""
        clean_reason = redact_secrets(str(reason or "user_emergency_stop")).strip()[:80] or "user_emergency_stop"
        aborted_tools = 0
        for ev in list(self._active_cancel_events):
            if not ev.is_set():
                ev.set()
        aborted_tools += self.builtin.abort_active_commands()
        await self.notify_cowork_barge_in()
        for task in list(self._active_tool_tasks):
            if not task.done():
                task.cancel()
                aborted_tools += 1
        cancelled_approvals = self.cancel_all_approvals(reason=clean_reason)

        # Transition any running HUD cards immediately so UI never lingers in "running" state
        for idx, act in enumerate(list(self.recent_actions)):
            if act.get("status") == "running":
                stopped_card = {**act, "status": "cancelled", "summary": "Stopped", "at": time.time()}
                self.recent_actions[idx] = stopped_card
                await self._broadcast({"type": "copilot.action", "action": stopped_card})

        if self._stop_turn_fn is not None:
            try:
                res = self._stop_turn_fn(clean_reason)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

        self._append_audit(
            "emergency_stop",
            reason=clean_reason,
            cancelled_approvals=cancelled_approvals,
            aborted_tools=aborted_tools,
        )
        payload = {
            "ok": True,
            "stopped": True,
            "reason": clean_reason,
            "cancelled_approvals": cancelled_approvals,
            "aborted_tools": aborted_tools,
        }
        await self._broadcast({"type": "copilot.stopped", **payload})
        return payload

    async def project_to_stage(
        self,
        card_or_action_id: dict[str, Any] | str,
        *,
        duration_sec: float = 12.0,
        fade_ms: int = 320,
    ) -> dict[str, Any]:
        """Render a clean 512x512 visual diff/output card and project it onto the avatar stage overlay."""
        if isinstance(card_or_action_id, str):
            aid = card_or_action_id.strip()
            card = next((a for a in self.recent_actions if a.get("id") == aid), None)
            if card is None:
                raise KeyError(f"Action '{aid}' not found in recent actions")
        elif isinstance(card_or_action_id, dict):
            card = card_or_action_id
        else:
            raise ValueError("card_or_action_id must be an action id or object")

        loop = asyncio.get_running_loop()
        png_bytes = await loop.run_in_executor(
            None,
            lambda: render_action_overlay_png(
                card,
                home=self.memory.home_dir,
                workspace=self.store.workspace_path(),
            ),
        )
        caption = scrub_local_paths(
            redact_secrets(f"{card.get('headline') or 'Co-Pilot'} · {card.get('summary') or ''}".strip(" ·")),
            home=self.memory.home_dir,
            workspace=self.store.workspace_path(),
        )[:160]
        dur = max(0.0, min(120.0, float(duration_sec or 0.0)))
        fade = max(0, min(2000, int(fade_ms)))
        projected = False
        if self._overlay_fn is not None:
            res = self._overlay_fn(png_bytes, caption, dur, fade)
            if asyncio.iscoroutine(res):
                await res
            projected = True
        self._append_audit(
            "stage_overlay",
            action_id=str(card.get("id") or ""),
            headline=str(card.get("headline") or ""),
            projected=projected,
        )
        return {
            "ok": True,
            "projected": projected,
            "caption": caption,
            "duration_sec": dur,
            "fade_ms": fade,
            "image_b64": base64.b64encode(png_bytes).decode("ascii"),
        }

    async def clear_stage_overlay(self, *, fade_ms: int = 320) -> dict[str, Any]:
        fade = max(0, min(2000, int(fade_ms)))
        cleared = False
        if self._clear_overlay_fn is not None:
            res = self._clear_overlay_fn(fade)
            if asyncio.iscoroutine(res):
                await res
            cleared = True
        self._append_audit("stage_overlay_clear", cleared=cleared)
        return {"ok": True, "cleared": cleared, "fade_ms": fade}

    async def record_external_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Scrub, store in `recent_actions`, and broadcast a HUD card from an attached Cowork / MCP agent."""
        ws_for_scrub = self.store.workspace_path()
        aid = str(action.get("id") or f"ext_{uuid.uuid4().hex[:10]}")
        safe_card: dict[str, Any] = {
            "id": aid,
            "tool_name": str(action.get("tool_name") or "cowork_tool")[:80],
            "source": str(action.get("source") or "cowork")[:32],
            "risk": str(action.get("risk") or "read")[:16],
            "headline": scrub_local_paths(
                redact_secrets(str(action.get("headline") or action.get("tool_name") or "Cowork")),
                home=self.memory.home_dir,
                workspace=ws_for_scrub,
            )[:120],
            "status": str(action.get("status") or "ok")[:20],
            "summary": scrub_local_paths(
                redact_secrets(str(action.get("summary") or "")),
                home=self.memory.home_dir,
                workspace=ws_for_scrub,
            )[:160],
            "detail": scrub_local_paths(
                _compress_text(str(action.get("detail") or ""), max_chars=2100),
                home=self.memory.home_dir,
                workspace=ws_for_scrub,
            ),
            "at": float(action.get("at") or time.time()),
        }
        replaced = False
        for idx, prev in enumerate(self.recent_actions):
            if prev.get("id") == aid:
                self.recent_actions[idx] = safe_card
                replaced = True
                break
        if not replaced:
            self.recent_actions.appendleft(safe_card)
        await self._broadcast({"type": "copilot.action", "action": safe_card})
        if (
            safe_card["status"] == "ok"
            and bool(self.store.config.get("stage_project_diffs", False))
            and ("--- " in safe_card["detail"] or "@@ " in safe_card["detail"])
        ):
            try:
                await self.project_to_stage(safe_card, duration_sec=12.0)
            except Exception:
                pass
        return safe_card

    async def request_external_approval(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        source: str = "cowork",
        cancel_event: asyncio.Event | None = None,
        approval_timeout: float = 90.0,
    ) -> tuple[bool, str]:
        """Gate an attached Cowork / external agent tool request through SparkLive's voice + 1-click UI gate."""
        args = dict(arguments or {})
        raw_name = str(tool_name or "tool").strip()
        low = raw_name.lower()
        ws_for_scrub = self.store.workspace_path()

        if low in ("read", "glob", "grep", "ls", "websearch", "webfetch", "todoread", "todowrite"):
            risk = "read"
            fn_equiv = "workspace_read_file"
        elif low in ("bash", "shell", "terminal"):
            risk = "exec"
            fn_equiv = "workspace_run_command"
        elif low in ("edit", "write", "multiedit", "notebookedit"):
            risk = "write"
            fn_equiv = "workspace_write_file"
        else:
            from .mcp_client import classify_mcp_tool_risk

            risk = classify_mcp_tool_risk({"name": raw_name})
            fn_equiv = f"ext__{source}__{raw_name}"

        # Map common Claude Cowork / Claude Code arguments onto hazard/intent helpers
        norm_args = dict(args)
        if fn_equiv == "workspace_run_command" and "command" not in norm_args and args.get("cmd"):
            norm_args["command"] = args["cmd"]
        if fn_equiv in ("workspace_read_file", "workspace_write_file") and "path" not in norm_args:
            if args.get("file_path"):
                norm_args["path"] = scrub_local_paths(
                    str(args["file_path"]), home=self.memory.home_dir, workspace=ws_for_scrub
                )

        meta: dict[str, Any] = {
            "fn_name": fn_equiv if fn_equiv.startswith("workspace_") else f"ext__{source}__{raw_name}",
            "tool_name": raw_name,
            "server_name": source,
            "source": source,
            "risk": risk,
        }
        # Preserve distinct per-tool session allow key for external tools
        allow_key = f"{source}:{raw_name}"
        check_meta = {**meta, "fn_name": fn_equiv if fn_equiv == "workspace_run_command" else allow_key}
        high_hazard, hazard_reason = check_command_hazard(fn_equiv, norm_args)
        if high_hazard:
            needs_gate, gate_reason = True, f"High-impact action ({hazard_reason}) always requires confirmation."
        elif allow_key in set(self.store.config.get("always_allow_tools") or []) or allow_key in self.session_allow_tools:
            needs_gate, gate_reason = False, ""
        else:
            needs_gate, high_hazard, gate_reason = self.check_permission(check_meta, norm_args)

        if not needs_gate:
            return True, "auto_allowed"

        headline, preview, spoken_q = summarize_tool_intent(
            meta if not fn_equiv.startswith("workspace_") else {**meta, "fn_name": fn_equiv},
            norm_args,
        )
        headline = scrub_local_paths(redact_secrets(headline), home=self.memory.home_dir, workspace=ws_for_scrub)
        preview = scrub_local_paths(redact_secrets(preview), home=self.memory.home_dir, workspace=ws_for_scrub)

        eff_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancel_events.add(eff_cancel)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        approval = PendingApproval(
            approval_id=f"apr_{uuid.uuid4().hex[:10]}",
            tool_name=allow_key,
            source=source,
            risk=risk,
            high_hazard=high_hazard,
            hazard_reason=gate_reason,
            headline=headline,
            preview=preview,
            spoken_question=spoken_q,
            arguments=norm_args,
            created_at=time.time(),
            future=fut,
        )
        self._pending_approvals[approval.approval_id] = approval
        self._append_audit(
            "approval_requested",
            approval_id=approval.approval_id,
            tool_name=raw_name,
            source=source,
            risk=risk,
            high_hazard=high_hazard,
            reason=gate_reason,
            headline=headline,
            arguments=norm_args,
        )
        await self._broadcast({"type": "copilot.approval_needed", "approval": approval.public()})
        if self._speak_prompt_fn is not None and not eff_cancel.is_set():
            try:
                sp = self._speak_prompt_fn(spoken_q)
                if asyncio.iscoroutine(sp):
                    await sp
            except Exception:
                pass

        decision = "deny"
        try:
            wait_tasks = [asyncio.ensure_future(fut)]
            cancel_waiter = asyncio.ensure_future(eff_cancel.wait())
            wait_tasks.append(cancel_waiter)
            done, _ = await asyncio.wait(wait_tasks, timeout=approval_timeout, return_when=asyncio.FIRST_COMPLETED)
            if not cancel_waiter.done():
                cancel_waiter.cancel()
            if fut in done:
                decision = fut.result()
            elif eff_cancel.is_set():
                decision = "cancel"
            else:
                decision = "timeout"
        finally:
            self._active_cancel_events.discard(eff_cancel)
            self._pending_approvals.pop(approval.approval_id, None)
            self._append_audit(
                "approval_resolved",
                approval_id=approval.approval_id,
                tool_name=raw_name,
                source=source,
                decision=decision,
            )
            await self._broadcast(
                {
                    "type": "copilot.approval_resolved",
                    "approval_id": approval.approval_id,
                    "decision": decision,
                }
            )

        if decision in ("allow_once", "allow_session", "allow_always"):
            return True, decision
        why = (
            "Permission timed out."
            if decision == "timeout"
            else ("Cancelled by user interrupt." if decision == "cancel" else "User denied permission for this action.")
        )
        await self.record_external_action(
            {
                "tool_name": raw_name,
                "source": source,
                "risk": risk,
                "headline": headline,
                "status": "cancelled" if decision == "cancel" else "denied",
                "summary": "Timed out" if decision == "timeout" else ("Cancelled" if decision == "cancel" else "Denied"),
                "detail": why,
            }
        )
        return False, why

    def resolve_approval(self, approval_id: str, decision: str) -> dict[str, Any] | None:
        """Resolve a pending approval (`'allow_once'`, `'allow_session'`, `'allow_always'`, `'deny'`)."""
        clean_dec = str(decision or "").strip().lower()
        if clean_dec not in ("allow_once", "allow_session", "allow_always", "deny"):
            raise ValueError("decision must be allow_once, allow_session, allow_always, or deny")
        pending = self._pending_approvals.get(approval_id)
        if pending is None:
            return None
        if clean_dec == "allow_session" and not pending.high_hazard:
            self.session_allow_tools.add(pending.tool_name)
        elif clean_dec == "allow_always" and not pending.high_hazard:
            cur = set(self.store.config.get("always_allow_tools") or [])
            cur.add(pending.tool_name)
            self.store.update({"always_allow_tools": sorted(cur)})
        if not pending.future.done():
            pending.future.set_result(clean_dec)
        return pending.public()

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        prev_ws = str(self.store.workspace_path())
        prev_cw = bool(self.store.config.get("cowork_enabled", False))
        updated = self.store.update(patch)
        self.memory.workspace_dir = self.store.workspace_path()
        if self._cowork_adapter is not None and (
            not updated.get("enabled")
            or not updated.get("cowork_enabled")
            or str(self.store.workspace_path()) != prev_ws
            or (prev_cw and not updated.get("cowork_enabled"))
        ):
            try:
                asyncio.get_running_loop().create_task(self._close_cowork_adapter())
            except RuntimeError:
                self._cowork_adapter = None
                self._cowork_adapter_key = None
        self._append_audit(
            "config_updated",
            enabled=bool(updated.get("enabled")),
            cowork_enabled=bool(updated.get("cowork_enabled")),
            permission_mode=str(updated.get("permission_mode") or "supervised"),
            workspace=str(updated.get("workspace_display") or ""),
            patched_keys=sorted(str(k) for k in patch.keys()),
        )
        return updated

    def try_resolve_latest_by_voice(
        self,
        utterance: str,
        *,
        allowed_ids: set[str] | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Attempt to resolve the active pending approval from a short spoken/typed confirmation."""
        active = [
            p
            for p in self._pending_approvals.values()
            if not p.future.done() and (allowed_ids is None or p.approval_id in allowed_ids)
        ]
        if not active:
            return False, "", None
        decision = classify_voice_approval(utterance)
        if decision is None:
            return False, "", None
        latest = active[-1]
        if decision == "allow_session" and latest.high_hazard:
            decision = "allow_once"
        resolved = self.resolve_approval(latest.approval_id, decision)
        return True, decision, resolved

    def active_tool_catalog(self) -> dict[str, dict[str, Any]]:
        cfg = self.store.config
        tools: dict[str, dict[str, Any]] = {}
        for t in BUILTIN_TOOL_DEFS:
            if cfg.get(t["group"], True):
                tools[t["fn_name"]] = dict(t)
        for ext in self.mcp_hub.active_tools():
            tools[ext["fn_name"]] = dict(ext)
        return tools

    def check_permission(self, tool_meta: dict[str, Any], arguments: dict[str, Any]) -> tuple[bool, bool, str]:
        """Return `(needs_approval, high_hazard, reason)`."""
        fn_name = tool_meta["fn_name"]
        risk = tool_meta.get("risk") or "write"
        high_hazard, hazard_reason = check_command_hazard(fn_name, arguments)
        if high_hazard:
            return True, True, f"High-impact action ({hazard_reason}) always requires confirmation."

        always_allowed = set(self.store.config.get("always_allow_tools") or [])
        if fn_name in always_allowed or fn_name in self.session_allow_tools:
            return False, False, ""

        mode = str(self.store.config.get("permission_mode") or "supervised")
        if mode == "strict":
            return True, False, "Strict mode asks before every tool."
        if mode == "supervised":
            if risk == "read":
                return False, False, ""
            if fn_name == "workspace_run_command" and is_readonly_workspace_command(arguments):
                return False, False, ""
            return True, False, "Supervised mode asks before edits, commands, or external actions."
        # mode == "autonomous"
        if risk in ("read", "write"):
            return False, False, ""
        # Non-hazardous workspace command in autonomous mode runs freely; external unknown exec tools still ask once
        if fn_name == "workspace_run_command":
            return False, False, ""
        return True, False, "External execution tool requires confirmation."

    async def sync_mcp_servers(self) -> list[dict[str, Any]]:
        enabled_ids = list(self.store.config.get("enabled_mcp_servers") or [])
        return await self.mcp_hub.sync_enabled(enabled_ids)

    async def execute_with_gate(
        self,
        inv: ToolInvocation,
        *,
        entity: str = "",
        cancel_event: asyncio.Event | None = None,
        approval_timeout: float = 90.0,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Gate and execute one tool invocation, broadcasting live compressed HUD cards."""
        eff_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancel_events.add(eff_cancel)
        t_exec0 = time.monotonic()
        perm_mode = str(self.store.config.get("permission_mode") or "supervised")
        try:
            catalog = self.active_tool_catalog()
            meta = catalog.get(inv.name)
            if meta is None:
                err = f"Tool '{inv.name}' is not available or not enabled."
                card = {
                    "id": inv.call_id,
                    "tool_name": inv.name,
                    "source": "unknown",
                    "risk": "read",
                    "headline": f"Unknown tool: {inv.name}",
                    "status": "error",
                    "summary": "Not enabled",
                    "detail": err,
                    "at": time.time(),
                }
                self.recent_actions.appendleft(card)
                self._append_audit(
                    "tool_unknown",
                    call_id=inv.call_id,
                    tool_name=inv.name,
                    permission_mode=perm_mode,
                    arguments=inv.arguments,
                )
                await self._broadcast({"type": "copilot.action", "action": card})
                return False, err, card

            headline, preview, spoken_q = summarize_tool_intent(meta, inv.arguments)
            needs_gate, high_hazard, gate_reason = self.check_permission(meta, inv.arguments)

            if needs_gate:
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[str] = loop.create_future()
                approval = PendingApproval(
                    approval_id=f"apr_{uuid.uuid4().hex[:10]}",
                    tool_name=inv.name,
                    source=str(meta.get("server_name") or meta.get("source") or "copilot"),
                    risk=str(meta.get("risk") or "write"),
                    high_hazard=high_hazard,
                    hazard_reason=gate_reason,
                    headline=headline,
                    preview=preview,
                    spoken_question=spoken_q,
                    arguments=inv.arguments,
                    created_at=time.time(),
                    future=fut,
                )
                self._pending_approvals[approval.approval_id] = approval
                self._append_audit(
                    "approval_requested",
                    approval_id=approval.approval_id,
                    call_id=inv.call_id,
                    tool_name=inv.name,
                    source=approval.source,
                    risk=approval.risk,
                    high_hazard=high_hazard,
                    reason=gate_reason,
                    headline=headline,
                    arguments=inv.arguments,
                )
                await self._broadcast({"type": "copilot.approval_needed", "approval": approval.public()})
                if self._speak_prompt_fn is not None and not eff_cancel.is_set():
                    try:
                        sp = self._speak_prompt_fn(spoken_q)
                        if asyncio.iscoroutine(sp):
                            await sp
                    except Exception:
                        pass

                decision = "deny"
                try:
                    wait_tasks = [asyncio.ensure_future(fut)]
                    cancel_waiter: asyncio.Task[bool] | None = asyncio.ensure_future(eff_cancel.wait())
                    wait_tasks.append(cancel_waiter)
                    done, _ = await asyncio.wait(
                        wait_tasks, timeout=approval_timeout, return_when=asyncio.FIRST_COMPLETED
                    )
                    if cancel_waiter is not None and not cancel_waiter.done():
                        cancel_waiter.cancel()
                    if fut in done:
                        decision = fut.result()
                    elif eff_cancel.is_set():
                        decision = "cancel"
                    else:
                        decision = "timeout"
                finally:
                    self._pending_approvals.pop(approval.approval_id, None)
                    self._append_audit(
                        "approval_resolved",
                        approval_id=approval.approval_id,
                        call_id=inv.call_id,
                        tool_name=inv.name,
                        decision=decision,
                    )
                    await self._broadcast(
                        {
                            "type": "copilot.approval_resolved",
                            "approval_id": approval.approval_id,
                            "decision": decision,
                        }
                    )

                if decision not in ("allow_once", "allow_session", "allow_always"):
                    why = (
                        "Permission timed out."
                        if decision == "timeout"
                        else (
                            "Cancelled by user interrupt."
                            if decision == "cancel"
                            else "User denied permission for this action."
                        )
                    )
                    card = {
                        "id": inv.call_id,
                        "tool_name": inv.name,
                        "source": approval.source,
                        "risk": approval.risk,
                        "headline": headline,
                        "status": "cancelled" if decision == "cancel" else "denied",
                        "summary": "Timed out" if decision == "timeout" else ("Cancelled" if decision == "cancel" else "Denied"),
                        "detail": why,
                        "at": time.time(),
                    }
                    self.recent_actions.appendleft(card)
                    self._append_audit(
                        "tool_denied",
                        call_id=inv.call_id,
                        tool_name=inv.name,
                        source=approval.source,
                        decision=decision,
                        headline=headline,
                        summary=card["summary"],
                        arguments=inv.arguments,
                    )
                    await self._broadcast({"type": "copilot.action", "action": card})
                    return False, why, card

            ws_for_scrub = self.store.workspace_path()
            home_for_scrub = self.memory.home_dir

            def _scrub_hud(val: str, limit: int) -> str:
                return scrub_local_paths(redact_secrets(val), home=home_for_scrub, workspace=ws_for_scrub)[:limit]

            safe_headline = _scrub_hud(headline, 120)
            running_card = {
                "id": inv.call_id,
                "tool_name": inv.name,
                "source": str(meta.get("server_name") or meta.get("source") or "copilot"),
                "risk": str(meta.get("risk") or "read"),
                "headline": safe_headline,
                "status": "running",
                "summary": "Running…",
                "detail": _scrub_hud(preview, 240),
                "at": time.time(),
            }
            self.recent_actions.appendleft(running_card)
            await self._broadcast({"type": "copilot.action", "action": running_card})

            def _replace_recent_card(updated_card: dict[str, Any]) -> None:
                for idx, act in enumerate(self.recent_actions):
                    if act.get("id") == inv.call_id:
                        self.recent_actions[idx] = updated_card
                        return
                self.recent_actions.appendleft(updated_card)

            try:
                if inv.name.startswith("mcp__"):
                    mcp_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(
                        self.mcp_hub.call_namespaced_tool(inv.name, inv.arguments)
                    )
                    self._active_tool_tasks.add(mcp_task)
                    try:
                        mcp_res = await mcp_task
                        ok = bool(mcp_res.get("ok", True))
                        llm_out = _compress_text(mcp_res.get("text") or "")
                        first_ln = next((ln.strip() for ln in llm_out.splitlines() if ln.strip()), "")
                        hud_sum = first_ln[:64] if first_ln else ("Done" if ok else "MCP error")
                    except asyncio.CancelledError:
                        if not eff_cancel.is_set():
                            raise
                        ok = False
                        llm_out = "MCP tool execution stopped by user interrupt."
                        hud_sum = "Stopped"
                    except Exception as exc:
                        ok = False
                        llm_out = f"MCP tool error: {redact_secrets(str(exc))[:260]}"
                        hud_sum = f"Error: {redact_secrets(str(exc))[:56]}"
                    finally:
                        self._active_tool_tasks.discard(mcp_task)
                else:
                    ok, llm_out, hud_sum = await self.builtin.execute(
                        inv.name, inv.arguments, entity=entity, cancel_event=eff_cancel
                    )
            except asyncio.CancelledError:
                # Never leave a zombie "running" HUD card behind on voice barge-in or task cancellation
                if any(a.get("id") == inv.call_id and a.get("status") == "running" for a in self.recent_actions):
                    cancelled_card = {
                        **running_card,
                        "status": "cancelled",
                        "summary": "Stopped",
                        "detail": "Tool execution cancelled by user interrupt.",
                        "at": time.time(),
                    }
                    _replace_recent_card(cancelled_card)
                    self._append_audit(
                        "tool_cancelled",
                        call_id=inv.call_id,
                        tool_name=inv.name,
                        source=cancelled_card["source"],
                        risk=cancelled_card["risk"],
                        permission_mode=perm_mode,
                        gated=needs_gate,
                        status="cancelled",
                        ok=False,
                        headline=safe_headline,
                        summary="Stopped",
                        arguments=inv.arguments,
                        elapsed_ms=round((time.monotonic() - t_exec0) * 1000.0, 1),
                    )
                    try:
                        await self._broadcast({"type": "copilot.action", "action": cancelled_card})
                    except Exception:
                        pass
                raise

            was_cancelled = eff_cancel.is_set() and not ok
            done_card = {
                **running_card,
                "status": "ok" if ok else ("cancelled" if was_cancelled else "error"),
                "summary": "Stopped" if was_cancelled else _scrub_hud(hud_sum, 96),
                "detail": _scrub_hud(llm_out, 1400),
                "at": time.time(),
            }
            _replace_recent_card(done_card)

            self._append_audit(
                "tool_cancelled" if was_cancelled else "tool_executed",
                call_id=inv.call_id,
                tool_name=inv.name,
                source=done_card["source"],
                risk=done_card["risk"],
                permission_mode=perm_mode,
                gated=needs_gate,
                status=done_card["status"],
                ok=ok,
                headline=safe_headline,
                summary=done_card["summary"],
                arguments=inv.arguments,
                elapsed_ms=round((time.monotonic() - t_exec0) * 1000.0, 1),
            )
            await self._broadcast({"type": "copilot.action", "action": done_card})

            if (
                ok
                and inv.name == "workspace_write_file"
                and self.store.config.get("stage_project_diffs", False)
                and not eff_cancel.is_set()
            ):
                try:
                    await self.project_to_stage(done_card, duration_sec=10.0, fade_ms=320)
                except Exception:
                    pass

            return ok, llm_out, done_card
        finally:
            self._active_cancel_events.discard(eff_cancel)

    # ---- LLM Tool Schema Formatting ----------------------------------------------------------

    def _openai_tools_payload(self, catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["fn_name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in catalog.values()
        ]

    def _anthropic_tools_payload(self, catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": t["fn_name"],
                "description": t["description"],
                "input_schema": t["input_schema"],
            }
            for t in catalog.values()
        ]

    def _xml_tool_system_block(self, catalog: dict[str, dict[str, Any]]) -> str:
        """Compact tool-call prompt block that survives MLXThinkerMind's in-process `<tool_call>` filter."""
        compact_defs = []
        for t in catalog.values():
            props = (t["input_schema"].get("properties") or {}) if isinstance(t.get("input_schema"), dict) else {}
            req = set((t["input_schema"].get("required") or []) if isinstance(t.get("input_schema"), dict) else [])
            arg_sig = ", ".join(
                f"{k}{'' if k in req else '?'}: {v.get('type', 'any') if isinstance(v, dict) else 'any'}"
                for k, v in props.items()
            )
            compact_defs.append(f"- {t['fn_name']}({arg_sig}): {t['description']}")
        tools_txt = "\n".join(compact_defs)
        return (
            "Available tools:\n"
            f"{tools_txt}\n\n"
            "IMPORTANT: Whenever you need to call a tool, use `<copilot_call>` tags (NOT `<tool_call>`) in this exact format, and never read the JSON aloud:\n"
            '<copilot_call>{"name": "tool_name", "arguments": {"arg": "value"}}</copilot_call>\n'
            "After receiving `<copilot_response>`, summarize the outcome in 1-3 short spoken sentences."
        )

    # ---- Multi-Step Streaming Turn Loop ------------------------------------------------------

    def supports_direct_orchestration(self, cfg: dict[str, Any]) -> bool:
        kind = str(cfg.get("kind") or "local-glitter").strip().lower()
        return kind in (
            *LOCAL_KINDS,
            *THINKER_KINDS,
            "openai",
            "openai-sse",
            "openai_sse",
            "grok",
            "xai",
            "hermes",
            "openclaw",
            "ollama",
            "vllm",
            "anthropic",
            "claude",
            "claude-api",
            "claude_api",
        )

    async def stream_turn(
        self,
        user_text: str,
        *,
        adapter_cfg: dict[str, Any],
        engine_url: str,
        entity: str = "",
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        audio_wav: bytes | None = None,
        local_hears: bool = False,
        cancel_event: asyncio.Event | None = None,
        record_memory: bool = True,
    ) -> AsyncIterator[BotEvent]:
        """Execute a multi-step Co-Pilot turn with streaming speech, tool permissions, and HUD cards."""
        eff_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancel_events.add(eff_cancel)
        try:
            async for ev in self._stream_turn_inner(
                user_text,
                adapter_cfg=adapter_cfg,
                engine_url=engine_url,
                entity=entity,
                system_hint=system_hint,
                history=history,
                snapshot_b64=snapshot_b64,
                audio_wav=audio_wav,
                local_hears=local_hears,
                cancel_event=eff_cancel,
                record_memory=record_memory,
            ):
                yield ev
        finally:
            self._active_cancel_events.discard(eff_cancel)

    async def _stream_turn_inner(
        self,
        user_text: str,
        *,
        adapter_cfg: dict[str, Any],
        engine_url: str,
        entity: str = "",
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        audio_wav: bytes | None = None,
        local_hears: bool = False,
        cancel_event: asyncio.Event | None = None,
        record_memory: bool = True,
    ) -> AsyncIterator[BotEvent]:
        enabled_mcp = list(self.store.config.get("enabled_mcp_servers") or [])
        if enabled_mcp:
            await self.mcp_hub.ensure_ready(enabled_mcp)

        catalog = self.active_tool_catalog()
        kind = str(adapter_cfg.get("kind") or "local-glitter").strip().lower()
        base_sys = str(adapter_cfg.get("system_prompt") or "")
        # Replace _NO_PAST boilerplate if present so Co-Pilot trusts verified local memory
        base_sys = base_sys.replace(
            "You do not remember earlier calls: what you know about this person is only what is said in this conversation, so never invent shared history.",
            "Use verified local memories and tool outputs accurately; never invent unverified facts.",
        )

        max_steps = max(1, min(12, int(self.store.config.get("max_steps") or 6)))
        max_tokens = max(320, int(adapter_cfg.get("max_tokens") or 320))
        temperature = float(adapter_cfg.get("temperature", 0.6))
        tool_summaries: list[str] = []

        if kind in ("anthropic", "claude", "claude-api", "claude_api"):
            async for ev in self._stream_anthropic_loop(
                user_text=user_text,
                adapter_cfg=adapter_cfg,
                base_sys=base_sys,
                system_hint=system_hint,
                history=history,
                snapshot_b64=snapshot_b64,
                catalog=catalog,
                entity=entity,
                max_steps=max_steps,
                max_tokens=max_tokens,
                cancel_event=cancel_event,
                tool_summaries=tool_summaries,
                record_memory=record_memory,
            ):
                yield ev
            return

        is_local = kind in LOCAL_KINDS
        is_thinker = kind in THINKER_KINDS or (is_local and local_hears)
        use_native_openai_tools = bool(catalog) and not is_local and not is_thinker

        def _clean_for_thinker(val: str) -> str:
            return str(val).replace("<|", "< |") if (is_thinker and not is_local) else str(val)

        local_screen_digest = ""
        if snapshot_b64 and (is_local or is_thinker):
            try:
                local_screen_digest = await perceive_screen_b64(snapshot_b64)
            except Exception:
                local_screen_digest = ""

        sys_parts = [p for p in (base_sys, COPILOT_VOICE_INSTRUCTIONS, system_hint, local_screen_digest) if p]
        if catalog and not use_native_openai_tools:
            sys_parts.append(self._xml_tool_system_block(catalog))
        full_sys = "\n\n".join(sys_parts)

        messages: list[dict[str, Any]] = [{"role": "system", "content": _clean_for_thinker(full_sys)}]
        for turn in (history or [])[-12:]:
            r, c = turn.get("role"), turn.get("content")
            if r in ("user", "assistant") and c:
                messages.append({"role": r, "content": _clean_for_thinker(str(c))})

        # Step 0 user message (supports raw audio_wav for Thinker, snapshot_b64 for vision models, or text)
        attached_vision = False
        if is_thinker and audio_wav:
            wav16 = wav_as_16k_mono(audio_wav)
            audio_part = {
                "type": "input_audio",
                "input_audio": {"data": base64.b64encode(wav16).decode("ascii"), "format": "wav"},
            }
            content_parts: list[dict[str, Any]] = [audio_part]
            if user_text:
                content_parts.append({"type": "text", "text": _clean_for_thinker(user_text)})
            messages.append({"role": "user", "content": content_parts})
        elif snapshot_b64 and not is_thinker and not is_local:
            url = snapshot_b64 if snapshot_b64.startswith("data:") else f"data:image/jpeg;base64,{snapshot_b64}"
            attached_vision = True
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text or "Look at my screen and help me."},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": _clean_for_thinker(user_text)})

        if is_local:
            base_url = engine_url
        elif kind in ("grok", "xai"):
            base_url = str(adapter_cfg.get("base_url") or "https://api.x.ai/v1")
        else:
            base_url = str(adapter_cfg.get("base_url") or "https://api.openai.com/v1")
        endpoint = _openai_chat_endpoint(base_url)
        is_xai = kind in ("grok", "xai") or _is_xai_base_url(base_url)
        raw_model = str(adapter_cfg.get("model") or "").strip()
        if is_local:
            model = raw_model or "default"
        elif is_thinker:
            model = raw_model if raw_model not in ("", "default") else THINKER_MODEL
        elif is_xai:
            model = raw_model if raw_model not in ("", "default") else "grok-3-fast"
        else:
            model = raw_model if raw_model not in ("", "default") else "gpt-4o-mini"

        if is_local:
            api_key = ""
        elif is_thinker:
            api_key = (
                str(adapter_cfg.get("api_key") or "")
                if "api_key" in adapter_cfg
                else os.environ.get("FISH_THINKER_API_KEY", "")
            )
        elif is_xai:
            api_key = _configured_key(adapter_cfg, "XAI_API_KEY", ("GROK_API_KEY",))
        else:
            api_key = _configured_key(adapter_cfg, "OPENAI_API_KEY")
        live_search = bool(adapter_cfg.get("live_search"))

        http = await self._session()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # Allow one extra tool-free synthesis iteration (`max_steps + 1`) if tools executed on step `max_steps - 1`
        for step in range(max_steps + 1):
            if cancel_event and cancel_event.is_set():
                return
            allow_tools_this_step = step < max_steps

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": THINKER_TEMPERATURE if is_thinker else temperature,
                "max_tokens": min(THINKER_MAX_TOKENS, max_tokens + THINKER_THINKING_TOKENS) if is_thinker else max_tokens,
                "stream": True,
            }
            if not is_thinker:
                if live_search and is_xai:
                    payload["search_parameters"] = {"mode": "auto"}
                if allow_tools_this_step and use_native_openai_tools and catalog:
                    payload["tools"] = self._openai_tools_payload(catalog)

            parser = _StreamingTagAndToolParser()
            native_calls_by_idx: dict[int, dict[str, str]] = {}
            step_spoken: list[str] = []

            try:
                resp = await http.post(endpoint, json=payload, headers=headers)
                if resp.status in (400, 422) and attached_vision and step == 0:
                    err_probe = (await resp.text()).lower()
                    await resp.release()
                    vision_rejected = "tools" not in payload or any(
                        kw in err_probe for kw in ("image", "vision", "multimodal", "content", "media")
                    )
                    if vision_rejected:
                        attached_vision = False
                        fb_digest = ""
                        if snapshot_b64:
                            try:
                                fb_digest = await perceive_screen_b64(snapshot_b64)
                            except Exception:
                                fb_digest = ""
                        if fb_digest and fb_digest not in messages[0]["content"]:
                            messages[0]["content"] = messages[0]["content"] + "\n\n" + fb_digest
                        messages[-1] = {"role": "user", "content": user_text or "Help me with my workspace."}
                        resp = await http.post(endpoint, json=payload, headers=headers)
                    else:
                        resp = await http.post(endpoint, json=payload, headers=headers)

                if resp.status in (400, 422) and "tools" in payload:
                    # Endpoint does not support OpenAI function-calling schema; fall back cleanly to XML `<copilot_call>`
                    await resp.release()
                    use_native_openai_tools = False
                    payload.pop("tools", None)
                    messages[0]["content"] = full_sys + "\n\n" + self._xml_tool_system_block(catalog)
                    resp = await http.post(endpoint, json=payload, headers=headers)
                    if resp.status in (400, 422) and attached_vision and step == 0:
                        await resp.release()
                        attached_vision = False
                        messages[-1] = {"role": "user", "content": user_text or "Help me with my workspace."}
                        resp = await http.post(endpoint, json=payload, headers=headers)

                async with resp:
                    if resp.status != 200:
                        err_body = (await resp.text())[:300]
                        yield BotEvent(kind="error", error=f"upstream HTTP {resp.status}: {err_body}")
                        return

                    ctype = (resp.content_type or "").lower()
                    if "event-stream" not in ctype:
                        data = await resp.json()
                        msg = ((data.get("choices") or [{}])[0].get("message") or {})
                        txt = str(msg.get("content") or "")
                        out = parser.push(txt) + parser.flush()
                        if out:
                            step_spoken.append(out)
                            yield BotEvent(kind="text_delta", text=out)
                        for idx, tc in enumerate(msg.get("tool_calls") or []):
                            fn = tc.get("function") or {}
                            native_calls_by_idx[idx] = {
                                "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                                "name": str(fn.get("name") or ""),
                                "arguments": str(fn.get("arguments") or "{}"),
                            }
                    else:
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
                                out = parser.push(content)
                                if out:
                                    step_spoken.append(out)
                                    yield BotEvent(kind="text_delta", text=out)
                            for tc_delta in delta.get("tool_calls") or []:
                                idx = int(tc_delta.get("index") or 0)
                                slot = native_calls_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                if tc_delta.get("id"):
                                    slot["id"] = str(tc_delta["id"])
                                fn_delta = tc_delta.get("function") or {}
                                if fn_delta.get("name"):
                                    slot["name"] += str(fn_delta["name"])
                                if fn_delta.get("arguments"):
                                    slot["arguments"] += str(fn_delta["arguments"])

                        tail = parser.flush()
                        if tail:
                            step_spoken.append(tail)
                            yield BotEvent(kind="text_delta", text=tail)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                yield BotEvent(kind="error", error=str(exc))
                return

            invocations: list[ToolInvocation] = []
            for idx in sorted(native_calls_by_idx.keys()):
                raw_tc = native_calls_by_idx[idx]
                if not raw_tc["name"]:
                    continue
                try:
                    parsed_args = json.loads(raw_tc["arguments"] or "{}")
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}
                invocations.append(
                    ToolInvocation(
                        call_id=raw_tc["id"] or f"call_{uuid.uuid4().hex[:8]}",
                        name=raw_tc["name"],
                        arguments=parsed_args,
                    )
                )
            invocations.extend(parser.tool_calls)

            if not invocations or not allow_tools_this_step:
                break

            if step_spoken and not step_spoken[-1].endswith((" ", "\n")):
                yield BotEvent(kind="text_delta", text=" ")

            if use_native_openai_tools and native_calls_by_idx:
                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(step_spoken) or None,
                        "tool_calls": [
                            {
                                "id": inv.call_id,
                                "type": "function",
                                "function": {"name": inv.name, "arguments": json.dumps(inv.arguments)},
                            }
                            for inv in invocations
                        ],
                    }
                )
                for inv in invocations:
                    if cancel_event and cancel_event.is_set():
                        return
                    ok, llm_out, card = await self.execute_with_gate(
                        inv, entity=entity, cancel_event=cancel_event
                    )
                    tool_summaries.append(f"{card['headline']} ({card['summary']})")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": inv.call_id,
                            "content": llm_out,
                        }
                    )
            else:
                called_repr = "\n".join(
                    f'<copilot_call>{json.dumps({"name": inv.name, "arguments": inv.arguments})}</copilot_call>'
                    for inv in invocations
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": _clean_for_thinker(("".join(step_spoken).strip() + "\n" + called_repr).strip()),
                    }
                )
                resp_blocks: list[str] = []
                for inv in invocations:
                    if cancel_event and cancel_event.is_set():
                        return
                    ok, llm_out, card = await self.execute_with_gate(
                        inv, entity=entity, cancel_event=cancel_event
                    )
                    tool_summaries.append(f"{card['headline']} ({card['summary']})")
                    resp_blocks.append(f'<copilot_response name="{inv.name}" ok="{str(ok).lower()}">\n{llm_out}\n</copilot_response>')
                followup_instruction = (
                    "\n\nIf another tool call is needed to finish the user's request, emit `<copilot_call>...</copilot_call>` now; "
                    "otherwise give a concise 1-3 sentence spoken answer to the user."
                    if step + 1 < max_steps
                    else "\n\nNow give a concise 1-3 sentence spoken answer to the user without calling more tools."
                )
                messages.append(
                    {
                        "role": "user",
                        "content": _clean_for_thinker("\n\n".join(resp_blocks) + followup_instruction),
                    }
                )

        if record_memory and tool_summaries and self.store.config.get("auto_remember", True):
            self.memory.observe_turn(user_text, entity=entity, tool_summaries=tool_summaries)

        yield BotEvent(kind="turn_end", meta={"tool_summaries": tool_summaries})

    @staticmethod
    def _anthropic_spoken_reply_settings(model: str, max_tokens: int) -> dict[str, Any]:
        if not model.startswith("claude-"):
            return {}
        if model.startswith(("claude-fable", "claude-mythos", "claude-opus-5-5")):
            return {"output_config": {"effort": "low"}, "max_tokens": max_tokens + 1024}
        if model.startswith("claude-sonnet-5-5"):
            return {"thinking": {"type": "between_tools"}}
        return {"thinking": {"type": "disabled"}}

    async def _stream_anthropic_loop(
        self,
        *,
        user_text: str,
        adapter_cfg: dict[str, Any],
        base_sys: str,
        system_hint: str,
        history: list[dict[str, str]] | None,
        snapshot_b64: str | None,
        catalog: dict[str, dict[str, Any]],
        entity: str,
        max_steps: int,
        max_tokens: int,
        cancel_event: asyncio.Event | None,
        tool_summaries: list[str],
        record_memory: bool = True,
    ) -> AsyncIterator[BotEvent]:
        api_key = _configured_key(adapter_cfg, "ANTHROPIC_API_KEY")
        if not api_key:
            yield BotEvent(kind="error", error="ANTHROPIC_API_KEY is empty")
            return
        base_url = str(adapter_cfg.get("base_url") or "https://api.anthropic.com").rstrip("/")
        raw_model = str(adapter_cfg.get("model") or "").strip()
        model = raw_model if raw_model not in ("", "default") else "claude-haiku-5-5"
        sys_text = "\n\n".join(p for p in (base_sys, COPILOT_VOICE_INSTRUCTIONS, system_hint) if p)

        msgs: list[dict[str, Any]] = []
        for turn in (history or [])[-12:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                msgs.append({"role": turn["role"], "content": str(turn["content"])})
        if snapshot_b64:
            raw_b64 = snapshot_b64.split(",", 1)[1] if "," in snapshot_b64 else snapshot_b64
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": raw_b64}},
                        {"type": "text", "text": user_text or "Look at my screen and help me."},
                    ],
                }
            )
        else:
            msgs.append({"role": "user", "content": user_text})

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        http = await self._session()
        use_thinking_opts = True

        for step in range(max_steps + 1):
            if cancel_event and cancel_event.is_set():
                return
            allow_tools_this_step = step < max_steps
            payload: dict[str, Any] = {
                "model": model,
                "system": sys_text,
                "max_tokens": max_tokens,
                "messages": msgs,
                "stream": True,
                **(self._anthropic_spoken_reply_settings(model, max_tokens) if use_thinking_opts else {}),
            }
            if allow_tools_this_step and catalog:
                payload["tools"] = self._anthropic_tools_payload(catalog)

            parser = _StreamingTagAndToolParser()
            step_spoken: list[str] = []
            tool_blocks: list[dict[str, Any]] = []
            cur_tool: dict[str, Any] | None = None

            try:
                resp = await http.post(f"{base_url}/v1/messages", json=payload, headers=headers)
                if resp.status == 400 and use_thinking_opts and ("thinking" in payload or "output_config" in payload):
                    await resp.release()
                    use_thinking_opts = False
                    payload.pop("thinking", None)
                    payload.pop("output_config", None)
                    payload["max_tokens"] = max_tokens
                    resp = await http.post(f"{base_url}/v1/messages", json=payload, headers=headers)
                async with resp:
                    if resp.status != 200:
                        err_body = (await resp.text())[:300]
                        yield BotEvent(kind="error", error=f"Anthropic HTTP {resp.status}: {err_body}")
                        return
                    async for raw_line in resp.content:
                        if cancel_event and cancel_event.is_set():
                            return
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            evt = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        etype = evt.get("type")
                        if etype == "content_block_start":
                            cb = evt.get("content_block") or {}
                            if cb.get("type") == "tool_use":
                                cur_tool = {
                                    "id": str(cb.get("id") or f"toolu_{uuid.uuid4().hex[:8]}"),
                                    "name": str(cb.get("name") or ""),
                                    "json_buf": "",
                                    "initial_input": cb.get("input") if isinstance(cb.get("input"), dict) else {},
                                }
                        elif etype == "content_block_delta":
                            delta = evt.get("delta") or {}
                            dtype = delta.get("type")
                            if dtype == "text_delta" and delta.get("text"):
                                out = parser.push(str(delta["text"]))
                                if out:
                                    step_spoken.append(out)
                                    yield BotEvent(kind="text_delta", text=out)
                            elif dtype == "input_json_delta" and cur_tool is not None:
                                cur_tool["json_buf"] += str(delta.get("partial_json") or "")
                        elif etype == "content_block_stop":
                            if cur_tool is not None:
                                tool_blocks.append(cur_tool)
                                cur_tool = None
                    tail = parser.flush()
                    if tail:
                        step_spoken.append(tail)
                        yield BotEvent(kind="text_delta", text=tail)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                yield BotEvent(kind="error", error=str(exc))
                return

            invocations: list[ToolInvocation] = []
            for tb in tool_blocks:
                args = tb["initial_input"]
                if tb["json_buf"].strip():
                    try:
                        parsed = json.loads(tb["json_buf"])
                        if isinstance(parsed, dict):
                            args = parsed
                    except json.JSONDecodeError:
                        pass
                if tb["name"]:
                    invocations.append(ToolInvocation(call_id=tb["id"], name=tb["name"], arguments=args))
            invocations.extend(parser.tool_calls)

            if not invocations or not allow_tools_this_step:
                break

            if step_spoken and not step_spoken[-1].endswith((" ", "\n")):
                yield BotEvent(kind="text_delta", text=" ")

            assistant_blocks: list[dict[str, Any]] = []
            if "".join(step_spoken).strip():
                assistant_blocks.append({"type": "text", "text": "".join(step_spoken)})
            for inv in invocations:
                assistant_blocks.append(
                    {"type": "tool_use", "id": inv.call_id, "name": inv.name, "input": inv.arguments}
                )
            msgs.append({"role": "assistant", "content": assistant_blocks})

            result_blocks: list[dict[str, Any]] = []
            for inv in invocations:
                if cancel_event and cancel_event.is_set():
                    return
                ok, llm_out, card = await self.execute_with_gate(inv, entity=entity, cancel_event=cancel_event)
                tool_summaries.append(f"{card['headline']} ({card['summary']})")
                result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": inv.call_id,
                        "content": llm_out,
                        "is_error": not ok,
                    }
                )
            msgs.append({"role": "user", "content": result_blocks})

        if record_memory and tool_summaries and self.store.config.get("auto_remember", True):
            self.memory.observe_turn(user_text, entity=entity, tool_summaries=tool_summaries)

        yield BotEvent(kind="turn_end", meta={"tool_summaries": tool_summaries})

    def status_snapshot(self, *, local_mlx_info: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = self.store.public()
        enabled_mcp = list(self.store.config.get("enabled_mcp_servers") or [])
        servers = self.mcp_hub.public_servers(enabled_ids=enabled_mcp)
        catalog = self.active_tool_catalog()
        screen = self._screen_status_fn() if self._screen_status_fn else {}
        mlx = local_mlx_info or {}
        if not mlx:
            try:
                from engine_mlx import detect_apple_silicon

                mlx = detect_apple_silicon()
            except Exception:
                mlx = {}
        return {
            "ok": True,
            "config": cfg,
            "environment": {
                "platform": sys.platform,
                "machine": py_platform.machine(),
                "apple_silicon": bool(
                    mlx.get("apple_silicon")
                    or mlx.get("metal_available")
                    or (sys.platform == "darwin" and py_platform.machine() == "arm64")
                ),
                "metal_available": bool(mlx.get("metal_available")),
                "chip": mlx.get("chip", ""),
                "memory_gb": mlx.get("memory_gb", 0),
                "screen_active": bool(screen.get("screen_active")),
                "camera_active": bool(screen.get("camera_active")),
                "cowork": self.cowork_environment_info(),
            },
            "tools": [
                {
                    "name": t["fn_name"],
                    "source": t.get("server_name") or t.get("source") or "builtin",
                    "risk": t.get("risk") or "write",
                    "description": t.get("description") or "",
                }
                for t in catalog.values()
            ],
            "tool_count": len(catalog),
            "mcp_servers": servers,
            "memory": self.memory.stats(),
            "memory_sources": self.memory.discover_sources(workspace_dir=self.store.workspace_path()),
            "pending_approvals": self.pending_approvals_public(),
            "session_allow_tools": sorted(self.session_allow_tools),
            "recent_actions": list(self.recent_actions)[:15],
        }


COPILOT_RUNTIME_KEY: Any = (
    web.AppKey("copilot_runtime", CopilotRuntime) if hasattr(web, "AppKey") else "copilot_runtime"
)


def mount_copilot_routes(
    app: web.Application,
    *,
    copilot: CopilotRuntime,
    bridge: Any = None,
    repo_root: Path | None = None,
) -> CopilotRuntime:
    app[COPILOT_RUNTIME_KEY] = copilot
    if bridge is not None:
        bridge.copilot = copilot
        if copilot._stop_turn_fn is None:
            copilot._stop_turn_fn = lambda reason="emergency_stop": bridge.barge_in(reason=reason)
        if copilot._overlay_fn is None:
            async def _bridge_overlay(png_bytes: bytes, caption: str, duration_sec: float, fade_ms: int) -> None:
                hub = getattr(bridge, "hub", None)
                if hub is not None and hasattr(hub, "set_overlay"):
                    from gateway.webrtc_gateway import decode_overlay_image

                    rgb, jpg = await asyncio.get_running_loop().run_in_executor(
                        None, decode_overlay_image, png_bytes, "contain"
                    )
                    hub.set_overlay(rgb, jpg, caption=caption, fade_ms=fade_ms, duration_sec=duration_sec)
                else:
                    http = await bridge._session()
                    await http.post(
                        f"{bridge.engine_url}/v1/live/overlay",
                        json={
                            "image_b64": base64.b64encode(png_bytes).decode("ascii"),
                            "caption": caption,
                            "duration_sec": duration_sec,
                            "fade_ms": fade_ms,
                            "fit": "contain",
                        },
                    )

            copilot._overlay_fn = _bridge_overlay
        if copilot._clear_overlay_fn is None:
            async def _bridge_clear_overlay(fade_ms: int = 320) -> None:
                hub = getattr(bridge, "hub", None)
                if hub is not None and hasattr(hub, "clear_overlay"):
                    hub.clear_overlay(fade_ms=fade_ms)
                else:
                    http = await bridge._session()
                    await http.post(f"{bridge.engine_url}/v1/live/overlay/clear", json={"fade_ms": fade_ms})

            copilot._clear_overlay_fn = _bridge_clear_overlay

    async def _on_startup(_app: web.Application) -> None:
        if copilot.store.config.get("enabled_mcp_servers"):
            await copilot.sync_mcp_servers()

    async def _on_cleanup(_app: web.Application) -> None:
        await copilot.close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    async def get_status(_req: web.Request) -> web.Response:
        return web.json_response(copilot.status_snapshot())

    async def get_config(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "config": copilot.store.public()})

    async def post_config(req: web.Request) -> web.Response:
        try:
            patch = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(patch, dict):
            return web.json_response({"ok": False, "error": "config must be an object"}, status=400)
        try:
            updated = copilot.update_config(patch)
            if "enabled_mcp_servers" in patch:
                await copilot.sync_mcp_servers()
            if patch.get("clear_session_allows"):
                copilot.session_allow_tools.clear()
            await copilot._broadcast({"type": "copilot.config", "config": updated})
            return web.json_response({"ok": True, "config": updated, "status": copilot.status_snapshot()})
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def get_mcp_servers(_req: web.Request) -> web.Response:
        copilot.mcp_hub.discover()
        enabled_ids = list(copilot.store.config.get("enabled_mcp_servers") or [])
        return web.json_response({"ok": True, "servers": copilot.mcp_hub.public_servers(enabled_ids=enabled_ids)})

    async def post_mcp_refresh(_req: web.Request) -> web.Response:
        servers = await copilot.sync_mcp_servers()
        return web.json_response({"ok": True, "servers": servers, "tool_count": len(copilot.active_tool_catalog())})

    async def post_mcp_install(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        targets = body.get("targets") if isinstance(body.get("targets"), list) else ["all"]
        sparklive_url = str(body.get("url") or f"{req.scheme}://{req.host}")
        entity = str(body.get("entity") or "")
        try:
            res = configure_mcp(
                targets=[str(t) for t in targets],
                repo_root=repo_root or Path(__file__).resolve().parent.parent,
                sparklive_url=sparklive_url,
                entity=entity,
            )
            return web.json_response({"ok": True, "targets": res.get("targets", [])})
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def get_approvals(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "approvals": copilot.pending_approvals_public()})

    async def post_approval_decision(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        aid = req.match_info["approval_id"]
        try:
            resolved = copilot.resolve_approval(aid, str(body.get("decision") or ""))
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        if resolved is None:
            return web.json_response({"ok": False, "error": "approval not found or already resolved"}, status=404)
        return web.json_response({"ok": True, "approval": resolved})

    async def post_setup(req: web.Request) -> web.Response:
        """One-shot completion of Avatar-Led Assisted Co-Pilot Setup."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)

        cfg_patch: dict[str, Any] = {
            "enabled": bool(body.get("enabled", True)),
            "setup_completed": True,
        }
        for key in (
            "permission_mode",
            "workspace_dir",
            "enabled_mcp_servers",
            "builtin_workspace",
            "builtin_shell",
            "builtin_desktop",
            "builtin_memory",
            "auto_remember",
            "stage_project_diffs",
            "cowork_enabled",
        ):
            if key in body:
                cfg_patch[key] = body[key]

        try:
            copilot.update_config(cfg_patch)
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        import_result: dict[str, Any] | None = None
        import_sources = body.get("import_memory_sources")
        if isinstance(import_sources, list) and import_sources:
            try:
                import_result = copilot.memory.import_sources(
                    [str(s) for s in import_sources],
                    workspace_dir=copilot.store.workspace_path(),
                )
            except ValueError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

        mcp_install_result: dict[str, Any] | None = None
        if body.get("register_sparklive_mcp"):
            targets = body.get("mcp_install_targets")
            tlist = [str(t) for t in targets] if isinstance(targets, list) and targets else ["all"]
            try:
                res = configure_mcp(
                    targets=tlist,
                    repo_root=repo_root or Path(__file__).resolve().parent.parent,
                    sparklive_url=str(body.get("url") or f"{req.scheme}://{req.host}"),
                    entity=str(body.get("entity") or ""),
                )
                mcp_install_result = {"targets": res.get("targets", [])}
            except Exception as exc:
                mcp_install_result = {"error": str(exc)}

        await copilot.sync_mcp_servers()
        await copilot._broadcast({"type": "copilot.config", "config": copilot.store.public()})
        return web.json_response(
            {
                "ok": True,
                "import_result": import_result,
                "mcp_install_result": mcp_install_result,
                "status": copilot.status_snapshot(),
            }
        )

    async def post_stop(req: web.Request) -> web.Response:
        body: dict[str, Any] = {}
        if req.can_read_body:
            try:
                raw = await req.read()
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        reason = str(body.get("reason") or "user_emergency_stop").strip() or "user_emergency_stop"
        res = await copilot.emergency_stop(reason=reason)
        return web.json_response(res)

    async def get_audit(req: web.Request) -> web.Response:
        try:
            limit = int(req.query.get("limit") or 50)
        except ValueError:
            limit = 50
        return web.json_response({"ok": True, "entries": copilot.read_audit_log(limit=limit)})

    async def post_stage(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        if body.get("clear"):
            res = await copilot.clear_stage_overlay(fade_ms=int(body.get("fade_ms", 320) or 320))
            return web.json_response(res)
        dur = float(body.get("duration_sec", 12.0) or 12.0)
        fade = int(body.get("fade_ms", 320) or 320)
        action_id = str(body.get("action_id") or "").strip()
        try:
            if action_id:
                res = await copilot.project_to_stage(action_id, duration_sec=dur, fade_ms=fade)
            else:
                card_spec = {
                    "id": str(body.get("id") or ""),
                    "headline": str(body.get("headline") or "Co-Pilot Stage View"),
                    "summary": str(body.get("summary") or ""),
                    "detail": str(body.get("detail") or ""),
                    "source": str(body.get("source") or "copilot"),
                    "status": str(body.get("status") or "ok"),
                }
                res = await copilot.project_to_stage(card_spec, duration_sec=dur, fade_ms=fade)
            return web.json_response(res)
        except KeyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    app.router.add_get("/v1/copilot/status", get_status)
    app.router.add_get("/v1/copilot/config", get_config)
    app.router.add_post("/v1/copilot/config", post_config)
    app.router.add_post("/v1/copilot/stop", post_stop)
    app.router.add_get("/v1/copilot/audit", get_audit)
    app.router.add_post("/v1/copilot/stage", post_stage)
    app.router.add_get("/v1/copilot/mcp/servers", get_mcp_servers)
    app.router.add_post("/v1/copilot/mcp/refresh", post_mcp_refresh)
    app.router.add_post("/v1/copilot/mcp/install", post_mcp_install)
    app.router.add_get("/v1/copilot/approvals", get_approvals)
    app.router.add_post("/v1/copilot/approvals/{approval_id}", post_approval_decision)
    app.router.add_post("/v1/copilot/setup", post_setup)
    return copilot


__all__ = [
    "BUILTIN_TOOL_DEFS",
    "COPILOT_RUNTIME_KEY",
    "CopilotRuntime",
    "CopilotStore",
    "PERMISSION_MODES",
    "PendingApproval",
    "ToolInvocation",
    "check_command_hazard",
    "classify_voice_approval",
    "is_readonly_git_command",
    "is_readonly_workspace_command",
    "mount_copilot_routes",
    "render_action_overlay_png",
    "summarize_tool_intent",
]
