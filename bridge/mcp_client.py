# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency External MCP Discovery & Client Hub for SparkLive Co-Pilot.

Discovers MCP tool servers already configured in Claude Desktop, Google Antigravity
(including installed Antigravity plugins), Claude Code, OpenAI Codex (`~/.codex/config.toml`),
and Cursor, and connects to user-enabled servers over stdio (or streamable HTTP) JSON-RPC 2.0
so any voice/video model (including Local Apple Silicon MLX) can invoke external tools under
SparkLive's human-in-the-loop Permission Gate.

Security & reliability invariants:
  - Never connects to SparkLive's own `mcp_server.py` (prevents recursive self-invocation)
  - Never exposes `env`, `headers`, or secret CLI arguments in public status responses
  - Drains child `stderr` continuously so verbose MCP servers never deadlock on OS pipe buffers
  - Classifies unknown/mutating MCP tools as `"write"` or `"exec"` so `supervised` mode always asks first
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import sys
try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]
from typing import Any
import urllib.error
import urllib.request

from .mcp_installer import SERVER_KEY, default_target_config_paths
from .memory import redact_secrets, scrub_local_paths

_EXEC_NAME_RE = re.compile(
    r"(?:^|[_\-.])(exec|execute|run|shell|bash|zsh|terminal|cmd|command|delete|remove|drop|destroy|kill|deploy|push|sudo|eval)(?:$|[_\-.])",
    re.IGNORECASE,
)
_WRITE_VERB_RE = re.compile(
    r"(?:^|[_\-.])(create|update|write|edit|patch|modify|set|post|put|send|New|add|insert|commit|merge|apply|install|uninstall|move|rename|copy|upload|trigger|start|stop|restart|close|archive)(?:$|[_\-.])",
    re.IGNORECASE,
)
_READ_PREFIX_RE = re.compile(
    r"^(list|get|read|search|find|query|inspect|describe|show|view|count|check|status|ping|whoami|lookup|resolve)(?:$|[_\-.]|[A-Z])"
)


def classify_mcp_tool_risk(tool: dict[str, Any]) -> str:
    """Classify an MCP tool schema into `'read'`, `'write'`, or `'exec'`."""
    name = str(tool.get("name") or "").strip()
    annotations = tool.get("annotations") if isinstance(tool.get("annotations"), dict) else {}
    if annotations.get("destructiveHint") is True:
        return "exec"
    if _EXEC_NAME_RE.search(name):
        return "exec"
    if annotations.get("readOnlyHint") is True and not _WRITE_VERB_RE.search(name):
        return "read"
    if _READ_PREFIX_RE.search(name) and not _WRITE_VERB_RE.search(name):
        return "read"
    return "write"


def _slug(value: str, max_len: int = 24) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "").strip()).strip("_").lower()
    return (s or "srv")[:max_len]


def make_namespaced_tool_name(server_id: str, tool_name: str) -> str:
    """Create an OpenAI/Anthropic-valid function name (`<= 64` chars, `[a-zA-Z0-9_-]+`)."""
    s_part = _slug(server_id, max_len=20)
    t_part = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(tool_name or "").strip()).strip("_") or "tool"
    combined = f"mcp__{s_part}__{t_part}"
    if len(combined) <= 64:
        return combined
    digest = hashlib.sha1(f"{server_id}:{tool_name}".encode("utf-8")).hexdigest()[:6]
    keep = 64 - len(f"mcp__{s_part}__") - 7
    return f"mcp__{s_part}__{t_part[:max(8, keep)]}_{digest}"


def _is_self_sparklive_entry(name: str, cfg: dict[str, Any]) -> bool:
    if str(name or "").strip().lower() == SERVER_KEY:
        return True
    cmd = str(cfg.get("command") or "")
    args = [str(a) for a in (cfg.get("args") or []) if a is not None]
    joined = " ".join([cmd, *args]).lower()
    if "mcp_server.py" in joined:
        return True
    if "sparklive" in joined and "mcp" in args:
        return True
    return False


def discover_external_mcp_servers(
    *,
    home: Path | None = None,
    platform: str | None = None,
    extra_servers: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Discover external MCP server definitions across Claude Desktop, Antigravity (+ plugins), Claude Code, Codex, and Cursor.

    Returns internal configs keyed by `server_id`. Caller must use `public_servers()` before
    exposing to HTTP clients so secrets stay private.
    """
    base_home = Path(home).expanduser() if home is not None else Path.home()
    paths = default_target_config_paths(home=base_home, platform=platform)
    source_files: list[tuple[str, Path]] = [
        ("claude-desktop", paths["claude-desktop"]),
        ("antigravity", paths["antigravity"]),
        ("antigravity", base_home / ".gemini" / "antigravity" / "mcp_config.json"),
        ("antigravity", base_home / ".gemini" / "settings.json"),
    ]
    plugins_dir = base_home / ".gemini" / "config" / "plugins"
    plugin_roots: set[Path] = set()
    if plugins_dir.is_dir():
        try:
            for pdir in sorted(plugins_dir.iterdir()):
                if not pdir.is_dir() or pdir.name.startswith("."):
                    continue
                for fname in ("mcp_config.json", "mcp.json", ".mcp.json"):
                    cand = pdir / fname
                    if cand.is_file():
                        source_files.append(("antigravity", cand))
                        plugin_roots.add(pdir)
        except OSError:
            pass
    source_files.extend(
        [
            ("claude-code", paths["claude-code"]),
            ("cursor", base_home / ".cursor" / "mcp.json"),
        ]
    )

    found: dict[str, dict[str, Any]] = {}

    def _expand_plugin_vars(val: str, plugin_dir: Path | None) -> str:
        if not val or plugin_dir is None:
            return val
        pstr = str(plugin_dir)
        for token in ("${CLAUDE_PLUGIN_ROOT}", "${GEMINI_PLUGIN_ROOT}", "${extensionPath}"):
            val = val.replace(token, pstr)
        return val

    def _register(raw_name: str, entry: Any, source: str, *, plugin_dir: Path | None = None) -> None:
        if not isinstance(entry, dict):
            return
        if entry.get("disabled") is True or entry.get("enabled") is False:
            return
        if _is_self_sparklive_entry(raw_name, entry):
            return
        cmd = _expand_plugin_vars(str(entry.get("command") or "").strip(), plugin_dir)
        url = str(entry.get("url") or entry.get("serverUrl") or entry.get("httpUrl") or "").strip()
        if not cmd and not url:
            return
        server_id = re.sub(r"[^a-zA-Z0-9_\-]+", "-", str(raw_name or "").strip().lower()).strip("-")
        if not server_id:
            return
        if server_id in found:
            # Record additional source where same server appears
            sources = found[server_id].setdefault("sources", [found[server_id]["source"]])
            if source not in sources:
                sources.append(source)
            return
        args = (
            [_expand_plugin_vars(str(a), plugin_dir) for a in entry.get("args", [])]
            if isinstance(entry.get("args"), list)
            else []
        )
        env = (
            {str(k): _expand_plugin_vars(str(v), plugin_dir) for k, v in entry["env"].items() if v is not None}
            if isinstance(entry.get("env"), dict)
            else {}
        )
        raw_headers = entry.get("headers") if isinstance(entry.get("headers"), dict) else entry.get("http_headers")
        headers = (
            {str(k): str(v) for k, v in raw_headers.items() if v is not None}
            if isinstance(raw_headers, dict)
            else {}
        )
        env_headers = entry.get("env_http_headers")
        if isinstance(env_headers, dict):
            for hdr_name, env_var in env_headers.items():
                env_key = str(env_var or "").strip()
                if hdr_name and env_key and str(hdr_name) not in headers and os.environ.get(env_key):
                    headers[str(hdr_name)] = os.environ[env_key]
        bearer_env = str(entry.get("bearer_token_env_var") or "").strip()
        if bearer_env and "Authorization" not in headers and os.environ.get(bearer_env):
            headers["Authorization"] = f"Bearer {os.environ[bearer_env]}"
        cwd = _expand_plugin_vars(str(entry.get("cwd") or "").strip(), plugin_dir)
        transport = "stdio" if cmd else "http"
        raw_label = Path(cmd).name if cmd else re.sub(r"://[^/@]+@", "://", url.split("?", 1)[0])[:60]
        cmd_label = scrub_local_paths(redact_secrets(raw_label), home=base_home)
        found[server_id] = {
            "id": server_id,
            "name": str(raw_name).strip(),
            "source": source,
            "sources": [source],
            "transport": transport,
            "command": cmd,
            "args": args,
            "env": env,
            "url": url,
            "headers": headers,
            "cwd": cwd,
            "command_label": cmd_label,
        }

    for source, cfg_path in source_files:
        try:
            if not cfg_path.is_file():
                continue
            raw = cfg_path.read_text(encoding="utf-8-sig")
            if not raw.strip():
                continue
            doc = json.loads(raw)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        p_root = cfg_path.parent if cfg_path.parent in plugin_roots else None
        top_servers = doc.get("mcpServers") if isinstance(doc.get("mcpServers"), dict) else doc.get("servers")
        if isinstance(top_servers, dict):
            for name, entry in top_servers.items():
                _register(str(name), entry, source, plugin_dir=p_root)
        # Claude Code can also store per-project mcpServers inside `projects[path].mcpServers`
        if source == "claude-code" and isinstance(doc.get("projects"), dict):
            for proj_cfg in doc["projects"].values():
                if isinstance(proj_cfg, dict) and isinstance(proj_cfg.get("mcpServers"), dict):
                    for name, entry in proj_cfg["mcpServers"].items():
                        _register(str(name), entry, source)

    # Codex TOML config (`~/.codex/config.toml` `[mcp_servers.*]`)
    codex_toml = base_home / ".codex" / "config.toml"
    if tomllib is not None and codex_toml.is_file():
        try:
            raw_toml = codex_toml.read_text(encoding="utf-8-sig")
            if raw_toml.strip():
                toml_doc = tomllib.loads(raw_toml)
                if isinstance(toml_doc, dict):
                    for key in ("mcp_servers", "mcpServers"):
                        tbl = toml_doc.get(key)
                        if isinstance(tbl, dict):
                            for name, entry in tbl.items():
                                _register(str(name), entry, "codex")
                    if isinstance(toml_doc.get("projects"), dict):
                        for proj_cfg in toml_doc["projects"].values():
                            if isinstance(proj_cfg, dict):
                                for key in ("mcp_servers", "mcpServers"):
                                    if isinstance(proj_cfg.get(key), dict):
                                        for name, entry in proj_cfg[key].items():
                                            _register(str(name), entry, "codex")
        except (OSError, ValueError):
            pass

    if isinstance(extra_servers, dict):
        for name, entry in extra_servers.items():
            _register(str(name), entry, "custom")

    return found


class StdioMCPClient:
    """Async JSON-RPC 2.0 stdio client for external MCP servers (newline-delimited & Content-Length)."""

    def __init__(self, server_cfg: dict[str, Any]) -> None:
        self.cfg = dict(server_cfg)
        self.server_id = str(server_cfg["id"])
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=25)
        self._use_content_length = False
        self._initialized = False
        self.tools: list[dict[str, Any]] = []
        self.server_info: dict[str, Any] = {}
        self.last_error: str = ""

    @property
    def connected(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def stderr_summary(self) -> str:
        return redact_secrets("\n".join(self._stderr_tail)).strip()[-500:]

    async def connect(self, *, timeout: float = 15.0) -> list[dict[str, Any]]:
        async with self._connect_lock:
            if self.connected and self._initialized:
                return self.tools
            await self._cleanup_unlocked()
            cmd = str(self.cfg.get("command") or "").strip()
            args = [str(a) for a in (self.cfg.get("args") or [])]
            if not cmd:
                raise RuntimeError(f"MCP server '{self.server_id}' has no stdio command")
            merged_env = os.environ.copy()
            for k, v in (self.cfg.get("env") or {}).items():
                merged_env[str(k)] = str(v)
            cwd = str(self.cfg.get("cwd") or "").strip() or None
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    cmd,
                    *args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=merged_env,
                    cwd=cwd,
                    limit=16 * 1024 * 1024,
                )
            except OSError as exc:
                self.last_error = redact_secrets(f"Failed to launch '{Path(cmd).name}': {exc}")
                raise RuntimeError(self.last_error) from exc

            self._stderr_tail.clear()
            self._reader_task = asyncio.create_task(self._stdout_loop())
            self._stderr_task = asyncio.create_task(self._stderr_loop())

            try:
                init_res = await self._request(
                    "initialize",
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "sparklive-copilot", "version": "0.5.0"},
                    },
                    timeout=timeout,
                )
                self.server_info = init_res.get("serverInfo") if isinstance(init_res, dict) else {}
                await self._notify("notifications/initialized", {})
                tools_res = await self._request("tools/list", {}, timeout=timeout)
                raw_tools = tools_res.get("tools") if isinstance(tools_res, dict) else []
                self.tools = [t for t in (raw_tools or []) if isinstance(t, dict) and t.get("name")]
                self._initialized = True
                self.last_error = ""
                return self.tools
            except Exception as exc:
                err_tail = self.stderr_summary()
                detail = f"{exc}" + (f" ({err_tail})" if err_tail and err_tail not in str(exc) else "")
                self.last_error = redact_secrets(detail)[:400]
                await self._cleanup_unlocked()
                raise RuntimeError(self.last_error) from exc

    async def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                txt = line.decode("utf-8", errors="replace").rstrip()
                if txt:
                    self._stderr_tail.append(txt[:240])
        except Exception:
            pass

    async def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        reader = proc.stdout
        try:
            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith(b"content-length:"):
                    self._use_content_length = True
                    try:
                        length = int(stripped.split(b":", 1)[1].strip())
                    except ValueError:
                        continue
                    while True:
                        hdr = await reader.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    body = await reader.readexactly(length)
                    payload_str = body.decode("utf-8", errors="replace")
                else:
                    payload_str = stripped.decode("utf-8", errors="replace")

                try:
                    msg = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and msg["id"] is not None:
                    try:
                        rid = int(msg["id"])
                    except (TypeError, ValueError):
                        continue
                    fut = self._pending.pop(rid, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except (asyncio.IncompleteReadError, asyncio.CancelledError):
            pass
        except Exception as exc:
            self.last_error = redact_secrets(str(exc))[:300]
        finally:
            err_msg = self.stderr_summary() or "MCP server closed stdout"
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError(err_msg))
            self._pending.clear()

    async def _write_message(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise RuntimeError(f"MCP server '{self.server_id}' is not running")
        encoded = json.dumps(payload).encode("utf-8")
        async with self._write_lock:
            if self._use_content_length:
                header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
                proc.stdin.write(header + encoded)
            else:
                proc.stdin.write(encoded + b"\n")
            await proc.stdin.drain()

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write_message({"jsonrpc": "2.0", "method": method, "params": params})

    async def _request(self, method: str, params: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
        rid = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[rid] = fut
        try:
            await self._write_message({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            resp = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            raise RuntimeError(f"MCP '{self.server_id}' timed out on {method} after {timeout:.0f}s") from None
        except Exception:
            self._pending.pop(rid, None)
            raise
        if "error" in resp and resp["error"]:
            err = resp["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"MCP '{self.server_id}' error on {method}: {msg}")
        result = resp.get("result")
        return result if isinstance(result, dict) else {}

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 35.0,
    ) -> dict[str, Any]:
        if not self.connected:
            await self.connect()
        res = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout=timeout,
        )
        return _normalize_mcp_call_result(res)

    async def close(self) -> None:
        async with self._connect_lock:
            await self._cleanup_unlocked()

    async def _cleanup_unlocked(self) -> None:
        self._initialized = False
        self._use_content_length = False
        proc, self._proc = self._proc, None
        rtask, self._reader_task = self._reader_task, None
        etask, self._stderr_task = self._stderr_task, None
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError("MCP client closed"))
        self._pending.clear()
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except Exception:
                        pass
        for t in (rtask, etask):
            if t is not None and not t.done():
                t.cancel()


class HttpMCPClient:
    """Minimal streamable HTTP JSON-RPC 2.0 MCP client for URL-configured MCP servers."""

    def __init__(self, server_cfg: dict[str, Any]) -> None:
        self.cfg = dict(server_cfg)
        self.server_id = str(server_cfg["id"])
        self._next_id = 1
        self._session_id: str = ""
        self.connected = False
        self.tools: list[dict[str, Any]] = []
        self.server_info: dict[str, Any] = {}
        self.last_error: str = ""

    def _rpc_sync(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        url = str(self.cfg.get("url") or "").strip()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(self.cfg.get("headers") or {}),
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self._session_id = str(sid).strip()
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            raw = resp.read().decode("utf-8", errors="replace")
            if "event-stream" in ctype:
                for line in raw.splitlines():
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk and chunk != "[DONE]":
                            return json.loads(chunk)
                return {}
            return json.loads(raw) if raw.strip() else {}

    async def connect(self, *, timeout: float = 12.0) -> list[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        self._session_id = ""
        try:
            rid = self._next_id
            self._next_id += 1
            init_resp = await loop.run_in_executor(
                None,
                self._rpc_sync,
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "sparklive-copilot", "version": "0.5.0"},
                    },
                },
                timeout,
            )
            if "error" in init_resp and init_resp["error"]:
                err = init_resp["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"MCP '{self.server_id}' error on initialize: {msg}")
            self.server_info = (init_resp.get("result") or {}).get("serverInfo") or {}
            try:
                await loop.run_in_executor(
                    None,
                    self._rpc_sync,
                    {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                    timeout,
                )
            except Exception:
                pass
            rid2 = self._next_id
            self._next_id += 1
            list_resp = await loop.run_in_executor(
                None,
                self._rpc_sync,
                {"jsonrpc": "2.0", "id": rid2, "method": "tools/list", "params": {}},
                timeout,
            )
            if "error" in list_resp and list_resp["error"]:
                err = list_resp["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"MCP '{self.server_id}' error on tools/list: {msg}")
            raw_tools = (list_resp.get("result") or {}).get("tools") or []
            self.tools = [t for t in raw_tools if isinstance(t, dict) and t.get("name")]
            self.connected = True
            self.last_error = ""
            return self.tools
        except Exception as exc:
            self.connected = False
            self.last_error = redact_secrets(str(exc))[:300]
            raise RuntimeError(self.last_error) from exc

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        rid = self._next_id
        self._next_id += 1
        resp = await loop.run_in_executor(
            None,
            self._rpc_sync,
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments or {}},
            },
            timeout,
        )
        if "error" in resp and resp["error"]:
            err = resp["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"MCP '{self.server_id}' error: {msg}")
        return _normalize_mcp_call_result(resp.get("result") or {})

    async def close(self) -> None:
        self.connected = False
        self._session_id = ""


def _normalize_mcp_call_result(res: dict[str, Any]) -> dict[str, Any]:
    is_error = bool(res.get("isError", False))
    content = res.get("content") if isinstance(res.get("content"), list) else []
    texts: list[str] = []
    images: list[dict[str, str]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype == "text" and block.get("text") is not None:
            texts.append(redact_secrets(str(block["text"])))
        elif btype == "image" and block.get("data"):
            images.append(
                {
                    "mimeType": str(block.get("mimeType") or "image/png"),
                    "data": str(block["data"]),
                }
            )
        elif btype == "resource" and isinstance(block.get("resource"), dict):
            rtxt = block["resource"].get("text")
            if rtxt:
                texts.append(redact_secrets(str(rtxt)))
    joined = "\n".join(texts).strip()
    if not joined and not images:
        joined = redact_secrets(json.dumps(res))
    return {
        "ok": not is_error,
        "text": joined,
        "images": images,
        "is_error": is_error,
    }


class MCPToolHub:
    """Manages discovery, selective connection, schema exposure, and invocation of external MCP tools."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        platform: str | None = None,
        extra_servers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._home = home
        self._platform = platform
        self._extra_servers: dict[str, dict[str, Any]] = dict(extra_servers or {})
        self._catalog: dict[str, dict[str, Any]] = {}
        self._clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        self._tool_map: dict[str, dict[str, Any]] = {}
        self._last_failed_at: dict[str, float] = {}
        self.discover()

    def discover(self) -> dict[str, dict[str, Any]]:
        self._catalog = discover_external_mcp_servers(
            home=self._home,
            platform=self._platform,
            extra_servers=self._extra_servers,
        )
        return self._catalog

    def set_extra_servers(self, extra: dict[str, dict[str, Any]]) -> None:
        self._extra_servers = dict(extra or {})
        self.discover()

    async def sync_enabled(self, enabled_ids: list[str], *, connect_timeout: float = 12.0) -> list[dict[str, Any]]:
        """Connect enabled servers (closing any deselected ones) and rebuild the active federated tool map."""
        import time as _time

        self.discover()
        self._last_failed_at.clear()
        wanted = {str(s).strip().lower() for s in enabled_ids if str(s).strip()}

        # Close clients that are no longer enabled
        for sid in list(self._clients.keys()):
            if sid not in wanted or sid not in self._catalog:
                client = self._clients.pop(sid)
                await client.close()

        # Connect newly enabled clients concurrently
        async def _connect_one(sid: str) -> None:
            cfg = self._catalog.get(sid)
            if not cfg:
                return
            client = self._clients.get(sid)
            if client is None:
                client = HttpMCPClient(cfg) if cfg["transport"] == "http" else StdioMCPClient(cfg)
                self._clients[sid] = client
            if not client.connected:
                try:
                    await client.connect(timeout=connect_timeout)
                    self._last_failed_at.pop(sid, None)
                except Exception:
                    self._last_failed_at[sid] = _time.monotonic()

        await asyncio.gather(*(_connect_one(sid) for sid in sorted(wanted) if sid in self._catalog))
        self._rebuild_tool_map(wanted)
        return self.public_servers(enabled_ids=list(wanted))

    async def ensure_ready(
        self,
        enabled_ids: list[str],
        *,
        retry_cooldown: float = 45.0,
        connect_timeout: float = 12.0,
    ) -> None:
        """Fast turn-time readiness check: avoids disk re-scans and skips servers in failure cooldown."""
        import time as _time

        wanted = {str(s).strip().lower() for s in enabled_ids if str(s).strip()}
        if not wanted:
            if self._clients:
                for sid in list(self._clients.keys()):
                    client = self._clients.pop(sid)
                    await client.close()
                self._tool_map.clear()
            return
        if not self._catalog or any(sid not in self._catalog for sid in wanted):
            await asyncio.get_running_loop().run_in_executor(None, self.discover)
        now = _time.monotonic()
        need_connect: list[str] = []
        for sid in sorted(wanted):
            if sid not in self._catalog:
                continue
            client = self._clients.get(sid)
            if client is not None and client.connected:
                continue
            if (now - self._last_failed_at.get(sid, 0.0)) < retry_cooldown:
                continue
            need_connect.append(sid)

        if not need_connect and set(self._clients.keys()) <= wanted:
            self._rebuild_tool_map(wanted)
            return

        for sid in list(self._clients.keys()):
            if sid not in wanted:
                client = self._clients.pop(sid)
                await client.close()

        async def _connect_one(sid: str) -> None:
            cfg = self._catalog.get(sid)
            if not cfg:
                return
            client = self._clients.get(sid)
            if client is None:
                client = HttpMCPClient(cfg) if cfg["transport"] == "http" else StdioMCPClient(cfg)
                self._clients[sid] = client
            if not client.connected:
                try:
                    await client.connect(timeout=connect_timeout)
                    self._last_failed_at.pop(sid, None)
                except Exception:
                    self._last_failed_at[sid] = _time.monotonic()

        if need_connect:
            await asyncio.gather(*(_connect_one(sid) for sid in need_connect))
        self._rebuild_tool_map(wanted)

    def _rebuild_tool_map(self, enabled_set: set[str]) -> None:
        new_map: dict[str, dict[str, Any]] = {}
        for sid in sorted(enabled_set):
            client = self._clients.get(sid)
            cfg = self._catalog.get(sid)
            if client is None or cfg is None or not client.connected:
                continue
            for tool in client.tools:
                orig_name = str(tool.get("name") or "").strip()
                if not orig_name:
                    continue
                fn_name = make_namespaced_tool_name(sid, orig_name)
                schema = tool.get("inputSchema")
                if not isinstance(schema, dict) or schema.get("type") != "object":
                    schema = {"type": "object", "properties": {}}
                risk = classify_mcp_tool_risk(tool)
                new_map[fn_name] = {
                    "fn_name": fn_name,
                    "server_id": sid,
                    "server_name": cfg["name"],
                    "source": cfg["source"],
                    "tool_name": orig_name,
                    "description": str(tool.get("description") or f"MCP tool {orig_name} from {cfg['name']}")[:400],
                    "input_schema": schema,
                    "risk": risk,
                }
        self._tool_map = new_map

    def active_tools(self) -> list[dict[str, Any]]:
        return list(self._tool_map.values())

    def lookup_tool(self, fn_name: str) -> dict[str, Any] | None:
        return self._tool_map.get(fn_name)

    async def call_namespaced_tool(
        self,
        fn_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 35.0,
    ) -> dict[str, Any]:
        meta = self._tool_map.get(fn_name)
        if meta is None:
            raise KeyError(f"Unknown or disconnected MCP tool: {fn_name}")
        client = self._clients.get(meta["server_id"])
        if client is None:
            raise RuntimeError(f"MCP server '{meta['server_id']}' is not connected")
        return await client.call_tool(meta["tool_name"], arguments or {}, timeout=timeout)

    def public_servers(self, *, enabled_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Return safe, secret-free summaries of all discovered MCP servers."""
        enabled_set = {str(s).strip().lower() for s in (enabled_ids or []) if str(s).strip()}
        out: list[dict[str, Any]] = []
        for sid, cfg in sorted(self._catalog.items()):
            client = self._clients.get(sid)
            connected = bool(client and client.connected)
            tools_public = []
            if client and client.tools:
                for t in client.tools:
                    tname = str(t.get("name") or "")
                    tools_public.append(
                        {
                            "name": tname,
                            "fn_name": make_namespaced_tool_name(sid, tname),
                            "description": str(t.get("description") or "")[:180],
                            "risk": classify_mcp_tool_risk(t),
                        }
                    )
            out.append(
                {
                    "id": sid,
                    "name": cfg["name"],
                    "source": cfg["source"],
                    "sources": list(cfg.get("sources") or [cfg["source"]]),
                    "transport": cfg["transport"],
                    "command_label": cfg["command_label"],
                    "enabled": sid in enabled_set,
                    "connected": connected,
                    "tool_count": len(tools_public),
                    "tools": tools_public,
                    "error": client.last_error if client else "",
                }
            )
        return out

    async def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        self._tool_map.clear()
        for c in clients:
            try:
                await c.close()
            except Exception:
                pass


__all__ = [
    "HttpMCPClient",
    "MCPToolHub",
    "StdioMCPClient",
    "classify_mcp_tool_risk",
    "discover_external_mcp_servers",
    "make_namespaced_tool_name",
]
