# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency MCP configuration installer for Claude Desktop, Google Antigravity, and Claude Code.

Safely registers (or removes) the SparkLive stdio MCP server (`bridge/mcp_server.py`) inside
each client's JSON configuration file:
  - Treats 0-byte / whitespace-only config files cleanly as `{}`
  - Preserves 100% of all existing top-level keys and other `mcpServers` entries
  - Writes an atomic `.sparklive.bak` backup preserving `0o600` / original file permissions
  - Uses atomic sibling temp-file + `os.replace` writes
  - Never logs, prints, or returns other servers' secrets or environment variables
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any

CONCRETE_TARGETS: tuple[str, ...] = ("claude-desktop", "antigravity", "claude-code")
SUPPORTED_TARGETS: tuple[str, ...] = ("claude-desktop", "antigravity", "claude-code", "all")
SERVER_KEY = "sparklive"


def default_target_config_paths(
    *,
    home: Path | None = None,
    platform: str | None = None,
) -> dict[str, Path]:
    """Resolve target MCP config file paths dynamically from `Path.home()`."""
    base_home = Path(home) if home is not None else Path.home()
    plat = platform or sys.platform

    if plat == "darwin":
        claude_desktop = base_home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    elif plat == "win32":
        appdata = Path(os.environ.get("APPDATA") or (base_home / "AppData" / "Roaming"))
        claude_desktop = appdata / "Claude" / "claude_desktop_config.json"
    else:
        xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (base_home / ".config"))
        claude_desktop = xdg / "Claude" / "claude_desktop_config.json"

    return {
        "claude-desktop": claude_desktop,
        "antigravity": base_home / ".gemini" / "config" / "mcp_config.json",
        "claude-code": base_home / ".claude.json",
    }


def _resolve_python_command(repo_root: Path) -> str:
    """Prefer `<repo_root>/.venv/bin/python` (preserving symlink path!) with `sys.executable` fallback."""
    candidates = [
        repo_root / ".venv" / "bin" / "python",
        repo_root / ".venv" / "bin" / "python3",
        repo_root / ".venv" / "Scripts" / "python.exe",
    ]
    for cand in candidates:
        # Use os.path.lexists + is_file without Path.resolve() so venv activation symlink is preserved
        if os.path.lexists(cand) and cand.is_file():
            return str(cand)
    return sys.executable or "python3"


def build_sparklive_mcp_entry(
    repo_root: Path | None = None,
    sparklive_url: str = "http://127.0.0.1:8790",
    entity: str = "",
) -> dict[str, Any]:
    """Build the `"sparklive"` `mcpServers` JSON entry."""
    if repo_root is not None:
        eff_root = Path(os.path.abspath(Path(repo_root).expanduser()))
    else:
        eff_root = Path(os.path.abspath(Path(__file__).resolve().parent.parent))

    python_cmd = _resolve_python_command(eff_root)
    server_script = str(eff_root / "bridge" / "mcp_server.py")
    clean_url = (sparklive_url or "http://127.0.0.1:8790").strip() or "http://127.0.0.1:8790"

    env: dict[str, str] = {"SPARKLIVE_URL": clean_url}
    if entity and entity.strip():
        env["SPARKLIVE_ENTITY"] = entity.strip()

    return {
        "command": python_cmd,
        "args": [server_script],
        "env": env,
    }


def _expand_targets(targets: list[str] | tuple[str, ...] | None) -> list[str]:
    raw_list = list(targets) if targets else ["all"]
    expanded: list[str] = []
    seen: set[str] = set()
    for raw in raw_list:
        t = str(raw or "").strip().lower()
        if not t:
            continue
        if t not in SUPPORTED_TARGETS:
            raise ValueError(
                f"Unsupported MCP target: {raw!r}. Supported targets: {', '.join(SUPPORTED_TARGETS)}"
            )
        items = CONCRETE_TARGETS if t == "all" else (t,)
        for item in items:
            if item not in seen:
                seen.add(item)
                expanded.append(item)
    if not expanded:
        expanded = list(CONCRETE_TARGETS)
    return expanded


def _atomic_write_bytes(dest: Path, payload: bytes, mode: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _read_existing_config(path: Path) -> tuple[dict[str, Any], bytes, bool, bool, int]:
    """Read an existing JSON config safely.

    Returns `(parsed_dict, raw_bytes, existed, was_empty, file_mode)`.
    0-byte or whitespace-only files are treated cleanly as `{}`.
    """
    if not path.exists():
        return {}, b"", False, False, 0o600

    st = path.stat()
    orig_mode = stat.S_IMODE(st.st_mode) or 0o600
    raw_bytes = path.read_bytes()
    if not raw_bytes or not raw_bytes.strip():
        return {}, raw_bytes, True, True, orig_mode

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Config file at {path} is not valid UTF-8") from exc

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        # Never embed raw file contents in error strings to guarantee zero secret leakage
        raise ValueError(
            f"Refusing to modify malformed JSON in {path} (line {exc.lineno}, column {exc.colno})"
        ) from None

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object in {path}, got {type(parsed).__name__}")

    if "mcpServers" in parsed and parsed["mcpServers"] is not None and not isinstance(parsed["mcpServers"], dict):
        raise ValueError(f"Expected 'mcpServers' in {path} to be a JSON object")

    return parsed, raw_bytes, True, False, orig_mode


def configure_mcp(
    targets: list[str],
    *,
    repo_root: Path | None = None,
    sparklive_url: str = "http://127.0.0.1:8790",
    entity: str = "",
    print_only: bool = False,
    uninstall: bool = False,
    config_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Install, print, or uninstall the SparkLive MCP server entry across selected client configs.

    Never returns, logs, or prints any existing MCP servers' env vars, keys, or secrets.
    """
    resolved_targets = _expand_targets(targets)
    defaults = default_target_config_paths()
    overrides = {str(k).strip().lower(): Path(v) for k, v in (config_paths or {}).items()}
    entry = build_sparklive_mcp_entry(repo_root=repo_root, sparklive_url=sparklive_url, entity=entity)
    snippet = {"mcpServers": {SERVER_KEY: entry}}

    mode_label = "print" if print_only else ("uninstall" if uninstall else "install")
    target_summaries: list[dict[str, Any]] = []

    for target in resolved_targets:
        cfg_path = overrides.get(target, defaults[target])

        if print_only:
            target_summaries.append(
                {
                    "target": target,
                    "path": str(cfg_path),
                    "action": "printed",
                    "changed": False,
                    "backup_path": None,
                }
            )
            continue

        doc, raw_bytes, existed, was_empty, file_mode = _read_existing_config(cfg_path)
        existing_servers = doc.get("mcpServers")
        servers_dict: dict[str, Any] = dict(existing_servers) if isinstance(existing_servers, dict) else {}
        other_count = sum(1 for k in servers_dict if k != SERVER_KEY)

        if uninstall:
            if SERVER_KEY not in servers_dict:
                target_summaries.append(
                    {
                        "target": target,
                        "path": str(cfg_path),
                        "action": "not_present",
                        "changed": False,
                        "existed": existed,
                        "was_empty": was_empty,
                        "backup_path": None,
                        "preserved_servers_count": other_count,
                    }
                )
                continue

            backup_path: Path | None = None
            if existed and not was_empty:
                backup_path = cfg_path.with_name(f"{cfg_path.name}.sparklive.bak")
                _atomic_write_bytes(backup_path, raw_bytes, file_mode)

            servers_dict.pop(SERVER_KEY, None)
            new_doc = dict(doc)
            new_doc["mcpServers"] = servers_dict
            serialized = (json.dumps(new_doc, indent=2) + "\n").encode("utf-8")
            _atomic_write_bytes(cfg_path, serialized, file_mode)

            target_summaries.append(
                {
                    "target": target,
                    "path": str(cfg_path),
                    "action": "uninstalled",
                    "changed": True,
                    "existed": existed,
                    "was_empty": was_empty,
                    "backup_path": str(backup_path) if backup_path else None,
                    "preserved_servers_count": other_count,
                }
            )
            continue

        # Install / update
        already_equal = servers_dict.get(SERVER_KEY) == entry and existed and not was_empty
        backup_path = None
        if existed and not was_empty:
            backup_path = cfg_path.with_name(f"{cfg_path.name}.sparklive.bak")
            _atomic_write_bytes(backup_path, raw_bytes, file_mode)

        had_prev = SERVER_KEY in servers_dict
        servers_dict[SERVER_KEY] = entry
        new_doc = dict(doc)
        new_doc["mcpServers"] = servers_dict
        serialized = (json.dumps(new_doc, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(cfg_path, serialized, file_mode)

        target_summaries.append(
            {
                "target": target,
                "path": str(cfg_path),
                "action": "unchanged" if already_equal else ("updated" if had_prev else "installed"),
                "changed": not already_equal,
                "existed": existed,
                "was_empty": was_empty,
                "backup_path": str(backup_path) if backup_path else None,
                "preserved_servers_count": other_count,
            }
        )

    return {
        "ok": True,
        "action": mode_label,
        "server_name": SERVER_KEY,
        "entry": entry,
        "snippet": snippet,
        "targets": target_summaries,
        "results": {item["target"]: item for item in target_summaries},
        "paths": {item["target"]: item["path"] for item in target_summaries},
    }


__all__ = [
    "CONCRETE_TARGETS",
    "SERVER_KEY",
    "SUPPORTED_TARGETS",
    "build_sparklive_mcp_entry",
    "configure_mcp",
    "default_target_config_paths",
]
