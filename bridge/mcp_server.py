#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency stdio MCP Server for SparkLive ambient desk presence.

NOTE: For real-time, sub-second, interruptible FaceTime voice calls, use the
SparkLive Voice-Call Bridge (`bridge/call_session.py`: OpenAI/Anthropic SSE,
Claude Code stream-json, Codex, or `/ws/agent`).

This lightweight MCP server is for **ambient desk presence** in terminal/IDE coding
agents (Claude Code, Codex, Cursor, etc.) that want to speak notifications aloud,
react visually, show screenshots as video overlays, or take a camera snapshot on demand.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sys
import urllib.request
from typing import Any

try:
    from .embodiment import EmbodimentDirector, StreamingSentenceSplitter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bridge.embodiment import EmbodimentDirector, StreamingSentenceSplitter

AVATAR_URL = os.environ.get("SPARKLIVE_URL", "http://127.0.0.1:8790").rstrip("/")
DEFAULT_ENTITY = os.environ.get("SPARKLIVE_ENTITY", "")

_director = EmbodimentDirector()


def _http_json(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{AVATAR_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOOLS: list[dict[str, Any]] = [
    {
        "name": "avatar_speak",
        "description": (
            "Speak aloud through the live SparkLive avatar (Drama 3 voice + 25 fps FlashHead lip-sync). "
            "Automatically chunks long text into natural clauses and picks expressive voice registers."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {"type": "string", "description": "Spoken text (optional inline cues: [laughs], [sighs], [whispering]). A tone cue holds until another one or [normal]."},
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


def handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "avatar_speak":
        text = str(args.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "text is required"}
        if args.get("interrupt"):
            try:
                _http_json("POST", "/v1/live/barge_in", {}, timeout=3.0)
            except Exception:
                pass
        entity = _resolve_entity(str(args.get("entity") or ""))
        tone = str(args.get("tone") or "")
        splitter = StreamingSentenceSplitter()
        segs = splitter.push(text) + splitter.flush()
        sent = 0
        plan = None
        for seg in segs:
            plan = _director.plan_segment(seg, explicit_tone=tone, previous=plan)
            if not plan.text:
                continue
            _http_json("POST", "/v1/live/speak", plan.to_speak_payload(entity, queue=(sent > 0)))
            sent += 1
        return {"ok": True, "entity": entity, "segments": sent}

    if name == "avatar_direct":
        payload: dict[str, Any] = {"source": "mcp"}
        if args.get("mood"):
            payload["mood"] = str(args["mood"])
        if args.get("gesture"):
            payload["gesture"] = str(args["gesture"])
        return _http_json("POST", "/v1/live/direct", payload, timeout=5.0)

    if name == "avatar_overlay":
        p = Path(str(args.get("image_path") or "")).expanduser()
        if not p.is_file():
            return {"ok": False, "error": f"file not found: {p}"}
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return _http_json(
            "POST",
            "/v1/live/overlay",
            {
                "image_b64": b64,
                "caption": str(args.get("caption") or ""),
                "duration_sec": float(args.get("duration_sec") or 0.0),
            },
            timeout=10.0,
        )

    if name == "avatar_clear_overlay":
        return _http_json("POST", "/v1/live/overlay/clear", {}, timeout=5.0)

    if name == "avatar_status":
        return _http_json("GET", "/health", timeout=5.0)

    return {"ok": False, "error": f"unknown tool: {name}"}


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if method == "initialize":
            res = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "sparklive-mcp", "version": "0.4.3"},
            }
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                out = handle_tool_call(str(params.get("name") or ""), dict(params.get("arguments") or {}))
                res = {"content": [{"type": "text", "text": json.dumps(out)}], "isError": not bool(out.get("ok", True))}
            except Exception as exc:
                res = {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}], "isError": True}
        else:
            if rid is None:
                continue
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}) + "\n"
            )
            sys.stdout.flush()
            continue
        if rid is not None:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
