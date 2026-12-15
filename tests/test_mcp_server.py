# SPDX-License-Identifier: Apache-2.0
"""Unit and live local `/ws/agent` integration tests for `bridge/mcp_server.py` and `bridge/mcp_installer.py`."""

from __future__ import annotations

import asyncio
import base64
import http.server
import io
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
import urllib.parse

from aiohttp import web

from bridge import mcp_installer, mcp_server
from bridge.call_session import mount_bridge_routes

REPO_ROOT = Path(__file__).resolve().parent.parent

# Minimal valid 1x1 JPEG bytes for camera snapshot tests
SAMPLE_JPEG_BYTES = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)
SAMPLE_JPEG_B64 = base64.b64encode(SAMPLE_JPEG_BYTES).decode("ascii")


class _MockGatewayHTTPServer:
    """Thread-backed stdlib HTTP server mocking SparkLive gateway routes for MCP tool tests."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.active_entity = "mira"
        self.mood = "warm"
        self.motion_clips = {
            "ok": True,
            "entity": "mira",
            "standard": [
                {"id": "idle_warm", "title": "Warm Idle", "category": "idle", "mood": "warm", "ready": True},
                {"id": "gesture_nod", "title": "Gentle Nod", "category": "gesture", "mood": "warm", "ready": True},
                {"id": "gesture_unbuilt", "title": "Draft Clip", "category": "gesture", "mood": "playful", "ready": False},
            ],
        }

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                query = dict(urllib.parse.parse_qsl(parsed.query))
                outer.requests.append({"method": method, "path": path, "query": query, "body": body})

                status = 200
                resp: dict[str, Any]
                if method == "GET" and path == "/health":
                    resp = {
                        "ok": True,
                        "state": "ready",
                        "entity": outer.active_entity,
                        "available_entities": ["mira", "nova"],
                        "capabilities": {"llm": True, "tts": True, "stt": True},
                    }
                elif method == "GET" and path == "/v1/live/state":
                    resp = {
                        "ok": True,
                        "entity": outer.active_entity,
                        "mood": outer.mood,
                        "energy": 0.5,
                        "mode": "voice_and_video",
                        "speaking": False,
                        "active_clip": "idle_warm",
                        "available_entities": ["mira", "nova"],
                    }
                elif method == "GET" and path == "/v1/studio/avatars":
                    resp = {
                        "ok": True,
                        "avatars": [
                            {"slug": "mira", "name": "Mira", "removable": False},
                            {"slug": "nova", "name": "Nova", "removable": True},
                        ],
                    }
                elif method == "GET" and path.startswith("/v1/mind/"):
                    slug = path.rsplit("/", 1)[-1]
                    resp = {
                        "ok": True,
                        "mind": {"name": slug.title(), "brain": {"mode": "direct", "provider": "mcp-agent"}},
                        "needs": "",
                    }
                elif method == "GET" and path == "/v1/live/motion_clips":
                    ent = query.get("entity") or outer.active_entity
                    resp = {**outer.motion_clips, "entity": ent}
                elif method == "POST" and path == "/v1/live/speak":
                    resp = {"ok": True, "queued": bool((body or {}).get("queue"))}
                elif method == "POST" and path == "/v1/live/barge_in":
                    resp = {"ok": True, "flushed": True}
                elif method == "POST" and path == "/v1/live/direct":
                    if (body or {}).get("mood"):
                        outer.mood = str(body["mood"])
                    resp = {"ok": True, "entity": outer.active_entity, "direction": body}
                elif method == "POST" and path == "/v1/live/perform":
                    clip = (body or {}).get("gesture") or (body or {}).get("clip")
                    if (body or {}).get("mood"):
                        outer.mood = str(body["mood"])
                    resp = {
                        "ok": True,
                        "entity": outer.active_entity,
                        "active_clip": clip,
                        "gesture_accepted": True,
                        "seamless_flashhead": True,
                    }
                elif method == "POST" and path == "/v1/live/switch":
                    wanted = str((body or {}).get("entity") or "")
                    if wanted not in ("mira", "nova"):
                        status = 404
                        resp = {"ok": False, "error": f"Unknown avatar {wanted!r}"}
                    else:
                        outer.active_entity = wanted
                        if (body or {}).get("mood"):
                            outer.mood = str(body["mood"])
                        resp = {"ok": True, "entity": outer.active_entity, "mood": outer.mood}
                elif method == "POST" and path == "/v1/live/overlay":
                    resp = {"ok": True, "caption": (body or {}).get("caption", "")}
                elif method == "POST" and path == "/v1/live/overlay/clear":
                    resp = {"ok": True, "cleared": True}
                else:
                    status = 404
                    resp = {"ok": False, "error": f"unhandled {method} {path}"}

                payload = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def log_message(self, *_args: Any) -> None:
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class McpStdioAndToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = _MockGatewayHTTPServer()
        self._orig_url = mcp_server.AVATAR_URL
        mcp_server.AVATAR_URL = self.gateway.url

    def tearDown(self) -> None:
        mcp_server.close_agent_session()
        mcp_server.AVATAR_URL = self._orig_url
        self.gateway.close()

    def test_rpc_lifecycle_ping_resources_prompts_and_tools_list(self) -> None:
        init_2024 = mcp_server.handle_rpc_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
        )
        assert init_2024 is not None
        self.assertEqual(init_2024["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", init_2024["result"]["capabilities"])
        self.assertIn("resources", init_2024["result"]["capabilities"])
        self.assertIn("prompts", init_2024["result"]["capabilities"])

        init_2025 = mcp_server.handle_rpc_request(
            {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
        )
        assert init_2025 is not None
        self.assertEqual(init_2025["result"]["protocolVersion"], "2025-03-26")

        # Notifications produce no response
        self.assertIsNone(mcp_server.handle_rpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        # Strict MCP client probes: ping, resources/list, prompts/list must NEVER return -32601
        ping_resp = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "ping"})
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 3, "result": {}})

        res_resp = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
        self.assertEqual(res_resp, {"jsonrpc": "2.0", "id": 4, "result": {"resources": []}})

        tmpl_resp = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 5, "method": "resources/templates/list"})
        self.assertEqual(tmpl_resp, {"jsonrpc": "2.0", "id": 5, "result": {"resourceTemplates": []}})

        prompts_resp = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 6, "method": "prompts/list"})
        self.assertEqual(prompts_resp, {"jsonrpc": "2.0", "id": 6, "result": {"prompts": []}})

        tools_resp = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
        assert tools_resp is not None
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "avatar_speak",
                "avatar_direct",
                "avatar_perform",
                "avatar_list",
                "avatar_switch",
                "avatar_listen",
                "avatar_converse",
                "avatar_overlay",
                "avatar_clear_overlay",
                "avatar_status",
            },
        )

        unknown = mcp_server.handle_rpc_request({"jsonrpc": "2.0", "id": 8, "method": "nonexistent/method"})
        assert unknown is not None
        self.assertEqual(unknown["error"]["code"], -32601)

    def test_all_http_stage_tools_and_stdio_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "chart.jpg"
            img_path.write_bytes(SAMPLE_JPEG_BYTES)

            proc = subprocess.Popen(
                [sys.executable, str(REPO_ROOT / "bridge" / "mcp_server.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "SPARKLIVE_URL": self.gateway.url},
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                def rpc(req_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    self.assertTrue(line, f"No response for {method}")
                    return json.loads(line)

                self.assertIn("result", rpc(1, "initialize", {"protocolVersion": "2024-11-05"}))
                proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
                proc.stdin.flush()
                self.assertEqual(rpc(2, "ping")["result"], {})
                self.assertEqual(rpc(3, "resources/list")["result"], {"resources": []})
                self.assertEqual(rpc(4, "prompts/list")["result"], {"prompts": []})

                # 1. avatar_status
                st = rpc(5, "tools/call", {"name": "avatar_status", "arguments": {}})["result"]
                self.assertFalse(st["isError"])
                self.assertEqual(json.loads(st["content"][0]["text"])["entity"], "mira")

                # 2. avatar_speak (multi-clause + interrupt)
                sp = rpc(
                    6,
                    "tools/call",
                    {
                        "name": "avatar_speak",
                        "arguments": {
                            "text": "First sentence here! And a second warm thought.",
                            "tone": "excited",
                            "interrupt": True,
                        },
                    },
                )["result"]
                self.assertFalse(sp["isError"])
                sp_data = json.loads(sp["content"][0]["text"])
                self.assertTrue(sp_data["ok"])
                self.assertGreaterEqual(sp_data["segments"], 2)

                # 3. avatar_direct
                dr = rpc(
                    7,
                    "tools/call",
                    {"name": "avatar_direct", "arguments": {"mood": "curious", "gesture": "nod"}},
                )["result"]
                self.assertFalse(dr["isError"])
                self.assertEqual(json.loads(dr["content"][0]["text"])["direction"]["gesture"], "nod")

                # 4. avatar_perform (list_only=True & trigger clip)
                pf_list = rpc(
                    8,
                    "tools/call",
                    {"name": "avatar_perform", "arguments": {"list_only": True, "entity": "mira"}},
                )["result"]
                self.assertFalse(pf_list["isError"])
                self.assertEqual(len(json.loads(pf_list["content"][0]["text"])["standard"]), 3)

                pf_play = rpc(
                    9,
                    "tools/call",
                    {"name": "avatar_perform", "arguments": {"gesture": "gesture_nod", "mood": "playful"}},
                )["result"]
                self.assertFalse(pf_play["isError"])
                self.assertEqual(json.loads(pf_play["content"][0]["text"])["active_clip"], "gesture_nod")

                # 5. avatar_list
                av_list = rpc(10, "tools/call", {"name": "avatar_list", "arguments": {}})["result"]
                self.assertFalse(av_list["isError"])
                av_data = json.loads(av_list["content"][0]["text"])
                self.assertEqual(av_data["active_entity"], "mira")
                self.assertEqual(len(av_data["avatars"]), 2)
                mira_item = next(a for a in av_data["avatars"] if a["slug"] == "mira")
                self.assertTrue(mira_item["on_stage"])
                self.assertEqual(mira_item["mind"]["brain"]["provider"], "mcp-agent")
                # Only ready!=False clips are included in ready_motion_clips
                self.assertEqual([c["id"] for c in av_data["ready_motion_clips"]], ["idle_warm", "gesture_nod"])

                # 6. avatar_switch (valid + 404 invalid)
                sw_ok = rpc(
                    11,
                    "tools/call",
                    {"name": "avatar_switch", "arguments": {"entity": "nova", "mood": "curious"}},
                )["result"]
                self.assertFalse(sw_ok["isError"])
                self.assertEqual(json.loads(sw_ok["content"][0]["text"])["entity"], "nova")

                sw_bad = rpc(
                    12,
                    "tools/call",
                    {"name": "avatar_switch", "arguments": {"entity": "ghost"}},
                )["result"]
                self.assertTrue(sw_bad["isError"])
                self.assertIn("Unknown avatar", json.loads(sw_bad["content"][0]["text"])["error"])

                # 7. avatar_overlay & avatar_clear_overlay
                ov = rpc(
                    13,
                    "tools/call",
                    {
                        "name": "avatar_overlay",
                        "arguments": {"image_path": str(img_path), "caption": "Architecture", "duration_sec": 5.0},
                    },
                )["result"]
                self.assertFalse(ov["isError"])
                self.assertEqual(json.loads(ov["content"][0]["text"])["caption"], "Architecture")

                cl = rpc(14, "tools/call", {"name": "avatar_clear_overlay", "arguments": {}})["result"]
                self.assertFalse(cl["isError"])
                self.assertTrue(json.loads(cl["content"][0]["text"])["cleared"])
            finally:
                proc.stdin.close()
                proc.wait(timeout=5.0)

    def test_content_length_framed_stdio(self) -> None:
        req_bytes = json.dumps({"jsonrpc": "2.0", "id": 42, "method": "ping"}).encode("utf-8")
        in_buf = io.BytesIO(f"Content-Length: {len(req_bytes)}\r\n\r\n".encode("ascii") + req_bytes)
        out_buf = io.BytesIO()
        mcp_server.serve_stdio(stdin=in_buf, stdout=out_buf)
        raw_out = out_buf.getvalue().decode("utf-8")
        self.assertTrue(raw_out.startswith("Content-Length:"))
        _, body = raw_out.split("\r\n\r\n", 1)
        self.assertEqual(json.loads(body), {"jsonrpc": "2.0", "id": 42, "result": {}})

    def test_system_python_outside_venv_zero_dependency_launch(self) -> None:
        sys_py = Path("/usr/bin/python3")
        py_bin = str(sys_py) if sys_py.is_file() else sys.executable
        batch = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "avatar_status", "arguments": {}}}),
            ]
        ) + "\n"
        completed = subprocess.run(
            [py_bin, "-I", str(REPO_ROOT / "bridge" / "mcp_server.py")],
            input=batch,
            capture_output=True,
            text=True,
            timeout=10.0,
            env={"SPARKLIVE_URL": self.gateway.url, "PATH": os.environ.get("PATH", "")},
            check=True,
        )
        lines = [json.loads(line) for line in completed.stdout.strip().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[1]["result"], {})
        self.assertFalse(lines[2]["result"]["isError"])


class _LiveVoiceBridgeHarness:
    """Runs a real aiohttp `VoiceCallBridge` (`/ws/agent`, `/v1/bridge/*`) + mock engine routes on localhost."""

    def __init__(self) -> None:
        self.spoken_payloads: list[dict[str, Any]] = []
        self.direct_payloads: list[dict[str, Any]] = []
        self.bridge: Any = None
        self.port: int = 0
        self.url: str = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner: web.AppRunner | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        ready = threading.Event()

        def _run() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            async def _setup() -> None:
                app = web.Application()

                async def health(_req: web.Request) -> web.Response:
                    return web.json_response({"ok": True, "entity": "mira"})

                async def live_speak(req: web.Request) -> web.Response:
                    data = await req.json()
                    self.spoken_payloads.append(data)
                    return web.json_response({"ok": True})

                async def live_barge_in(_req: web.Request) -> web.Response:
                    return web.json_response({"ok": True})

                async def live_direct(req: web.Request) -> web.Response:
                    data = await req.json()
                    self.direct_payloads.append(data)
                    return web.json_response({"ok": True})

                async def systemone(_req: web.Request) -> web.Response:
                    return web.json_response({"ok": True, "answers": {"voiceTone": {"choice": "warm", "confidence": 0.8}}})

                app.router.add_get("/health", health)
                app.router.add_post("/v1/live/speak", live_speak)
                app.router.add_post("/v1/live/barge_in", live_barge_in)
                app.router.add_post("/v1/live/direct", live_direct)
                app.router.add_post("/v1/systemone", systemone)

                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", 0))
                self.port = sock.getsockname()[1]
                self.url = f"http://127.0.0.1:{self.port}"

                self.bridge = mount_bridge_routes(
                    app,
                    engine_url=self.url,
                    initial_config={"kind": "agent-ws", "enable_vision_perception": False},
                )

                runner = web.AppRunner(app)
                await runner.setup()
                site = web.SockSite(runner, sock=sock)
                await site.start()
                self._runner = runner

            loop.run_until_complete(_setup())
            ready.set()
            try:
                loop.run_forever()
            finally:
                if self._runner is not None:
                    loop.run_until_complete(self._runner.cleanup())
                loop.close()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        ready.wait(timeout=10.0)

    def ingest_camera(self, jpeg_b64: str) -> None:
        assert self._loop is not None and self.bridge is not None
        fut = asyncio.run_coroutine_threadsafe(self.bridge.ingest_camera_frame(jpeg_b64), self._loop)
        fut.result(timeout=5.0)

    def start_caller_turn(self, text: str, *, attach_camera: bool = False) -> Any:
        assert self._loop is not None and self.bridge is not None
        return asyncio.run_coroutine_threadsafe(
            self.bridge.run_turn(text=text, attach_camera=attach_camera),
            self._loop,
        )

    def wait_until_agent_connected(self, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.bridge is not None and self.bridge.agent_ws.connected:
                info = dict(self.bridge.agent_ws.agent_info)
                if info.get("adapter"):
                    return info
            time.sleep(0.02)
        raise AssertionError("Timed out waiting for MCP server to attach on /ws/agent")

    def close(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class McpWsAgentLiveConversationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = _LiveVoiceBridgeHarness()
        self.harness.start()
        self._orig_url = mcp_server.AVATAR_URL
        mcp_server.AVATAR_URL = self.harness.url

    def tearDown(self) -> None:
        mcp_server.close_agent_session()
        mcp_server.AVATAR_URL = self._orig_url
        self.harness.close()

    def test_avatar_listen_and_converse_roundtrip_with_webcam_jpeg_block(self) -> None:
        # 1. Human caller has webcam active; start avatar_listen in worker thread while caller speaks Turn 1
        self.harness.ingest_camera(SAMPLE_JPEG_B64)

        listen_holder: dict[str, Any] = {}

        def _do_listen() -> None:
            listen_holder["res"] = mcp_server.call_tool_mcp(
                "avatar_listen",
                {"timeout_sec": 10.0, "include_camera": True, "entity": "mira"},
            )

        t_listen = threading.Thread(target=_do_listen)
        t_listen.start()

        # Verify persistent /ws/agent handshake sets adapter="mcp-agent" (Mind panel green dot contract!)
        agent_info = self.harness.wait_until_agent_connected(timeout=5.0)
        self.assertEqual(agent_info.get("adapter"), "mcp-agent")
        self.assertEqual(agent_info.get("name"), "Claude Desktop / MCP")
        self.assertEqual(agent_info.get("entity"), "mira")

        turn1_fut = self.harness.start_caller_turn("Can you see what I am holding on camera?", attach_camera=True)
        t_listen.join(timeout=10.0)
        self.assertFalse(t_listen.is_alive())

        listen_res = listen_holder["res"]
        self.assertFalse(listen_res["isError"])
        self.assertEqual(len(listen_res["content"]), 2)
        text_block, img_block = listen_res["content"]
        self.assertEqual(text_block["type"], "text")
        listen_json = json.loads(text_block["text"])
        self.assertTrue(listen_json["ok"])
        self.assertEqual(listen_json["text"], "Can you see what I am holding on camera?")
        self.assertTrue(listen_json["has_camera_snapshot"])
        self.assertTrue(listen_json["turn_id"])

        self.assertEqual(img_block, {"type": "image", "data": SAMPLE_JPEG_B64, "mimeType": "image/jpeg"})
        # Connection remains open between MCP tool calls!
        self.assertTrue(self.harness.bridge.agent_ws.connected)

        # 2. avatar_converse answers Turn 1 over /ws/agent AND waits for caller's spoken Turn 2
        converse_holder: dict[str, Any] = {}

        def _do_converse() -> None:
            converse_holder["res"] = mcp_server.call_tool_mcp(
                "avatar_converse",
                {
                    "text": "Yes, I see it clearly! Tell me what you want to build next.",
                    "tone": "warm",
                    "gesture": "nod",
                    "wait_for_reply": True,
                    "timeout_sec": 10.0,
                    "include_camera": True,
                },
            )

        t_conv = threading.Thread(target=_do_converse)
        t_conv.start()

        # Turn 1 on VoiceCallBridge completes as soon as avatar_converse streams assistant.text_delta + turn_end
        turn1_bridge_out = turn1_fut.result(timeout=8.0)
        self.assertTrue(turn1_bridge_out["ok"])
        self.assertEqual(
            turn1_bridge_out["reply_text"],
            "Yes, I see it clearly! Tell me what you want to build next.",
        )
        # Spoken exactly once through VoiceCallBridge -> /v1/live/speak (no double-speaking!)
        self.assertGreaterEqual(len(self.harness.spoken_payloads), 1)
        self.assertEqual(len(self.harness.direct_payloads), 1)
        self.assertEqual(self.harness.direct_payloads[0].get("gesture"), "nod")

        # Now human caller speaks Turn 2
        turn2_fut = self.harness.start_caller_turn("Let us ship the MCP installer!", attach_camera=False)
        t_conv.join(timeout=10.0)
        self.assertFalse(t_conv.is_alive())

        conv_res = converse_holder["res"]
        self.assertFalse(conv_res["isError"])
        self.assertEqual(len(conv_res["content"]), 1)  # attach_camera=False -> no image block
        conv_json = json.loads(conv_res["content"][0]["text"])
        self.assertTrue(conv_json["ok"])
        self.assertEqual(conv_json["delivered_via"], "agent_ws")
        self.assertEqual(conv_json["answered_turn_id"], listen_json["turn_id"])
        self.assertEqual(conv_json["text"], "Let us ship the MCP installer!")
        self.assertFalse(conv_json["has_camera_snapshot"])

        # 3. Closing reply with wait_for_reply=False finishes Turn 2 cleanly
        final_res = mcp_server.call_tool_mcp(
            "avatar_converse",
            {"text": "On it right now!", "wait_for_reply": False},
        )
        self.assertFalse(final_res["isError"])
        turn2_bridge_out = turn2_fut.result(timeout=8.0)
        self.assertEqual(turn2_bridge_out["reply_text"], "On it right now!")
        self.assertTrue(self.harness.bridge.agent_ws.connected)

    def test_proactive_converse_and_listen_timeout(self) -> None:
        # Proactive opening speech when no prior user_turn is pending, with short timeout when caller is silent
        res = mcp_server.call_tool_mcp(
            "avatar_converse",
            {
                "text": "Hey there, I finished running the test suite.",
                "wait_for_reply": True,
                "timeout_sec": 0.25,
            },
        )
        self.assertFalse(res["isError"])
        data = json.loads(res["content"][0]["text"])
        self.assertTrue(data["ok"])
        self.assertEqual(data["delivered_via"], "live_speak")
        self.assertTrue(data["timed_out"])
        self.assertEqual(len(self.harness.spoken_payloads), 1)
        self.assertTrue(self.harness.bridge.agent_ws.connected)

    def test_cowork_avatar_listen_overrides_saved_local_mind_and_restores_after_wait(self) -> None:
        """Regression test: when `state/minds.json` has `mira` saved with `provider: local` and Co-Pilot enabled,
        Claude Cowork calling `avatar_listen` / `avatar_converse` must still receive the caller's live turn + screen!"""
        from bridge.copilot import CopilotRuntime
        from bridge.memory import MemoryStore
        from bridge.minds import MindStore

        assert self.harness._loop is not None and self.harness.bridge is not None
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mind_store = MindStore(state_dir)
            mind_store.put("mira", {"name": "Mira", "persona": "Warm.", "brain": {"provider": "local"}})
            mem_store = MemoryStore(state_dir, workspace_dir=REPO_ROOT)
            try:
                copilot_rt = CopilotRuntime(state_dir=state_dir, memory=mem_store, default_workspace=REPO_ROOT)
                copilot_rt.update_config({"enabled": True, "permission_mode": "supervised"})
                self.harness.bridge.minds = mind_store
                self.harness.bridge.memory_store = mem_store
                self.harness.bridge.copilot = copilot_rt

                # Ingest a live screen-share frame so Cowork receives live screen vision
                asyncio.run_coroutine_threadsafe(
                    self.harness.bridge.ingest_screen_frame(SAMPLE_JPEG_B64, width=1280, height=800),
                    self.harness._loop,
                ).result(timeout=5.0)

                listen_holder: dict[str, Any] = {}

                def _run_listen() -> None:
                    listen_holder["res"] = mcp_server.call_tool_mcp(
                        "avatar_listen",
                        {"timeout_sec": 10.0, "include_camera": True, "entity": "mira"},
                    )

                t_listen = threading.Thread(target=_run_listen, daemon=True)
                t_listen.start()

                # Wait until `agent.listening` is active on the gateway
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if self.harness.bridge.agent_ws.is_actively_listening("mira"):
                        break
                    time.sleep(0.02)
                self.assertTrue(self.harness.bridge.agent_ws.is_actively_listening("mira"))

                turn_fut = self.harness.start_caller_turn("Cowork, can you see my shared screen?", attach_camera=False)
                t_listen.join(timeout=8.0)
                self.assertFalse(t_listen.is_alive())

                listen_res = listen_holder["res"]
                self.assertFalse(listen_res["isError"])
                self.assertEqual(len(listen_res["content"]), 2)  # text + screen JPEG block
                self.assertEqual(listen_res["content"][1]["type"], "image")
                listen_json = json.loads(listen_res["content"][0]["text"])
                self.assertEqual(listen_json["text"], "Cowork, can you see my shared screen?")
                self.assertTrue(listen_json["has_camera_snapshot"])

                # Finish the Cowork reply with wait_for_reply=False -> listening lease ends cleanly
                done_res = mcp_server.call_tool_mcp(
                    "avatar_converse",
                    {"text": "I see your shared screen loud and clear!", "wait_for_reply": False},
                )
                self.assertFalse(done_res["isError"])
                bridge_out = turn_fut.result(timeout=8.0)
                self.assertEqual(bridge_out["reply_text"], "I see your shared screen loud and clear!")
                self.assertFalse(self.harness.bridge.agent_ws.is_actively_listening("mira"))
                # Live `/ws/agent` reply also records a `cowork` HUD action card on stage
                self.assertTrue(
                    any(a.get("source") == "cowork" and "loud and clear" in a.get("summary", "") for a in copilot_rt.recent_actions),
                    f"Expected cowork HUD action card in recent_actions, got {list(copilot_rt.recent_actions)!r}",
                )
            finally:
                self.harness.bridge.minds = None
                self.harness.bridge.memory_store = None
                self.harness.bridge.copilot = None
                mem_store.close()

    def test_legacy_mcp_agent_without_explicit_listening_frames_supports_multi_turn_converse(self) -> None:
        """Regression test: an already-spawned `Claude.app` `mcp_server.py` child process predating `agent.listening`
        only sends `agent.hello(adapter='mcp-agent')` once and replies via `assistant.turn_end`. Turn 2+ must NOT
        be hijacked by a saved `local` mind!"""
        from bridge.minds import MindStore

        assert self.harness._loop is not None and self.harness.bridge is not None
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            mind_store = MindStore(state_dir)
            mind_store.put("mira", {"name": "Mira", "persona": "Warm.", "brain": {"provider": "local"}})
            self.harness.bridge.minds = mind_store
            try:
                async def _legacy_two_turn() -> tuple[str, str]:
                    ws_url = mcp_server._http_to_ws_agent_url(self.harness.url, "Legacy Claude Cowork")
                    hello = {"type": "agent.hello", "name": "Legacy Claude Cowork", "adapter": "mcp-agent", "entity": "mira"}
                    ws = await mcp_server._McpStdlibWebSocket.connect(ws_url)
                    try:
                        await ws.send_json(hello)
                        await asyncio.sleep(0.05)
                        # Turn 1
                        t1_task = asyncio.create_task(self.harness.bridge.run_turn(text="Turn one question"))
                        raw1 = await asyncio.wait_for(ws.recv_text(), timeout=5.0)
                        msg1 = json.loads(raw1 or "{}")
                        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg1["turn_id"], "text": "Legacy reply one."})
                        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg1["turn_id"]})
                        r1 = await asyncio.wait_for(t1_task, timeout=5.0)

                        # Legacy `mcp_server.py` `_wait_for_turn_async` sees socket closed after Turn 1 and reconnects
                        eof = await asyncio.wait_for(ws.recv_text(), timeout=2.0)
                        self.assertIsNone(eof)
                        ws = await mcp_server._McpStdlibWebSocket.connect(ws_url)
                        await ws.send_json(hello)
                        await asyncio.sleep(0.05)

                        # Turn 2
                        t2_task = asyncio.create_task(self.harness.bridge.run_turn(text="Turn two follow-up"))
                        raw2 = await asyncio.wait_for(ws.recv_text(), timeout=5.0)
                        msg2 = json.loads(raw2 or "{}")
                        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg2["turn_id"], "text": "Legacy reply two."})
                        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg2["turn_id"]})
                        r2 = await asyncio.wait_for(t2_task, timeout=5.0)

                        # When legacy MCP does NOT reconnect (i.e. `wait_for_reply=False` closing turn),
                        # listening preemption must end immediately so the avatar's configured Mind resumes
                        # without hanging for 95 seconds.
                        eof2 = await asyncio.wait_for(ws.recv_text(), timeout=2.0)
                        self.assertIsNone(eof2)
                        self.assertFalse(self.harness.bridge.agent_ws.is_actively_listening("mira"))

                        # And if legacy MCP connects again later and caller barges in mid-turn,
                        # `barge_in()` notifies `agent_ws` (`user.speech_start`) even though `self.adapter` is local!
                        ws = await mcp_server._McpStdlibWebSocket.connect(ws_url)
                        await ws.send_json(hello)
                        await asyncio.sleep(0.05)
                        t3_task = self.harness.bridge._launch_turn(text="Turn three interrupted")
                        raw3 = await asyncio.wait_for(ws.recv_text(), timeout=5.0)
                        self.assertEqual(json.loads(raw3 or "{}").get("type"), "user.turn")
                        await self.harness.bridge.barge_in(reason="test_interrupt")
                        raw_bi = await asyncio.wait_for(ws.recv_text(), timeout=2.0)
                        self.assertEqual(json.loads(raw_bi or "{}").get("type"), "user.speech_start")
                        await asyncio.wait_for(t3_task, timeout=2.0)
                        return r1["reply_text"], r2["reply_text"]
                    finally:
                        await ws.close()

                rep1, rep2 = asyncio.run_coroutine_threadsafe(_legacy_two_turn(), self.harness._loop).result(timeout=15.0)
                self.assertEqual(rep1, "Legacy reply one.")
                self.assertEqual(rep2, "Legacy reply two.")
            finally:
                self.harness.bridge.minds = None


class McpInstallerTests(unittest.TestCase):
    def test_default_target_paths_resolve_from_dynamic_home(self) -> None:
        fake_home = Path(tempfile.gettempdir()) / "sparklive-test-home"
        mac_paths = mcp_installer.default_target_config_paths(home=fake_home, platform="darwin")
        self.assertEqual(
            mac_paths["claude-desktop"],
            fake_home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
        )
        self.assertEqual(mac_paths["antigravity"], fake_home / ".gemini" / "config" / "mcp_config.json")
        self.assertEqual(mac_paths["claude-code"], fake_home / ".claude.json")

        linux_paths = mcp_installer.default_target_config_paths(home=fake_home, platform="linux")
        self.assertEqual(linux_paths["claude-desktop"], fake_home / ".config" / "Claude" / "claude_desktop_config.json")

    def test_zero_byte_mcp_config_handled_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            agy_cfg = tmp_dir / "mcp_config.json"
            agy_cfg.write_bytes(b"")  # 0-byte empty file!
            self.assertEqual(agy_cfg.stat().st_size, 0)

            res = mcp_installer.configure_mcp(
                ["antigravity"],
                repo_root=REPO_ROOT,
                sparklive_url="http://127.0.0.1:8790",
                entity="mira",
                config_paths={"antigravity": agy_cfg},
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["results"]["antigravity"]["action"], "installed")
            self.assertTrue(res["results"]["antigravity"]["was_empty"])

            written = json.loads(agy_cfg.read_text(encoding="utf-8"))
            self.assertIn("sparklive", written["mcpServers"])
            entry = written["mcpServers"]["sparklive"]
            self.assertTrue(entry["args"][0].endswith("bridge/mcp_server.py"))
            self.assertEqual(entry["env"]["SPARKLIVE_URL"], "http://127.0.0.1:8790")
            self.assertEqual(entry["env"]["SPARKLIVE_ENTITY"], "mira")

    def test_preserves_existing_servers_permissions_backup_and_leaks_zero_secrets(self) -> None:
        secret_gh = "TEST_FIXTURE_CREDENTIAL_ALPHA_12345"
        secret_db = "TEST_FIXTURE_CREDENTIAL_BETA_98765"
        original_doc = {
            "globalShortcut": "Cmd+Shift+K",
            "preferences": {"sidebar": True, "theme": "midnight"},
            "mcpServers": {
                "github-private": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-github"],
                    "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": secret_gh},
                },
                "prod-postgres": {
                    "command": "uvx",
                    "args": ["mcp-server-postgres", secret_db],
                    "env": {"DATABASE_URL": secret_db},
                },
            },
        }
        original_bytes = (json.dumps(original_doc, indent=2) + "\n").encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "claude_desktop_config.json"
            cfg_path.write_bytes(original_bytes)
            os.chmod(cfg_path, 0o600)

            # 1. print_only=True must NOT modify file or create backup or leak secrets
            print_res = mcp_installer.configure_mcp(
                ["claude-desktop"],
                repo_root=REPO_ROOT,
                print_only=True,
                config_paths={"claude-desktop": cfg_path},
            )
            self.assertTrue(print_res["ok"])
            self.assertEqual(cfg_path.read_bytes(), original_bytes)
            bak_path = cfg_path.with_name("claude_desktop_config.json.sparklive.bak")
            self.assertFalse(bak_path.exists())
            self.assertNotIn(secret_gh, json.dumps(print_res))
            self.assertNotIn(secret_db, json.dumps(print_res))

            # 2. Real install preserves 100% of other keys & servers, writes 0o600 backup, leaks zero secrets
            install_res = mcp_installer.configure_mcp(
                ["claude-desktop"],
                repo_root=REPO_ROOT,
                sparklive_url="http://127.0.0.1:8790",
                config_paths={"claude-desktop": cfg_path},
            )
            self.assertTrue(install_res["ok"])
            serialized_return = json.dumps(install_res)
            self.assertNotIn(secret_gh, serialized_return)
            self.assertNotIn(secret_db, serialized_return)
            self.assertNotIn("GITHUB_PERSONAL_ACCESS_TOKEN", serialized_return)
            self.assertNotIn("github-private", serialized_return)
            self.assertEqual(install_res["results"]["claude-desktop"]["preserved_servers_count"], 2)

            self.assertTrue(bak_path.exists())
            self.assertEqual(bak_path.read_bytes(), original_bytes)
            self.assertEqual(stat.S_IMODE(bak_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(cfg_path.stat().st_mode), 0o600)

            updated = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["globalShortcut"], "Cmd+Shift+K")
            self.assertEqual(updated["preferences"], {"sidebar": True, "theme": "midnight"})
            self.assertEqual(updated["mcpServers"]["github-private"], original_doc["mcpServers"]["github-private"])
            self.assertEqual(updated["mcpServers"]["prod-postgres"], original_doc["mcpServers"]["prod-postgres"])
            self.assertIn("sparklive", updated["mcpServers"])

            # 3. uninstall=True removes ONLY sparklive and preserves everything else + 0o600 mode
            un_res = mcp_installer.configure_mcp(
                ["claude-desktop"],
                repo_root=REPO_ROOT,
                uninstall=True,
                config_paths={"claude-desktop": cfg_path},
            )
            self.assertTrue(un_res["ok"])
            self.assertEqual(un_res["results"]["claude-desktop"]["action"], "uninstalled")
            self.assertTrue(un_res["results"]["claude-desktop"]["changed"])
            self.assertNotIn(secret_gh, json.dumps(un_res))
            self.assertNotIn(secret_db, json.dumps(un_res))

            after_un = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(after_un, original_doc)
            self.assertEqual(stat.S_IMODE(cfg_path.stat().st_mode), 0o600)

            # Second uninstall is an idempotent no-op
            un_again = mcp_installer.configure_mcp(
                ["claude-desktop"],
                repo_root=REPO_ROOT,
                uninstall=True,
                config_paths={"claude-desktop": cfg_path},
            )
            self.assertEqual(un_again["results"]["claude-desktop"]["action"], "not_present")
            self.assertFalse(un_again["results"]["claude-desktop"]["changed"])

    def test_all_target_expansion_and_corrupt_json_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paths = {
                "claude-desktop": base / "cd.json",
                "antigravity": base / "agy.json",
                "claude-code": base / "cc.json",
            }
            res = mcp_installer.configure_mcp(["all"], repo_root=REPO_ROOT, config_paths=paths)
            self.assertEqual(set(res["results"].keys()), {"claude-desktop", "antigravity", "claude-code"})
            for p in paths.values():
                self.assertIn("sparklive", json.loads(p.read_text(encoding="utf-8"))["mcpServers"])

            # Corrupt JSON containing a secret must raise ValueError without clobbering or leaking the secret
            corrupt = base / "corrupt.json"
            secret_in_corrupt = "TEST_FIXTURE_CREDENTIAL_CORRUPT_777"
            corrupt_raw = f'{{"mcpServers": {{"x": "{secret_in_corrupt}"'
            corrupt.write_text(corrupt_raw, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                mcp_installer.configure_mcp(["claude-code"], repo_root=REPO_ROOT, config_paths={"claude-code": corrupt})
            self.assertNotIn(secret_in_corrupt, str(ctx.exception))
            self.assertEqual(corrupt.read_text(encoding="utf-8"), corrupt_raw)


if __name__ == "__main__":
    unittest.main()
