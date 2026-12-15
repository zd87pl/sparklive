# SPDX-License-Identifier: Apache-2.0
"""Unit and `/ws/agent` integration tests for `bridge/attach.py` and `bin/sparklive`."""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
from typing import Any
import unittest
from unittest import mock

from aiohttp import web

from bridge.adapters import AgentWSAdapter
from bridge.attach import (
    _StdlibAgyCLIAdapter,
    _StdlibGeminiNativeSSEAdapter,
    _StdlibOpenAISSEAdapter,
    _ThinkBlockFilter,
    _build_local_adapter,
    run_attach_loop,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_sparklive_cli():
    loader = importlib.machinery.SourceFileLoader("sparklive_cli_under_test", str(REPO_ROOT / "bin" / "sparklive"))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(mod)
    return mod


class _MockUpstreamHTTPServer:
    """Local HTTP server recording requests and streaming OpenAI or Gemini SSE responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.models_payload: dict[str, Any] = {
            "data": [
                {"id": "grok-2-image-1212"},
                {"id": "grok-4-0709"},
                {"id": "grok-4-fast"},
            ]
        }
        self.openai_chunks: list[str] = ["<th", "ink>hidden reasoning</thi", "nk>Hello ", "from upstream!"]
        self.gemini_chunks: list[dict[str, Any]] = [
            {"candidates": [{"content": {"parts": [{"thought": True, "text": "internal gemini thought"}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "<think>tag thought</think>Live "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "grounded answer!"}]}}]},
        ]
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append(
                    {
                        "method": "GET",
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "json": None,
                    }
                )
                raw = json.dumps(outer.models_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body_bytes = self.rfile.read(length) if length > 0 else b"{}"
                parsed = json.loads(body_bytes.decode("utf-8"))
                outer.requests.append(
                    {
                        "method": "POST",
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "json": parsed,
                    }
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if ":streamGenerateContent" in self.path:
                    for chunk in outer.gemini_chunks:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                else:
                    for piece in outer.openai_chunks:
                        evt = {"choices": [{"delta": {"content": piece}}]}
                        self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

            def log_message(self, *_args: Any) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class AttachAdapterConstructionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.upstream = _MockUpstreamHTTPServer()
        self.addCleanup(self.upstream.close)

    def test_think_block_filter_handles_split_tags_and_preserves_math(self) -> None:
        flt = _ThinkBlockFilter()
        pieces = ["<th", "ink>step 1\nstep 2</th", "ink>  Hi! ", "3 <", " 5 and <tool_", "call>rm</tool_call>done."]
        out = "".join(flt.push(p) for p in pieces) + flt.flush()
        self.assertEqual(out, "Hi! 3 < 5 and done.")

    def test_grok_requires_key_and_resolves_xai_or_grok_env(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ("XAI_API_KEY", "GROK_API_KEY")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(ValueError) as ctx:
                _build_local_adapter("grok")
            self.assertIn("XAI_API_KEY", str(ctx.exception))
            self.assertIn("Mind panel", str(ctx.exception))

        with mock.patch.dict(os.environ, {**clean_env, "GROK_API_KEY": "test-grok-fallback-key"}, clear=True):
            ad = _build_local_adapter("xai", live_search=True)
            self.assertIsInstance(ad, _StdlibOpenAISSEAdapter)
            assert isinstance(ad, _StdlibOpenAISSEAdapter)
            self.assertEqual(ad.name, "grok")
            self.assertEqual(ad.base_url, "https://api.x.ai/v1")
            self.assertEqual(ad.model, "grok-3-fast")
            self.assertEqual(ad.api_key, "test-grok-fallback-key")
            self.assertEqual(ad.extra_body, {"search_parameters": {"mode": "auto"}})

        with mock.patch.dict(
            os.environ,
            {**clean_env, "XAI_API_KEY": "test-xai-primary", "SPARKLIVE_GROK_LIVE_SEARCH": "1", "SPARKLIVE_GROK_MODEL": "grok-4"},
            clear=True,
        ):
            ad2 = _build_local_adapter("grok")
            assert isinstance(ad2, _StdlibOpenAISSEAdapter)
            self.assertEqual(ad2.api_key, "test-xai-primary")
            self.assertEqual(ad2.model, "grok-4")
            self.assertEqual(ad2.extra_body, {"search_parameters": {"mode": "auto"}})

    def test_grok_auto_model_queries_v1_models(self) -> None:
        ad = _build_local_adapter(
            "grok",
            bot_url=f"{self.upstream.base_url}/v1",
            api_key="test-xai-key",
            model="auto",
        )
        assert isinstance(ad, _StdlibOpenAISSEAdapter)
        self.assertEqual(ad.model, "grok-4-fast")
        self.assertIsNone(ad.extra_body)
        self.assertEqual(self.upstream.requests[-1]["method"], "GET")
        self.assertEqual(self.upstream.requests[-1]["path"], "/v1/models")

    async def test_antigravity_priority_modes_and_missing_config_guidance(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("ANTIGRAVITY_OPENAI_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY", "SPARKLIVE_GEMINI_API_URL")
        }
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch("shutil.which", return_value=None),
            mock.patch("bridge.attach._has_antigravity_sdk", return_value=False),
        ):
            with self.assertRaises(ValueError) as ctx:
                _build_local_adapter("antigravity")
            msg = str(ctx.exception)
            self.assertIn("GEMINI_API_KEY", msg)
            self.assertIn("ANTIGRAVITY_OPENAI_URL", msg)
            self.assertIn("./bin/sparklive mcp --install antigravity", msg)

        # Mode 1: ANTIGRAVITY_OPENAI_URL / --bot-url takes highest priority
        with mock.patch.dict(
            os.environ,
            {**clean_env, "ANTIGRAVITY_OPENAI_URL": f"{self.upstream.base_url}/v1", "GEMINI_API_KEY": "test-gem-key"},
            clear=True,
        ):
            m1 = _build_local_adapter("agy")
            self.assertIsInstance(m1, _StdlibOpenAISSEAdapter)
            self.assertEqual(m1.name, "antigravity")

        # Mode 2: `agy` CLI (--binary or shutil.which("agy")) when --bot-url is unset
        with tempfile.TemporaryDirectory() as tmp:
            fake_agy = Path(tmp) / "fake_agy"
            fake_agy.write_text("#!/bin/sh\nprintf '<think>plan</think>Hello from agy CLI!\\n'\n", encoding="utf-8")
            fake_agy.chmod(0o755)
            with mock.patch.dict(os.environ, {**clean_env, "GEMINI_API_KEY": "test-gem-key"}, clear=True):
                m2 = _build_local_adapter("antigravity", binary=str(fake_agy))
                self.assertIsInstance(m2, _StdlibAgyCLIAdapter)
                self.assertEqual(m2.name, "antigravity")
                events = [ev async for ev in m2.stream_turn("Test CLI turn")]
                spoken = "".join(ev.text for ev in events if ev.kind == "text_delta").strip()
                self.assertEqual(spoken, "Hello from agy CLI!")
                self.assertEqual(events[-1].kind, "turn_end")

        # Mode 3a: GEMINI_API_KEY native streamGenerateContent with Google Search grounding
        with (
            mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "GEMINI_API_KEY": "test-gem-key",
                    "SPARKLIVE_GEMINI_API_URL": f"{self.upstream.base_url}/v1beta",
                },
                clear=True,
            ),
            mock.patch("shutil.which", return_value=None),
        ):
            m3 = _build_local_adapter("antigravity", live_search=True)
            self.assertIsInstance(m3, _StdlibGeminiNativeSSEAdapter)
            assert isinstance(m3, _StdlibGeminiNativeSSEAdapter)
            self.assertEqual(m3.name, "antigravity")
            self.assertTrue(m3.enable_search)

        # Mode 3b: google-antigravity Python SDK fallback when no GEMINI_API_KEY is set
        class _FakeResponse:
            def __aiter__(self):
                async def _gen():
                    for tok in ("<think>sdk-thought</think>", "Hello ", "from SDK!"):
                        yield tok

                return _gen()

        class _FakeAgent:
            def __init__(self, _cfg: Any) -> None:
                pass

            async def __aenter__(self) -> "_FakeAgent":
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def chat(self, _prompt: str) -> _FakeResponse:
                return _FakeResponse()

        fake_pkg = types.ModuleType("google")
        fake_sdk = types.ModuleType("google.antigravity")
        fake_sdk.Agent = _FakeAgent  # type: ignore[attr-defined]
        fake_sdk.LocalAgentConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_sdk.CapabilitiesConfig = lambda **kw: kw  # type: ignore[attr-defined]
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch("shutil.which", return_value=None),
            mock.patch.dict(sys.modules, {"google": fake_pkg, "google.antigravity": fake_sdk}),
        ):
            m_sdk = _build_local_adapter("antigravity")
            self.assertEqual(m_sdk.name, "antigravity")
            sdk_events = [ev async for ev in m_sdk.stream_turn("Hello SDK")]
            sdk_text = "".join(ev.text for ev in sdk_events if ev.kind == "text_delta")
            self.assertEqual(sdk_text, "Hello from SDK!")

    def test_hermes_and_gemini_presets(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("HERMES_API_URL", "SPARKLIVE_BOT_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY")
        }
        with mock.patch.dict(os.environ, {**clean_env, "HERMES_API_URL": "http://127.0.0.1:8642/v1"}, clear=True):
            hermes = _build_local_adapter("hermes")
            assert isinstance(hermes, _StdlibOpenAISSEAdapter)
            self.assertEqual(hermes.name, "hermes")
            self.assertEqual(hermes.base_url, "http://127.0.0.1:8642/v1")

        with mock.patch.dict(os.environ, clean_env, clear=True):
            hermes_default = _build_local_adapter("hermes")
            assert isinstance(hermes_default, _StdlibOpenAISSEAdapter)
            self.assertEqual(hermes_default.name, "hermes")
            self.assertEqual(hermes_default.base_url, "http://127.0.0.1:11434/v1")

        with mock.patch.dict(os.environ, {**clean_env, "GEMINI_API_KEY": "test-gemini-key"}, clear=True):
            gem = _build_local_adapter("gemini")
            assert isinstance(gem, _StdlibOpenAISSEAdapter)
            self.assertEqual(gem.name, "gemini")
            self.assertEqual(gem.model, "gemini-2.5-flash")
            self.assertEqual(gem._endpoint(), "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")

            gem_grounded = _build_local_adapter("gemini", live_search=True)
            self.assertIsInstance(gem_grounded, _StdlibGeminiNativeSSEAdapter)
            self.assertEqual(gem_grounded.name, "gemini")


class AttachWebSocketRoundTripTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.upstream = _MockUpstreamHTTPServer()
        self.agent_ws = AgentWSAdapter()
        self.bridge_configs: list[dict[str, Any]] = []

        app = web.Application()

        async def handle_bridge_cfg(req: web.Request) -> web.Response:
            body = await req.json()
            self.bridge_configs.append(body)
            return web.json_response({"ok": True, "config": body})

        async def handle_ws_agent(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            self.agent_ws.attach(ws, {"name": req.query.get("name", "")})
            try:
                async for msg in ws:
                    if msg.type == web.WSMsgType.TEXT:
                        self.agent_ws.handle_incoming(json.loads(msg.data))
            finally:
                self.agent_ws.detach(ws)
            return ws

        app.router.add_post("/v1/bridge/config", handle_bridge_cfg)
        app.router.add_get("/ws/agent", handle_ws_agent)

        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.gw_url = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()
        self.upstream.close()

    async def _wait_for_agent_hello(self, expected_adapter: str) -> None:
        for _ in range(50):
            if self.agent_ws.connected and self.agent_ws.agent_info.get("adapter") == expected_adapter:
                return
            await asyncio.sleep(0.03)
        self.fail(f"Timed out waiting for adapter={expected_adapter!r}; got {self.agent_ws.agent_info!r}")

    async def test_ws_agent_roundtrip_grok_with_live_search_vision_and_think_stripping(self) -> None:
        task = asyncio.create_task(
            run_attach_loop(
                sparklive_url=self.gw_url,
                bot_kind="grok",
                bot_url=f"{self.upstream.base_url}/v1",
                api_key="test-xai-token",
                live_search=True,
                auto_config=True,
            )
        )
        try:
            await self._wait_for_agent_hello("grok")
            self.assertEqual(self.agent_ws.agent_info.get("name"), "xAI Grok")
            self.assertEqual(self.bridge_configs[-1]["kind"], "agent-ws")

            events = [
                ev
                async for ev in self.agent_ws.stream_turn(
                    "What is happening on X right now?",
                    snapshot_b64="ZmFrZS1qcGVn",
                )
            ]
            reply = "".join(ev.text for ev in events if ev.kind == "text_delta")
            self.assertEqual(reply, "Hello from upstream!")
            self.assertNotIn("<think>", reply)

            post_req = [r for r in self.upstream.requests if r["method"] == "POST"][-1]
            self.assertEqual(post_req["path"], "/v1/chat/completions")
            self.assertEqual(post_req["headers"].get("authorization"), "Bearer test-xai-token")
            self.assertEqual(post_req["json"]["search_parameters"], {"mode": "auto"})
            user_content = post_req["json"]["messages"][-1]["content"]
            self.assertEqual(user_content[1]["image_url"]["url"], "data:image/jpeg;base64,ZmFrZS1qcGVn")
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def test_ws_agent_roundtrip_antigravity_hello_and_google_search_grounding(self) -> None:
        env = {
            "GEMINI_API_KEY": "test-antigravity-gemini-key",
            "SPARKLIVE_GEMINI_API_URL": f"{self.upstream.base_url}/v1beta",
        }
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.dict(os.environ, {"ANTIGRAVITY_OPENAI_URL": ""}, clear=False),
            mock.patch("shutil.which", return_value=None),
        ):
            task = asyncio.create_task(
                run_attach_loop(
                    sparklive_url=self.gw_url,
                    bot_kind="antigravity",
                    live_search=True,
                    auto_config=False,
                )
            )
            try:
                await self._wait_for_agent_hello("antigravity")
                self.assertEqual(self.agent_ws.agent_info.get("name"), "Google Antigravity")
                self.assertEqual(self.agent_ws.agent_info.get("adapter"), "antigravity")

                events = [
                    ev
                    async for ev in self.agent_ws.stream_turn(
                        "Search the web for today's headlines",
                        snapshot_b64="Y2FtZXJhLWZyYW1l",
                    )
                ]
                reply = "".join(ev.text for ev in events if ev.kind == "text_delta")
                self.assertEqual(reply, "Live grounded answer!")
                self.assertNotIn("thought", reply)
                self.assertNotIn("<think>", reply)

                post_req = [r for r in self.upstream.requests if r["method"] == "POST"][-1]
                self.assertIn("/v1beta/models/gemini-2.5-flash:streamGenerateContent", post_req["path"])
                self.assertEqual(post_req["headers"].get("x-goog-api-key"), "test-antigravity-gemini-key")
                self.assertEqual(post_req["json"]["tools"], [{"google_search": {}}])
                parts = post_req["json"]["contents"][-1]["parts"]
                self.assertEqual(parts[0]["inlineData"]["data"], "Y2FtZXJhLWZyYW1l")
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def test_ws_agent_roundtrip_hermes_and_gemini(self) -> None:
        for bot_kind, expected_adapter, expected_name in (
            ("hermes", "hermes", "Hermes Agent"),
            ("gemini", "gemini", "Google Gemini"),
        ):
            task = asyncio.create_task(
                run_attach_loop(
                    sparklive_url=self.gw_url,
                    bot_kind=bot_kind,
                    bot_url=f"{self.upstream.base_url}/v1",
                    api_key="test-token",
                    auto_config=False,
                )
            )
            try:
                await self._wait_for_agent_hello(expected_adapter)
                self.assertEqual(self.agent_ws.agent_info.get("name"), expected_name)
                events = [ev async for ev in self.agent_ws.stream_turn(f"Hello {bot_kind}")]
                reply = "".join(ev.text for ev in events if ev.kind == "text_delta")
                self.assertEqual(reply, "Hello from upstream!")
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                for _ in range(20):
                    if not self.agent_ws.connected:
                        break
                    await asyncio.sleep(0.02)


class SparkLiveCliIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_sparklive_cli()

    def test_attach_cli_parses_grok_antigravity_gemini_and_live_search(self) -> None:
        parser = self.cli.build_parser()

        g_args = parser.parse_args(["attach", "grok", "--live-search", "--model", "auto"])
        self.assertEqual(g_args.bot, "grok")
        self.assertTrue(g_args.live_search)
        self.assertEqual(g_args.model, "auto")

        x_args = parser.parse_args(["attach", "xai", "--live-search"])
        self.assertEqual(x_args.bot, "xai")
        self.assertTrue(x_args.live_search)

        a_args = parser.parse_args(["attach", "antigravity", "--live-search", "--no-auto-config"])
        self.assertEqual(a_args.bot, "antigravity")
        self.assertTrue(a_args.live_search)
        self.assertTrue(a_args.no_auto_config)

        agy_args = parser.parse_args(["attach", "agy"])
        self.assertEqual(agy_args.bot, "agy")
        self.assertFalse(agy_args.live_search)

        gem_args = parser.parse_args(["attach", "gemini", "--live-search"])
        self.assertEqual(gem_args.bot, "gemini")
        self.assertTrue(gem_args.live_search)

        cw_args = parser.parse_args(["attach", "cowork"])
        self.assertEqual(cw_args.bot, "cowork")
        cwr_args = parser.parse_args(["attach", "coworker"])
        self.assertEqual(cwr_args.bot, "coworker")

    def test_cmd_attach_forwards_live_search_and_formats_value_error_cleanly(self) -> None:
        captured: dict[str, Any] = {}

        async def _fake_attach_loop(**kwargs: Any) -> None:
            captured.update(kwargs)

        with mock.patch("bridge.attach.run_attach_loop", side_effect=_fake_attach_loop):
            rc = self.cli.main(["attach", "grok", "--live-search", "--url", "http://127.0.0.1:8790", "--no-auto-config"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["bot_kind"], "grok")
        self.assertTrue(captured["live_search"])
        self.assertFalse(captured["auto_config"])

        err_buf = io.StringIO()
        async def _failing_loop(**_kwargs: Any) -> None:
            raise ValueError("Missing xAI Grok API key")

        with (
            mock.patch("bridge.attach.run_attach_loop", side_effect=_failing_loop),
            contextlib.redirect_stderr(err_buf),
        ):
            rc_err = self.cli.main(["attach", "grok"])
        self.assertEqual(rc_err, 1)
        self.assertIn("Missing xAI Grok API key", err_buf.getvalue())

    def test_mcp_cli_install_print_uninstall_and_bare_stdio_backward_compatibility(self) -> None:
        fake_configure = mock.MagicMock(
            return_value={
                "ok": True,
                "entry": {"command": "python3", "args": ["mcp_server.py"]},
                "targets": {
                    "claude-desktop": {"path": "~/Library/Application Support/Claude/claude_desktop_config.json", "status": "installed"},
                    "antigravity": {"path": "~/.gemini/config/mcp_config.json", "status": "installed"},
                },
            }
        )
        fake_installer_mod = types.ModuleType("bridge.mcp_installer")
        fake_installer_mod.configure_mcp = fake_configure  # type: ignore[attr-defined]

        out_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"bridge.mcp_installer": fake_installer_mod}),
            contextlib.redirect_stdout(out_buf),
        ):
            rc = self.cli.main(
                [
                    "mcp",
                    "--install",
                    "claude-desktop",
                    "--install",
                    "antigravity",
                    "--url",
                    "http://127.0.0.1:8790",
                    "--entity",
                    "mira",
                ]
            )
        self.assertEqual(rc, 0)
        fake_configure.assert_called_once_with(
            targets=["claude-desktop", "antigravity"],
            repo_root=self.cli.REPO_ROOT,
            sparklive_url="http://127.0.0.1:8790",
            entity="mira",
            print_only=False,
            uninstall=False,
        )
        self.assertIn("claude-desktop", out_buf.getvalue())
        self.assertIn("antigravity", out_buf.getvalue())

        # --print-config without --install defaults targets to ["all"] and prints valid JSON config
        fake_configure.reset_mock()
        print_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"bridge.mcp_installer": fake_installer_mod}),
            contextlib.redirect_stdout(print_buf),
        ):
            rc_print = self.cli.main(["mcp", "--print-config"])
        self.assertEqual(rc_print, 0)
        fake_configure.assert_called_once_with(
            targets=["all"],
            repo_root=self.cli.REPO_ROOT,
            sparklive_url=os.environ.get("SPARKLIVE_URL", "http://127.0.0.1:8790"),
            entity="",
            print_only=True,
            uninstall=False,
        )
        self.assertIn('"mcpServers"', print_buf.getvalue())

        # --uninstall with --install claude-code
        fake_configure.reset_mock()
        un_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"bridge.mcp_installer": fake_installer_mod}),
            contextlib.redirect_stdout(un_buf),
        ):
            rc_un = self.cli.main(["mcp", "--install", "claude-code", "--uninstall"])
        self.assertEqual(rc_un, 0)
        fake_configure.assert_called_once_with(
            targets=["claude-code"],
            repo_root=self.cli.REPO_ROOT,
            sparklive_url=os.environ.get("SPARKLIVE_URL", "http://127.0.0.1:8790"),
            entity="",
            print_only=False,
            uninstall=True,
        )

        # Bare `sparklive mcp` invokes `bridge.mcp_server.main()` over stdio without calling mcp_installer
        fake_mcp_main = mock.MagicMock()
        fake_server_mod = types.ModuleType("bridge.mcp_server")
        fake_server_mod.main = fake_mcp_main  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"bridge.mcp_server": fake_server_mod}):
            rc_bare = self.cli.main(["mcp"])
        self.assertEqual(rc_bare, 0)
        fake_mcp_main.assert_called_once_with()

    def test_attach_module_runs_with_zero_pip_dependencies(self) -> None:
        import subprocess

        # `-S` disables site-packages completely, proving pure Python stdlib compatibility
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                    "from bridge.attach import _build_local_adapter, _ThinkBlockFilter; "
                    "ad = _build_local_adapter('grok', api_key='k', live_search=True); "
                    "assert ad.name == 'grok' and ad.extra_body == {'search_parameters': {'mode': 'auto'}}; "
                    "assert (_ThinkBlockFilter().push('<think>x</think>ok')) == 'ok'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cowork_attach_adapter_defaults_and_permission_gate_roundtrip(self) -> None:
        from bridge.attach import _build_local_adapter, _default_agent_name
        from bridge.copilot import CopilotRuntime
        from bridge.memory import MemoryStore

        self.assertEqual(_default_agent_name("cowork"), "Claude Cowork")
        self.assertEqual(_default_agent_name("coworker"), "Claude Cowork")
        ad = _build_local_adapter("cowork", binary="/tmp/custom-claude")
        self.assertTrue(getattr(ad, "cowork_mode", False))
        self.assertTrue(getattr(ad, "permission_prompt_stdio", False))
        self.assertEqual(getattr(ad, "binary", ""), "/tmp/custom-claude")

        async def _verify_gate() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                st = Path(tmp)
                mem = MemoryStore(st, workspace_dir=REPO_ROOT)
                try:
                    cp = CopilotRuntime(state_dir=st, memory=mem, default_workspace=REPO_ROOT)
                    cp.update_config({"enabled": True, "permission_mode": "supervised"})
                    # Read-only tool auto-allows in supervised mode
                    ok_read, _ = await cp.request_external_approval("Read", {"file_path": "README.md"}, source="cowork")
                    self.assertTrue(ok_read)

                    # Write tool pauses for voice/UI approval and resolves when user says "Yes, go ahead"
                    gate_task = asyncio.create_task(
                        cp.request_external_approval("Write", {"file_path": "notes.md"}, source="cowork")
                    )
                    for _ in range(30):
                        if cp.has_pending_approval():
                            break
                        await asyncio.sleep(0.01)
                    self.assertTrue(cp.has_pending_approval())
                    matched, dec, _ = cp.try_resolve_latest_by_voice("Yes, go ahead")
                    self.assertTrue(matched)
                    self.assertEqual(dec, "allow_once")
                    allowed, reason = await gate_task
                    self.assertTrue(allowed)
                    self.assertEqual(reason, "allow_once")
                finally:
                    mem.close()

        asyncio.run(_verify_gate())

    def test_attach_cowork_without_entity_overrides_saved_local_mind_ephemerally_and_ui_cowork_toggle_works(self) -> None:
        """Regression test:
        1) `./bin/sparklive attach cowork` (without `--entity`) must route turns to Cowork even when `mira` has
           `provider: local` saved in `state/minds.json`, and disconnecting must NOT corrupt `state/minds.json`.
        2) Toggling `cowork_enabled: True` in `CopilotRuntime` routes `VoiceCallBridge.run_turn()` directly to Cowork."""
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from bridge.attach import run_attach_loop
        from bridge.call_session import mount_bridge_routes
        from bridge.copilot import CopilotRuntime, mount_copilot_routes
        from bridge.memory import MemoryStore
        from bridge.minds import MindStore, mount_mind_routes

        fake_claude_code = (
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    if msg.get('type') == 'user':\n"
            "        txt = msg['message']['content'][0]['text']\n"
            "        reply = 'Cowork attached reply!' if 'attached' in txt else 'Cowork UI toggle reply!'\n"
            "        sys.stdout.write(json.dumps({'type': 'assistant', 'message': {'id': 'm1', 'content': [{'type': 'text', 'text': reply}]}}) + '\\n')\n"
            "        sys.stdout.write(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False}) + '\\n')\n"
            "        sys.stdout.flush()\n"
        )

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                st = Path(tmp)
                fake_bin = st / "fake-claude"
                fake_bin.write_text(fake_claude_code)
                os.chmod(fake_bin, 0o755)

                async def _eng_health(_r):
                    return web.json_response({"ok": True, "entity": "mira", "capabilities": {"llm": True, "tts": True}})

                async def _eng_ok(_r):
                    return web.json_response({"ok": True})

                async def _eng_sys1(_r):
                    return web.json_response({"answers": {}})

                async def _eng_chat(_r):
                    return web.json_response(
                        {"choices": [{"message": {"role": "assistant", "content": "Local Thinker hijacked!"}}]}
                    )

                eng = web.Application()
                eng.router.add_get("/health", _eng_health)
                eng.router.add_post("/v1/live/speak", _eng_ok)
                eng.router.add_post("/v1/live/barge_in", _eng_ok)
                eng.router.add_post("/v1/live/direct", _eng_ok)
                eng.router.add_post("/v1/systemone", _eng_sys1)
                eng.router.add_post("/v1/chat/completions", _eng_chat)
                eng_srv = TestServer(eng)
                await eng_srv.start_server()
                eng_url = str(eng_srv.make_url("")).rstrip("/")

                gw = web.Application()
                br = mount_bridge_routes(gw, engine_url=eng_url)
                minds = mount_mind_routes(gw, bridge=br, store=MindStore(st))
                minds.put("mira", {"name": "Mira", "persona": "Warm.", "brain": {"provider": "local"}})
                mem = MemoryStore(st, workspace_dir=REPO_ROOT)
                cp = CopilotRuntime(state_dir=st, memory=mem, broadcast_fn=br.broadcast, default_workspace=REPO_ROOT)
                cp.update_config({"enabled": True, "permission_mode": "supervised"})
                mount_copilot_routes(gw, copilot=cp, bridge=br, repo_root=REPO_ROOT)
                gw_srv = TestServer(gw)
                await gw_srv.start_server()
                gw_url = str(gw_srv.make_url("")).rstrip("/")

                try:
                    # Part 1: `attach cowork` with entity="" (omitted!)
                    attach_task = asyncio.create_task(
                        run_attach_loop(
                            sparklive_url=gw_url,
                            bot_kind="cowork",
                            binary=str(fake_bin),
                            entity="",
                            auto_config=True,
                        )
                    )
                    for _ in range(50):
                        if br.agent_ws.connected and br.agent_ws.is_actively_listening("mira"):
                            break
                        await asyncio.sleep(0.02)
                    self.assertTrue(br.agent_ws.is_actively_listening("mira"))

                    res_attached = await br.run_turn(text="Hello attached coworker")
                    self.assertEqual(res_attached["reply_text"], "Cowork attached reply!")
                    # Saved mind on disk was NEVER overwritten to claude-code!
                    self.assertEqual((minds.get("mira") or {})["brain"]["provider"], "local")

                    attach_task.cancel()
                    try:
                        await attach_task
                    except (asyncio.CancelledError, Exception):
                        pass
                    for _ in range(50):
                        if not br.agent_ws.connected:
                            break
                        await asyncio.sleep(0.02)
                    self.assertFalse(br.agent_ws.is_actively_listening("mira"))

                    # Part 2: 1-click Web UI `cowork_enabled: True` toggle
                    with mock.patch("bridge.adapters.resolve_claude_binary", return_value=str(fake_bin)):
                        cp.update_config({"enabled": True, "cowork_enabled": True})
                        res_ui = await br.run_turn(text="Hello UI coworker")
                        self.assertEqual(res_ui["reply_text"], "Cowork UI toggle reply!")
                        cp.update_config({"cowork_enabled": False})
                finally:
                    await cp.close()
                    mem.close()
                    await gw_srv.close()
                    await eng_srv.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
