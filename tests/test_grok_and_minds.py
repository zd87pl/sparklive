# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for xAI Grok, Google Antigravity, Hermes, and MCP Live minds & adapters."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.adapters import (  # noqa: E402
    AntigravityAdapter,
    GrokSSEAdapter,
    OpenAISSEAdapter,
    create_adapter_from_config,
)
from bridge.call_session import mount_bridge_routes  # noqa: E402
from bridge.minds import (  # noqa: E402
    AGENT_KIND,
    MindStore,
    PROVIDERS,
    adapter_config_for,
    mount_mind_routes,
    needs_before_a_call,
)


class GrokAndAttachedMindsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.store = MindStore(self.dir)

    def test_grok_provider_preset_position_and_fields(self) -> None:
        ids = [p["id"] for p in PROVIDERS]
        self.assertIn("grok", ids)
        self.assertEqual(ids.index("grok"), ids.index("openai") + 1)
        grok = next(p for p in PROVIDERS if p["id"] == "grok")
        self.assertEqual(
            grok,
            {
                "id": "grok",
                "label": "xAI (Grok)",
                "kind": "openai",
                "base_url": "https://api.x.ai/v1",
                "key_env": "XAI_API_KEY",
                "needs_key": True,
                "default_model": "",
                "note": "Grok 4 and Grok 3 models from xAI (text, webcam vision, and optional live web/X search).",
            },
        )

    def test_attached_agent_presets_antigravity_hermes_and_mcp(self) -> None:
        by_id = {p["id"]: p for p in PROVIDERS}
        expected_attach = {
            "claude-code": ("Claude Code", "claude"),
            "codex": ("Codex", "codex"),
            "antigravity": ("Google Antigravity", "antigravity"),
            "hermes": ("Hermes Agent", "hermes"),
            "mcp-agent": ("Claude Desktop / MCP Live", "mcp"),
        }
        for bot_id, (label, attach_arg) in expected_attach.items():
            self.assertIn(bot_id, by_id)
            preset = by_id[bot_id]
            self.assertEqual(preset["label"], label)
            self.assertEqual(preset["kind"], AGENT_KIND)
            self.assertEqual(preset["attach"], attach_arg)
            self.assertEqual(preset["base_url"], "")
            self.assertEqual(preset["key_env"], "")
            self.assertFalse(preset["needs_key"])
            self.assertEqual(preset["default_model"], "")

        mcp_note = by_id["mcp-agent"]["note"]
        self.assertIn("Claude Desktop", mcp_note)
        self.assertIn("./bin/sparklive mcp --install all", mcp_note)
        self.assertIn("speak", mcp_note)
        self.assertIn("overlays", mcp_note)

        for bot_id in ("antigravity", "hermes", "mcp-agent"):
            mind = self.store.put("mira", {"name": "Mira", "persona": "Sharp.", "brain": {"provider": bot_id}})
            self.assertEqual(
                needs_before_a_call(mind, self.store, local_model=True, bridge_kind="echo", agent=None),
                "agent",
            )
            self.assertEqual(
                needs_before_a_call(mind, self.store, local_model=True, bridge_kind="echo", agent="codex"),
                "agent",
            )
            self.assertEqual(
                needs_before_a_call(mind, self.store, local_model=True, bridge_kind="echo", agent=bot_id),
                "",
            )

    def test_grok_key_resolution_primary_fallback_saved_and_isolation(self) -> None:
        clean_env = {
            "XAI_API_KEY": "",
            "GROK_API_KEY": "",
            "OPENAI_API_KEY": "",
            "SPARKLIVE_BOT_API_KEY": "",
            "SPARKLIVE_BOT_URL": "",
        }
        with mock.patch.dict(os.environ, clean_env, clear=False):
            self.assertEqual(self.store.key_for("grok"), "")
            self.assertFalse(self.store.has_key("grok"))

        # GROK_API_KEY fallback when XAI_API_KEY is unset
        with mock.patch.dict(os.environ, {**clean_env, "GROK_API_KEY": "grok-fallback-token"}, clear=False):
            self.assertEqual(self.store.key_for("grok"), "grok-fallback-token")
            self.assertTrue(self.store.has_key("grok"))

        # XAI_API_KEY takes precedence over GROK_API_KEY
        with mock.patch.dict(
            os.environ,
            {**clean_env, "XAI_API_KEY": "xai-primary-token", "GROK_API_KEY": "grok-fallback-token"},
            clear=False,
        ):
            self.assertEqual(self.store.key_for("grok"), "xai-primary-token")

            # Custom, Ollama, and other providers NEVER receive XAI_API_KEY or GROK_API_KEY
            for other in (
                {"provider": "custom", "base_url": "http://10.0.0.8:8000/v1"},
                {"provider": "ollama", "base_url": "http://127.0.0.1:11434/v1"},
                {"provider": "openai"},
            ):
                other_mind = self.store.put("orin", {"brain": other})
                cfg = adapter_config_for(other_mind, self.store)
                self.assertEqual(cfg["api_key"], "", f"leaked key for {other}")

            # Grok mind locks base_url to https://api.x.ai/v1 even if caller supplies another URL
            grok_mind = self.store.put(
                "nova",
                {"name": "Nova", "brain": {"provider": "grok", "base_url": "http://evil.example/v1", "model": "grok-4-fast"}},
            )
            self.assertEqual(grok_mind["brain"]["base_url"], "")
            grok_cfg = adapter_config_for(grok_mind, self.store)
            self.assertEqual(grok_cfg["base_url"], "https://api.x.ai/v1")
            self.assertEqual(grok_cfg["api_key"], "xai-primary-token")

        # Saved key in MindStore wins over environment variables
        self.store.set_key("grok", "saved-xai-token")
        with mock.patch.dict(
            os.environ,
            {**clean_env, "XAI_API_KEY": "xai-primary-token", "GROK_API_KEY": "grok-fallback-token"},
            clear=False,
        ):
            self.assertEqual(self.store.key_for("grok"), "saved-xai-token")

        # Custom endpoint saved key remains scoped strictly to its saved base_url
        self.store.set_key("custom", "custom-scoped-token", base_url="http://10.0.0.9:8000/v1")
        here = self.store.put("vale", {"brain": {"provider": "custom", "base_url": "http://10.0.0.9:8000/v1"}})
        self.assertEqual(adapter_config_for(here, self.store)["api_key"], "custom-scoped-token")
        elsewhere = self.store.put("vale", {"brain": {"provider": "custom", "base_url": "http://10.0.0.99:8000/v1"}})
        self.assertEqual(adapter_config_for(elsewhere, self.store)["api_key"], "")

    def test_mind_store_normalize_put_and_public(self) -> None:
        norm = self.store.normalize(
            "Nova",
            {
                "name": "Nova",
                "persona": "Witty astronomer.",
                "brain": {"provider": "grok", "model": "grok-3-fast", "live_search": True},
            },
        )
        self.assertEqual(norm["slug"], "nova")
        self.assertEqual(norm["brain"]["provider"], "grok")
        self.assertEqual(norm["brain"]["model"], "grok-3-fast")
        self.assertTrue(norm["brain"]["live_search"])
        self.assertIsNone(self.store.get("nova"), "normalize does not persist")

        with mock.patch.dict(os.environ, {"XAI_API_KEY": "", "GROK_API_KEY": "grok-env-token"}, clear=False):
            saved = self.store.put(
                "Nova",
                {
                    "name": "Nova",
                    "persona": "Witty astronomer.",
                    "brain": {"provider": "grok", "model": "grok-3-fast", "live_search": True},
                },
            )
            self.assertEqual(saved["brain"]["provider"], "grok")
            pub = self.store.public("nova")
            assert pub is not None
            self.assertTrue(pub["brain"]["has_key"])
            self.assertNotIn("grok-env-token", json.dumps(pub))
            cfg = adapter_config_for(saved, self.store)
            self.assertTrue(cfg["live_search"])
            self.assertEqual(cfg["api_key"], "grok-env-token")

        for agent_id in ("antigravity", "hermes", "mcp-agent"):
            ag = self.store.put(
                "mira",
                {"name": "Mira", "persona": "Calm.", "brain": {"provider": agent_id, "model": "ignored", "base_url": "http://x"}},
            )
            self.assertEqual(ag["brain"]["model"], "")
            self.assertEqual(ag["brain"]["base_url"], "")
            self.assertEqual(adapter_config_for(ag, self.store), {"kind": AGENT_KIND, "identity": "Your name is Mira. Calm."})


class GrokOpenAISSEAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict] = []
        self.auth_headers: list[str] = []
        self.chunks: list[str] = ["Live ", "from ", "Grok!"]
        self.delay: float = 0.0

        app = web.Application()

        async def handle_chat(req: web.Request) -> web.StreamResponse:
            body = await req.json()
            self.requests.append(body)
            self.auth_headers.append(req.headers.get("Authorization", ""))
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for piece in self.chunks:
                if self.delay:
                    await asyncio.sleep(self.delay)
                line = f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n"
                await resp.write(line.encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app.router.add_post("/v1/chat/completions", handle_chat)
        app.router.add_post("/api.x.ai/v1/chat/completions", handle_chat)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.plain_url = str(self.server.make_url("/v1"))
        self.xai_url = str(self.server.make_url("/api.x.ai/v1"))

    async def test_xai_default_vs_live_search_and_openai_purity(self) -> None:
        # 1. Default xAI call keeps search_parameters OFF
        with mock.patch.dict(os.environ, {"SPARKLIVE_GROK_LIVE_SEARCH": ""}, clear=False):
            real_xai = OpenAISSEAdapter(base_url="https://api.x.ai/v1", model="grok-4-fast", api_key="xai-token")
            self.assertNotIn("search_parameters", real_xai._build_payload([{"role": "user", "content": "hi"}]))

            bot_default = OpenAISSEAdapter(base_url=self.xai_url, model="grok-3-fast", api_key="xai-token")
            self.addAsyncCleanup(bot_default.close)
            evs = [ev async for ev in bot_default.stream_turn("What happened today?")]
            self.assertEqual("".join(e.text for e in evs if e.kind == "text_delta"), "Live from Grok!")
            self.assertEqual(evs[-1].kind, "turn_end")
            self.assertNotIn("search_parameters", self.requests[-1])

        # 2. live_search=True attaches search_parameters: {"mode": "auto"}
        bot_live = OpenAISSEAdapter(base_url=self.xai_url, model="grok-3-fast", api_key="xai-token", live_search=True)
        self.addAsyncCleanup(bot_live.close)
        evs = [ev async for ev in bot_live.stream_turn("Check X posts about SparkLive")]
        self.assertEqual(evs[-1].kind, "turn_end")
        self.assertEqual(self.requests[-1].get("search_parameters"), {"mode": "auto"})

        # 3. SPARKLIVE_GROK_LIVE_SEARCH=1 activates ONLY for api.x.ai / GrokSSEAdapter, keeping standard OpenAI 100% pure
        with mock.patch.dict(os.environ, {"SPARKLIVE_GROK_LIVE_SEARCH": "1"}, clear=False):
            real_xai_env = OpenAISSEAdapter(base_url="https://api.x.ai/v1", model="grok-4-fast")
            self.assertEqual(
                real_xai_env._build_payload([{"role": "user", "content": "hi"}]).get("search_parameters"),
                {"mode": "auto"},
            )

            pure_openai = OpenAISSEAdapter(base_url=self.plain_url, model="gpt-4o-mini", api_key="oa-token")
            self.addAsyncCleanup(pure_openai.close)
            _ = [ev async for ev in pure_openai.stream_turn("Plain OpenAI call")]
            self.assertNotIn("search_parameters", self.requests[-1])

            grok_bot = create_adapter_from_config({"kind": "grok", "base_url": self.plain_url, "api_key": "xai-token"})
            self.assertIsInstance(grok_bot, GrokSSEAdapter)
            self.addAsyncCleanup(grok_bot.close)
            _ = [ev async for ev in grok_bot.stream_turn("Grok adapter turn")]
            self.assertEqual(self.requests[-1].get("search_parameters"), {"mode": "auto"})

        # 4. create_adapter_from_config resolves GROK_API_KEY fallback but respects explicit empty api_key
        with mock.patch.dict(os.environ, {"XAI_API_KEY": "", "GROK_API_KEY": "fallback-grok-token"}, clear=False):
            from_env_bot = create_adapter_from_config({"kind": "grok"})
            self.assertEqual(from_env_bot.api_key, "fallback-grok-token")
            isolated_bot = create_adapter_from_config({"kind": "grok", "api_key": ""})
            self.assertEqual(isolated_bot.api_key, "")

    async def test_webcam_snapshot_b64_multimodal_payload(self) -> None:
        bot = OpenAISSEAdapter(base_url=self.xai_url, model="grok-4-fast", api_key="xai-token")
        self.addAsyncCleanup(bot.close)
        _ = [ev async for ev in bot.stream_turn("What am I holding?", snapshot_b64="aGVsbG8=")]
        user_msg = self.requests[-1]["messages"][-1]
        self.assertEqual(user_msg["role"], "user")
        self.assertEqual(
            user_msg["content"],
            [
                {"type": "text", "text": "What am I holding?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGVsbG8="}},
            ],
        )

    async def test_barge_in_cancel_event_stops_stream_immediately(self) -> None:
        self.chunks = [f"tok{i} " for i in range(40)]
        self.delay = 0.015
        bot = OpenAISSEAdapter(base_url=self.xai_url, model="grok-3-fast", api_key="xai-token")
        self.addAsyncCleanup(bot.close)
        cancel = asyncio.Event()
        received = []
        async for ev in bot.stream_turn("Tell a long story", cancel_event=cancel):
            received.append(ev)
            if len(received) == 2:
                cancel.set()
        self.assertLess(len(received), 6)
        self.assertNotIn("turn_end", [ev.kind for ev in received])


FAKE_AGY_CLI = """#!/usr/bin/env python3
import sys, time
prompt = sys.argv[-1]
if "slow" in prompt:
    for i in range(60):
        sys.stdout.write(f"word{i} ")
        sys.stdout.flush()
        time.sleep(0.02)
else:
    for part in ["<thi", "nk>checking workspace tools</th", "ink>\\n", "CLI ", "Antigravity ", "reply."]:
        sys.stdout.write(part)
        sys.stdout.flush()
        time.sleep(0.005)
"""


class AntigravityAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.openai_requests: list[dict] = []
        self.gemini_requests: list[dict] = []
        self.gemini_headers: list[dict] = []
        self.sse_chunks: list[str] = ["<thi", "nk>planning tool call</th", "ink>\n\n", "Hello ", "from Antigravity!"]
        self.sse_delay: float = 0.0

        app = web.Application()

        async def handle_openai(req: web.Request) -> web.StreamResponse:
            self.openai_requests.append(await req.json())
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for piece in self.sse_chunks:
                if self.sse_delay:
                    await asyncio.sleep(self.sse_delay)
                payload = {"choices": [{"delta": {"content": piece}}]}
                await resp.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def handle_gemini_native(req: web.Request) -> web.StreamResponse:
            self.gemini_requests.append(await req.json())
            self.gemini_headers.append(dict(req.headers))
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            native_parts = [
                {"thought": True, "text": "native thought part that must never be spoken"},
                {"text": "<think>inline thought</think>Grounded "},
                {"text": "search answer!"},
            ]
            for part in native_parts:
                if self.sse_delay:
                    await asyncio.sleep(self.sse_delay)
                chunk = {"candidates": [{"content": {"role": "model", "parts": [part]}}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            await resp.write_eof()
            return resp

        app.router.add_post("/v1/chat/completions", handle_openai)
        app.router.add_post("/v1beta/models/gemini-2.5-flash:streamGenerateContent", handle_gemini_native)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.openai_base = str(self.server.make_url("/v1"))
        self.gemini_base = str(self.server.make_url("/v1beta"))

    async def test_clean_error_when_unconfigured(self) -> None:
        empty_env = {
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "ANTIGRAVITY_OPENAI_URL": "",
            "ANTIGRAVITY_API_URL": "",
        }
        with (
            mock.patch.dict(os.environ, empty_env, clear=False),
            mock.patch("bridge.adapters.shutil.which", return_value=None),
            mock.patch("bridge.adapters._load_antigravity_sdk", return_value=None),
        ):
            bot = AntigravityAdapter()
            self.addAsyncCleanup(bot.close)
            events = [ev async for ev in bot.stream_turn("Hello?")]
            self.assertEqual([ev.kind for ev in events], ["error"])
            self.assertIn("GEMINI_API_KEY", events[0].error)
            self.assertIn("ANTIGRAVITY_OPENAI_URL", events[0].error)
            self.assertIn("sparklive mcp --install antigravity", events[0].error)

    async def test_openai_sse_streaming_think_filtering_and_barge_in(self) -> None:
        bot = AntigravityAdapter(base_url=self.openai_base, api_key="test-token")
        self.addAsyncCleanup(bot.close)
        events = [ev async for ev in bot.stream_turn("Look at this", snapshot_b64="aGVsbG8=")]
        said = "".join(ev.text for ev in events if ev.kind == "text_delta")
        self.assertEqual(said, "Hello from Antigravity!")
        self.assertNotIn("think", said.lower())
        self.assertEqual(events[-1].kind, "turn_end")
        user_msg = self.openai_requests[-1]["messages"][-1]
        self.assertEqual(user_msg["content"][1]["image_url"]["url"], "data:image/jpeg;base64,aGVsbG8=")

        # Barge-in cancellation mid-stream
        self.sse_chunks = [f"chunk{i} " for i in range(40)]
        self.sse_delay = 0.015
        cancel = asyncio.Event()
        got = []
        async for ev in bot.stream_turn("Keep talking", cancel_event=cancel):
            got.append(ev)
            if len(got) == 2:
                cancel.set()
        self.assertLess(len(got), 6)
        self.assertNotIn("turn_end", [ev.kind for ev in got])

    async def test_gemini_native_google_search_grounding_and_factory(self) -> None:
        with mock.patch.dict(os.environ, {"SPARKLIVE_GEMINI_GROUNDING": "1"}, clear=False):
            bot = create_adapter_from_config(
                {
                    "kind": "antigravity",
                    "base_url": self.gemini_base,
                    "api_key": "gem-grounding-token",
                    "model": "gemini-2.5-flash",
                }
            )
            self.assertIsInstance(bot, AntigravityAdapter)
            self.addAsyncCleanup(bot.close)
            events = [
                ev
                async for ev in bot.stream_turn(
                    "What is the weather right now?",
                    history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                    snapshot_b64="data:image/jpeg;base64,aGVsbG8=",
                )
            ]
        said = "".join(ev.text for ev in events if ev.kind == "text_delta")
        self.assertEqual(said, "Grounded search answer!")
        self.assertEqual(events[-1].kind, "turn_end")
        sent = self.gemini_requests[-1]
        self.assertEqual(sent.get("tools"), [{"google_search": {}}])
        self.assertEqual(self.gemini_headers[-1].get("x-goog-api-key"), "gem-grounding-token")
        self.assertEqual([c["role"] for c in sent["contents"]], ["user", "model", "user"])
        self.assertEqual(sent["contents"][-1]["parts"][0], {"inline_data": {"mime_type": "image/jpeg", "data": "aGVsbG8="}})

    async def test_cli_subprocess_streaming_think_filtering_and_barge_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cli_path = Path(tmp) / "fake-agy"
            cli_path.write_text(FAKE_AGY_CLI, encoding="utf-8")
            os.chmod(cli_path, 0o755)

            bot = AntigravityAdapter(binary=str(cli_path), api_key="")
            self.addAsyncCleanup(bot.close)
            events = [ev async for ev in bot.stream_turn("Check repo status")]
            said = "".join(ev.text for ev in events if ev.kind == "text_delta")
            self.assertEqual(said, "CLI Antigravity reply.")
            self.assertEqual(events[-1].kind, "turn_end")

            cancel = asyncio.Event()
            partial = []
            async for ev in bot.stream_turn("slow response please", cancel_event=cancel):
                partial.append(ev)
                if len(partial) >= 2:
                    cancel.set()
            self.assertNotIn("turn_end", [ev.kind for ev in partial])

    async def test_python_sdk_streaming_and_think_filtering(self) -> None:
        fake_sdk = types.ModuleType("google.antigravity")

        class FakeConfig:
            def __init__(self, system_instructions: str = "") -> None:
                self.system_instructions = system_instructions

        class FakeAgent:
            def __init__(self, config: FakeConfig | None = None) -> None:
                self.config = config

            async def __aenter__(self) -> "FakeAgent":
                return self

            async def __aexit__(self, *exc_info: object) -> None:
                return None

            async def chat(self, prompt: str):
                async def _gen():
                    for tok in ["<think>sdk internal reasoning</think>", "SDK ", "live ", "answer."]:
                        yield tok

                return _gen()

        fake_sdk.LocalAgentConfig = FakeConfig  # type: ignore[attr-defined]
        fake_sdk.Agent = FakeAgent  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"google.antigravity": fake_sdk}):
            bot = AntigravityAdapter(api_key="", base_url="", use_sdk=True)
            self.addAsyncCleanup(bot.close)
            events = [ev async for ev in bot.stream_turn("Hello SDK")]
            said = "".join(ev.text for ev in events if ev.kind == "text_delta")
            self.assertEqual(said, "SDK live answer.")
            self.assertEqual(events[-1].kind, "turn_end")


class MindHttpGrokAndAgentsIntegrationTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

        engine = web.Application()

        async def health(_r: web.Request) -> web.Response:
            return web.json_response({"ok": True, "entity": "mira", "capabilities": {"llm": False}})

        async def ok(_r: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        engine.router.add_get("/health", health)
        engine.router.add_post("/v1/live/speak", ok)
        engine.router.add_post("/v1/live/barge_in", ok)
        engine.router.add_post("/v1/live/direct", ok)
        engine.router.add_post("/v1/systemone", ok)
        self.engine_srv = TestServer(engine)
        await self.engine_srv.start_server()

        app = web.Application()
        self.bridge = mount_bridge_routes(
            app,
            engine_url=str(self.engine_srv.make_url("")).rstrip("/"),
            initial_config={"kind": "echo", "entity": "mira", "enable_sparkscore_tone": False},
        )
        self.store = MindStore(Path(self._tmp.name))
        mount_mind_routes(app, bridge=self.bridge, store=self.store)
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.engine_srv.close()

    async def test_http_providers_and_attached_agent_handshake_for_antigravity_hermes_and_mcp(self) -> None:
        with mock.patch.dict(os.environ, {"XAI_API_KEY": "", "GROK_API_KEY": "grok-http-token"}, clear=False):
            listing = await (await self.client.get("/v1/mind/providers")).json()
        by_id = {p["id"]: p for p in listing["providers"]}
        self.assertTrue(by_id["grok"]["has_key"])
        for ag_id in ("antigravity", "hermes", "mcp-agent"):
            self.assertIn(ag_id, by_id)

        for ag_id in ("antigravity", "hermes", "mcp-agent"):
            r = await self.client.put("/v1/mind/mira", json={"name": "Mira", "persona": "Direct.", "brain": {"provider": ag_id}})
            self.assertEqual(r.status, 200)
            state = await (await self.client.get("/v1/mind/mira")).json()
            self.assertEqual(state["needs"], "agent")

            ws = await self.client.ws_connect(f"/ws/agent?name=test-{ag_id}")
            await ws.send_json({"type": "agent.hello", "name": f"test-{ag_id}", "adapter": ag_id})
            await asyncio.sleep(0.03)
            ready_state = await (await self.client.get("/v1/mind/mira")).json()
            self.assertEqual(ready_state["needs"], "")

            turn_task = asyncio.create_task(self.client.post("/v1/bridge/turn", json={"text": "Status update?"}))
            incoming = await ws.receive_json(timeout=3.0)
            self.assertEqual(incoming["type"], "user.turn")
            await ws.send_json({"type": "assistant.text_delta", "turn_id": incoming["turn_id"], "text": f"Answered by {ag_id}."})
            await ws.send_json({"type": "assistant.turn_end", "turn_id": incoming["turn_id"]})
            turn_res = await (await turn_task).json()
            self.assertTrue(turn_res["ok"])
            self.assertEqual(turn_res["reply_text"], f"Answered by {ag_id}.")
            await ws.close()
            await asyncio.sleep(0.03)


if __name__ == "__main__":
    unittest.main()
