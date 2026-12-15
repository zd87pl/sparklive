# SPDX-License-Identifier: Apache-2.0
"""Tests for per-avatar minds: name, persona, direct-model brain, saved keys, and the Enntity Runtime plug."""

import asyncio
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
import unittest.mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.adapters import create_adapter_from_config
from bridge.call_session import mount_bridge_routes
from bridge.minds import (
    MindStore,
    PROVIDERS,
    adapter_config_for,
    compose_system_prompt,
    mount_mind_routes,
)


class MindStoreUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unknown_avatar_has_no_mind_until_one_is_saved(self):
        store = MindStore(self.dir)
        self.assertIsNone(store.get("nova"))
        saved = store.put("Nova", {"name": "Nova", "persona": "Warm and curious.", "brain": {"provider": "anthropic"}})
        self.assertEqual(saved["slug"], "nova")
        self.assertEqual(saved["brain"]["mode"], "direct")
        self.assertTrue(saved["brain"]["model"], "a provider default model is filled in")
        reloaded = MindStore(self.dir).get("nova")
        self.assertEqual(reloaded["name"], "Nova")
        self.assertEqual(reloaded["persona"], "Warm and curious.")

    def test_put_merges_and_rejects_bad_values(self):
        store = MindStore(self.dir)
        store.put("nova", {"name": "Nova", "persona": "Warm.", "brain": {"provider": "custom", "base_url": "http://x/v1", "model": "m"}})
        merged = store.put("nova", {"persona": "Dry wit."})
        self.assertEqual(merged["name"], "Nova")
        self.assertEqual(merged["persona"], "Dry wit.")
        self.assertEqual(merged["brain"]["model"], "m")
        with self.assertRaises(ValueError):
            store.put("nova", {"brain": {"provider": "no-such-provider"}})
        with self.assertRaises(ValueError):
            store.put("nova", {"brain": {"mode": "telepathy"}})
        with self.assertRaises(ValueError):
            store.put("nova", {"brain": {"provider": "custom", "base_url": "file:///etc/passwd"}})
        with self.assertRaises(ValueError):
            store.put("", {"name": "x"})

    def test_keys_are_stored_privately_and_never_shown(self):
        store = MindStore(self.dir)
        store.set_key("anthropic", "sk-test-123")
        self.assertTrue(store.has_key("anthropic"))
        self.assertEqual(store.key_for("anthropic"), "sk-test-123")
        mode = stat.S_IMODE((self.dir / "secrets.json").stat().st_mode)
        self.assertEqual(mode, 0o600)
        store.put("nova", {"name": "Nova", "brain": {"provider": "anthropic"}})
        self.assertNotIn("sk-test-123", json.dumps(store.public("nova")))
        self.assertNotIn("sk-test-123", (self.dir / "minds.json").read_text())
        self.assertTrue(store.public("nova")["brain"]["has_key"])
        store.set_key("anthropic", "")
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):  # whatever this machine exports
            self.assertFalse(MindStore(self.dir).has_key("anthropic"))

    def test_a_saved_key_is_only_ever_sent_to_the_address_it_was_saved_for(self):
        store = MindStore(self.dir)
        store.set_key("anthropic", "sk-cloud")
        cloud = store.put("nova", {"brain": {"provider": "anthropic", "base_url": "http://elsewhere.example/v1"}})
        self.assertEqual(cloud["brain"]["base_url"], "")
        self.assertEqual(adapter_config_for(cloud, store)["base_url"], "https://api.anthropic.com")

        store.set_key("custom", "sk-mine", base_url="http://10.0.0.5:8000/v1")
        mine = store.put("orin", {"brain": {"provider": "custom", "base_url": "http://10.0.0.5:8000/v1/"}})
        self.assertEqual(adapter_config_for(mine, store)["api_key"], "sk-mine")
        moved = store.put("orin", {"brain": {"base_url": "http://elsewhere.example/v1"}})
        self.assertEqual(adapter_config_for(moved, store)["api_key"], "")
        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_BOT_API_KEY": "sk-env"}):
            self.assertEqual(adapter_config_for(moved, store)["api_key"], "")

        store.set_key("runtime", "rt-token", base_url="wss://home.example/acp")
        there = store.put("vela", {"brain": {"mode": "runtime", "runtime_url": "wss://home.example/acp"}})
        self.assertEqual(adapter_config_for(there, store)["api_key"], "rt-token")
        away = store.put("vela", {"brain": {"runtime_url": "wss://elsewhere.example/acp"}})
        self.assertEqual(adapter_config_for(away, store)["api_key"], "")

    def test_the_environments_key_never_goes_to_an_address_a_caller_chose(self):
        store = MindStore(self.dir)
        with unittest.mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-owner", "ANTHROPIC_API_KEY": "sk-owner-2"}):
            for brain in (
                {"provider": "custom", "base_url": "http://elsewhere.example/v1"},
                {"provider": "ollama", "base_url": "http://elsewhere.example/v1"},
                {"provider": "groq"},  # its own address, and no key of its own: not handed another provider's
            ):
                mind = store.put("nova", {"brain": brain})
                adapter = create_adapter_from_config(adapter_config_for(mind, store))
                self.assertEqual(adapter.api_key, "", brain)
            # the box owner's own startup config still reads it
            self.assertEqual(create_adapter_from_config({"kind": "openai"}).api_key, "sk-owner")

    def test_a_mind_is_filed_under_the_avatars_own_slug(self):
        store = MindStore(self.dir)
        self.assertEqual(store.put("My_Bot", {"name": "A"})["slug"], "my_bot")
        self.assertIsNone(store.get("my-bot"))
        for word in ("providers", "models"):
            with self.assertRaises(ValueError):
                store.put(word, {"name": "x"})
        for word in ("keys", "test"):
            self.assertEqual(store.put(word, {"name": "x"})["slug"], word)

    def test_system_prompt_carries_name_and_persona_without_claiming_a_past(self):
        prompt = compose_system_prompt({"name": "Nova", "persona": "Warm, curious, quick to laugh."})
        self.assertIn("Nova", prompt)
        self.assertIn("Warm, curious, quick to laugh.", prompt)
        self.assertIn("spoken", prompt)
        self.assertIn("do not remember", prompt)
        bare = compose_system_prompt({"name": "", "persona": ""})
        self.assertNotIn("Your name is .", bare)

    def test_adapter_config_per_provider(self):
        store = MindStore(self.dir)
        store.set_key("anthropic", "sk-a")
        a = adapter_config_for(store.put("a", {"name": "A", "brain": {"provider": "anthropic", "model": "claude-x"}}), store)
        self.assertEqual((a["kind"], a["model"], a["api_key"]), ("anthropic", "claude-x", "sk-a"))
        self.assertIn("Your name is A.", a["system_prompt"])
        c = adapter_config_for(
            store.put("c", {"name": "C", "brain": {"provider": "custom", "base_url": "http://10.0.0.2:8100/v1", "model": "m"}}), store
        )
        self.assertEqual((c["kind"], c["base_url"], c["model"]), ("openai", "http://10.0.0.2:8100/v1", "m"))
        loc = adapter_config_for(store.put("l", {"name": "L", "brain": {"provider": "local"}}), store)
        self.assertEqual(loc["kind"], "local-glitter")
        rt = adapter_config_for(store.put("r", {"name": "R", "brain": {"mode": "runtime"}}), store)
        self.assertEqual(rt["kind"], "agent-ws")
        # your own agent, attached from where it is signed in: it is told who it speaks as, and keeps its own rules
        own = adapter_config_for(store.put("m", {"name": "Mira", "persona": "Dry wit.", "brain": {"provider": "claude-code"}}), store)
        self.assertEqual(own, {"kind": "agent-ws", "identity": "Your name is Mira. Dry wit."})
        self.assertEqual(store.get("m")["brain"]["model"], "")

    def test_every_provider_preset_is_well_formed(self):
        ids = [p["id"] for p in PROVIDERS]
        self.assertEqual(len(ids), len(set(ids)))
        for p in PROVIDERS:
            self.assertIn(p["kind"], ("openai", "anthropic", "local-glitter", "agent-ws", "fish-thinker"))
            self.assertTrue(p["label"])
            if p["kind"] == "agent-ws":  # an agent of your own is attached, not called: no address, key or model
                self.assertIn(p["attach"], ("claude", "codex", "antigravity", "hermes", "mcp"))
                self.assertFalse(p["base_url"] or p["key_env"] or p["needs_key"] or p["default_model"], p["id"])
            elif p["id"] not in ("local", "custom"):
                self.assertTrue(p["base_url"].startswith("http"), p["id"])


class MindHttpTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        self.state = Path(self._tmp.name)
        self.upstream_requests: list[dict] = []
        self.spoken: list[dict] = []
        self.active_entity = "nova"
        self.engine_has_no_language_model = False

        mock = web.Application()

        async def health(_req):
            caps = {"llm": not self.engine_has_no_language_model}
            return web.json_response({"ok": True, "entity": self.active_entity, "capabilities": caps})

        async def speak(req):
            self.spoken.append(await req.json())
            return web.json_response({"ok": True})

        async def ok(_req):
            return web.json_response({"ok": True})

        async def chat(req):
            if self.engine_has_no_language_model:
                return web.json_response({"ok": False, "error": "Chat LLM Sparkle not loaded"}, status=503)
            body = await req.json()
            self.upstream_requests.append({"auth": req.headers.get("Authorization", ""), **body})
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            name = "Nova" if "Nova" in body["messages"][0]["content"] else "Orin"
            for c in [f"I'm {name}. ", "Good to see you."]:
                await resp.write(f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n".encode())
                await asyncio.sleep(0.01)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def models(req):
            return web.json_response({"data": [{"id": "fast-1"}, {"id": "fast-2"}], "auth": req.headers.get("Authorization", "")})

        mock.router.add_get("/health", health)
        mock.router.add_post("/v1/live/speak", speak)
        mock.router.add_post("/v1/live/barge_in", ok)
        mock.router.add_post("/v1/live/direct", ok)
        mock.router.add_post("/v1/systemone", ok)
        mock.router.add_post("/v1/chat/completions", chat)
        mock.router.add_get("/v1/models", models)

        async def big_models(req):
            resp = web.StreamResponse(headers={"content-type": "application/json"})
            await resp.prepare(req)
            rows = [{"id": f"vendor/model-{i}", "description": "x" * 1500} for i in range(500)]
            blob = json.dumps({"data": rows}).encode()
            for at in range(0, len(blob), 8192):  # in pieces, the way a real list arrives
                await resp.write(blob[at : at + 8192])
                await asyncio.sleep(0)
            return resp

        async def locked_models(_req):
            return web.json_response({"error": "bad key"}, status=401)

        async def mixed_models(_req):
            return web.json_response({"data": [
                {"id": "vendor/chat-fast", "architecture": {"output_modalities": ["text"]}},
                {"id": "vendor/paints", "architecture": {"output_modalities": ["image", "text"]}},
                {"id": "vendor/chat-vision", "architecture": {"input_modalities": ["image", "text"], "output_modalities": ["text"]}},
                {"id": "text-embedding-9"}, {"id": "tts-2"}, {"id": "whisper-4"},
            ]})

        mock.router.add_get("/mixed/v1/models", mixed_models)
        mock.router.add_get("/big/v1/models", big_models)
        mock.router.add_get("/locked/v1/models", locked_models)
        self.mock_server = TestServer(mock)
        await self.mock_server.start_server()
        self.mock_base = str(self.mock_server.make_url("")).rstrip("/")

        app = web.Application()
        self.bridge = mount_bridge_routes(
            app, engine_url=self.mock_base, initial_config={"kind": "echo", "enable_sparkscore_tone": False}
        )
        self.store = MindStore(self.state)
        mount_mind_routes(app, bridge=self.bridge, store=self.store)
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.mock_server.close()
        self._tmp.cleanup()

    def _brain(self, **extra):
        return {"provider": "custom", "base_url": f"{self.mock_base}/v1", "model": "fast-1", **extra}

    async def test_avatar_without_a_mind_keeps_the_bridge_as_configured(self):
        r = await self.client.post("/v1/bridge/turn", json={"text": "hello"})
        body = await r.json()
        self.assertTrue(body["ok"])
        self.assertIn("I heard you say", body["reply_text"])
        self.assertEqual(self.upstream_requests, [])

    async def test_the_page_is_told_what_an_avatar_still_needs_before_a_call(self):
        """So a first call opens on what to set up, not on an avatar that cannot answer."""

        async def needs(slug: str) -> str:
            return (await (await self.client.get(f"/v1/mind/{slug}")).json())["needs"]

        self.engine_has_no_language_model = True
        self.assertEqual(await needs("mira"), "")  # no mind of her own, and another bot answers for the whole bridge
        await self.client.post("/v1/bridge/config", json={"kind": "local-glitter"})
        self.assertEqual(await needs("mira"), "mind")  # a new install on the default profile
        self.engine_has_no_language_model = False
        self.assertEqual(await needs("mira"), "")  # ... unless the box runs a model
        self.engine_has_no_language_model = True

        await self.client.put("/v1/mind/mira", json={"name": "Mira", "brain": {"provider": "local"}})
        self.assertEqual(await needs("mira"), "mind")  # "This Spark" on a box that runs no model
        await self.client.put("/v1/mind/mira", json={"name": "Mira", "brain": {"provider": "anthropic"}})
        with unittest.mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):  # whatever this machine exports
            self.assertEqual(await needs("mira"), "key")
        await self.client.post("/v1/mind/keys", json={"provider": "anthropic", "api_key": "sk-test"})
        self.assertEqual(await needs("mira"), "")
        await self.client.put("/v1/mind/mira", json={"name": "Mira", "brain": {"mode": "runtime"}})
        self.assertEqual(await needs("mira"), "")  # a Runtime brings its own mind
        await self.client.put("/v1/mind/mira", json={"name": "Mira", "brain": {"mode": "direct", "provider": "claude-code"}})
        self.assertEqual(await needs("mira"), "agent")  # her mind is a Claude Code session, and none is attached
        ws = await self.client.ws_connect("/ws/agent?name=laptop-claude")
        await asyncio.sleep(0.05)
        self.assertEqual(await needs("mira"), "")
        await ws.send_json({"type": "agent.hello", "name": "laptop-codex", "adapter": "codex"})
        await asyncio.sleep(0.05)
        self.assertEqual(await needs("mira"), "agent")  # ... and Codex is not it
        await ws.close()

    async def test_a_box_with_no_language_model_says_what_to_do(self):
        """A new install's first message: the starter avatar has no mind and the box runs no model of its own."""
        self.engine_has_no_language_model = True
        await self.client.post("/v1/bridge/config", json={"kind": "local-glitter"})
        for _ in range(2):  # first with no mind, then with one that names this box
            body = await (await self.client.post("/v1/bridge/turn", json={"text": "hello"})).json()
            self.assertFalse(body["ok"])
            self.assertIn("runs no language model", body["error"])
            self.assertIn("Mind panel", body["error"])
            self.assertNotIn("503", body["error"])
            await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": {"provider": "local"}})

    async def test_config_endpoint_cannot_choose_a_program_to_run(self):
        for field, value in (("binary", "/bin/sh"), ("extra_args", ["-c", "id"]), ("cwd", "/")):
            r = await self.client.post("/v1/bridge/config", json={"kind": "claude-code", field: value})
            body = await r.json()
            self.assertEqual(r.status, 400, body)
            self.assertIn(field, body["error"])
        self.assertEqual(self.bridge.config["kind"], "echo")
        self.assertNotIn("binary", self.bridge.config)

    async def test_a_new_address_over_the_network_does_not_get_the_key_already_held(self):
        await self.client.post("/v1/mind/keys", json={"provider": "custom", "api_key": "sk-secret-9", "base_url": self._brain()["base_url"]})
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": self._brain()})
        await self.client.post("/v1/bridge/turn", json={"text": "hi"})
        self.assertEqual(self.bridge.adapter.api_key, "sk-secret-9")
        r = await self.client.post("/v1/bridge/config", json={"base_url": "http://elsewhere.example/v1"})
        self.assertEqual(r.status, 200)
        self.assertEqual(self.bridge.adapter.base_url, "http://elsewhere.example/v1")
        self.assertEqual(self.bridge.adapter.api_key, "")
        with unittest.mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-owner"}):
            await self.client.post("/v1/bridge/config", json={"kind": "openai", "base_url": "http://other.example/v1"})
            self.assertEqual(self.bridge.adapter.api_key, "")
            r = await self.client.post("/v1/bridge/config", json={"kind": "enntity-runtime", "runtime_url": "ws://elsewhere.example/x"})
            self.assertEqual(self.bridge.config["api_key"], "")
            r = await self.client.post("/v1/bridge/config", json={"kind": "openai", "api_key_env": "ENNTITY_RUNTIME_TOKEN"})
            self.assertEqual(r.status, 400)
            self.assertIn("api_key_env", (await r.json())["error"])
        # a caller who brings a key with the address is taken at their word
        await self.client.post("/v1/bridge/config", json={"kind": "openai", "base_url": f"{self.mock_base}/v1", "api_key": "sk-theirs"})
        self.assertEqual(self.bridge.adapter.api_key, "sk-theirs")

    async def test_a_body_that_is_not_an_object_is_refused_not_crashed_on(self):
        for path, body in (("/v1/mind/keys", []), ("/v1/mind/test", ["x"]), ("/v1/bridge/config", [1])):
            r = await self.client.post(path, json=body)
            self.assertEqual(r.status, 400, path)
        r = await self.client.put("/v1/mind/nova", data='{"brain":{"max_tokens":1e999}}', headers={"content-type": "application/json"})
        self.assertEqual(r.status, 400)
        r = await self.client.get("/v1/mind/models", params={"provider": "custom", "base_url": f"{self.mock_base}/v1?x=1"})
        self.assertEqual(r.status, 400)

    async def test_saved_mind_answers_as_the_avatar_by_name(self):
        r = await self.client.put(
            "/v1/mind/nova", json={"name": "Nova", "persona": "Warm, curious, quick to laugh.", "brain": self._brain()}
        )
        saved = await r.json()
        self.assertTrue(saved["ok"], saved)
        self.assertEqual(saved["mind"]["name"], "Nova")

        r = await self.client.post("/v1/bridge/turn", json={"text": "What's your name?"})
        body = await r.json()
        self.assertTrue(body["ok"], body)
        self.assertIn("I'm Nova.", body["reply_text"])
        sys_msg = self.upstream_requests[-1]["messages"][0]
        self.assertEqual(sys_msg["role"], "system")
        self.assertIn("Your name is Nova.", sys_msg["content"])
        self.assertIn("quick to laugh", sys_msg["content"])
        self.assertTrue(self.upstream_requests[-1]["stream"])
        self.assertTrue(self.spoken, "the reply reached the avatar")

    async def test_switching_avatar_switches_mind_and_forgets_the_other_conversation(self):
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": self._brain()})
        await self.client.put("/v1/mind/orin", json={"name": "Orin", "persona": "Dry.", "brain": self._brain()})
        await self.client.post("/v1/bridge/turn", json={"text": "Remember the word pineapple."})
        self.active_entity = "orin"
        r = await self.client.post("/v1/bridge/turn", json={"text": "Who are you?"})
        body = await r.json()
        self.assertIn("I'm Orin.", body["reply_text"])
        last = self.upstream_requests[-1]["messages"]
        self.assertIn("Your name is Orin.", last[0]["content"])
        self.assertNotIn("pineapple", json.dumps(last))

    async def test_an_avatar_may_be_called_test_or_keys(self):
        for slug in ("test", "keys"):
            r = await self.client.put(f"/v1/mind/{slug}", json={"name": slug.title(), "brain": self._brain()})
            saved = await r.json()
            self.assertTrue(saved["ok"], saved)
            got = await (await self.client.get(f"/v1/mind/{slug}")).json()
            self.assertEqual(got["mind"]["name"], slug.title())
            self.assertEqual((await self.client.delete(f"/v1/mind/{slug}")).status, 200)
        # The routes of those names still do their own work.
        r = await self.client.post("/v1/mind/test", json={"name": "Nova", "brain": self._brain()})
        self.assertIn("first_token_ms", await r.json())
        # A name whose GET is a route of its own is still refused, and says why.
        r = await self.client.put("/v1/mind/models", json={"name": "Models", "brain": self._brain()})
        self.assertEqual(r.status, 400)
        self.assertIn("cannot be an avatar's name", (await r.json())["error"])

    async def test_editing_a_mind_takes_effect_on_the_next_turn(self):
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "persona": "Warm.", "brain": self._brain()})
        await self.client.post("/v1/bridge/turn", json={"text": "hi"})
        await self.client.put("/v1/mind/nova", json={"persona": "Speaks only in questions."})
        await self.client.post("/v1/bridge/turn", json={"text": "hi again"})
        self.assertIn("Speaks only in questions.", self.upstream_requests[-1]["messages"][0]["content"])

    async def test_saved_key_is_sent_upstream_and_never_returned(self):
        r = await self.client.post(
            "/v1/mind/keys", json={"provider": "custom", "api_key": "sk-secret-9", "base_url": self._brain()["base_url"]}
        )
        self.assertEqual((await r.json())["has_key"], True)
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": self._brain()})
        await self.client.post("/v1/bridge/turn", json={"text": "hi"})
        self.assertEqual(self.upstream_requests[-1]["auth"], "Bearer sk-secret-9")
        for path in ("/v1/mind/nova", "/v1/mind/providers", "/v1/bridge/config"):
            text = await (await self.client.get(path)).text()
            self.assertNotIn("sk-secret-9", text, path)

    async def test_test_endpoint_reports_first_word_latency(self):
        r = await self.client.post("/v1/mind/test", json={"name": "Nova", "persona": "Warm.", "brain": self._brain()})
        body = await r.json()
        self.assertTrue(body["ok"], body)
        self.assertIn("I'm Nova.", body["reply"])
        self.assertGreater(body["first_token_ms"], 0)
        self.assertGreaterEqual(body["total_ms"], body["first_token_ms"])
        self.assertEqual(self.spoken, [], "a test never speaks through the avatar")

        r = await self.client.post(
            "/v1/mind/test", json={"brain": {"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "model": "x"}}
        )
        bad = await r.json()
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["error"])

    async def test_models_are_listed_from_the_endpoint(self):
        await self.client.post("/v1/mind/keys", json={"provider": "custom", "api_key": "sk-k"})
        r = await self.client.get("/v1/mind/models", params={"provider": "custom", "base_url": f"{self.mock_base}/v1"})
        body = await r.json()
        self.assertEqual(body["models"], ["fast-1", "fast-2"])

    async def test_a_long_model_list_is_read_whole(self):
        # A provider with hundreds of models answers in many pieces; every one of them is a choice.
        r = await self.client.get("/v1/mind/models", params={"provider": "custom", "base_url": f"{self.mock_base}/big/v1"})
        body = await r.json()
        self.assertTrue(body["ok"], body)
        self.assertEqual(len(body["models"]), 500)
        self.assertEqual(body["models"][-1], "vendor/model-499")

    async def test_only_models_that_can_hold_a_conversation_are_offered(self):
        r = await self.client.get("/v1/mind/models", params={"provider": "custom", "base_url": f"{self.mock_base}/mixed/v1"})
        self.assertEqual((await r.json())["models"], ["vendor/chat-fast", "vendor/chat-vision"])

    async def test_a_refused_key_is_said_plainly(self):
        r = await self.client.get("/v1/mind/models", params={"provider": "custom", "base_url": f"{self.mock_base}/locked/v1"})
        body = await r.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["models"], [])
        self.assertIn("key", body["error"])

    async def test_providers_listing_shows_presets_and_key_state(self):
        body = await (await self.client.get("/v1/mind/providers")).json()
        ids = [p["id"] for p in body["providers"]]
        for want in ("local", "anthropic", "openai", "custom"):
            self.assertIn(want, ids)
        self.assertIn("runtime", body)
        self.assertFalse(body["runtime"]["connected"])

    async def test_runtime_mode_routes_turns_to_the_connected_runtime(self):
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": {"mode": "runtime"}})
        r = await self.client.post("/v1/bridge/turn", json={"text": "hi"})
        self.assertFalse((await r.json())["ok"], "nothing is connected yet")

        ws = await self.client.ws_connect("/ws/agent?name=enntity-runtime")
        await ws.send_json({"type": "agent.hello", "runtime": "enntity", "entity": "Nova", "features": ["memory", "direct"]})
        await asyncio.sleep(0.05)
        status = await (await self.client.get("/v1/mind/providers")).json()
        self.assertTrue(status["runtime"]["connected"])
        self.assertEqual(status["runtime"]["entity"], "Nova")

        turn = asyncio.create_task(self.client.post("/v1/bridge/turn", json={"text": "Do you remember me?"}))
        msg = await ws.receive_json(timeout=3)
        self.assertEqual(msg["type"], "user.turn")
        self.assertEqual(msg["text"], "Do you remember me?")
        self.assertEqual(msg["avatar"], "nova")
        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg["turn_id"], "text": "Of course I do."})
        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg["turn_id"]})
        body = await (await turn).json()
        self.assertEqual(body["reply_text"], "Of course I do.")
        await ws.close()

    async def test_your_own_agent_answers_as_the_avatar_and_the_page_can_see_it_connect(self):
        async def agent() -> dict:
            return (await (await self.client.get("/v1/mind/providers")).json())["agent"]

        listing = (await (await self.client.get("/v1/mind/providers")).json())["providers"]
        self.assertEqual(
            {p["id"]: p.get("attach") for p in listing if p.get("attach")},
            {
                "claude-code": "claude",
                "codex": "codex",
                "antigravity": "antigravity",
                "hermes": "hermes",
                "mcp-agent": "mcp",
            },
        )
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "persona": "Dry wit.", "brain": {"provider": "claude-code"}})
        self.assertEqual(await agent(), {"connected": False, "name": "", "adapter": "", "since": 0, "needs_token": False})  # no light yet
        tried = await (await self.client.post("/v1/mind/test", json={"name": "Nova", "brain": {"provider": "claude-code"}})).json()
        self.assertEqual((tried["ok"], tried["error"]), (False, "No external bot connected to /ws/agent"))

        ws = await self.client.ws_connect("/ws/agent?name=laptop-claude")
        await ws.send_json({"type": "agent.hello", "name": "laptop-claude", "adapter": "claude-code"})
        await asyncio.sleep(0.05)
        now = await agent()
        self.assertEqual((now["connected"], now["name"], now["adapter"]), (True, "laptop-claude", "claude-code"))
        self.assertGreater(now["since"], 0)  # when it attached: a new attachment is checked anew

        # attached is not the same as answering: the editor asks it for one word, as the avatar being edited
        check = asyncio.create_task(self.client.post("/v1/mind/test", json={"name": "Orin", "brain": {"provider": "claude-code"}}))
        msg = await ws.receive_json(timeout=3)
        self.assertEqual(msg["social_hint"], "Your name is Orin.")
        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg["turn_id"], "text": "Hello, I'm Orin."})
        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg["turn_id"]})
        answered = await (await check).json()
        self.assertEqual((answered["ok"], answered["reply"], answered["agent"]["name"]), (True, "Hello, I'm Orin.", "laptop-claude"))

        turn = asyncio.create_task(self.client.post("/v1/bridge/turn", json={"text": "Who are you?"}))
        msg = await ws.receive_json(timeout=3)
        self.assertEqual((msg["type"], msg["text"], msg["avatar"]), ("user.turn", "Who are you?", "nova"))
        self.assertTrue(msg["social_hint"].startswith("Your name is Nova. Dry wit."))  # the session is told who it speaks as
        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg["turn_id"], "text": "Nova, at your service."})
        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg["turn_id"]})
        self.assertEqual((await (await turn).json())["reply_text"], "Nova, at your service.")

        await ws.close()
        await asyncio.sleep(0.05)
        self.assertFalse((await agent())["connected"])
        # another avatar on the same attached agent is not told it is Nova
        await self.client.put("/v1/mind/orin", json={"name": "Orin", "brain": {"mode": "runtime"}})
        self.active_entity = "orin"
        ws = await self.client.ws_connect("/ws/agent?name=runtime")
        turn = asyncio.create_task(self.client.post("/v1/bridge/turn", json={"text": "hi"}))
        msg = await ws.receive_json(timeout=3)
        self.assertNotIn("Nova", msg["social_hint"])
        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg["turn_id"]})
        await turn
        await ws.close()

    async def test_a_check_of_the_attached_agent_never_cuts_across_a_call(self):
        """The agent is one session: a second turn sent to it ends the first."""
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": {"provider": "claude-code"}})
        ws = await self.client.ws_connect("/ws/agent?name=laptop-claude")
        check = {"name": "Nova", "brain": {"provider": "claude-code"}}

        turn = asyncio.create_task(self.client.post("/v1/bridge/turn", json={"text": "hi"}))
        msg = await ws.receive_json(timeout=3)
        refused = await (await self.client.post("/v1/mind/test", json=check)).json()
        self.assertEqual((refused["ok"], refused["error"]), (False, "it is answering on a call right now"))
        await ws.send_json({"type": "assistant.text_delta", "turn_id": msg["turn_id"], "text": "Hello."})
        await ws.send_json({"type": "assistant.turn_end", "turn_id": msg["turn_id"]})
        self.assertEqual((await (await turn).json())["reply_text"], "Hello.")  # the call's turn was left whole

        # a check that is under way gives way to an interruption from the call
        asked = asyncio.create_task(self.client.post("/v1/mind/test", json=check))
        await ws.receive_json(timeout=3)
        await self.bridge.barge_in()
        self.assertEqual((await (await asked).json())["error"], "a call took its turn")
        self.assertEqual((await ws.receive_json(timeout=3))["type"], "user.speech_start")

        # and one that is never answered is given up, and stopped where it runs
        with unittest.mock.patch("bridge.minds.AGENT_TEST_SECONDS", 0.05):
            silent = await (await self.client.post("/v1/mind/test", json=check)).json()
        self.assertEqual((silent["ok"], silent["error"]), (False, "no answer in 0 seconds"))
        await ws.receive_json(timeout=3)  # the check's turn
        self.assertEqual((await ws.receive_json(timeout=3))["type"], "user.speech_start")
        await ws.close()

    async def test_a_bridge_wide_setting_does_not_take_an_avatar_off_its_own_mind(self):
        """`sparklive attach` sets the bridge to the attached agent; an avatar with a saved mind keeps that mind."""
        await self.client.put("/v1/mind/nova", json={"name": "Nova", "brain": self._brain()})
        first = await (await self.client.post("/v1/bridge/turn", json={"text": "hi"})).json()
        self.assertIn("I'm Nova.", first["reply_text"])
        await self.client.post("/v1/bridge/config", json={"kind": "agent-ws"})
        again = await (await self.client.post("/v1/bridge/turn", json={"text": "hi again"})).json()
        self.assertIn("I'm Nova.", again.get("reply_text") or "")
        # and the next avatar still starts a conversation of its own
        await self.client.post("/v1/bridge/config", json={"kind": "agent-ws"})
        await self.client.put("/v1/mind/orin", json={"name": "Orin", "brain": self._brain()})
        self.active_entity = "orin"
        await self.client.post("/v1/bridge/turn", json={"text": "hello"})
        self.assertNotIn("hi again", json.dumps(self.upstream_requests[-1]["messages"]))


if __name__ == "__main__":
    unittest.main()
