# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for HTML tag stripping in TTS, streaming deltas, and captions."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import AsyncIterator
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.adapters import BotAdapter, BotEvent
from bridge.call_session import mount_bridge_routes
from bridge.embodiment import (
    StreamingHtmlTagFilter,
    StreamingSentenceSplitter,
    clean_speakable_text,
    strip_html_tags,
)
from engine_mlx.tts import _plan_expressive_clauses, clean_spoken_text
from gateway.webrtc_gateway import create_app


def _stream_html(text: str, size: int, *, preserve_cues: bool = True) -> str:
    flt = StreamingHtmlTagFilter(preserve_cues=preserve_cues)
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    return "".join(flt.push(p) for p in pieces) + flt.flush()


class StreamingHtmlTagFilterTests(unittest.TestCase):
    def test_strips_span_across_all_chunk_boundaries(self):
        raw = "<span>Hello..</span>"
        for size in range(1, len(raw) + 1):
            self.assertEqual(_stream_html(raw, size), "Hello..", f"chunk size={size}")

    def test_strips_attributes_and_quoted_angle_brackets(self):
        raw = '<span class="greet" data-expr="a > b" style=\'color: red\'>Hello..</span>'
        for size in (1, 2, 3, 5, 11, len(raw)):
            self.assertEqual(_stream_html(raw, size), "Hello..", f"chunk size={size}")

    def test_block_and_break_tags_preserve_word_separation(self):
        cases = [
            ("<p>First.</p><p>Second.</p>", "First. Second."),
            ("Hello<br>world", "Hello world"),
            ("Hello<br/>world", "Hello world"),
            ("Hello<br />world", "Hello world"),
            ("<div><p><span>Hello..</span></p></div>", "Hello.."),
            ("<ul><li>One</li><li>Two</li></ul>", "One Two"),
        ]
        for raw, expected in cases:
            for size in (1, 2, 4, len(raw)):
                self.assertEqual(_stream_html(raw, size), expected, f"{raw!r} size={size}")

    def test_strips_html_comments_across_chunks(self):
        raw = "<!-- internal note -->Hello<!-- mid --> world"
        for size in (1, 2, 3, 7, len(raw)):
            self.assertEqual(_stream_html(raw, size), "Hello world", f"chunk size={size}")

    def test_preserves_square_bracket_and_vocal_cues(self):
        raw = "[laughs] <span>Hello..</span> [whispering] <em>secret</em>"
        self.assertEqual(strip_html_tags(raw, preserve_cues=True), "[laughs] Hello.. [whispering] secret")
        self.assertEqual(
            strip_html_tags("<whisper>psst</whisper> <span>normal</span>", preserve_cues=True),
            "<whisper>psst</whisper> normal",
        )
        self.assertEqual(
            strip_html_tags("<whisper>psst</whisper> <span>normal</span>", preserve_cues=False),
            "psst normal",
        )

    def test_preserves_non_html_angle_brackets_and_emoticons(self):
        cases = [
            "3 < 5",
            "x < y and y > z",
            "I <3 this",
            "a <= b and c <- d",
            "ratio <a/b> ok",
            "expr <foo=bar> ok",
            "unclosed <tail",
        ]
        for raw in cases:
            for size in (1, 3, len(raw)):
                self.assertEqual(_stream_html(raw, size), raw, f"{raw!r} size={size}")

    def test_empty_and_tag_only_inputs(self):
        self.assertEqual(strip_html_tags(""), "")
        self.assertEqual(strip_html_tags("<span></span>"), "")
        self.assertEqual(strip_html_tags("<p><br/></p>"), "")

    def test_drops_truncated_closing_tags_and_comments_on_flush(self):
        cases = [
            ("Hello..</sp", "Hello.."),
            ("<span>Hello..</span></p", "Hello.."),
            ("<span>Hello..</span><!-- truncated note", "Hello.."),
        ]
        for raw, expected in cases:
            for size in (1, 2, 5, len(raw)):
                self.assertEqual(_stream_html(raw, size), expected, f"{raw!r} size={size}")


class EmbodimentAndMlxTtsHtmlTests(unittest.TestCase):
    def test_clean_speakable_text_strips_html_and_keeps_cues(self):
        self.assertEqual(clean_speakable_text("<span>Hello..</span>"), "Hello..")
        self.assertEqual(
            clean_speakable_text("<p>[laughs] <b>Oh really?</b></p><p><whisper>secret</whisper></p>"),
            "[laughs] Oh really? [whispering] secret [normal]",
        )
        # Closing vocal cue tags must never leak into spoken text
        for raw in (
            "<soft>Hello</soft>",
            "<excited>Yay!</excited>",
            "<sigh>oh</sigh>",
            "<laugh>haha</laugh>",
            "<normal>back</normal>",
        ):
            cleaned = clean_speakable_text(raw)
            self.assertNotIn("</", cleaned, raw)

    def test_streaming_sentence_splitter_strips_html(self):
        splitter = StreamingSentenceSplitter(first_min_chars=5)
        segs: list[str] = []
        for chunk in ("<span>Hel", "lo..</span> ", "<p>[laughs] How ", "are<br/>you?</p>"):
            segs.extend(splitter.push(chunk))
        segs.extend(splitter.flush())
        joined = " ".join(segs)
        self.assertNotIn("<", joined)
        self.assertNotIn(">", joined)
        self.assertIn("Hello..", joined)
        self.assertIn("[laughs]", joined)
        self.assertIn("How are you?", joined)

    def test_mlx_tts_clean_and_clauses_strip_html_but_keep_cues(self):
        cleaned, cues = clean_spoken_text("<span>[laughs] Hello..</span>")
        self.assertEqual(cleaned, "Hello..")
        self.assertEqual(cues, ["laughs"])

        clauses = _plan_expressive_clauses("<span>Hello..</span>", "warm")
        self.assertEqual(len(clauses), 1)
        self.assertEqual(clauses[0][0], "Hello..")

        whisper_clauses = _plan_expressive_clauses("<p>[whispering] <b>secret</b></p>", "warm")
        self.assertEqual(len(whisper_clauses), 1)
        self.assertEqual(whisper_clauses[0][0], "secret")
        self.assertTrue(whisper_clauses[0][5])

        # Closing vocal cue tags like </soft>, </excited>, </sigh>, </laugh>, </normal> must never leak
        soft_clean, soft_cues = clean_spoken_text("<soft>Hello</soft> world")
        self.assertEqual(soft_clean, "Hello world")
        self.assertIn("soft", soft_cues)
        soft_clauses = _plan_expressive_clauses("<soft>Hello</soft> world", "warm")
        self.assertEqual([(c[0], c[1]) for c in soft_clauses], [("Hello", "soft"), ("world", "warm")])

        for raw, expected in (
            ("<excited>Yay!</excited>", "Yay!"),
            ("<sigh>oh</sigh>", "oh"),
            ("<laugh>haha</laugh>", "haha"),
            ("<normal>back</normal>", "back"),
        ):
            txt, _ = clean_spoken_text(raw)
            self.assertEqual(txt, expected, raw)
            cls = _plan_expressive_clauses(raw, "warm")
            self.assertEqual(" ".join(c[0] for c in cls), expected, raw)

        self.assertEqual(_plan_expressive_clauses("<span></span>", "warm"), [])


class _ChunkedHtmlAdapter(BotAdapter):
    name = "chunked-html-test"

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces

    async def stream_turn(self, user_text: str, **kwargs) -> AsyncIterator[BotEvent]:
        for p in self._pieces:
            yield BotEvent(kind="text_delta", text=p)
        yield BotEvent(kind="turn_end")


class BridgeHtmlStrippingIntegrationTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self.spoken_calls: list[dict] = []

        mock_engine = web.Application()

        async def mock_health(_req):
            return web.json_response({"ok": True, "entity": "mira", "capabilities": {"tts": True, "stt": True}})

        async def mock_speak(req):
            self.spoken_calls.append(await req.json())
            return web.json_response({"ok": True})

        async def mock_barge(_req):
            return web.json_response({"ok": True})

        mock_engine.router.add_get("/health", mock_health)
        mock_engine.router.add_post("/v1/live/speak", mock_speak)
        mock_engine.router.add_post("/v1/live/barge_in", mock_barge)

        self._engine_server = TestServer(mock_engine)
        await self._engine_server.start_server()
        engine_url = str(self._engine_server.make_url("")).rstrip("/")

        app = web.Application()
        self.bridge = mount_bridge_routes(
            app,
            engine_url=engine_url,
            initial_config={
                "kind": "local-glitter",
                "entity": "mira",
                "enable_vision_perception": False,
                "enable_sparkscore_tone": False,
            },
        )
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self._engine_server.close()

    async def test_run_turn_strips_html_from_tts_captions_and_history(self):
        self.bridge.adapter = _ChunkedHtmlAdapter(
            ["<sp", "an>", "Hello..", "</sp", "an> ", "<p>[laughs] Nice", " to<br/>meet you!</p>"]
        )

        ws = await self.client.ws_connect("/ws/call")
        hello = await ws.receive_json()
        self.assertEqual(hello["type"], "bridge.hello")

        res = await self.bridge.run_turn(text="Hi Mira")
        self.assertTrue(res["ok"])
        self.assertEqual(res["reply_text"], "Hello.. [laughs] Nice to meet you!")

        # Drain WS events for this turn
        events: list[dict] = []
        while True:
            try:
                ev = await asyncio.wait_for(ws.receive_json(), timeout=0.5)
                events.append(ev)
                if ev.get("type") == "assistant.turn_end":
                    break
            except asyncio.TimeoutError:
                break
        await ws.close()

        deltas = "".join(e["text"] for e in events if e.get("type") == "assistant.text_delta")
        turn_ends = [e for e in events if e.get("type") == "assistant.turn_end"]
        self.assertEqual(deltas, "Hello.. [laughs] Nice to meet you!")
        self.assertEqual(len(turn_ends), 1)
        self.assertEqual(turn_ends[0]["text"], "Hello.. [laughs] Nice to meet you!")

        # TTS /v1/live/speak payloads contain no HTML tags and preserve [laughs]
        spoken_text = " ".join(c["text"] for c in self.spoken_calls)
        self.assertNotIn("<span>", spoken_text)
        self.assertNotIn("</span>", spoken_text)
        self.assertNotIn("<p>", spoken_text)
        self.assertNotIn("<br", spoken_text)
        self.assertIn("Hello..", spoken_text)
        self.assertIn("[laughs]", spoken_text)
        self.assertIn("Nice to meet you!", spoken_text)

        # Conversation history is clean so HTML tags are not fed back to the model
        self.assertEqual(self.bridge.history[-1], {"role": "assistant", "content": "Hello.. [laughs] Nice to meet you!"})


class WebCaptionSpokenHelperTests(unittest.TestCase):
    def test_web_index_spoken_helper_strips_html_and_cues(self):
        html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
        m = re.search(r"const spoken = [\s\S]*?\.trim\(\);", html)
        self.assertIsNotNone(m, "expected spoken() helper in web/index.html")
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        js = (
            m.group(0)
            + "\n"
            + r"""
const assert = require("assert");
assert.strictEqual(spoken("<span>Hello..</span>"), "Hello..");
assert.strictEqual(spoken('<span class="x" title="a > b">Hello..</span>'), "Hello..");
assert.strictEqual(spoken("<p>First.</p><p>Second.</p>"), "First. Second.");
assert.strictEqual(spoken("Hello<br/>world"), "Hello world");
assert.strictEqual(spoken("[laughs] <span>Hello..</span> [whispering] hi"), "Hello.. hi");
assert.strictEqual(spoken("<whisper>psst</whisper>"), "psst");
assert.strictEqual(spoken("<!-- note -->Hi"), "Hi");
assert.strictEqual(spoken("<span>Hello..</span><!-- truncated"), "Hello..");
assert.strictEqual(spoken("Hello..</sp"), "Hello..");
assert.strictEqual(spoken("3 < 5 and I <3 this"), "3 < 5 and I <3 this");
"""
        )
        proc = subprocess.run([node, "-e", js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class GatewayExternalSpeakHtmlTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self.engine_speaks: list[dict] = []

        mock_engine = web.Application()

        async def mock_health(_req):
            return web.json_response({"ok": True, "entity": "mira", "capabilities": {"tts": True, "stt": True}})

        async def mock_speak(req):
            self.engine_speaks.append(await req.json())
            return web.json_response({"ok": True, "duration_ms": 120.0})

        mock_engine.router.add_get("/health", mock_health)
        mock_engine.router.add_post("/v1/live/speak", mock_speak)

        self._engine_server = TestServer(mock_engine)
        await self._engine_server.start_server()
        self._state = tempfile.TemporaryDirectory()
        env_patch = {f"SPARKLIVE_{k}_DIR": f"{self._state.name}/{k.lower()}" for k in ("STATE", "PACKS", "BANKS")}
        with mock.patch.dict(os.environ, env_patch):
            return create_app(str(self._engine_server.make_url("")).rstrip("/"), REPO_ROOT / "web")

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self._engine_server.close()
        self._state.cleanup()

    async def test_external_speak_strips_html_for_engine_and_captions(self):
        ws = await self.client.ws_connect("/ws/call")
        hello = await ws.receive_json()
        self.assertEqual(hello["type"], "bridge.hello")

        resp = await self.client.post(
            "/v1/live/speak",
            json={"text": "<span>[laughs] Hello..</span>", "queue": False},
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual(len(self.engine_speaks), 1)
        self.assertEqual(self.engine_speaks[0]["text"], "[laughs] Hello..")

        events: list[dict] = []
        while True:
            try:
                ev = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                events.append(ev)
                if ev.get("type") == "assistant.turn_end":
                    break
            except asyncio.TimeoutError:
                break
        await ws.close()

        deltas = [e["text"] for e in events if e.get("type") == "assistant.text_delta"]
        turn_ends = [e["text"] for e in events if e.get("type") == "assistant.turn_end"]
        self.assertEqual(deltas, ["[laughs] Hello.."])
        self.assertEqual(turn_ends, ["[laughs] Hello.."])

    async def test_external_speak_tag_only_returns_empty_without_calling_engine(self):
        resp = await self.client.post("/v1/live/speak", json={"text": "<span></span>"})
        self.assertEqual(resp.status, 200)
        body = await resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["backend"], "empty")
        self.assertEqual(self.engine_speaks, [])


if __name__ == "__main__":
    unittest.main()
