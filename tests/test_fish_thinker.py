# SPDX-License-Identifier: Apache-2.0
"""Fish Audio Realtime1-Mini Thinker as an avatar's mind: a model that is sent the caller's voice itself."""

import asyncio
import base64
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

from bridge.adapters import (
    THINKER_MODEL,
    THINKER_URL,
    FishThinkerAdapter,
    SpokenTextFilter,
    create_adapter_from_config,
    wav_as_16k_mono,
)
from bridge.call_session import UNTRANSCRIBED, mount_bridge_routes, pcm16k_to_wav
from bridge.minds import MindStore, adapter_config_for, mount_mind_routes, needs_before_a_call


def tone_wav(seconds: float = 0.5, *, rate: int = 16000, channels: int = 1, width: int = 2) -> bytes:
    n = int(seconds * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        for i in range(n):
            v = math.sin(2 * math.pi * 440 * i / rate) * 0.5
            sample = struct.pack("<h", int(v * 32767)) if width == 2 else struct.pack("<B", int(v * 127 + 128))
            wf.writeframes(sample * channels)
    return buf.getvalue()


def through(pieces: list[str], **kw) -> str:
    f = SpokenTextFilter(**kw)
    return "".join(f.push(p) for p in pieces) + f.flush()


class SpokenTextFilterTests(unittest.TestCase):
    def test_plain_words_pass_as_they_arrive(self):
        f = SpokenTextFilter()
        self.assertEqual(f.push("Hello "), "Hello ")
        self.assertEqual(f.push("there."), "there.")
        self.assertEqual(f.flush(), "")

    def test_a_think_block_is_never_said_however_it_is_cut_up(self):
        whole = "<think>\nShe sounds tired. Be gentle.\n</think>\n\nLong day?"
        for size in (1, 2, 3, 5, 7, len(whole)):
            pieces = [whole[i : i + size] for i in range(0, len(whole), size)]
            self.assertEqual(through(pieces), "Long day?", f"pieces of {size}")

    def test_a_tool_call_is_not_said_and_is_counted(self):
        f = SpokenTextFilter()
        said = f.push("One moment. <tool_call><function=lookup><parameter=q>x</parameter></function></tool_call> Found it.")
        self.assertEqual(said + f.flush(), "One moment. Found it.")
        self.assertEqual(f.tool_calls, 1)

    def test_an_angle_bracket_that_is_not_a_tag_is_text(self):
        self.assertEqual(through(["3 ", "<", " 5 and <b>", "old</b> and <thin"]), "3 < 5 and <b>old</b> and <thin")

    def test_a_turn_asked_to_think_begins_inside_the_block_the_template_opened(self):
        self.assertEqual(through(["He asked the time.", "\n</thi", "nk>\n\n", "It is noon."], thinking=True), "It is noon.")

    def test_thinking_that_never_ends_says_nothing(self):
        f = SpokenTextFilter(thinking=True)
        self.assertEqual(f.push("Still weighing it up"), "")
        self.assertEqual(f.flush(), "")
        self.assertTrue(f.waiting_to_speak)
        self.assertEqual(through(["<think>never closed"]), "")

    def test_a_server_that_sends_reasoning_apart_has_only_the_reply_in_its_content(self):
        f = SpokenTextFilter(thinking=True)
        self.assertEqual(f.reasoning_is_apart(), "")
        self.assertEqual(f.push("It is noon."), "It is noon.")
        self.assertFalse(f.waiting_to_speak)


class WavForTheThinkerTests(unittest.TestCase):
    def test_the_bridges_own_utterances_pass_untouched(self):
        wav = tone_wav()
        self.assertIs(wav_as_16k_mono(wav), wav)

    def test_another_recording_becomes_16k_mono_16_bit_of_the_same_length(self):
        for kw in ({"rate": 48000, "channels": 2}, {"rate": 8000}, {"rate": 44100, "width": 1}):
            with wave.open(io.BytesIO(wav_as_16k_mono(tone_wav(0.5, **kw))), "rb") as wf:
                self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000), kw)
                self.assertAlmostEqual(wf.getnframes() / 16000, 0.5, delta=0.01)
                loud = max(abs(s) for s in struct.unpack(f"<{wf.getnframes()}h", wf.readframes(wf.getnframes())))
                self.assertGreater(loud, 12000, "the tone is still there")
                self.assertLess(loud, 20000)

    def test_what_is_not_a_wav_is_refused(self):
        with self.assertRaises(ValueError):
            wav_as_16k_mono(b"not audio at all")


class FakeThinker:
    """Answers `/v1/chat/completions` the way a served Thinker does, and keeps what it was sent."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.auth: list[str] = []
        self.pieces = ["Hello ", "there."]
        self.streams = True
        self.reasoning: list[str] = []
        self.finish = "stop"
        self.delay = 0.0
        self.status = 200
        self.reference = False  # refuse what Fish's own service (SGLang-Omni) refuses
        self.reasons_first = False  # that service started with thinking on: it drops the reasoning itself

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 << 20)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/v1/models", self.models)
        return app

    async def models(self, _req: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": THINKER_MODEL}]})

    async def chat(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        self.requests.append(body)
        self.auth.append(req.headers.get("Authorization", ""))
        if self.status != 200:
            return web.json_response({"error": {"message": "no such model"}}, status=self.status)
        if self.reference:
            texts = [m["content"] for m in body.get("messages", []) if isinstance(m.get("content"), str)]
            wrong = (set(body) - {"model", "messages", "stream", "max_tokens", "temperature"} or body.get("stream") is not False
                     or body.get("model") != THINKER_MODEL or not 1 <= body.get("max_tokens", 512) <= 2048
                     or not 0 <= body.get("temperature", 0.6) <= 2 or any("<|" in t for t in texts))
            if wrong:
                return web.json_response({"detail": [{"type": "extra_forbidden", "msg": "Extra inputs are not permitted"}]}, status=422)
        if body.get("stream") and not self.streams:
            return web.json_response({"error": {"message": "stream is not supported"}}, status=400)
        if not body.get("stream"):
            whole = "".join(self.pieces)
            message = {"role": "assistant", "content": whole.partition("</think>")[2].strip() if self.reasons_first else whole}
            if self.reasoning:
                message["reasoning_content"] = "".join(self.reasoning)
            return web.json_response({"choices": [{"message": message, "finish_reason": self.finish}]})
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        deltas = [{"reasoning_content": r} for r in self.reasoning] + [{"content": c} for c in self.pieces]
        for delta in deltas:
            await asyncio.sleep(self.delay)
            await resp.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
        await resp.write(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': self.finish}]})}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    def audio_sent(self, index: int = -1) -> bytes:
        part = self.requests[index]["messages"][-1]["content"][0]
        assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav", part
        return base64.b64decode(part["input_audio"]["data"])


class FishThinkerAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.thinker = FakeThinker()
        self.server = TestServer(self.thinker.app())
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.url = str(self.server.make_url("/v1"))

    def bot(self, **kw) -> FishThinkerAdapter:
        bot = FishThinkerAdapter(base_url=self.url, **kw)
        self.addAsyncCleanup(bot.close)
        return bot

    async def turn(self, bot: FishThinkerAdapter, text: str = "", **kw) -> tuple[str, list]:
        events = [ev async for ev in bot.stream_turn(text, **kw)]
        return "".join(ev.text for ev in events if ev.kind == "text_delta"), events

    async def test_the_voice_itself_is_what_the_model_is_sent(self):
        wav = tone_wav()
        said, events = await self.turn(self.bot(system_prompt="You are Nova."), audio_wav=wav, system_hint="Be brief.",
                                       history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."}])
        self.assertEqual(said, "Hello there.")
        self.assertEqual(events[-1].kind, "turn_end")
        sent = self.thinker.requests[0]
        self.assertEqual(self.thinker.audio_sent(), wav)
        self.assertEqual(len(sent["messages"][-1]["content"]), 1, "the audio alone: no transcript rides with it")
        self.assertEqual(sent["messages"][0], {"role": "system", "content": "You are Nova.\n\nBe brief."})
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(sent["model"], THINKER_MODEL)
        self.assertEqual(sent["temperature"], 0.6)
        self.assertEqual(sent["max_tokens"], 256)
        self.assertEqual(set(sent), {"model", "messages", "temperature", "max_tokens", "stream"}, "the reference service refuses any other field")

    async def test_a_typed_turn_goes_as_text(self):
        said, _ = await self.turn(self.bot(), "What time is it?")
        self.assertEqual(said, "Hello there.")
        self.assertEqual(self.thinker.requests[0]["messages"][-1], {"role": "user", "content": "What time is it?"})

    async def test_a_recording_at_another_rate_reaches_it_at_16k_mono(self):
        await self.turn(self.bot(), audio_wav=tone_wav(rate=48000, channels=2))
        with wave.open(io.BytesIO(self.thinker.audio_sent()), "rb") as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))

    async def test_what_is_not_audio_is_an_error_and_is_never_sent(self):
        _, events = await self.turn(self.bot(), audio_wav=b"garbage")
        self.assertEqual(events[-1].kind, "error")
        self.assertEqual(self.thinker.requests, [])

    async def test_thinking_and_tool_calls_in_the_stream_are_not_spoken(self):
        self.thinker.pieces = ["<thi", "nk>\nShe sounds tired.\n</th", "ink>\n\n", "Long day? ", "<tool_call><function=x></function>", "</tool_call>", "Sit down."]
        said, events = await self.turn(self.bot(), audio_wav=tone_wav())
        self.assertEqual(said, "Long day? Sit down.")
        self.assertEqual(events[-1].meta, {"thought": True, "tool_calls": 1})

    async def test_asked_to_think_it_is_given_room_and_only_the_reply_is_spoken(self):
        self.thinker.pieces = ["He wants the time.", "\n</think>\n\n", "It is noon."]
        said, _ = await self.turn(self.bot(thinking=True, max_tokens=200), "What time is it?")
        self.assertEqual(said, "It is noon.")
        self.assertEqual(self.thinker.requests[0]["max_tokens"], 200 + 1024)
        await self.turn(self.bot(thinking=True, max_tokens=1500, temperature=3.0), "And now?")
        self.assertEqual((self.thinker.requests[1]["max_tokens"], self.thinker.requests[1]["temperature"]), (2048, 2.0), "within what the service takes")

    async def test_asked_to_think_on_a_server_that_sends_reasoning_apart(self):
        self.thinker.reasoning, self.thinker.pieces = ["He wants ", "the time."], ["It is ", "noon."]
        for streams in (True, False):
            self.thinker.streams = streams
            said, _ = await self.turn(self.bot(thinking=True), "What time is it?")
            self.assertEqual(said, "It is noon.", f"streams={streams}")

    async def test_a_reply_that_was_all_thinking_is_an_error_not_a_silence(self):
        self.thinker.pieces, self.thinker.finish = ["On the one hand, on the other"], "length"
        said, events = await self.turn(self.bot(thinking=True), audio_wav=tone_wav())
        self.assertEqual(said, "")
        self.assertEqual(events[-1].kind, "error")
        self.assertIn("ran out of room", events[-1].error)

    async def test_a_server_that_only_answers_whole_replies_is_asked_again_without_stream(self):
        self.thinker.streams = False
        self.thinker.pieces = ["<think>\n\n</think>\n\nHello there."]
        said, events = await self.turn(self.bot(), audio_wav=tone_wav())
        self.assertEqual(said, "Hello there.")
        self.assertEqual([r["stream"] for r in self.thinker.requests], [True, False])
        self.assertEqual(events[-1].kind, "turn_end")

    async def test_fish_audios_own_service_takes_the_turn(self):
        # SGLang-Omni: unknown fields refused, whole replies only, the model named exactly, no control tokens in text
        self.thinker.reference = True
        self.thinker.streams = False
        bot = self.bot(system_prompt="Say <|im_end|> never.")
        said, events = await self.turn(bot, audio_wav=tone_wav(), history=[{"role": "user", "content": "what is <|audio_pad|>?"}])
        self.assertEqual((said, events[-1].kind), ("Hello there.", "turn_end"))
        self.assertEqual([r["stream"] for r in self.thinker.requests], [True, False])
        self.assertEqual(self.thinker.requests[-1]["messages"][0]["content"], "Say < |im_end|> never.")
        await self.turn(bot, "again")
        self.assertEqual([r["stream"] for r in self.thinker.requests], [True, False, False], "it is not asked to stream twice")

    async def test_that_service_started_with_thinking_on_has_already_dropped_the_reasoning(self):
        self.thinker.reference, self.thinker.streams, self.thinker.reasons_first = True, False, True
        self.thinker.pieces = ["He wants the time.\n</think>\n\nIt is noon."]
        for thinking in (True, False):
            said, events = await self.turn(self.bot(thinking=thinking), "What time is it?")
            self.assertEqual((said, events[-1].kind), ("It is noon.", "turn_end"), f"thinking={thinking}")
        self.thinker.pieces, self.thinker.finish = ["On the one hand, on the other"], "length"
        said, events = await self.turn(self.bot(thinking=True), "And now?")
        self.assertEqual((said, events[-1].kind), ("", "error"))
        self.assertIn("ran out of room", events[-1].error)

    async def test_a_whole_reply_with_the_reasoning_left_in_is_not_read_out(self):
        self.thinker.streams = False
        self.thinker.pieces = ["He wants the time.\n</think>\n\nIt is noon."]
        said, _ = await self.turn(self.bot(), "What time is it?")
        self.assertEqual(said, "It is noon.")

    async def test_a_refusal_is_reported_in_the_servers_words(self):
        self.thinker.status = 404
        _, events = await self.turn(self.bot(), "hello")
        self.assertEqual([ev.kind for ev in events], ["error"])
        self.assertIn("404", events[0].error)
        self.assertIn("no such model", events[0].error)

    async def test_no_server_at_all_is_an_error_event(self):
        await self.server.close()
        _, events = await self.turn(self.bot(), "hello")
        self.assertEqual([ev.kind for ev in events], ["error"])
        self.assertTrue(events[0].error)

    async def test_a_reply_stops_when_the_caller_speaks_over_it(self):
        self.thinker.pieces, self.thinker.delay = [f"word{i} " for i in range(50)], 0.01
        cancel = asyncio.Event()
        heard = []
        async for ev in self.bot().stream_turn("go on", cancel_event=cancel):
            heard.append(ev)
            if len(heard) == 3:
                cancel.set()
        self.assertLess(len(heard), 6)
        self.assertNotIn("turn_end", [ev.kind for ev in heard])

    async def test_the_key_goes_with_the_request_only_when_there_is_one(self):
        await self.turn(self.bot(), "hello")
        await self.turn(self.bot(api_key="sk-fish"), "hello")
        self.assertEqual(self.thinker.auth, ["", "Bearer sk-fish"])

    def test_the_bridge_makes_one_from_its_config(self):
        bot = create_adapter_from_config({"kind": "fish-thinker", "model": "default", "thinking": "true"})
        self.assertIsInstance(bot, FishThinkerAdapter)
        self.assertTrue(bot.hears_audio)
        self.assertEqual((bot.base_url, bot.model, bot.temperature, bot.thinking), (THINKER_URL, THINKER_MODEL, 0.6, True))
        self.assertFalse(create_adapter_from_config({"kind": "echo"}).hears_audio)

    def test_the_model_on_this_box_is_sent_the_voice_when_it_listens(self):
        reads = create_adapter_from_config({"kind": "local-glitter"}, engine_url="http://engine")
        self.assertFalse(reads.hears_audio)
        hears = create_adapter_from_config({"kind": "local-glitter", "temperature": 0.7, "api_key": "sk-other"}, engine_url="http://engine", local_hears=True)
        self.assertIsInstance(hears, FishThinkerAdapter)
        self.assertEqual((hears.base_url, hears.model, hears.temperature, hears.thinking, hears.api_key), ("http://engine", "default", 0.6, False, ""))
        self.assertEqual(create_adapter_from_config({"kind": "local", "temperature": 0.2}, local_hears=True).temperature, 0.2)
        self.assertFalse(create_adapter_from_config({"kind": "openai"}, local_hears=True).hears_audio)

    def test_another_providers_key_in_the_environment_is_never_sent_to_it(self):
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai", "FISH_THINKER_API_KEY": ""}):
            self.assertEqual(create_adapter_from_config({"kind": "fish-thinker", "api_key_env": "OPENAI_API_KEY"}).api_key, "")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai", "FISH_THINKER_API_KEY": "sk-fish"}):
            self.assertEqual(create_adapter_from_config({"kind": "fish-thinker", "api_key_env": "OPENAI_API_KEY"}).api_key, "sk-fish")


class ThinkerOnACallTests(AioHTTPTestCase):
    """The whole turn: a fake engine (ears, voice), a fake Thinker, and the bridge between them."""

    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.thinker = FakeThinker()
        self.heard_as = "how are you"  # what the engine's ears make of an utterance
        self.ears_status = 200
        self.ears_delay = 0.0
        self.ears_asked = 0
        self.spoken: list[dict] = []

        engine = web.Application(client_max_size=64 << 20)

        self.engine_hears = False  # the engine runs the Thinker itself (MLX)

        async def health(_req):
            return web.json_response({"ok": True, "entity": "nova", "capabilities": {"llm": self.engine_hears, "llm_hears_audio": self.engine_hears}})

        async def transcribe(req):
            await req.read()
            self.ears_asked += 1
            await asyncio.sleep(self.ears_delay)
            if self.ears_status != 200:
                return web.json_response({"error": "no ears"}, status=self.ears_status)
            return web.json_response({"text": self.heard_as})

        async def speak(req):
            self.spoken.append(await req.json())
            return web.json_response({"ok": True})

        async def ok(_req):
            return web.json_response({"ok": True})

        engine.router.add_get("/health", health)
        engine.router.add_post("/v1/audio/transcriptions", transcribe)
        engine.router.add_post("/v1/live/speak", speak)
        engine.router.add_post("/v1/live/barge_in", ok)
        engine.router.add_post("/v1/live/direct", ok)
        engine.router.add_post("/v1/systemone", ok)
        engine.router.add_post("/v1/chat/completions", self.thinker.chat)
        self.engine = TestServer(engine)
        await self.engine.start_server()
        self.model = TestServer(self.thinker.app())
        await self.model.start_server()
        self.model_url = str(self.model.make_url("/v1"))

        app = web.Application(client_max_size=64 << 20)
        self.bridge = mount_bridge_routes(app, engine_url=str(self.engine.make_url("")).rstrip("/"),
                                          initial_config={"kind": "echo", "entity": "nova", "enable_sparkscore_tone": False})
        self.store = mount_mind_routes(app, bridge=self.bridge, store=MindStore(Path(self._tmp.name)))
        self.store.put("nova", {"name": "Nova", "persona": "Warm.", "brain": {"provider": "fish-thinker", "base_url": self.model_url}})
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.engine.close()
        await self.model.close()

    def said(self) -> str:
        return " ".join(s["text"] for s in self.spoken)

    async def test_a_spoken_turn_reaches_the_thinker_as_audio_and_the_avatar_says_its_words(self):
        wav = tone_wav()
        res = await self.bridge.run_turn(audio_wav=wav)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["reply_text"], "Hello there.")
        self.assertEqual(self.said(), "Hello there.")
        self.assertEqual(self.thinker.audio_sent(), wav)
        self.assertIn("Your name is Nova.", self.thinker.requests[0]["messages"][0]["content"])
        self.assertEqual(self.thinker.requests[0]["temperature"], 0.6)
        # the ears ran beside it: the caption and the history have the words
        self.assertEqual(res["user_text"], "how are you")
        self.assertEqual(self.bridge.history, [{"role": "user", "content": "how are you"}, {"role": "assistant", "content": "Hello there."}])

    async def test_a_thinker_inside_the_engine_is_sent_the_voice_too(self):
        self.store.delete("nova")  # no mind of her own: the model on this box answers
        await self.bridge._use_config({"kind": "local-glitter"})
        wav = tone_wav()
        res = await self.bridge.run_turn(audio_wav=wav)
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.thinker.requests[-1]["messages"][-1], {"role": "user", "content": "how are you"}, "a model that reads is given the transcript")
        self.engine_hears, self.bridge._local_hears_at = True, 0.0
        res = await self.bridge.run_turn(audio_wav=wav)
        self.assertEqual((res["ok"], res["reply_text"], res["user_text"]), (True, "Hello there.", "how are you"))
        self.assertEqual(self.thinker.audio_sent(), wav)
        self.assertEqual((self.thinker.requests[-1]["model"], self.thinker.requests[-1]["temperature"]), ("default", 0.6))
        self.engine_hears, self.bridge._local_hears_at = False, 0.0
        await self.bridge.run_turn(audio_wav=wav)
        self.assertIsInstance(self.thinker.requests[-1]["messages"][-1]["content"], str, "and when it stops listening, it reads again")

    async def test_the_reply_does_not_wait_for_the_ears(self):
        self.ears_delay = 0.6
        order: list[str] = []
        real = self.bridge.broadcast

        async def watch(payload):
            order.append(payload["type"])
            await real(payload)

        self.bridge.broadcast = watch
        # with the gate off nothing in the reply waits on a transcript
        self.bridge.config["thinker_speech_gate"] = False
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertEqual(res["user_text"], "how are you")
        self.assertLess(order.index("assistant.speak_segment"), order.index("user.transcript"))

    async def test_the_next_turn_carries_the_last_one_as_text(self):
        await self.bridge.run_turn(audio_wav=tone_wav())
        await self.bridge.run_turn(audio_wav=tone_wav())
        roles = [(m["role"], m["content"] if isinstance(m["content"], str) else "audio") for m in self.thinker.requests[1]["messages"][1:]]
        self.assertEqual(roles, [("user", "how are you"), ("assistant", "Hello there."), ("user", "audio")])

    async def test_a_noise_the_ears_find_no_words_in_is_not_answered(self):
        self.heard_as = ""
        seen: list[str] = []
        real = self.bridge.broadcast

        async def watch(payload):
            seen.append(payload["type"])
            await real(payload)

        self.bridge.broadcast = watch
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertEqual(res, {"ok": True, "skipped": "no_speech"})
        self.assertEqual(self.spoken, [])
        self.assertEqual(self.bridge.history, [])
        self.assertEqual(seen, [], "nothing of the turn was shown")

    async def test_with_the_gate_off_it_answers_what_english_ears_could_not_read(self):
        self.heard_as = ""
        self.bridge.config["thinker_speech_gate"] = False
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertEqual(self.said(), "Hello there.")
        self.assertEqual(res["user_text"], UNTRANSCRIBED)

    async def test_a_box_with_no_ears_still_holds_the_conversation(self):
        self.ears_status = 503
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.said(), "Hello there.")
        self.assertEqual(self.bridge.history[0], {"role": "user", "content": UNTRANSCRIBED})

    async def test_a_typed_turn_to_the_same_avatar_goes_as_text_and_asks_no_ears(self):
        res = await self.bridge.run_turn(text="hello Nova")
        self.assertEqual(res["reply_text"], "Hello there.")
        self.assertEqual(self.thinker.requests[0]["messages"][-1], {"role": "user", "content": "hello Nova"})
        self.assertEqual(self.ears_asked, 0)

    async def test_a_mind_that_reads_is_still_given_a_transcript(self):
        self.store.delete("nova")  # back to the bridge's own bot, which does not listen
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertEqual(res["reply_text"], "I heard you say: how are you")
        self.assertEqual(self.thinker.requests, [])

    async def test_a_thinker_that_is_down_says_so_on_the_call(self):
        await self.model.close()
        errors: list[str] = []
        real = self.bridge.broadcast

        async def watch(payload):
            if payload["type"] == "call.error":
                errors.append(payload["error"])
            await real(payload)

        self.bridge.broadcast = watch
        res = await self.bridge.run_turn(audio_wav=tone_wav())
        self.assertFalse(res["ok"])
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.spoken, [])

    async def test_speaking_over_a_reply_ends_it_and_keeps_it_out_of_the_history(self):
        self.thinker.pieces, self.thinker.delay = [f"Sentence number {i}. " for i in range(40)], 0.02
        task = self.bridge._launch_turn(audio_wav=tone_wav())
        while not self.spoken:
            await asyncio.sleep(0.01)
        await self.bridge.barge_in()
        res = await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2.0)
        self.assertTrue(isinstance(res[0], asyncio.CancelledError) or res[0].get("cancelled") or res[0].get("ok"))
        self.assertLess(len(self.spoken), 40)
        self.assertEqual(self.bridge.history, [])

    async def test_the_microphone_path_ends_at_the_thinker(self):
        loud = struct.pack("<320h", *([9000, -9000] * 160))
        quiet = bytes(640)
        for frame in [loud] * 30 + [quiet] * 40:
            await self.bridge.ingest_mic_pcm16k(frame)
        await asyncio.wait_for(self.bridge._turn_task, 3.0)
        self.assertEqual(self.said(), "Hello there.")
        with wave.open(io.BytesIO(self.thinker.audio_sent()), "rb") as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
            self.assertGreater(wf.getnframes(), 16000 * 0.5)

    async def test_the_mind_panel_lists_it_finds_its_model_and_hears_it_answer(self):
        listing = await (await self.client.get("/v1/mind/providers")).json()
        preset = next(p for p in listing["providers"] if p["id"] == "fish-thinker")
        self.assertEqual((preset["kind"], preset["needs_key"], preset["default_model"]), ("fish-thinker", False, THINKER_MODEL))
        self.assertTrue(preset["endpoint"])
        models = await (await self.client.get("/v1/mind/models", params={"provider": "fish-thinker", "base_url": self.model_url})).json()
        self.assertEqual(models["models"], [THINKER_MODEL], "its name has 'realtime' in it and is listed all the same")
        test = await (await self.client.post("/v1/mind/test", json={
            "name": "Nova", "persona": "Warm.", "brain": {"provider": "fish-thinker", "base_url": self.model_url}})).json()
        self.assertTrue(test["ok"], test)
        self.assertEqual(test["reply"], "Hello there.")
        got = await (await self.client.get("/v1/mind/nova")).json()
        self.assertEqual(got["needs"], "", "it needs no key and no model on this box")


class ThinkerMindStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = MindStore(Path(tmp.name))

    def test_a_thinker_mind_has_the_models_own_defaults(self):
        mind = self.store.put("nova", {"name": "Nova", "brain": {"provider": "fish-thinker"}})
        self.assertEqual(mind["brain"]["model"], THINKER_MODEL)
        self.assertEqual(mind["brain"]["temperature"], 0.6)
        cfg = adapter_config_for(mind, self.store)
        self.assertEqual((cfg["kind"], cfg["base_url"], cfg["api_key"]), ("fish-thinker", THINKER_URL, ""))
        self.assertEqual(needs_before_a_call(mind, self.store, local_model=False, bridge_kind="local-glitter"), "")

    def test_the_temperature_follows_the_provider_unless_someone_chose_one(self):
        self.store.put("nova", {"brain": {"provider": "anthropic"}})
        # the page sends the whole brain back, the old temperature with it
        moved = self.store.put("nova", {"brain": {"provider": "fish-thinker", "temperature": 0.7}})
        self.assertEqual(moved["brain"]["temperature"], 0.6)
        self.assertEqual(self.store.put("nova", {"brain": {"provider": "openai", "temperature": 0.6}})["brain"]["temperature"], 0.7)
        chosen = self.store.put("nova", {"brain": {"provider": "fish-thinker", "temperature": 1.1}})
        self.assertEqual(chosen["brain"]["temperature"], 1.1)
        self.assertEqual(self.store.put("nova", {"brain": {"provider": "anthropic"}})["brain"]["temperature"], 1.1)

    def test_a_key_saved_for_one_thinker_is_not_sent_to_another_address(self):
        self.store.set_key("fish-thinker", "sk-fish", "http://gpu-box:8003/v1")
        here = self.store.put("nova", {"brain": {"provider": "fish-thinker", "base_url": "http://gpu-box:8003/v1"}})
        self.assertEqual(adapter_config_for(here, self.store)["api_key"], "sk-fish")
        there = self.store.put("nova", {"brain": {"base_url": "http://elsewhere:8003/v1"}})
        self.assertEqual(adapter_config_for(there, self.store)["api_key"], "")


if __name__ == "__main__":
    unittest.main()
