# SPDX-License-Identifier: Apache-2.0
"""Integration tests for Voice-Call Bridge, Bot Adapters, Avatar Studio, Python SDK, and MCP Server."""

import asyncio
import base64
import io
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import unittest.mock
import wave

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from bridge.adapters import OpenAISSEAdapter
from bridge.call_session import EnergyVAD, mount_bridge_routes, pcm16k_to_wav
from studio.api import mount_studio_routes
from studio.builder import (
    DEFAULT_VOICE_SEED_TEXT,
    VOICE_STYLE_PRESETS,
    _level_recording,
    _wav_stats,
    encode_voice,
    portrait_prompt,
    slugify_avatar,
    validate_avatar_request,
)


def make_sine_pcm16k(freq_hz: float, dur_s: float, amp: float = 0.25) -> bytes:
    n = int(16000 * dur_s)
    vals = [int(max(-32767, min(32767, amp * 32767 * math.sin(2 * math.pi * freq_hz * i / 16000.0)))) for i in range(n)]
    return struct.pack(f"<{n}h", *vals)


def make_silence_pcm16k(dur_s: float) -> bytes:
    return b"\x00\x00" * int(16000 * dur_s)


def make_tiny_png() -> bytes:
    # Minimal 1x1 RGB PNG
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )


def _parse_sse(raw: str) -> list[dict]:
    return [json.loads(line[5:].strip()) for line in raw.splitlines() if line.startswith("data:")]


class VadAndStudioUnitTests(unittest.TestCase):
    def test_portraits_are_photoreal_unless_a_style_is_asked_for(self):
        plain = portrait_prompt("a calm woman, short dark bob")
        self.assertTrue(plain.startswith("Photorealistic "))
        self.assertTrue(plain.endswith("a calm woman, short dark bob"))
        for styled in ("an anime girl with silver hair", "watercolor painting of an old sailor", "a 3D cartoon robot-like man"):
            made = portrait_prompt(styled)
            self.assertNotIn("Photorealistic", made)
            self.assertIn("head-and-shoulders portrait of an adult", made)
            self.assertTrue(made.endswith(styled))
        self.assertIn("freckles.", portrait_prompt("a baker", variation="freckles"))

    def test_energy_vad_detects_speech_onset_and_utterance_end(self):
        vad = EnergyVAD(rms_threshold=300.0, onset_frames=3, hangover_frames=5, pre_roll_frames=2)
        ev1 = vad.push_pcm(make_silence_pcm16k(0.2))
        self.assertEqual(ev1, [])
        ev2 = vad.push_pcm(make_sine_pcm16k(220.0, 0.25, amp=0.2))
        self.assertTrue(any(k == "speech_start" for k, _ in ev2))
        ev3 = vad.push_pcm(make_silence_pcm16k(0.2))
        utts = [d for k, d in ev3 if k == "utterance"]
        self.assertEqual(len(utts), 1)
        self.assertGreater(len(utts[0]), 4000)

    def test_studio_validation_enforces_adult_only_and_clean_slugs(self):
        self.assertEqual(slugify_avatar("  Nova Prime! "), "nova-prime")
        self.assertEqual(validate_avatar_request("Nova", portrait_prompt="Warm friendly adult in studio"), [])
        self.assertTrue(validate_avatar_request("admin"))
        self.assertTrue(validate_avatar_request("Nova", portrait_prompt="A 12 year old kid smiling"))


class BridgeAndStudioHttpTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory(prefix="sparklive-test-")
        self.tmp_path = Path(self._tmp.name)
        self.spoken_calls: list[dict] = []
        self.direct_calls: list[dict] = []
        self.scorer_questions: list[list[str]] = []
        self.registered_calls: list[dict] = []
        self.barge_count = 0
        self.engine_cannot_encode_faces = False
        self.voice_encoder = False  # whether the engine's voice pack carries the audio encoder
        self.encoded_recordings: list[bytes] = []
        self.heard: str | None = None  # what the listener hears, when not its usual line
        self.take_seconds = 2.5  # how long the engine speaks for
        self.in_call = False  # whether somebody is in a call with the avatar on stage

        # Dedicated mock Glitter server started before gateway app is frozen
        mock_app = web.Application()

        async def mock_health(_req):
            return web.json_response({"ok": True, "entity": "nova", "capabilities": {"tts": True, "stt": True, "image_gen": True, "voice_encode": self.voice_encoder},
                                      "available_entities": sorted({c["entity"] for c in self.registered_calls})})  # fmt: skip

        async def mock_speak(req):
            body = await req.json()
            self.spoken_calls.append(body)
            return web.json_response({"ok": True})

        async def mock_direct(req):
            body = await req.json()
            self.direct_calls.append(body)
            return web.json_response({"ok": True})

        async def mock_barge(_req):
            self.barge_count += 1
            return web.json_response({"ok": True})

        async def mock_encode_anchor(req):
            if self.engine_cannot_encode_faces:
                return web.json_response({"ok": False}, status=404)
            raw = await req.read()
            if len(raw) != 512 * 512 * 3:
                return web.json_response({"ok": False, "error": f"bad rgb size {len(raw)}"}, status=400)
            lat = bytes(128 * 5 * 16 * 16 * 2)
            return web.json_response(
                {
                    "ok": True,
                    "shape": [128, 5, 16, 16],
                    "dtype": "BF16",
                    "encode_ms": 3.8,
                    "bytes": len(lat),
                    "latent_b64": base64.b64encode(lat).decode("ascii"),
                }
            )

        async def mock_register(req):
            body = await req.json()
            self.registered_calls.append(body)
            return web.json_response({"ok": True, "entity": body.get("entity")})

        async def mock_warm_regs(req):
            body = await req.json()
            return web.json_response({"ok": True, "entity": body.get("entity"), "warmed": 7})

        self.pitches: list[float] = []  # speaking pitch the engine reports, call by call (then 140 Hz)
        self.speech_calls: list[dict] = []
        self.portrait_voice = ""  # whose voice the engine says fits a portrait it is shown
        self.portrait_looks = 0

        async def mock_stt(_req):
            return web.json_response(
                {
                    "ok": True,
                    "text": self.heard or "Hey there, how is the build looking?",
                    "prosody": {
                        "rms_db": -22.0,
                        "brightness_db": -5.5,
                        "f0_median_hz": self.pitches.pop(0) if self.pitches else 140.0,
                        "f0_range_st": 8.5,
                        "f0_end_rise_st": 4.2,
                        "voicing_pct": 85.0,
                        "active_secs": 1.6,
                        "words_per_sec": 4.4,
                    },
                }
            )

        async def mock_speech(req):
            body = await req.json()
            self.speech_calls.append(body)
            wav_raw = pcm16k_to_wav(make_sine_pcm16k(180.0, self.take_seconds, amp=0.15), 16000)
            if body.get("return_codes") or body.get("response_format") == "json":
                codes = [[(cb * 10 + t) % 1024 for t in range(12)] for cb in range(10)]
                return web.json_response(
                    {
                        "ok": True,
                        "sample_rate": 44100,
                        "frames": 12,
                        "wav_b64": base64.b64encode(wav_raw).decode("ascii"),
                        "codes": codes,
                    }
                )
            return web.Response(body=wav_raw, content_type="audio/wav")

        async def mock_encode(req):
            wav = await req.read()
            if not self.voice_encoder:
                return web.json_response({"ok": False, "error": "no audio encoder: the voice pack carries no dac_enc_plan"}, status=501)  # fmt: skip
            if self.voice_encoder == "broken":
                return web.json_response({"ok": False, "error": "failed to deserialize TRT plan"}, status=500)
            if _wav_stats(wav)[0] > 29.7:
                return web.json_response({"ok": False, "error": "recording too long: the audio encoder takes at most 29 seconds"}, status=400)  # fmt: skip
            self.encoded_recordings.append(wav)
            codes = [[(700 + cb + t) % 1024 for t in range(40)] for cb in range(10)]
            return web.json_response({"ok": True, "sample_rate": 44100, "num_frames": 40, "codes": codes})

        async def mock_systemone(req):
            body = await req.json()
            if "voice" in body["questions"]:
                self.portrait_looks += 1
                self.assertTrue(body["images"][0].startswith("data:image/png;base64,"))
                return web.json_response(
                    {"answers": {"voice": {"choice": self.portrait_voice or "unclear", "confidence": 0.99}}}
                )
            self.scorer_questions.append(sorted(body["questions"]))
            if "people_count" in body["questions"]:  # a look through the camera: someone sitting quietly
                return web.json_response(
                    {
                        "answers": {
                            "people_count": {"choice": "one", "confidence": 0.9},
                            "emotion": {"choice": "relaxed", "confidence": 0.9},
                            "attention": {"choice": "engaged_here", "confidence": 0.9},
                            "energy": {"type": "score", "score": 0.0, "confidence": 0.9},
                        }
                    }
                )
            return web.json_response(
                {
                    "answers": {
                        "voiceTone": {"choice": "curious", "confidence": 0.78},
                        "energy": {"type": "score", "score": 4.0, "confidence": 0.9},
                    }
                }
            )

        async def mock_openai_sse(req):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            chunks = ["Oh nice, ", "everything compiled cleanly! ", "Ready to ship it?"]
            for c in chunks:
                line = f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n"
                await resp.write(line.encode("utf-8"))
                await asyncio.sleep(0.01)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def mock_images(req):
            body = await req.json()
            return web.json_response(
                {
                    "created": 1700000000,
                    "model": "flux2-klein-4b",
                    "data": [{"b64_json": base64.b64encode(make_tiny_png()).decode("ascii"), "width": 768, "height": 768}],
                }
            )

        mock_app.router.add_get("/health", mock_health)
        mock_app.router.add_post("/v1/images/generations", mock_images)
        mock_app.router.add_post("/v1/live/speak", mock_speak)
        mock_app.router.add_post("/v1/live/direct", mock_direct)
        mock_app.router.add_post("/v1/live/barge_in", mock_barge)
        mock_app.router.add_post("/v1/live/encode_anchor", mock_encode_anchor)
        mock_app.router.add_post("/v1/live/register_entity", mock_register)
        mock_app.router.add_post("/v1/live/warm_voice_registers", mock_warm_regs)
        mock_app.router.add_post("/v1/audio/transcriptions", mock_stt)
        mock_app.router.add_post("/v1/audio/speech", mock_speech)
        mock_app.router.add_post("/v1/audio/encode", mock_encode)
        mock_app.router.add_post("/v1/systemone", mock_systemone)
        mock_app.router.add_post("/v1/chat/completions", mock_openai_sse)

        self.mock_server = TestServer(mock_app)
        await self.mock_server.start_server()
        self.mock_base = str(self.mock_server.make_url("")).rstrip("/")

        app = web.Application()
        mount_bridge_routes(
            app,
            engine_url=self.mock_base,
            initial_config={"kind": "local-glitter", "entity": "nova", "enable_sparkscore_tone": True},
        )
        mount_studio_routes(
            app,
            engine_url=self.mock_base,
            web_root=REPO_ROOT / "web",
            packs_root=self.tmp_path / "avatars",
            banks_dir=self.tmp_path / "banks",
            is_live_active=lambda: self.in_call,
        )
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.mock_server.close()
        self._tmp.cleanup()

    async def test_openai_sse_bridge_streams_expressive_segments(self):
        async with self.client.post("/v1/bridge/turn", json={"text": "Did the build pass?"}) as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["segments"], 2)
        self.assertEqual(len(self.spoken_calls), 2)
        # The first segment is a punchy exclamation: excited. The question after it is spoken in the
        # same voice, with no cue of its own: a reply keeps the voice it began in.
        self.assertEqual(self.spoken_calls[0]["voice_register"], "excited")
        self.assertEqual(self.spoken_calls[1]["voice_register"], "excited")
        self.assertNotIn("[", self.spoken_calls[1]["text"])
        self.assertTrue(self.spoken_calls[0]["reset_conversation"])
        self.assertFalse(self.spoken_calls[0]["continue_conversation"])

    async def test_a_lively_turn_tells_the_engine_so(self):
        async with self.client.post("/v1/bridge/turn", json={"text": "We won! I can't believe it!"}) as r:
            self.assertTrue((await r.json())["ok"])
        for _ in range(50):
            if any("energy" in c for c in self.direct_calls):
                break
            await asyncio.sleep(0.02)
        # the scorer is asked how lively the moment is in the same call as the tone of voice
        self.assertIn(["energy", "voiceTone"], self.scorer_questions)
        self.assertEqual([c["energy"] for c in self.direct_calls if "energy" in c], [0.75])

    async def test_a_quiet_person_on_camera_calms_the_avatar(self):
        call_ws = await self.client.ws_connect("/ws/call")
        await call_ws.receive_json()
        await call_ws.send_json({"type": "camera.frame", "jpeg_b64": "aGVsbG8="})
        for _ in range(50):
            if self.direct_calls:
                break
            await asyncio.sleep(0.02)
        await call_ws.close()
        self.assertIn(["attention", "emotion", "energy", "people_count"], self.scorer_questions)
        self.assertEqual(self.direct_calls, [{"energy": 0.25, "source": "sparkscore"}])

    async def test_bidirectional_agent_ws_roundtrip_and_barge_in(self):
        # Switch bridge to agent-ws
        async with self.client.post("/v1/bridge/config", json={"kind": "agent-ws"}) as r:
            self.assertEqual(r.status, 200)

        agent_ws = await self.client.ws_connect("/ws/agent?name=test-hermes")
        call_ws = await self.client.ws_connect("/ws/call")
        hello = await call_ws.receive_json()
        self.assertEqual(hello["type"], "bridge.hello")

        async def bot_loop():
            msg = await agent_ws.receive_json()
            self.assertEqual(msg["type"], "user.turn")
            tid = msg["turn_id"]
            await agent_ws.send_json({"type": "assistant.direct", "turn_id": tid, "mood": "smile"})
            await agent_ws.send_json({"type": "assistant.text_delta", "turn_id": tid, "text": "Hello from my custom Hermes bot! "})
            await agent_ws.send_json({"type": "assistant.turn_end", "turn_id": tid})

        bot_task = asyncio.create_task(bot_loop())
        await call_ws.send_json({"type": "user.text", "text": "Hey bot!"})

        seen_end = False
        for _ in range(12):
            ev = await asyncio.wait_for(call_ws.receive_json(), timeout=2.0)
            if ev.get("type") == "assistant.turn_end":
                seen_end = True
                break
        await bot_task
        self.assertTrue(seen_end)
        self.assertTrue(any(c.get("mood") == "smile" for c in self.direct_calls))
        self.assertTrue(any("Hermes bot" in c["text"] for c in self.spoken_calls))

        # Test barge-in
        await call_ws.send_json({"type": "user.barge_in"})
        barge_ev = await asyncio.wait_for(agent_ws.receive_json(), timeout=2.0)
        self.assertEqual(barge_ev["type"], "user.speech_start")
        self.assertGreaterEqual(self.barge_count, 1)

        await call_ws.close()
        await agent_ws.close()

    async def test_studio_roll_voice_and_stage_avatar_pack(self):
        # Roll synthetic voice via mocked Drama 3
        async with self.client.post("/v1/studio/roll-voice", json={"text": "Hello world seed test."}) as r:
            self.assertEqual(r.status, 200)
            rv = await r.json()
        self.assertTrue(rv["ok"])
        self.assertGreater(rv["duration_s"], 2.0)

        # Build avatar pack (skipping GPU compile_bank inside unit test)
        async with self.client.post(
            "/v1/studio/build",
            json={
                "name": "Nova",
                "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                "voice_wav_b64": rv["wav_b64"],
                "voice_ref_text": rv["text"],
                "compile_bank": False,
                "register_live": False,
                "mint_registers": False,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            res = await r.json()
        self.assertTrue(res["ok"])
        self.assertEqual(res["avatar"]["slug"], "nova")
        pack_dir = Path(res["avatar"]["pack_dir"])
        self.assertTrue((pack_dir / "manifest.json").is_file())
        self.assertTrue((pack_dir / "identity" / "home.png").is_file())
        self.assertTrue((pack_dir / "voice" / "reference.wav").is_file())

        async with self.client.get("/v1/studio/avatars") as r:
            listed = await r.json()
        self.assertEqual(len(listed["avatars"]), 1)
        self.assertEqual(listed["avatars"][0]["slug"], "nova")

    async def test_a_recorded_voice_is_refused_where_it_cannot_be_made_into_one(self):
        """A recording becomes a voice through the voice model's audio encoder. A box whose voice pack
        has none used to build the avatar anyway, with no voice of its own: it spoke in a different
        voice every line."""
        recording = pcm16k_to_wav(make_sine_pcm16k(150.0, 6.0, amp=0.2), 16000)
        build = {"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                 "voice_wav_b64": base64.b64encode(recording).decode("ascii"), "voice_ref_text": "Hello."}  # fmt: skip
        self.assertFalse((await (await self.client.get("/v1/studio/avatars")).json())["can_record_voice"])
        for route in ("/v1/studio/build", "/v1/studio/build-stream"):
            async with self.client.post(route, json=build) as r:
                text = await r.text()
            self.assertIn("recording", text)
            self.assertIn("rolled voices", text)
            self.assertNotIn('"ok": true', text)
            self.assertFalse((self.tmp_path / "avatars" / "nova-avatar").exists(), "nothing of the avatar is left behind")

        # nor is anything left behind by a recording the encoder will not take
        self.voice_encoder = True
        build["voice_wav_b64"] = base64.b64encode(pcm16k_to_wav(make_sine_pcm16k(150.0, 16.0), 8000)).decode("ascii")  # 32 s
        async with self.client.post("/v1/studio/build", json=build) as r:
            self.assertEqual(r.status, 400)
            self.assertIn("too long", (await r.json())["error"])
        self.assertFalse((self.tmp_path / "avatars" / "nova-avatar").exists())

    async def test_a_recorded_voice_becomes_the_avatars_voice(self):
        """The engine's audio encoder turns the recording into the codes a rolled voice comes with, so
        the avatar is registered with a voice of its own and its moods are takes in that voice."""
        self.voice_encoder = True
        self.assertTrue((await (await self.client.get("/v1/studio/avatars")).json())["can_record_voice"])
        said = "Hey there, how is the build looking?"
        quiet = make_sine_pcm16k(150.0, 6.0, amp=0.02)
        recording = pcm16k_to_wav(b"\0" * 32000 + quiet + b"\0" * 48000, 16000)  # a second of nothing, a faint voice, more nothing
        async with self.client.post(
            "/v1/studio/build",
            json={"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                  "voice_wav_b64": base64.b64encode(recording).decode("ascii"), "voice_ref_text": said},  # fmt: skip
        ) as r:
            self.assertEqual(r.status, 200, await r.text())
            self.assertTrue((await r.json())["ok"])

        # the encoder heard the recording without its dead air, at a speaking level
        self.assertEqual(len(self.encoded_recordings), 1)
        dur, rms = _wav_stats(self.encoded_recordings[0])
        self.assertAlmostEqual(dur, 6.3, delta=0.1)
        self.assertAlmostEqual(rms, -22.0, delta=1.0)

        ref = json.loads((self.tmp_path / "banks" / "nova_voice_ref.json").read_text())
        self.assertEqual(ref["codes"], [[(700 + cb + t) % 1024 for t in range(40)] for cb in range(10)])
        self.assertEqual(ref["transcript"], said)
        self.assertEqual(self.registered_calls[-1]["entity"], "nova")
        self.assertTrue(self.registered_calls[-1].get("voice_ref_path", "").endswith("nova_voice_ref.json"))
        # its moods are takes spoken by the avatar the recording was registered as; the recording
        # itself stays the main voice, and is never read again by the voice model
        self.assertTrue(self.speech_calls)
        self.assertNotIn(DEFAULT_VOICE_SEED_TEXT, [c["input"] for c in self.speech_calls])
        self.assertTrue(all(c["voice"] == "nova" for c in self.speech_calls))
        self.assertEqual(ref["registers"]["warm"]["codes"], ref["codes"])
        self.assertGreater(len(ref["registers"]), 1)

    async def test_a_click_in_a_recording_does_not_cost_it_its_voice(self):
        """One loud click (a key, a knock on the desk) used to set the level everything else was
        measured against: the quiet voice after it was cut away as dead air, and the click kept."""
        self.voice_encoder = True
        click = struct.pack("<h", 32767) * 4
        voice = make_sine_pcm16k(150.0, 6.0, amp=0.03)
        recording = pcm16k_to_wav(b"\0" * 16000 + click + b"\0" * 32000 + voice + b"\0" * 32000, 16000)
        async with self.client.post(
            "/v1/studio/build",
            json={"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                  "voice_wav_b64": base64.b64encode(recording).decode("ascii"), "mint_registers": False},  # fmt: skip
        ) as r:
            self.assertEqual(r.status, 200, await r.text())
        dur, rms = _wav_stats(self.encoded_recordings[0])
        self.assertAlmostEqual(dur, 6.3, delta=0.1)  # the voice, without the click and the quiet around it
        self.assertAlmostEqual(rms, -22.0, delta=1.0)

    async def test_a_recording_with_too_little_voice_is_refused(self):
        """A voice is cloned from a few seconds of someone speaking. A cough and silence, or half a
        minute of talk, is refused before the engine is asked and before anything is built."""
        self.voice_encoder = True
        build = {"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii")}
        for pcm, rate, why in (
            (b"\0" * 32000 + make_sine_pcm16k(150.0, 1.5) + b"\0" * 96000, 16000, "three seconds"),
            (b"\0" * 200000, 16000, "three seconds"),
        ):
            build["voice_wav_b64"] = base64.b64encode(pcm16k_to_wav(pcm, rate)).decode("ascii")
            async with self.client.post("/v1/studio/build", json=build) as r:
                self.assertEqual(r.status, 400)
                self.assertIn(why, (await r.json())["error"])
        self.assertEqual(self.encoded_recordings, [])
        self.assertFalse((self.tmp_path / "avatars" / "nova-avatar").exists())
        with self.assertRaisesRegex(ValueError, "too long"):
            _level_recording(pcm16k_to_wav(make_sine_pcm16k(150.0, 31.0), 8000))  # 62 s

    async def test_an_encoder_that_fails_or_does_not_answer_says_so(self):
        """The recording was fine and the engine was not: the page is told that, not that the user
        sent something wrong, and no avatar is left half made."""
        self.voice_encoder = "broken"
        recording = pcm16k_to_wav(make_sine_pcm16k(150.0, 6.0, amp=0.2), 16000)
        async with self.client.post(
            "/v1/studio/build",
            json={"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                  "voice_wav_b64": base64.b64encode(recording).decode("ascii")},  # fmt: skip
        ) as r:
            self.assertIn("could not be made into a voice: failed to deserialize", (await r.json())["error"])
        self.assertFalse((self.tmp_path / "avatars" / "nova-avatar").exists())
        with self.assertRaisesRegex(RuntimeError, "did not answer"):
            await asyncio.get_running_loop().run_in_executor(None, encode_voice, "http://127.0.0.1:9", recording)

    async def test_a_recorded_voice_keeps_the_words_that_were_said(self):
        """A voice is cloned from a recording and its words together. When the user said something
        other than the line on the page, the words kept are the ones the listener heard."""
        self.voice_encoder = True
        self.heard = "Okay, this is me talking about something else entirely."
        recording = pcm16k_to_wav(make_sine_pcm16k(150.0, 6.0, amp=0.2), 16000)
        async with self.client.post(
            "/v1/studio/build",
            json={"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                  "voice_wav_b64": base64.b64encode(recording).decode("ascii"),
                  "voice_ref_text": "Hey there, nice to meet you.", "mint_registers": False},  # fmt: skip
        ) as r:
            self.assertEqual(r.status, 200, await r.text())
        ref = json.loads((self.tmp_path / "banks" / "nova_voice_ref.json").read_text())
        self.assertEqual(ref["transcript"], self.heard)

    async def test_a_rolled_voice_is_read_again_before_its_moods_are_made(self):
        """The first sample of a rolled voice is often a stiff read, and every mood made from it was
        stiff too. The build speaks a plain line again in the chosen voice, keeps the best take at
        the level every clip is kept at, and makes the moods from that."""
        self.voice_encoder, self.take_seconds = True, 8.0
        async with self.client.post("/v1/studio/roll-voice", json={"style": "witty"}) as r:
            rv = await r.json()
        self.assertNotEqual(rv["text"], DEFAULT_VOICE_SEED_TEXT)
        self.speech_calls.clear()
        build = {"name": "Nova", "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                 "voice_wav_b64": rv["wav_b64"], "voice_ref_text": rv["text"], "voice_codes": rv["voice_codes"]}  # fmt: skip
        encoded = [[(700 + cb + t) % 1024 for t in range(40)] for cb in range(10)]

        # a re-read that does not come out as the line leaves the chosen sample as the main voice
        async with self.client.post("/v1/studio/build", json=build) as r:
            self.assertTrue((await r.json())["ok"])
        ref = json.loads((self.tmp_path / "banks" / "nova_voice_ref.json").read_text())
        self.assertEqual(ref["transcript"], rv["text"])
        self.assertEqual([c["input"] for c in self.speech_calls[:4]], [DEFAULT_VOICE_SEED_TEXT] * 4)

        self.heard = DEFAULT_VOICE_SEED_TEXT
        self.speech_calls.clear(), self.registered_calls.clear()
        async with self.client.post("/v1/studio/build", json=build) as r:
            self.assertTrue((await r.json())["ok"])
        pack = self.tmp_path / "avatars" / "nova-avatar"
        ref = json.loads((self.tmp_path / "banks" / "nova_voice_ref.json").read_text())
        self.assertEqual(ref["transcript"], DEFAULT_VOICE_SEED_TEXT)
        self.assertEqual(json.loads((pack / "manifest.json").read_text())["voice"]["refText"], DEFAULT_VOICE_SEED_TEXT)
        self.assertEqual(ref["codes"], encoded)
        self.assertEqual(ref["registers"]["warm"]["codes"], encoded)
        main = (pack / "voice" / "reference.wav").read_bytes()
        self.assertIn(main, self.encoded_recordings)
        self.assertAlmostEqual(_wav_stats(main)[1], -22.0, delta=1.0)
        # four takes of the line in the avatar's own voice, then the moods
        self.assertEqual([c["input"] for c in self.speech_calls[:4]], [DEFAULT_VOICE_SEED_TEXT] * 4)
        self.assertTrue(all(c["voice"] == "nova" for c in self.speech_calls))
        self.assertGreater(len(self.speech_calls), 4)
        self.assertNotIn(DEFAULT_VOICE_SEED_TEXT, [c["input"] for c in self.speech_calls[4:]])
        # the engine is given the new main voice before the moods are spoken from it
        self.assertGreaterEqual(sum("voice_ref_path" in c for c in self.registered_calls), 2)

    async def test_rolled_voices_suit_the_face(self):
        portrait = base64.b64encode(make_tiny_png()).decode("ascii")
        self.portrait_voice = "man"
        self.pitches = [230.0, 118.0, 121.0]  # the first roll comes out high
        async with self.client.post(
            "/v1/studio/roll-voices-stream", json={"count": 2, "style": "warm", "portrait_b64": portrait}
        ) as r:
            voices = [e for e in _parse_sse(await r.text()) if e.get("type") == "voice"]
        self.assertEqual(len(voices), 2)
        # the face is looked at once; every roll asks for a man's voice, and the high one is rolled again
        self.assertEqual(self.portrait_looks, 1)
        self.assertEqual(len(self.speech_calls), 3)
        self.assertTrue(all(c["input"] == f"[deep male voice] {DEFAULT_VOICE_SEED_TEXT}" for c in self.speech_calls))
        self.assertEqual(len({c["seed"] for c in self.speech_calls}), 3)
        # the cue directs the voice; it is not part of what was said
        self.assertEqual(voices[0]["text"], DEFAULT_VOICE_SEED_TEXT)

        # a face the engine cannot place gets any voice, unchecked
        self.portrait_voice, self.speech_calls, self.pitches = "", [], [300.0]
        async with self.client.post("/v1/studio/roll-voice", json={"portrait_b64": portrait}) as r:
            self.assertTrue((await r.json())["ok"])
        self.assertEqual(len(self.speech_calls), 1)
        self.assertEqual(self.speech_calls[0]["input"], DEFAULT_VOICE_SEED_TEXT)

        # a style directs the take with a cue of its own, which is not part of what was said either
        async with self.client.post("/v1/studio/roll-voice", json={"style": "bright"}) as r:
            said = (await r.json())["text"]
        self.assertEqual(self.speech_calls[-1]["input"], f"[excited] {said}")
        self.assertEqual(said, VOICE_STYLE_PRESETS["bright"]["text"])

    async def test_studio_native_glitter_compile_and_6register_mint(self):
        # Full cold-start compile + 6-register minting with ZERO PyTorch or external repos!
        async with self.client.post("/v1/studio/roll-voice", json={"text": "Hey there, ready to build!"}) as r:
            self.assertEqual(r.status, 200)
            rv = await r.json()
        self.assertTrue(rv["ok"])
        self.assertEqual(len(rv.get("voice_codes") or []), 10)

        async with self.client.post(
            "/v1/studio/build",
            json={
                "name": "Aria",
                "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                "voice_wav_b64": rv["wav_b64"],
                "voice_ref_text": rv["text"],
                "voice_codes": rv["voice_codes"],
                "compile_bank": True,
                "register_live": True,
                "mint_registers": True,
                "activate": True,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            res = await r.json()
        self.assertTrue(res["ok"])
        av = res["avatar"]
        self.assertTrue(av["compiled"])
        self.assertTrue(av["registered_live"])
        self.assertTrue(av["activated"])
        self.assertGreaterEqual(len(av["voice_registers"]), 6)

        banks_dir = Path(av["banks_dir"])
        bank_file = banks_dir / "aria_wander_bank.safetensors"
        vref_file = banks_dir / "aria_voice_ref.json"
        self.assertTrue(bank_file.is_file())
        self.assertTrue(vref_file.is_file())

        # Verify safetensors header layout matches WanderBank::load expectations
        raw = bank_file.read_bytes()
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        for key in ("anchor.neutral", "color.neutral", "anchor.warm", "color.warm"):
            self.assertIn(key, hdr)
        self.assertEqual(hdr["anchor.neutral"]["dtype"], "BF16")
        self.assertEqual(hdr["anchor.neutral"]["shape"], [128, 5, 16, 16])

        # Verify nested 6-register voice_ref.json
        vref = json.loads(vref_file.read_text(encoding="utf-8"))
        self.assertEqual(len(vref["codes"]), 10)
        self.assertIn("registers", vref)
        for reg in ("warm", "curious", "playful", "excited", "soft", "thoughtful"):
            self.assertIn(reg, vref["registers"])
        self.assertGreaterEqual(len(self.registered_calls), 2)

    async def test_studio_sse_streams_portraits_voices_and_build(self):
        # 1. Stream 3 portraits over SSE
        async with self.client.post(
            "/v1/studio/generate-portraits-stream",
            json={"prompt": "Warm friendly architect", "count": 3, "size": "768x768"},
        ) as r:
            self.assertEqual(r.status, 200)
            pevs = _parse_sse(await r.text())
        portraits = [e for e in pevs if e.get("type") == "portrait"]
        self.assertEqual(len(portraits), 3)
        self.assertEqual([p["index"] for p in portraits], [0, 1, 2])
        self.assertTrue(any(e.get("type") == "done" and e.get("count") == 3 for e in pevs))

        # 2. Stream 3 distinct Drama 3 voices over SSE
        async with self.client.post(
            "/v1/studio/roll-voices-stream",
            json={"count": 3, "style": "warm"},
        ) as r:
            self.assertEqual(r.status, 200)
            vevs = _parse_sse(await r.text())
        voices = [e for e in vevs if e.get("type") == "voice"]
        self.assertEqual(len(voices), 3)
        self.assertEqual(len(voices[0].get("voice_codes") or []), 10)

        # 3. Stream avatar build progress over SSE
        async with self.client.post(
            "/v1/studio/build-stream",
            json={
                "name": "Sol",
                "portrait_b64": portraits[0]["image_b64"],
                "voice_wav_b64": voices[0]["wav_b64"],
                "voice_ref_text": voices[0]["text"],
                "voice_codes": voices[0]["voice_codes"],
                "compile_bank": True,
                "register_live": True,
                "mint_registers": True,
                "activate": True,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            bevs = _parse_sse(await r.text())
        stages = [e.get("stage") for e in bevs if e.get("type") == "progress"]
        self.assertIn("anchor", stages)
        self.assertIn("mint", stages)
        done_evs = [e for e in bevs if e.get("type") == "done"]
        self.assertEqual(len(done_evs), 1)
        self.assertTrue(done_evs[0]["ok"])
        self.assertEqual(done_evs[0]["avatar"]["slug"], "sol")

    async def test_a_build_the_engine_did_not_take_ends_in_an_error_not_a_call(self):
        self.engine_cannot_encode_faces = True
        async with self.client.post("/v1/studio/generate-portraits-stream", json={"prompt": "an adult", "count": 1}) as r:
            portrait = next(e for e in _parse_sse(await r.text()) if e.get("type") == "portrait")
        async with self.client.post("/v1/studio/roll-voices-stream", json={"count": 1, "style": "warm"}) as r:
            voice = next(e for e in _parse_sse(await r.text()) if e.get("type") == "voice")
        async with self.client.post(
            "/v1/studio/build-stream",
            json={"name": "Vale", "portrait_b64": portrait["image_b64"], "voice_wav_b64": voice["wav_b64"],
                  "voice_ref_text": voice["text"], "voice_codes": voice["voice_codes"]},
        ) as r:
            events = _parse_sse(await r.text())
        self.assertEqual([e for e in events if e.get("type") == "done"], [])
        errors = [e for e in events if e.get("type") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("face", errors[0]["error"])
        self.assertFalse(any(c.get("switch_to") for c in self.registered_calls))

    async def test_a_built_avatar_is_put_back_on_an_engine_that_restarted(self):
        from studio.api import AVATAR_RESTORE_KEY

        async with self.client.post("/v1/studio/generate-portraits-stream", json={"prompt": "an adult", "count": 1}) as r:
            portrait = next(e for e in _parse_sse(await r.text()) if e.get("type") == "portrait")
        async with self.client.post("/v1/studio/roll-voices-stream", json={"count": 1, "style": "warm"}) as r:
            voice = next(e for e in _parse_sse(await r.text()) if e.get("type") == "voice")
        async with self.client.post(
            "/v1/studio/build-stream",
            json={"name": "Vale", "portrait_b64": portrait["image_b64"], "voice_wav_b64": voice["wav_b64"],
                  "voice_ref_text": voice["text"], "voice_codes": voice["voice_codes"]},
        ) as r:
            self.assertTrue([e for e in _parse_sse(await r.text()) if e.get("type") == "done"])
        built = self.registered_calls[-1]
        self.registered_calls.clear()  # the engine restarts and knows only its bundled avatars

        restore = self.app[AVATAR_RESTORE_KEY]
        res = await asyncio.get_running_loop().run_in_executor(None, restore, "vale")
        self.assertTrue(res["ok"])
        self.assertEqual(self.registered_calls, [{**built, "switch_to": True}])
        # an avatar this studio never built is not ours to register
        self.assertIsNone(await asyncio.get_running_loop().run_in_executor(None, restore, "stranger"))
        self.assertEqual(len(self.registered_calls), 1)

    async def test_an_engine_that_has_just_started_is_told_who_is_here(self):
        """The page lists the avatars the engine knows, and a new engine knows none: on a new install
        the first screen would have no starter avatar, and after any restart none of the avatars built here."""
        packs, banks = self.tmp_path / "avatars", self.tmp_path / "banks"
        for slug in ("mira", "unfinished"):
            (packs / f"{slug}-avatar").mkdir(parents=True)
            (packs / f"{slug}-avatar" / "manifest.json").write_text(json.dumps({"slug": slug, "name": slug.title()}))
        banks.mkdir(exist_ok=True)
        for slug in ("mira", "handmade"):  # the second: a bank put here by hand, with no avatar folder
            for suffix in ("_wander_bank.safetensors", "_voice_ref.json"):
                (banks / f"{slug}{suffix}").write_bytes(b"compiled")
        self.registered_calls.clear()

        for _ in range(2):  # the second look finds the engine already knows her
            async with self.client.get("/v1/studio/avatars") as r:
                self.assertLessEqual({"mira", "unfinished", "handmade"}, {a["slug"] for a in (await r.json())["avatars"]})
        self.assertEqual([(c["entity"], c["switch_to"]) for c in self.registered_calls], [("mira", False)])

        self.registered_calls.clear()  # the engine restarts
        async with self.client.get("/v1/studio/avatars"):
            pass
        self.assertEqual([c["entity"] for c in self.registered_calls], ["mira"])

    async def test_an_avatar_that_arrives_from_elsewhere_is_ready_to_use(self):
        """The starter avatar, or a folder copied from another box, brings its compiled files with it."""
        from studio.api import AVATAR_RESTORE_KEY

        shipped = self.tmp_path / "avatars" / "mira-avatar"
        (shipped / "bank").mkdir(parents=True)
        (shipped / "dynamic_pack" / "gestures").mkdir(parents=True)
        (shipped / "manifest.json").write_text(json.dumps({"slug": "mira", "name": "Mira"}))
        for name in ("mira_wander_bank.safetensors", "mira_wander_manifest.json", "mira_voice_ref.json"):
            (shipped / "bank" / name).write_bytes(b"shipped " + name.encode())
        (shipped / "bank" / "nova_voice_ref.json").write_bytes(b"not this avatar's to bring")
        (self.tmp_path / "elsewhere.txt").write_text("a file outside the avatar's folder")
        (shipped / "bank" / "mira_link.json").symlink_to(self.tmp_path / "elsewhere.txt")
        (shipped / "dynamic_pack" / "gestures" / "smile.glitclip").write_bytes(b"clip")
        elsewhere = self.tmp_path / "elsewhere"  # an avatar folder whose bank is a link to some other folder
        elsewhere.mkdir()
        (elsewhere / "nova_voice_ref.json").write_bytes(b"not an avatar's own file")
        (self.tmp_path / "avatars" / "nova-avatar").mkdir()
        (self.tmp_path / "avatars" / "nova-avatar" / "bank").symlink_to(elsewhere, target_is_directory=True)
        banks, assets = self.tmp_path / "banks", self.tmp_path / "assets"

        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}):
            async with self.client.get("/v1/studio/avatars") as r:
                listed = {a["slug"]: a for a in (await r.json())["avatars"]}
            self.assertTrue(listed["mira"]["compiled"])
            self.assertEqual((banks / "mira_wander_bank.safetensors").read_bytes(), b"shipped mira_wander_bank.safetensors")
            self.assertFalse((banks / "nova_voice_ref.json").exists())
            self.assertFalse((banks / "mira_link.json").exists())  # a link could point anywhere on the box
            clip = assets / "scene_cache" / "dynamic_pack" / "mira" / "gestures" / "smile.glitclip"
            self.assertEqual(clip.read_bytes(), b"clip")
            self.assertEqual([f.name for f in banks.iterdir() if f.name.startswith(".")], [])  # nothing half-copied

            # what was built or changed here is never replaced by what arrived
            (banks / "mira_voice_ref.json").write_bytes(b"changed here")
            restore = self.app[AVATAR_RESTORE_KEY]
            res = await asyncio.get_running_loop().run_in_executor(None, restore, "mira")
        self.assertTrue(res["ok"])
        self.assertEqual(self.registered_calls[-1]["entity"], "mira")
        self.assertTrue(self.registered_calls[-1]["switch_to"])
        self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"changed here")

    def _install_mira(self, files: dict[str, bytes]) -> None:
        """Leave a published Mira in the avatars folder as the installer does: her files, then the
        list of their checksums."""
        pack = self.tmp_path / "avatars" / "mira-avatar"
        for name, content in files.items():
            (pack / name).parent.mkdir(parents=True, exist_ok=True)
            (pack / name).write_bytes(content)
        (pack / "manifest.json").write_text(json.dumps({"slug": "mira", "name": "Mira"}))
        listed = {name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()} for name, content in files.items()}
        (pack / "sparkle.json").write_text(json.dumps({"schema": "glitter.sparkle.v1", "name": "mira-avatar", "files": listed}))

    async def _look_at_the_avatars(self) -> list[tuple[str, bool]]:
        """Open the studio's list, and say what the engine was given because of it."""
        told = len(self.registered_calls)
        async with self.client.get("/v1/studio/avatars") as r:
            self.assertEqual(r.status, 200)
        return [(c["entity"], c["switch_to"]) for c in self.registered_calls[told:]]

    async def test_a_newer_published_avatar_replaces_one_nobody_changed_here(self):
        """A box that has the starter keeps the engine's own copy of her files. A newer starter has to
        reach that copy, or an update leaves her as she was: but never over what was changed here."""
        voice, bank, clip = "bank/mira_voice_ref.json", "bank/mira_wander_bank.safetensors", "dynamic_pack/gestures/smile.glitclip"
        banks, assets = self.tmp_path / "banks", self.tmp_path / "assets"
        kept_clip = assets / "scene_cache" / "dynamic_pack" / "mira" / "gestures" / "smile.glitclip"

        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}):
            self._install_mira({voice: b"first voice", bank: b"first bank", clip: b"first clip"})
            self.assertEqual(await self._look_at_the_avatars(), [("mira", False)])  # new to the engine
            self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"first voice")

            self._install_mira({voice: b"second voice", bank: b"first bank", clip: b"second clip"})
            # the engine knows her, with the voice it was given before: it is given her again
            self.assertEqual(await self._look_at_the_avatars(), [("mira", False)])
            self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"second voice")
            self.assertEqual((banks / "mira_wander_bank.safetensors").read_bytes(), b"first bank")
            self.assertEqual(kept_clip.read_bytes(), b"second clip")
            self.assertEqual([f.name for f in banks.iterdir() if f.name.startswith(".")], [])  # nothing half-copied
            self.assertEqual(await self._look_at_the_avatars(), [])  # once, not at every look

            # her voice is changed here: from now on what arrives replaces nothing of hers
            (banks / "mira_voice_ref.json").write_bytes(b"changed here")
            self._install_mira({voice: b"third voice", bank: b"third bank", clip: b"third clip"})
            self.assertEqual(await self._look_at_the_avatars(), [])
            self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"changed here")
            self.assertEqual((banks / "mira_wander_bank.safetensors").read_bytes(), b"first bank")  # not half of a newer her
            self.assertEqual(kept_clip.read_bytes(), b"second clip")

    async def test_a_box_that_kept_no_note_of_what_arrived_still_knows_an_untouched_avatar(self):
        """A box installed before this one kept notes has only the files. A copy that is the published
        file is untouched; one that differs may be somebody's work, and stays."""
        voice, bank = "bank/mira_voice_ref.json", "bank/mira_wander_bank.safetensors"
        banks, notes = self.tmp_path / "banks", self.tmp_path / "avatars" / ".shipped.json"
        self._install_mira({voice: b"first voice", bank: b"first bank"})
        await self._look_at_the_avatars()

        notes.unlink()  # as an older box is: her files as they arrived, and no note
        await self._look_at_the_avatars()
        self._install_mira({voice: b"second voice", bank: b"first bank"})
        self.assertEqual(await self._look_at_the_avatars(), [("mira", False)])
        self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"second voice")

        notes.unlink()  # an older box that took the newer starter before it took this code
        self._install_mira({voice: b"third voice", bank: b"first bank"})
        self.assertEqual(await self._look_at_the_avatars(), [])
        self.assertEqual((banks / "mira_voice_ref.json").read_bytes(), b"second voice")

        # a replacement that stopped half way is finished at the next look, not taken for a change made here
        self._install_mira({voice: b"fourth voice", bank: b"fourth bank"})
        notes.write_text(json.dumps({"mira": {voice: hashlib.sha256(b"second voice").hexdigest(), bank: hashlib.sha256(b"first bank").hexdigest()}}))
        (banks / "mira_voice_ref.json").write_bytes(b"fourth voice")
        self.assertEqual(await self._look_at_the_avatars(), [("mira", False)])
        self.assertEqual((banks / "mira_wander_bank.safetensors").read_bytes(), b"fourth bank")

    async def test_a_newer_avatar_waits_for_a_call_to_end_before_the_engine_takes_it(self):
        """Taking an avatar's files again restarts whatever she is doing on stage."""
        voice, bank = "bank/mira_voice_ref.json", "bank/mira_wander_bank.safetensors"
        self._install_mira({voice: b"first voice", bank: b"first bank"})
        await self._look_at_the_avatars()
        self._install_mira({voice: b"second voice", bank: b"first bank"})

        self.in_call = True
        self.assertEqual(await self._look_at_the_avatars(), [])
        self.assertEqual((self.tmp_path / "banks" / "mira_voice_ref.json").read_bytes(), b"second voice")
        self.in_call = False
        self.assertEqual(await self._look_at_the_avatars(), [("mira", False)])
        self.assertEqual(await self._look_at_the_avatars(), [])

    async def test_stdlib_attach_bridge_roundtrip(self):
        from bridge.attach import run_attach_loop

        gw_url = str(self.client.make_url("")).rstrip("/")
        attach_task = asyncio.create_task(
            run_attach_loop(sparklive_url=gw_url, bot_kind="echo", name="laptop-echo-test", auto_config=True)
        )
        try:
            # Wait for zero-dep RFC 6455 client to connect to /ws/agent
            for _ in range(40):
                async with self.client.get("/v1/bridge/config") as r:
                    cfg = (await r.json())["config"]
                if cfg.get("agent_ws_connected"):
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(cfg.get("agent_ws_connected"))

            async with self.client.post("/v1/bridge/turn", json={"text": "Testing laptop attach!"}) as r:
                self.assertEqual(r.status, 200)
                turn = await r.json()
            self.assertTrue(turn["ok"])
            self.assertIn("Testing laptop attach!", turn["reply_text"])
        finally:
            attach_task.cancel()
            try:
                await attach_task
            except asyncio.CancelledError:
                pass

    def test_portrait_lookup_honors_docker_env_roots(self):
        from gateway.webrtc_gateway import _find_entity_portrait_path

        empty_root = self.tmp_path / "empty-root"
        empty_root.mkdir(exist_ok=True)
        assets_dir = self.tmp_path / "mounted-assets"
        (assets_dir / "pixel_expr").mkdir(parents=True, exist_ok=True)
        asset_portrait = assets_dir / "pixel_expr" / "home.png"
        asset_portrait.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

        packs_dir = self.tmp_path / "state-avatars"
        (packs_dir / "nova-avatar" / "identity").mkdir(parents=True, exist_ok=True)
        studio_portrait = packs_dir / "nova-avatar" / "identity" / "home.png"
        studio_portrait.write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 32)

        prev_packs = os.environ.get("SPARKLIVE_PACKS_DIR")
        prev_assets = os.environ.get("SPARKLIVE_ASSETS_DIR")
        try:
            os.environ["SPARKLIVE_PACKS_DIR"] = str(packs_dir)
            os.environ["SPARKLIVE_ASSETS_DIR"] = str(assets_dir)
            self.assertEqual(_find_entity_portrait_path(empty_root, "pixel"), asset_portrait)
            self.assertEqual(_find_entity_portrait_path(empty_root, "nova"), studio_portrait)
        finally:
            if prev_packs is None:
                os.environ.pop("SPARKLIVE_PACKS_DIR", None)
            else:
                os.environ["SPARKLIVE_PACKS_DIR"] = prev_packs
            if prev_assets is None:
                os.environ.pop("SPARKLIVE_ASSETS_DIR", None)
            else:
                os.environ["SPARKLIVE_ASSETS_DIR"] = prev_assets

    def test_video_overlay_playback_and_idle_pull_pause(self):
        import time
        import numpy as np
        from gateway.webrtc_gateway import (
            GlitterMediaHub,
            OPUS_SAMPLES_PER_PKT,
            PCM44_SAMPLES_PER_FRAME,
            VIDEO_H,
            VIDEO_W,
            encode_jpeg_rgb,
        )

        hub = GlitterMediaHub("http://127.0.0.1:1")
        base_rgb = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        base_jpg = encode_jpeg_rgb(base_rgb)
        vid_frames = [
            encode_jpeg_rgb(np.full((VIDEO_H, VIDEO_W, 3), (i * 4) % 255, dtype=np.uint8))
            for i in range(40)
        ]
        tone44 = (np.ones(PCM44_SAMPLES_PER_FRAME, dtype=np.int16) * 500).tobytes()
        zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        tone48 = np.ones(OPUS_SAMPLES_PER_PKT, dtype=np.int16) * 500

        hub.set_video_overlay(
            vid_frames,
            pcm44_frames=[tone44] * len(vid_frames),
            pcm48_frames=[(tone48, tone48)] * len(vid_frames),
            caption="Galaga live",
            fade_ms=0,
            loop=False,
            has_audio=True,
        )
        st = hub.overlay_status()
        self.assertTrue(st["active"])
        self.assertEqual(st["kind"], "video")
        self.assertEqual(st["frames"], 40)
        # While >1s remains and not speaking, FlashHead idle pulls pause (0% GPU contention)
        now = time.monotonic()
        self.assertTrue(hub.is_overlay_pausing_idle_pulls(now))

        # Tick through frames: verifies 25fps progression + embedded audio mix + automatic fade-out wake
        _, jpg0, pcm0, pkts0, spk0 = hub.compose_output_tick(
            base_rgb, base_jpg, b"", (zero48, zero48), False, now, advance_video=True, need_rgb=False
        )
        self.assertEqual(jpg0, vid_frames[0])
        self.assertEqual(pcm0, tone44)
        self.assertTrue(spk0)
        self.assertTrue(np.array_equal(pkts0[0], tone48))

        # Advance near end (<25 frames left) -> idle pulls resume for seamless return to face
        for _ in range(20):
            hub.compose_output_tick(
                base_rgb, base_jpg, b"", (zero48, zero48), False, now, advance_video=True, need_rgb=False
            )
        self.assertFalse(hub.is_overlay_pausing_idle_pulls(now))
        # Advance to end + fade duration -> cleanly returns to base face
        for _ in range(25):
            hub.compose_output_tick(
                base_rgb, base_jpg, b"", (zero48, zero48), False, now + 2.0, advance_video=True, need_rgb=False
            )
        self.assertFalse(hub.overlay_status()["active"])


if __name__ == "__main__":
    unittest.main()
