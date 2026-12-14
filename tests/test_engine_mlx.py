# SPDX-License-Identifier: Apache-2.0
"""Tests for the native Apple Silicon (MLX) engine and end-to-end gateway integration."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aiohttp.test_utils import AioHTTPTestCase, TestServer
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_mlx import detect_apple_silicon
from engine_mlx.animator import PortraitAnimator, SAMPLES_PER_FRAME, VIDEO_H, VIDEO_W
from engine_mlx.prosody import compute_prosody, decode_wav_to_float32
from engine_mlx.server import CHUNK_FRAMES, SAMPLES_PER_CHUNK, AppleSiliconEngine, create_engine_app
from engine_mlx.starter_pack import AvatarMotionBank
from engine_mlx.tts import TARGET_SR, clean_spoken_text, pcm16_to_wav_bytes
from gateway.webrtc_gateway import create_app as create_gateway_app


class _DummyFlashHead:
    """Deterministic stub matching `FlashHeadGenerator` API to verify onset/return crossfades."""

    def __init__(self, fill_rgb: tuple[int, int, int] = (220, 140, 110)) -> None:
        self.loaded = True
        self.sampling_steps = 4
        self.fill_rgb = np.array(fill_rgb, dtype=np.uint8)
        self.reset_calls: list[str] = []
        self.chunk_calls: int = 0

    def encode_portrait(self, portrait_rgb_512: np.ndarray, entity_key: str = "") -> dict:
        return {"entity_key": entity_key, "shape": portrait_rgb_512.shape}

    def reset_stream(self, entity_key: str = "") -> None:
        self.reset_calls.append(entity_key)

    def generate_chunk(
        self,
        portrait_rgb_512: np.ndarray,
        pcm_int16: np.ndarray,
        sample_rate: int = 44100,
        n_frames: int = 24,
        mood: str = "warm",
        entity_key: str = "",
    ) -> np.ndarray:
        _ = (portrait_rgb_512, pcm_int16, sample_rate, mood, entity_key)
        self.chunk_calls += 1
        out = np.empty((n_frames, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        out[:] = self.fill_rgb
        return out


class EngineMLXUnitTests(unittest.TestCase):
    def test_detect_apple_silicon_is_sandbox_safe(self):
        hw = detect_apple_silicon()
        self.assertIn("os", hw)
        self.assertIn("chip", hw)
        self.assertIn("metal_available", hw)

    def test_clean_spoken_text_extracts_cues(self):
        text, cues = clean_spoken_text("[laughs] Hello there! [whispering] Nice to meet you.")
        self.assertEqual(text, "Hello there! Nice to meet you.")
        self.assertEqual(cues, ["laughs", "whispering"])

    def test_prosody_metrics_on_voiced_tone(self):
        sr = 16000
        t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
        sig = (0.3 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
        wav = pcm16_to_wav_bytes(pcm, sample_rate=sr)
        decoded, out_sr = decode_wav_to_float32(wav)
        self.assertEqual(out_sr, sr)
        p = compute_prosody(decoded, out_sr, text="hello world")
        self.assertGreater(p["rms_db"], -25.0)
        self.assertGreater(p["active_secs"], 0.5)
        self.assertAlmostEqual(p["f0_median_hz"], 180.0, delta=12.0)
        self.assertGreater(p["words_per_sec"], 1.0)

    def test_cli_local_dry_run(self):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "bin" / "sparklive"), "local", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("-m engine_mlx", lines[0])
        self.assertIn("webrtc_gateway.py", lines[1])

    def test_animator_crossfades_smoothly_across_idle_and_flashhead_speech(self):
        with tempfile.TemporaryDirectory() as td:
            pack_dir = Path(td) / "mira-avatar"
            (pack_dir / "identity").mkdir(parents=True)
            Image.fromarray(np.full((VIDEO_H, VIDEO_W, 3), 40, dtype=np.uint8), mode="RGB").save(
                pack_dir / "identity" / "home.png"
            )
            bank = AvatarMotionBank(pack_dir, slug="mira")
            fh = _DummyFlashHead(fill_rgb=(240, 240, 240))
            anim = PortraitAnimator("mira", motion_bank=bank, flashhead=fh, crossfade_frames=4)

            idle0 = anim.render_chunk(n_frames=24, is_speaking=False, mood="warm", energy=0.5)
            self.assertEqual(idle0.shape, (24, VIDEO_H, VIDEO_W, 3))
            idle_val = float(idle0[-1].mean())
            self.assertLess(idle_val, 60.0)

            pcm = np.zeros(SAMPLES_PER_CHUNK, dtype=np.int16)
            spk0 = anim.render_chunk(n_frames=24, pcm44=pcm, is_speaking=True, mood="warm", energy=0.5)
            self.assertEqual(fh.reset_calls, ["mira"])
            # First 4 frames smoothly ramp monotonically from ~40 toward 240 (no harsh 40->240 jump cut!)
            means_onset = [float(spk0[i].mean()) for i in range(5)]
            self.assertGreater(means_onset[0], 45.0)
            self.assertLess(means_onset[0], 90.0)
            self.assertLess(means_onset[0], means_onset[1])
            self.assertLess(means_onset[1], means_onset[2])
            self.assertLess(means_onset[2], means_onset[3])
            self.assertAlmostEqual(means_onset[4], 240.0, delta=1.0)

            # Mid-speech chunk 1 has zero crossfade and does NOT reset stream
            spk1 = anim.render_chunk(n_frames=24, pcm44=pcm, is_speaking=True, mood="warm", energy=0.5)
            self.assertEqual(len(fh.reset_calls), 1)
            self.assertAlmostEqual(float(spk1[0].mean()), 240.0, delta=1.0)

            # Return-to-idle smoothly ramps monotonically from 240 back down to ~40 over 4 frames
            idle1 = anim.render_chunk(n_frames=24, is_speaking=False, mood="warm", energy=0.5)
            self.assertEqual(len(fh.reset_calls), 2)
            means_ret = [float(idle1[i].mean()) for i in range(5)]
            self.assertLess(means_ret[0], 230.0)
            self.assertGreater(means_ret[0], 190.0)
            self.assertGreater(means_ret[0], means_ret[1])
            self.assertGreater(means_ret[1], means_ret[2])
            self.assertGreater(means_ret[2], means_ret[3])
            self.assertLess(means_ret[4], 60.0)


class EngineMLXHttpAndGatewayTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp_root = Path(self._tmp.name)
        avatars_dir = tmp_root / "avatars"
        banks_dir = tmp_root / "banks"
        self._env_patch = patch.dict(
            os.environ,
            {
                "SPARKLIVE_STATE_DIR": str(tmp_root / "state"),
                "SPARKLIVE_PACKS_DIR": str(avatars_dir),
                "SPARKLIVE_BANKS_DIR": str(banks_dir),
            },
        )
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        self.engine = AppleSiliconEngine(
            avatars_dir=avatars_dir,
            banks_dir=banks_dir,
            default_entity="mira",
            tts_backend="synth",
            fast_test_mode=True,
        )
        self.engine_server = TestServer(create_engine_app(self.engine))
        await self.engine_server.start_server()
        engine_url = str(self.engine_server.make_url("")).rstrip("/")
        return create_gateway_app(engine_url, REPO_ROOT / "web")

    async def tearDownAsync(self):
        await super().tearDownAsync()
        await self.engine_server.close()

    async def test_health_zero_needs_mind_friction_and_sal1_pipeline(self):
        async with self.client.get("/health") as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
            self.assertTrue(data.get("ok"))
            self.assertEqual(data.get("entity"), "mira")
            self.assertIn("mira", data.get("available_entities", []))
            self.assertTrue((data.get("capabilities") or {}).get("llm"))
            self.assertIn("mira", data.get("portraits", {}))

        # Verify zero "Needs a mind" friction for Mira on home screen
        async with self.client.get("/v1/mind/mira") as r:
            self.assertEqual(r.status, 200)
            mdata = await r.json()
            self.assertTrue(mdata["ok"])
            self.assertEqual(mdata["needs"], "")

        async with self.client.get("/v1/models") as r:
            self.assertEqual(r.status, 200)
            models = await r.json()
            self.assertEqual(models["object"], "list")
            self.assertTrue(any(m["id"] == "default" for m in models["data"]))

        # Directly verify SAL1 chunk from engine (idle)
        blob, hdrs = await self.engine.render_next_sal1_chunk()
        self.assertEqual(blob[:4], b"SAL1")
        flags, rgb_len, pcm_len = struct.unpack_from("<III", blob, 4)
        self.assertEqual(flags, 0)
        self.assertEqual(rgb_len, CHUNK_FRAMES * VIDEO_W * VIDEO_H * 3)
        self.assertEqual(pcm_len, 0)
        self.assertEqual(hdrs["x-sparklive-chunk-frames"], str(CHUNK_FRAMES))

        # Full conversational bridge turn -> LocalMind SSE -> TTS -> pipelined SAL1 speaking chunk
        async with self.client.post("/v1/bridge/turn", json={"text": "Hello Mira!"}) as r:
            self.assertEqual(r.status, 200)
            turn = await r.json()
            self.assertTrue(turn["ok"])
            self.assertIn("Mira", turn["reply_text"])
            self.assertGreaterEqual(turn["segments"], 1)

        blob2, _ = await self.engine.render_next_sal1_chunk()
        flags2, rgb_len2, pcm_len2 = struct.unpack_from("<III", blob2, 4)
        self.assertEqual(flags2, 1)
        self.assertEqual(rgb_len2, CHUNK_FRAMES * VIDEO_W * VIDEO_H * 3)
        self.assertEqual(pcm_len2, CHUNK_FRAMES * SAMPLES_PER_FRAME * 2)

        # Barge-in immediately flushes speech queue in <30 ms
        async with self.client.post("/v1/live/barge_in", json={}) as r:
            self.assertEqual(r.status, 200)
            bi = await r.json()
            self.assertTrue(bi["flushed"])
            self.assertLess(bi["elapsed_ms"], 30.0)
        blob3, _ = await self.engine.render_next_sal1_chunk()
        flags3, _, pcm_len3 = struct.unpack_from("<III", blob3, 4)
        self.assertEqual(flags3, 0)
        self.assertEqual(pcm_len3, 0)

    async def test_snapshot_and_paired_ws_stream(self):
        async with self.client.get("/v1/live/snapshot?format=jpeg") as r:
            self.assertEqual(r.status, 200)
            jpg = await r.read()
            self.assertTrue(jpg.startswith(b"\xff\xd8"))  # valid JPEG

        async with self.client.ws_connect("/ws/stream?paired=1&pcm_rate=44100") as ws:
            msg = await ws.receive(timeout=5.0)
            raw = msg.data
            self.assertEqual(raw[0], 0x03)
            pcm_len = struct.unpack_from("<I", raw, 6)[0]
            jpeg_slice = raw[10 + pcm_len :]
            self.assertTrue(jpeg_slice.startswith(b"\xff\xd8"))

    async def test_direct_systemone_register_switch_and_studio_audio(self):
        async with self.client.post(
            "/v1/live/direct", json={"mood": "playful", "energy": 0.85, "gesture": "wave"}
        ) as r:
            self.assertEqual(r.status, 200)
            d = await r.json()
            self.assertEqual(d["direction"]["mood"], "playful")
            self.assertAlmostEqual(d["direction"]["energy"], 0.85)

        # Also verify dict-shaped mood (used by vision-mirror) and Studio preview-live
        async with self.client.post(
            "/v1/live/direct",
            json={"mood": {"name": "smile", "intensity": 0.72, "sticky": False}},
        ) as r:
            self.assertEqual(r.status, 200)
            d2 = await r.json()
            self.assertEqual(d2["direction"]["mood"], "smile")

        async with self.client.post("/v1/studio/motions/preview-live", json={"id": "nod", "wait": True}) as r:
            self.assertEqual(r.status, 200)
            pl = await r.json()
            self.assertTrue(pl["ok"])
            self.assertTrue(pl.get("playing"))

        # Verify dict-shaped /v1/systemone (used by VoiceCallBridge)
        async with self.client.post(
            "/v1/systemone",
            json={
                "state": "The person just said: That is so awesome and exciting!",
                "questions": {
                    "voiceTone": {
                        "type": "choice",
                        "criteria": {"warm": "warm", "excited": "excited", "neutral": "neutral"},
                    },
                    "energy": {"type": "score", "criteria": ["a", "b", "c", "d", "e"]},
                },
            },
        ) as r:
            self.assertEqual(r.status, 200)
            s1 = await r.json()
            self.assertEqual(s1["answers"]["voiceTone"]["choice"], "excited")
            self.assertGreater(s1["answers"]["energy"]["score"], 2.5)

        async with self.client.post("/v1/live/register_entity", json={"entity": "nova", "switch_to": True}) as r:
            self.assertEqual(r.status, 200)
            reg = await r.json()
            self.assertIn("nova", reg["available_entities"])

        async with self.client.post(
            "/v1/audio/speech",
            json={"input": "Testing voice roll.", "voice": "warm", "response_format": "json", "return_codes": True},
        ) as r:
            self.assertEqual(r.status, 200)
            body = await r.json()
            self.assertTrue(body["ok"])
            self.assertEqual(len(body["codes"]), 10)
            wav = base64.b64decode(body["wav_b64"])
            self.assertTrue(wav.startswith(b"RIFF"))

        async with self.client.post("/v1/images/generations", json={"prompt": "Studio portrait of Nova"}) as r:
            self.assertEqual(r.status, 200)
            img_body = await r.json()
            png = base64.b64decode(img_body["data"][0]["b64_json"])
            self.assertTrue(png.startswith(b"\x89PNG"))


@unittest.skipUnless(
    detect_apple_silicon()["metal_available"],
    "Real Apple Silicon Metal GPU required for full neural turn E2E test",
)
class RealMetalFullTurnE2ETests(AioHTTPTestCase):
    """End-to-end Metal verification across Starter Pack, mlx-audio, parakeet-mlx, LocalMLXMind, and FlashHead."""

    async def get_application(self):
        self._tmp_state = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_state.cleanup)
        avatars_dir = REPO_ROOT / "state" / "avatars"
        banks_dir = REPO_ROOT / "assets" / "banks"
        self._env_patch = patch.dict(
            os.environ,
            {
                "SPARKLIVE_STATE_DIR": self._tmp_state.name,
                "SPARKLIVE_PACKS_DIR": str(avatars_dir),
                "SPARKLIVE_BANKS_DIR": str(banks_dir),
            },
        )
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        self.engine = AppleSiliconEngine(
            avatars_dir=avatars_dir,
            banks_dir=banks_dir,
            default_entity="mira",
            tts_backend="mlx",
            fast_test_mode=False,
        )
        preload_summary = self.engine.preload_all()
        self.assertTrue(preload_summary["tts_ok"])
        self.assertTrue(preload_summary["stt_ok"])
        self.assertTrue(preload_summary["mind_ok"])
        self.assertTrue(preload_summary["flashhead_ok"])

        self.engine_server = TestServer(create_engine_app(self.engine))
        await self.engine_server.start_server()
        engine_url = str(self.engine_server.make_url("")).rstrip("/")
        return create_gateway_app(engine_url, REPO_ROOT / "web")

    async def tearDownAsync(self):
        await super().tearDownAsync()
        await self.engine_server.close()

    async def _pull_sal1(self) -> tuple[int, np.ndarray, np.ndarray]:
        blob, _ = await self.engine.render_next_sal1_chunk()
        self.assertEqual(blob[:4], b"SAL1")
        flags, rgb_len, pcm_len = struct.unpack_from("<III", blob, 4)
        self.assertEqual(rgb_len, CHUNK_FRAMES * VIDEO_W * VIDEO_H * 3)
        frames = np.frombuffer(blob, dtype=np.uint8, count=rgb_len, offset=16).reshape(
            CHUNK_FRAMES, VIDEO_H, VIDEO_W, 3
        ).copy()
        pcm = (
            np.frombuffer(blob, dtype=np.int16, count=pcm_len // 2, offset=16 + rgb_len).copy()
            if pcm_len > 0
            else np.zeros(0, dtype=np.int16)
        )
        return flags, frames, pcm

    async def test_real_metal_idle_motion_full_mind_flashhead_turn_and_stt_roundtrip(self):
        # 1. Health & zero "Needs a mind" friction
        async with self.client.get("/health") as r:
            self.assertEqual(r.status, 200)
            h = await r.json()
            self.assertTrue(h["ok"])
            self.assertEqual(h["entity"], "mira")
            self.assertEqual(h["tts_backend"], "mlx-audio")
            self.assertTrue(h["stt_loaded"])
            self.assertTrue(h["llm_loaded"])
            self.assertTrue(h["flashhead_loaded"])
            self.assertGreaterEqual(h["motion_clips_count"], 17)
            self.assertTrue((h.get("capabilities") or {}).get("llm"))
            self.assertIn("mira", h.get("portraits", {}))

        async with self.client.get("/v1/mind/mira") as r:
            self.assertEqual(r.status, 200)
            mind_info = await r.json()
            self.assertTrue(mind_info["ok"])
            self.assertEqual(mind_info["needs"], "")

        async with self.client.get("/v1/studio/motions/mira") as r:
            self.assertEqual(r.status, 200)
            motions = await r.json()
            ready_clips = [c for c in motions.get("standard", []) if c.get("status") == "ready"]
            self.assertGreaterEqual(len(ready_clips), 17)

        # 2. Two consecutive idle SAL1 chunks verify real filmed motion from AvatarMotionBank
        fl_a, idle_a, pcm_a = await self._pull_sal1()
        fl_b, idle_b, pcm_b = await self._pull_sal1()
        self.assertEqual(fl_a, 0)
        self.assertEqual(fl_b, 0)
        self.assertEqual(pcm_a.size, 0)
        self.assertEqual(pcm_b.size, 0)
        idle_seq = np.concatenate([idle_a, idle_b], axis=0).astype(np.float32)
        frame_diffs = np.abs(idle_seq[1:] - idle_seq[:-1]).mean(axis=(1, 2, 3))
        self.assertGreater(float(frame_diffs.mean()), 0.15)
        self.assertGreater(float(np.abs(idle_seq[-1] - idle_seq[0]).mean()), 0.25)
        # No harsh jump cut across the chunk boundary between idle_a[-1] and idle_b[0]
        self.assertLess(float(np.abs(idle_b[0].astype(np.float32) - idle_a[-1].astype(np.float32)).mean()), 8.0)

        # 3. Full conversational turn: LocalMLXMind -> mlx-audio TTS -> FlashHeadGenerator SAL1 chunks
        async with self.client.post(
            "/v1/bridge/turn",
            json={"text": "Hello Mira! Tell me in one warm sentence how you feel today."},
        ) as r:
            self.assertEqual(r.status, 200)
            turn = await r.json()
            self.assertTrue(turn["ok"])
            self.assertGreater(len(turn["reply_text"].strip()), 10)
            self.assertGreaterEqual(turn["segments"], 1)

        speaking_frames_list: list[np.ndarray] = []
        return_idle: np.ndarray | None = None
        for _ in range(14):
            fl, fr, pcm = await self._pull_sal1()
            if fl == 1:
                self.assertEqual(pcm.size, SAMPLES_PER_CHUNK)
                speaking_frames_list.append(fr)
            else:
                return_idle = fr
                break
        if return_idle is None:
            self.engine.barge_in()
            fl_ret, return_idle, _ = await self._pull_sal1()
            self.assertEqual(fl_ret, 0)

        self.assertGreaterEqual(len(speaking_frames_list), 1)
        all_spk = np.concatenate(speaking_frames_list, axis=0).astype(np.float32)
        # Lower-face / mouth ROI (y=210..335, x=190..320) vs top-left studio background corner (y=12..84, x=12..84)
        mouth_temporal_std = float(all_spk[:, 210:335, 190:320, :].std(axis=0).mean())
        bg_corner_std = float(all_spk[:, 12:84, 12:84, :].std(axis=0).mean())
        self.assertGreater(mouth_temporal_std, 3.0)
        self.assertLess(bg_corner_std, 3.0)

        # Smooth 4-frame onset & return-to-idle transitions (zero jump cuts)
        onset_step = float(np.abs(speaking_frames_list[0][0].astype(np.float32) - idle_b[-1].astype(np.float32)).mean())
        return_step = float(
            np.abs(return_idle[0].astype(np.float32) - speaking_frames_list[-1][-1].astype(np.float32)).mean()
        )
        self.assertLess(onset_step, 10.0)
        self.assertLess(return_step, 10.0)

        # 4. Round-trip /v1/audio/transcriptions on real neural speech WAV -> parakeet-mlx + prosody
        async with self.client.post(
            "/v1/audio/speech",
            json={"input": "SparkLive runs natively on Apple Silicon Metal with real neural speech.", "voice": "warm"},
        ) as r:
            self.assertEqual(r.status, 200)
            speech_wav = await r.read()
            self.assertTrue(speech_wav.startswith(b"RIFF"))

        async with self.client.post(
            "/v1/audio/transcriptions",
            data=speech_wav,
            headers={"Content-Type": "audio/wav"},
        ) as r:
            self.assertEqual(r.status, 200)
            stt = await r.json()
            self.assertEqual(stt["backend"], "parakeet-mlx")
            transcript_low = stt["text"].lower()
            self.assertTrue("apple" in transcript_low or "silicon" in transcript_low or "metal" in transcript_low)
            self.assertIn("prosody", stt)
            self.assertGreater(stt["prosody"]["active_secs"], 0.8)
            self.assertGreater(stt["prosody"]["rms_db"], -35.0)


if __name__ == "__main__":
    unittest.main()
