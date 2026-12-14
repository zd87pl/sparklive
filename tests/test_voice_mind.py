# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for Apple Silicon Neural Voice (`mlx-audio`), Ears (`parakeet-mlx`), and Local Mind (`mlx-lm`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_mlx import detect_apple_silicon
from engine_mlx.local_mind import (
    DEFAULT_LOCAL_LLM_MODEL,
    LocalMLXMind,
    _ThinkingTagFilter,
    discover_cached_mlx_chat_models,
    normalize_chat_messages,
)
from engine_mlx.prosody import compute_prosody, decode_wav_to_float32
from engine_mlx.stt import MLXTranscriber
from engine_mlx.tts import (
    MLXTTS,
    REGISTER_PROFILES,
    TARGET_SR,
    _plan_expressive_clauses,
    clean_spoken_text,
    pcm16_to_wav_bytes,
    resample_to_44100_int16,
)


def _metal_available() -> bool:
    try:
        return bool(detect_apple_silicon().get("metal_available"))
    except Exception:
        return False


METAL_AVAILABLE = _metal_available()

# Shared singletons across Metal test methods so weights preload once per test suite run
_SHARED_TTS: MLXTTS | None = None
_SHARED_STT: MLXTranscriber | None = None
_SHARED_MIND: LocalMLXMind | None = None


def _get_shared_tts() -> MLXTTS:
    global _SHARED_TTS
    if _SHARED_TTS is None:
        _SHARED_TTS = MLXTTS(backend="mlx")
        assert _SHARED_TTS.preload(), f"TTS preload failed: {_SHARED_TTS.last_error}"
    return _SHARED_TTS


def _get_shared_stt() -> MLXTranscriber:
    global _SHARED_STT
    if _SHARED_STT is None:
        _SHARED_STT = MLXTranscriber()
        assert _SHARED_STT.preload(), f"STT preload failed: {_SHARED_STT.last_error}"
    return _SHARED_STT


def _get_shared_mind() -> LocalMLXMind:
    global _SHARED_MIND
    if _SHARED_MIND is None:
        _SHARED_MIND = LocalMLXMind(model_id=DEFAULT_LOCAL_LLM_MODEL)
        assert _SHARED_MIND.preload(), f"LocalMLXMind preload failed: {_SHARED_MIND.last_error}"
    return _SHARED_MIND


class VoiceMindPureUnitTests(unittest.TestCase):
    """Fast deterministic unit tests for text/cue parsing, audio resampling, and message normalization."""

    def test_clean_spoken_text_and_expressive_clauses(self) -> None:
        cleaned, cues = clean_spoken_text("[laughs] Hello there! [whispering] Nice to meet you.")
        self.assertEqual(cleaned, "Hello there! Nice to meet you.")
        self.assertEqual(cues, ["laughs", "whispering"])

        clauses = _plan_expressive_clauses(
            "[laughs] Oh, I love that! [whispering] Secretly, me too. [normal] Back to us.",
            "warm",
        )
        self.assertEqual(len(clauses), 3)
        self.assertEqual(clauses[0][1], "playful")
        self.assertFalse(clauses[0][5])
        self.assertEqual(clauses[1][1], "whisper")
        self.assertTrue(clauses[1][5])
        self.assertEqual(clauses[2][1], "warm")
        self.assertFalse(clauses[2][5])

    def test_all_six_registers_plus_whisper_configured(self) -> None:
        for reg in ("warm", "curious", "playful", "excited", "soft", "thoughtful", "whisper"):
            self.assertIn(reg, REGISTER_PROFILES)

    def test_normalize_multimodal_messages_strips_webcam_base64(self) -> None:
        msgs = [
            {"role": "system", "content": "You are Mira."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Can you hear me clearly?"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQSkZJRg=="}},
                ],
            },
        ]
        norm = normalize_chat_messages(msgs)
        self.assertEqual(len(norm), 2)
        self.assertEqual(norm[0], {"role": "system", "content": "You are Mira."})
        self.assertEqual(norm[1], {"role": "user", "content": "Can you hear me clearly?"})

    def test_thinking_tag_filter_suppresses_reasoning_blocks(self) -> None:
        flt = _ThinkingTagFilter()
        tokens = ["<th", "ink>\nLet me think", " carefully...</th", "ink>\n\n", "Hey ", "there!"]
        emitted = "".join(flt.push(t) for t in tokens) + flt.flush()
        self.assertEqual(emitted, "Hey there!")

    def test_resample_to_44100_int16_soft_limits_peaks(self) -> None:
        src = np.sin(np.linspace(0, 40 * np.pi, 24000, dtype=np.float32)) * 1.4
        pcm44 = resample_to_44100_int16(src, 24000, gain=1.1)
        self.assertEqual(pcm44.dtype, np.int16)
        self.assertAlmostEqual(pcm44.size, TARGET_SR, delta=10)
        self.assertLessEqual(int(np.max(np.abs(pcm44))), 32767)


@unittest.skipUnless(METAL_AVAILABLE, "Requires Apple Silicon Metal GPU")
class RealMetalVoiceEarsMindTests(unittest.IsolatedAsyncioTestCase):
    """Hardware tests verifying neural `mlx-audio` TTS, `parakeet-mlx` STT, and `LocalMLXMind` on Metal."""

    def test_01_neural_mlx_tts_preload_registers_cues_and_latency(self) -> None:
        tts = _get_shared_tts()
        self.assertTrue(tts.loaded)
        self.assertEqual(tts.active_backend, "mlx-audio")

        # Measure warm first-turn synthesis latency (<120 ms target)
        t0 = time.perf_counter()
        pcm_warm, backend = tts.synthesize(
            "Hello there, welcome to SparkLive on Apple Silicon!",
            register="warm",
        )
        warm_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(backend, "mlx-audio")
        self.assertEqual(pcm_warm.dtype, np.int16)
        self.assertGreater(pcm_warm.size, TARGET_SR)  # > 1.0s of 44.1 kHz speech
        self.assertLess(warm_ms, 120.0, f"Expected warm TTS <120 ms, got {warm_ms:.1f} ms")

        # Verify all 6 SparkLive registers synthesize distinct, natural non-silent audio on mlx-audio
        reg_outputs: dict[str, np.ndarray] = {"warm": pcm_warm}
        line = "Wait a second, did that really just happen?"
        for reg in ("curious", "playful", "excited", "soft", "thoughtful"):
            pcm, bname = tts.synthesize(line, register=reg)
            self.assertEqual(bname, "mlx-audio")
            self.assertGreater(pcm.size, int(TARGET_SR * 0.8))
            rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
            self.assertGreater(rms, 600.0, f"Register {reg} produced near-silent audio")
            reg_outputs[reg] = pcm

        # Excited delivery should be brisker and higher-energy than soft delivery on the exact same text
        self.assertLess(reg_outputs["excited"].size, reg_outputs["soft"].size)
        rms_excited = float(np.sqrt(np.mean(reg_outputs["excited"].astype(np.float32) ** 2)))
        rms_soft = float(np.sqrt(np.mean(reg_outputs["soft"].astype(np.float32) ** 2)))
        self.assertGreater(rms_excited, rms_soft)

        # Inline stage cues ([laughs], [sighs], [whispering]) + optional ref_audio_path alignment
        with tempfile.TemporaryDirectory() as tmp:
            ref_wav = Path(tmp) / "ref.wav"
            ref_wav.write_bytes(pcm16_to_wav_bytes(pcm_warm, TARGET_SR))
            pcm_cues, b_cues = tts.synthesize(
                "[laughs] That is hilarious! [sighs] Give me a second. [whispering] Keep this between us.",
                register="warm",
                ref_audio_path=ref_wav,
            )
            self.assertEqual(b_cues, "mlx-audio")
            self.assertGreater(pcm_cues.size, TARGET_SR * 2)

            # Confirm whisper clause has higher spectral brightness tilt & softer RMS than warm speech
            pcm_whisp, b_whisp = tts.synthesize(
                "[whispering] Hello there, welcome to SparkLive on Apple Silicon!",
                register="warm",
            )
            self.assertEqual(b_whisp, "mlx-audio")
            p_norm = compute_prosody(pcm_warm.astype(np.float32) / 32768.0, TARGET_SR)
            p_whisp = compute_prosody(pcm_whisp.astype(np.float32) / 32768.0, TARGET_SR)
            self.assertLess(p_whisp["rms_db"], p_norm["rms_db"])
            self.assertGreater(p_whisp["brightness_db"], p_norm["brightness_db"])

    def test_02_parakeet_mlx_stt_roundtrip_and_sub_100ms_latency(self) -> None:
        tts = _get_shared_tts()
        stt = _get_shared_stt()
        self.assertTrue(stt.loaded)

        phrase = "Hello from Apple Silicon, live neural speech recognition is working great."
        pcm44, backend = tts.synthesize(phrase, register="warm")
        self.assertEqual(backend, "mlx-audio")
        wav_bytes = pcm16_to_wav_bytes(pcm44, TARGET_SR)
        samples, sr = decode_wav_to_float32(wav_bytes)
        self.assertEqual(sr, TARGET_SR)
        self.assertGreater(samples.size, TARGET_SR * 2)

        t0 = time.perf_counter()
        res = stt.transcribe_wav(wav_bytes)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(res["backend"], "parakeet-mlx")
        transcript = res["text"].lower()
        for expected_word in ("hello", "apple", "silicon", "speech", "working"):
            self.assertIn(expected_word, transcript, f"Missing '{expected_word}' in transcript: {res['text']!r}")

        self.assertLess(
            res["elapsed_ms"],
            100.0,
            f"Expected warm Parakeet STT <100 ms, got {res['elapsed_ms']} ms (wall {wall_ms:.1f} ms)",
        )
        prosody = res["prosody"]
        self.assertGreater(prosody["rms_db"], -32.0)
        self.assertGreater(prosody["active_secs"], 1.0)
        self.assertGreater(prosody["voicing_pct"], 25.0)
        self.assertGreater(prosody["f0_median_hz"], 90.0)
        self.assertGreater(prosody["words_per_sec"], 1.0)

        # Also verify transcription on Mira's real studio reference voice WAV when installed
        mira_ref = REPO_ROOT / "state" / "avatars" / "mira-avatar" / "voice" / "reference.wav"
        if mira_ref.is_file():
            mira_res = stt.transcribe_wav(mira_ref.read_bytes())
            self.assertEqual(mira_res["backend"], "parakeet-mlx")
            self.assertIn("afternoon", mira_res["text"].lower())
            self.assertLess(mira_res["elapsed_ms"], 100.0)

    async def test_03_local_mlx_mind_streaming_sse_json_and_barge_in(self) -> None:
        mind = _get_shared_mind()
        self.assertTrue(mind.loaded)

        models = mind.list_models()
        model_ids = [m["id"] for m in models]
        self.assertIn("default", model_ids)
        self.assertIn(mind.active_model, model_ids)
        cached = discover_cached_mlx_chat_models()
        if "mlx-community/Qwen2.5-72B-Instruct-4bit" in cached:
            self.assertIn("mlx-community/Qwen2.5-72B-Instruct-4bit", model_ids)

        # 1. Streaming SSE (`/v1/chat/completions` contract expected by `bridge/adapters.py`)
        payload = {
            "model": "default",
            "stream": True,
            "temperature": 0.6,
            "max_tokens": 48,
            "messages": [
                {"role": "system", "content": "Your name is Mira. Answer in one warm short sentence."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hi Mira! Tell me your name and say hello."},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ=="}},
                    ],
                },
            ],
        }
        t0 = time.perf_counter()
        first_token_ms: float | None = None
        deltas: list[str] = []
        saw_done = False
        async for raw_frame in mind.stream_sse(payload):
            line = raw_frame.decode("utf-8").strip()
            self.assertTrue(line.startswith("data:"))
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            self.assertEqual(chunk["object"], "chat.completion.chunk")
            delta = chunk["choices"][0].get("delta") or {}
            content = delta.get("content")
            if content:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000.0
                deltas.append(content)

        self.assertTrue(saw_done)
        reply = "".join(deltas).strip()
        self.assertGreater(len(reply), 4)
        self.assertNotIn("<think>", reply.lower())
        self.assertIsNotNone(first_token_ms)
        assert first_token_ms is not None
        self.assertLess(first_token_ms, 200.0, f"Expected first token <200 ms, got {first_token_ms:.1f} ms")

        # 2. Non-streaming JSON completion
        json_res = await mind.complete(
            {
                "model": "default",
                "stream": False,
                "temperature": 0.2,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "What is two plus two? Answer briefly."}],
            }
        )
        self.assertEqual(json_res["object"], "chat.completion")
        content_json = json_res["choices"][0]["message"]["content"]
        self.assertTrue("4" in content_json or "four" in content_json.lower(), f"Unexpected reply: {content_json!r}")
        self.assertGreater(json_res["usage"]["completion_tokens"], 0)

        # 3. Barge-in interrupt stops in-flight generation in <30 ms
        long_payload = {
            "model": "default",
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 240,
            "messages": [{"role": "user", "content": "Tell me a detailed story about exploring the ocean."}],
        }
        stream_iter = mind.stream_sse(long_payload).__aiter__()
        emitted_before_barge = 0
        t_interrupt_elapsed = 0.0
        while True:
            frame = await stream_iter.__anext__()
            txt = frame.decode("utf-8").strip()
            if txt != "data: [DONE]":
                obj = json.loads(txt[5:].strip())
                if (obj["choices"][0].get("delta") or {}).get("content"):
                    emitted_before_barge += 1
            if emitted_before_barge >= 3:
                t_barge = time.perf_counter()
                interrupted = mind.interrupt()
                self.assertGreaterEqual(interrupted, 1)
                remaining = [f async for f in stream_iter]
                t_interrupt_elapsed = (time.perf_counter() - t_barge) * 1000.0
                # At most 1 trailing chunk + [DONE] after interrupt
                self.assertLessEqual(len(remaining), 3)
                break
        self.assertLess(t_interrupt_elapsed, 30.0, f"Barge-in took {t_interrupt_elapsed:.1f} ms (>30 ms)")

    async def test_04_concurrent_mind_streaming_and_neural_tts_overlap(self) -> None:
        """Simulate a real live voice turn where Sentence 1 TTS runs while Sentence 2 LLM tokens stream."""
        tts = _get_shared_tts()
        mind = _get_shared_mind()
        loop = asyncio.get_running_loop()

        async def _collect_llm() -> str:
            parts: list[str] = []
            async for frame in mind.stream_sse(
                {
                    "model": "default",
                    "stream": True,
                    "max_tokens": 48,
                    "messages": [{"role": "user", "content": "Share two cheerful sentences about sunny mornings."}],
                }
            ):
                s = frame.decode("utf-8").strip()
                if s.startswith("data:") and s[5:].strip() != "[DONE]":
                    c = (json.loads(s[5:].strip())["choices"][0].get("delta") or {}).get("content")
                    if c:
                        parts.append(c)
            return "".join(parts).strip()

        async def _run_tts() -> tuple[int, str]:
            await asyncio.sleep(0.01)
            pcm, bname = await loop.run_in_executor(
                None,
                lambda: tts.synthesize("Good morning! The light looks gorgeous out there today.", register="playful"),
            )
            return int(pcm.size), bname

        reply, (pcm_len, tts_backend) = await asyncio.gather(_collect_llm(), _run_tts())
        self.assertGreater(len(reply), 8)
        self.assertEqual(tts_backend, "mlx-audio")
        self.assertGreater(pcm_len, TARGET_SR)


if __name__ == "__main__":
    unittest.main()
