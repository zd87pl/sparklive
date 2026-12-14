# SPDX-License-Identifier: Apache-2.0
"""Unit and real Metal GPU neural rendering tests for `engine_mlx.flashhead`."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest
import wave

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_mlx.flashhead import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    FlashHeadGenerator,
    _normalize_portrait_512,
    _pcm_to_16k_float32,
    _timestep_transform,
    is_metal_available,
)


def _weights_present(model_dir: Path = DEFAULT_MODEL_DIR) -> bool:
    return all(
        (model_dir / rel).is_file()
        for rel in (
            "wav2vec2/model.safetensors",
            "VAE_LTX/diffusion_pytorch_model.safetensors",
            "Model_Lite/diffusion_pytorch_model.safetensors",
        )
    )


def _load_mira_portrait_and_speech() -> tuple[np.ndarray, np.ndarray, int]:
    """Load Mira's real 512x512 anchor portrait and 44.1 kHz speech WAV if present."""
    home_path = REPO_ROOT / "state" / "avatars" / "mira-avatar" / "identity" / "home.png"
    if home_path.is_file():
        portrait = _normalize_portrait_512(np.asarray(Image.open(home_path).convert("RGB")))
    else:
        yy, xx = np.mgrid[0:VIDEO_H, 0:VIDEO_W].astype(np.float32)
        portrait = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        portrait[..., 0] = np.clip(40 + 160 * np.exp(-((xx - 256) ** 2 + (yy - 240) ** 2) / 18000.0), 0, 255)
        portrait[..., 1] = np.clip(35 + 130 * np.exp(-((xx - 256) ** 2 + (yy - 240) ** 2) / 18000.0), 0, 255)
        portrait[..., 2] = np.clip(45 + 115 * np.exp(-((xx - 256) ** 2 + (yy - 240) ** 2) / 18000.0), 0, 255)

    candidates = [
        REPO_ROOT / "state" / "avatars" / "mira-avatar" / "voice" / "registers" / "excited.wav",
        REPO_ROOT / "state" / "avatars" / "mira-avatar" / "voice" / "reference.wav",
    ]
    for wav_path in candidates:
        if wav_path.is_file():
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(raw, dtype=np.int16)
                if n_ch > 1:
                    pcm = pcm.reshape(-1, n_ch)[:, 0]
                if pcm.size >= sr:
                    return portrait, pcm, sr

    # Fallback voiced harmonic burst sequence at 44.1 kHz
    sr = 44100
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    syllable_env = np.maximum(0.0, np.sin(2.0 * math.pi * 3.2 * t)) ** 0.7
    voiced = (
        0.55 * np.sin(2.0 * math.pi * 185.0 * t)
        + 0.28 * np.sin(2.0 * math.pi * 540.0 * t)
        + 0.17 * np.sin(2.0 * math.pi * 1450.0 * t)
    )
    pcm = np.clip(syllable_env * voiced * 24000.0, -32768, 32767).astype(np.int16)
    return portrait, pcm, sr


class FlashHeadPreprocessingAndContractTests(unittest.TestCase):
    def test_public_contract_and_headless_safe_instantiation(self) -> None:
        gen = FlashHeadGenerator()
        self.assertEqual(gen.fps, 25)
        self.assertEqual(gen.frame_size, (512, 512))
        self.assertEqual(gen.native_chunk_frames, 24)
        self.assertTrue(callable(gen.preload))
        self.assertTrue(callable(gen.encode_portrait))
        self.assertTrue(callable(gen.reset_stream))
        self.assertTrue(callable(gen.generate_chunk))
        gen.reset_stream("mira")
        gen.reset_stream("")

    def test_normalize_portrait_512_crops_and_converts_dtypes(self) -> None:
        rgba = np.full((800, 600, 4), 180, dtype=np.uint8)
        out = _normalize_portrait_512(rgba)
        self.assertEqual(out.shape, (VIDEO_H, VIDEO_W, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out == 180))

        flt = np.full((256, 256, 3), 0.5, dtype=np.float32)
        out_flt = _normalize_portrait_512(flt)
        self.assertEqual(out_flt.shape, (VIDEO_H, VIDEO_W, 3))
        self.assertEqual(out_flt.dtype, np.uint8)
        self.assertTrue(np.all((out_flt >= 126) & (out_flt <= 129)))

        with self.assertRaises(ValueError):
            _normalize_portrait_512(np.zeros((512, 512), dtype=np.uint8))

    def test_pcm_to_16k_resampling_and_framing(self) -> None:
        sr = 44100
        n_frames = 24
        n_in = (sr // VIDEO_FPS) * n_frames  # 42,336 samples
        t = np.arange(n_in, dtype=np.float32) / float(sr)
        sine_440 = (np.sin(2.0 * math.pi * 440.0 * t) * 16384.0).astype(np.int16)

        out_16k = _pcm_to_16k_float32(sine_440, sr, 15360)
        self.assertEqual(out_16k.shape, (15360,))
        self.assertEqual(out_16k.dtype, np.float32)
        self.assertGreater(float(np.std(out_16k)), 0.30)
        self.assertLessEqual(float(np.max(np.abs(out_16k))), 1.0)

        # Empty input yields exact-length silence
        silent = _pcm_to_16k_float32(np.array([], dtype=np.int16), sr, 7680)
        self.assertEqual(silent.shape, (7680,))
        self.assertEqual(float(np.max(np.abs(silent))), 0.0)

        # Stereo input mixes cleanly to mono
        stereo = np.stack([sine_440, sine_440], axis=-1)
        out_stereo = _pcm_to_16k_float32(stereo, sr, 15360)
        self.assertEqual(out_stereo.shape, (15360,))
        self.assertLess(float(np.max(np.abs(out_stereo - out_16k))), 1e-4)

    def test_shifted_timestep_schedule(self) -> None:
        gen = FlashHeadGenerator(sampling_steps=4, shift=5.0)
        ts = gen._build_timesteps()
        self.assertEqual(len(ts), 5)
        self.assertAlmostEqual(ts[0], 1000.0, places=4)
        self.assertAlmostEqual(ts[-1], 0.0, places=6)
        for a, b in zip(ts[:-1], ts[1:]):
            self.assertGreater(a, b)
        self.assertEqual(_timestep_transform(0.0, shift=5.0), 0.0)


@unittest.skipUnless(
    is_metal_available() and _weights_present(),
    "Requires Apple Silicon Metal GPU and downloaded FlashHead-Lite-MLX weights",
)
class FlashHeadMetalNeuralGenerationTests(unittest.TestCase):
    _gen: FlashHeadGenerator | None = None

    @classmethod
    def setUpClass(cls) -> None:
        gen = FlashHeadGenerator()
        assert gen.preload() is True
        cls._gen = gen

    def test_encode_portrait_caches_per_entity_with_zero_redundant_work(self) -> None:
        assert self._gen is not None
        portrait, _, _ = _load_mira_portrait_and_speech()

        cond1 = self._gen.encode_portrait(portrait, entity_key="mira_cache_test")
        self.assertEqual(tuple(cond1.ref_img_latent.shape), (5, 16, 16, 128))

        t0 = time.perf_counter()
        cond2 = self._gen.encode_portrait(portrait, entity_key="mira_cache_test")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIs(cond1, cond2)
        self.assertLess(dt_ms, 5.0, "Cached portrait lookup must avoid redundant VAE encoding")

    def test_neural_speech_drives_real_lipsync_continuity_and_variable_chunks(self) -> None:
        assert self._gen is not None
        portrait, speech_pcm, sr = _load_mira_portrait_and_speech()
        samples_per_chunk = (sr // VIDEO_FPS) * 24

        # 1. Silent baseline chunk
        self._gen.reset_stream("mira_test")
        silent_pcm = np.zeros(samples_per_chunk, dtype=np.int16)
        silent_frames = self._gen.generate_chunk(
            portrait,
            silent_pcm,
            sample_rate=sr,
            n_frames=24,
            mood="warm",
            entity_key="mira_test",
        )
        self.assertEqual(silent_frames.shape, (24, VIDEO_H, VIDEO_W, 3))
        self.assertEqual(silent_frames.dtype, np.uint8)
        self.assertGreater(float(silent_frames.mean()), 15.0)
        self.assertLess(float(silent_frames.mean()), 240.0)
        self.assertGreater(float(silent_frames.std()), 20.0)

        # 2. Two consecutive 24-frame spoken chunks (verifies lip-sync + seamless chunk boundary)
        self._gen.reset_stream("mira_test")
        # Pick an active voiced slice from the speech waveform
        best_offset = 0
        best_rms = -1.0
        for off in range(0, max(1, speech_pcm.size - 2 * samples_per_chunk), sr // 4):
            seg = speech_pcm[off : off + 2 * samples_per_chunk].astype(np.float32)
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > best_rms:
                best_rms = rms
                best_offset = off

        pcm_c0 = speech_pcm[best_offset : best_offset + samples_per_chunk]
        pcm_c1 = speech_pcm[best_offset + samples_per_chunk : best_offset + 2 * samples_per_chunk]

        speech_c0 = self._gen.generate_chunk(
            portrait,
            pcm_c0,
            sample_rate=sr,
            n_frames=24,
            mood="excited",
            entity_key="mira_test",
        )
        speech_c1 = self._gen.generate_chunk(
            portrait,
            pcm_c1,
            sample_rate=sr,
            n_frames=24,
            mood="excited",
            entity_key="mira_test",
        )
        self.assertEqual(speech_c0.shape, (24, VIDEO_H, VIDEO_W, 3))
        self.assertEqual(speech_c1.shape, (24, VIDEO_H, VIDEO_W, 3))

        # Verify smooth inter-chunk boundary continuity (no jump cut between chunk 0 frame 23 and chunk 1 frame 0)
        boundary_delta = float(
            np.abs(speech_c1[0].astype(np.float32) - speech_c0[-1].astype(np.float32)).mean()
        )
        self.assertLess(boundary_delta, 18.0, f"Unexpected inter-chunk jump cut: {boundary_delta:.2f}")

        # Verify lower-face / mouth region exhibits real speech-driven articulation vs silent baseline
        speech_all = np.concatenate([speech_c0, speech_c1], axis=0).astype(np.float32)
        silent_f = silent_frames.astype(np.float32)
        # Central face/mouth box in 512x512 portrait framing: y in [180..360], x in [170..342]
        speech_face_temporal_std = float(np.std(speech_all[:, 180:360, 170:342, :], axis=0).mean())
        silent_face_temporal_std = float(np.std(silent_f[:, 180:360, 170:342, :], axis=0).mean())
        speech_vs_silent_diff = float(
            np.abs(speech_c0[:, 180:360, 170:342, :].astype(np.float32) - silent_f[:, 180:360, 170:342, :]).mean()
        )
        self.assertGreater(speech_face_temporal_std, 1.0, "Spoken frames must articulate dynamically across time")
        self.assertGreater(speech_vs_silent_diff, 1.5, "Speech conditioning must visibly alter facial articulation")
        self.assertGreater(
            speech_face_temporal_std,
            silent_face_temporal_std * 1.15,
            "Spoken facial motion must exceed silent baseline motion",
        )

        # 3. Non-24 `n_frames` support (`n_frames=12` and `n_frames=0`) + `reset_stream`
        sub_chunk = self._gen.generate_chunk(
            portrait,
            pcm_c0[: len(pcm_c0) // 2],
            sample_rate=sr,
            n_frames=12,
            mood="warm",
            entity_key="mira_test",
        )
        self.assertEqual(sub_chunk.shape, (12, VIDEO_H, VIDEO_W, 3))
        empty_chunk = self._gen.generate_chunk(portrait, silent_pcm, sample_rate=sr, n_frames=0, entity_key="mira_test")
        self.assertEqual(empty_chunk.shape, (0, VIDEO_H, VIDEO_W, 3))
        self._gen.reset_stream("mira_test")


if __name__ == "__main__":
    unittest.main()
