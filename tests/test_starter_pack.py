# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for `engine_mlx.starter_pack` (`ensure_starter_avatar` & `AvatarMotionBank`)."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import wave

import av
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_mlx.starter_pack import (  # noqa: E402
    STARTER_AVATAR_REPO,
    STARTER_AVATAR_REVISION,
    VIDEO_FPS,
    VIDEO_H,
    VIDEO_W,
    AvatarMotionBank,
    canon_clip_id,
    decode_mp4_clip_25fps,
    ensure_starter_avatar,
    is_starter_avatar_installed,
)
from gateway.webrtc_gateway import _find_entity_portrait_path  # noqa: E402
from studio.builder import list_studio_avatars  # noqa: E402


def _make_portrait_array(size: int = 512) -> np.ndarray:
    """Create a crisp portrait-like test frame with distinct face features for motion & bookend tests."""
    img = Image.new("RGB", (size, size), (24, 30, 44))
    draw = ImageDraw.Draw(img)
    draw.ellipse((140, 96, 372, 360), fill=(218, 174, 150))
    draw.ellipse((195, 195, 235, 220), fill=(40, 62, 88))
    draw.ellipse((277, 195, 317, 220), fill=(40, 62, 88))
    draw.arc((216, 266, 296, 304), start=10, end=170, fill=(182, 92, 98), width=5)
    return np.asarray(img, dtype=np.uint8).copy()


def _write_test_wav(path: Path, freq_hz: float = 210.0, dur_s: float = 0.35, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    pcm = np.clip(0.25 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _write_bookended_mp4(
    mp4_path: Path,
    home_rgb: np.ndarray,
    *,
    n_frames: int = 30,
    fps: int = 25,
    peak_offset_xy: tuple[int, int] = (14, 10),
    marker_rgb: tuple[int, int, int] = (240, 180, 90),
) -> None:
    """Encode a real H.264 25 fps MP4 that starts on `home_rgb`, performs a distinct excursion, and returns home."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(mp4_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    cctx = stream.codec_context
    cctx.width = home_rgb.shape[1]
    cctx.height = home_rgb.shape[0]
    cctx.pix_fmt = "yuv420p"
    cctx.options = {"crf": "18", "preset": "ultrafast"}

    dx_max, dy_max = peak_offset_xy
    for i in range(n_frames):
        # Smooth excursion peaking at midpoint and returning to 0 at frame 0 and frame n_frames-1
        phase = math.sin(math.pi * i / float(max(1, n_frames - 1)))
        frame = np.roll(home_rgb, shift=(int(round(dy_max * phase)), int(round(dx_max * phase))), axis=(0, 1)).copy()
        # Local non-rigid feature modulation (e.g. blink / smile highlight) peaking mid-clip
        if phase > 0.05:
            patch = np.array(marker_rgb, dtype=np.float32)
            region = frame[200:240, 200:312].astype(np.float32)
            frame[200:240, 200:312] = np.clip(region * (1.0 - 0.45 * phase) + patch * (0.45 * phase), 0, 255).astype(
                np.uint8
            )
        vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def _populate_mock_mira_pack(pack_dir: Path) -> np.ndarray:
    """Populate a complete starter pack directory matching `Enntity/SparkLive-Starter-Mira` layout."""
    home = _make_portrait_array(512)
    (pack_dir / "identity").mkdir(parents=True, exist_ok=True)
    Image.fromarray(home, mode="RGB").save(pack_dir / "identity" / "home.png", format="PNG")

    _write_test_wav(pack_dir / "voice" / "reference.wav", freq_hz=205.0)
    registers_meta: dict[str, dict[str, str]] = {}
    for idx, reg in enumerate(("curious", "excited", "playful", "soft", "thoughtful")):
        rwav = pack_dir / "voice" / "registers" / f"{reg}.wav"
        _write_test_wav(rwav, freq_hz=215.0 + idx * 15.0)
        registers_meta[reg] = {"wav": f"voice/registers/{reg}.wav", "text": f"Register {reg} sample line."}
    (pack_dir / "voice" / "registers" / "registers.json").write_text(
        json.dumps({"registers": registers_meta}, indent=2),
        encoding="utf-8",
    )

    clip_defs = [
        ("idle-warm", (6, 4), (210, 175, 150), 25),
        ("idle-warm-b", (-6, 3), (205, 172, 148), 25),
        ("idle-breath", (0, -9), (215, 180, 155), 25),
        ("idle-fidget", (9, 2), (212, 176, 150), 25),
        ("idle-curious", (14, -8), (120, 225, 250), 25),
        ("idle-think", (-14, -10), (130, 180, 255), 25),
        ("idle-smug", (10, 5), (250, 170, 210), 25),
        ("idle-smile", (4, -4), (255, 215, 140), 25),
        ("idle-amped", (0, -14), (255, 230, 110), 25),
        ("nod", (0, 18), (160, 245, 160), 25),
        ("laugh", (3, -15), (255, 195, 130), 25),
        ("smile", (2, -5), (255, 210, 160), 25),
        ("head-shake", (18, 0), (240, 150, 150), 25),
        ("thumbs-up", (-8, -12), (150, 240, 200), 25),
    ]
    for cid, offset, color, n_f in clip_defs:
        _write_bookended_mp4(
            pack_dir / "clips" / f"{cid}.mp4",
            home,
            n_frames=n_f,
            peak_offset_xy=offset,
            marker_rgb=color,
        )

    manifest = {
        "schema_version": 2,
        "slug": "mira",
        "entityId": "mira",
        "name": "Mira",
        "displayName": "Mira",
        "pack_tier": "core",
        "home": "identity/home.png",
        "framing": {"faceCrop": [0.0, 0.0, 1.0, 1.0]},
        "voice": {
            "refAudio": "voice/reference.wav",
            "refText": "Yeah, that sounds good to me.",
        },
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    (pack_dir / "bank").mkdir(parents=True, exist_ok=True)
    (pack_dir / "bank" / "mira_wander_bank.safetensors").write_bytes(b"mock-safetensors-payload")
    (pack_dir / "bank" / "mira_wander_manifest.json").write_text(
        json.dumps({"schema_version": 2, "pack_tier": "core", "entity": "mira"}),
        encoding="utf-8",
    )
    (pack_dir / "bank" / "mira_voice_ref.json").write_text(
        json.dumps(
            {
                "entity": "mira",
                "transcript": "Yeah, that sounds good to me.",
                "sample_rate": 44100,
                "num_frames": 16,
                "codes": [[1] * 16 for _ in range(10)],
            }
        ),
        encoding="utf-8",
    )
    return home


class StarterPackAndMotionBankTests(unittest.TestCase):
    def test_ensure_starter_avatar_idempotent_and_adopts_banks(self):
        with tempfile.TemporaryDirectory(prefix="sparklive-starter-test-") as td:
            root = Path(td)
            avatars_dir = root / "state" / "avatars"
            banks_dir = root / "assets" / "banks"

            # Seed a legacy placeholder `mira/portrait.png` to verify cleanup on install
            (avatars_dir / "mira").mkdir(parents=True, exist_ok=True)
            (avatars_dir / "mira" / "portrait.png").write_bytes(b"placeholder")

            calls: list[tuple[str, str, str]] = []

            def fake_snapshot_download(*, repo_id: str, revision: str, local_dir: str, **_kwargs):
                calls.append((repo_id, revision, local_dir))
                _populate_mock_mira_pack(Path(local_dir))
                return local_dir

            with mock.patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot_download):
                installed_path = ensure_starter_avatar(avatars_dir, banks_dir=banks_dir)
                self.assertEqual(installed_path, (avatars_dir / "mira-avatar").resolve())
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][0], STARTER_AVATAR_REPO)
                self.assertEqual(calls[0][1], STARTER_AVATAR_REVISION)
                self.assertTrue(is_starter_avatar_installed(avatars_dir))
                self.assertFalse((avatars_dir / "mira").exists(), "stale placeholder dir cleaned up")

                # Second call must be a no-op (zero network / snapshot_download calls)
                again = ensure_starter_avatar(avatars_dir, banks_dir=banks_dir)
                self.assertEqual(again, installed_path)
                self.assertEqual(len(calls), 1)

            # Verify shipped bank files were adopted into banks_dir & Studio lists Mira as compiled
            self.assertTrue((banks_dir / "mira_wander_bank.safetensors").is_file())
            self.assertTrue((banks_dir / "mira_voice_ref.json").is_file())
            studio_list = list_studio_avatars(avatars_dir, banks_dir)
            mira_entry = next((a for a in studio_list if a["slug"] == "mira"), None)
            self.assertIsNotNone(mira_entry)
            assert mira_entry is not None
            self.assertTrue(mira_entry["has_portrait"])
            self.assertTrue(mira_entry["has_voice"])
            self.assertTrue(mira_entry["compiled"])
            self.assertGreaterEqual(len(mira_entry["voice_registers"]), 5)

            # Gateway `_find_entity_portrait_path` resolves Mira's real home.png
            with mock.patch.dict(os.environ, {"SPARKLIVE_PACKS_DIR": str(avatars_dir)}):
                found_portrait = _find_entity_portrait_path(root, "mira")
            self.assertIsNotNone(found_portrait)
            assert found_portrait is not None
            self.assertEqual(found_portrait.resolve(), (installed_path / "identity" / "home.png").resolve())

    def test_ensure_starter_avatar_extracts_tar_archive_if_packed(self):
        with tempfile.TemporaryDirectory(prefix="sparklive-tar-test-") as td:
            root = Path(td)
            staging = root / "staging" / "mira-avatar"
            _populate_mock_mira_pack(staging)
            tar_file = root / "mira_pack.tar"
            with tarfile.open(tar_file, "w") as tf:
                for p in staging.rglob("*"):
                    tf.add(p, arcname=str(p.relative_to(staging)))

            avatars_dir = root / "avatars"

            def fake_tar_download(*, local_dir: str, **_kwargs):
                dst = Path(local_dir)
                dst.mkdir(parents=True, exist_ok=True)
                (dst / "mira_pack.tar").write_bytes(tar_file.read_bytes())
                return local_dir

            with mock.patch("huggingface_hub.snapshot_download", side_effect=fake_tar_download):
                pack_path = ensure_starter_avatar(avatars_dir)
            self.assertTrue((pack_path / "manifest.json").is_file())
            self.assertTrue((pack_path / "clips" / "idle-warm.mp4").is_file())
            self.assertTrue(is_starter_avatar_installed(avatars_dir))

    def test_avatar_motion_bank_filmed_playback_energy_moods_gestures_and_continuity(self):
        with tempfile.TemporaryDirectory(prefix="sparklive-bank-test-") as td:
            pack_dir = Path(td) / "mira-avatar"
            expected_home = _populate_mock_mira_pack(pack_dir)

            bank = AvatarMotionBank(pack_dir, seed=7)
            self.assertEqual(bank.slug, "mira")
            self.assertTrue(bank.has_filmed_clips)

            # 1. Anchor portrait & voice references
            home = bank.home_rgb()
            self.assertEqual(home.shape, (VIDEO_H, VIDEO_W, 3))
            self.assertEqual(home.dtype, np.uint8)
            self.assertLess(float(np.abs(home.astype(np.float32) - expected_home.astype(np.float32)).mean()), 1.0)

            wav_curious, txt_curious = bank.voice_ref_for_register("curious")
            self.assertIsNotNone(wav_curious)
            assert wav_curious is not None
            self.assertEqual(wav_curious.name, "curious.wav")
            self.assertIn("curious", txt_curious.lower())
            wav_whisper, _ = bank.voice_ref_for_register("whisper")
            self.assertEqual(wav_whisper, bank.voice_ref_wav)
            self.assertIsNotNone(bank.voice_codes)

            # 2. Forward real filmed idle playback + seamless boundary continuity
            chunks = [bank.next_idle_chunk(24, mood="warm", energy=0.5) for _ in range(8)]
            all_frames = np.concatenate(chunks, axis=0)
            self.assertEqual(all_frames.shape, (8 * 24, VIDEO_H, VIDEO_W, 3))
            self.assertEqual(all_frames.dtype, np.uint8)

            diffs = np.abs(all_frames[1:].astype(np.float32) - all_frames[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
            self.assertGreater(float(diffs.mean()), 0.25, "real filmed clip must have genuine frame-to-frame motion")
            self.assertLess(float(diffs.max()), 18.0, "no harsh jump cuts across any clip boundary")

            # 3. Mood arrival immediately transitions to mood-specific filmed clip
            _ = bank.next_idle_chunk(24, mood="thoughtful", energy=0.5)
            self.assertEqual(bank.active_clip, "idle-think")
            _ = bank.next_idle_chunk(30, mood="thoughtful", energy=0.5)  # finishes idle-think back onto base idle
            _ = bank.next_idle_chunk(24, mood="playful", energy=0.5)
            self.assertEqual(bank.active_clip, "idle-smug")

            # 4. Energy director (`0..1`) paces accent frequency
            low_bank = AvatarMotionBank(pack_dir, seed=11)
            high_bank = AvatarMotionBank(pack_dir, seed=11)
            low_seen: list[str] = []
            high_seen: list[str] = []
            for _ in range(12):
                _ = low_bank.next_idle_chunk(25, mood="warm", energy=0.05)
                low_seen.append(low_bank.active_clip)
                _ = high_bank.next_idle_chunk(25, mood="warm", energy=0.95)
                high_seen.append(high_bank.active_clip)
            low_accents = sum(1 for c in low_seen if c not in ("idle-warm", "idle-warm-b"))
            high_accents = sum(1 for c in high_seen if c not in ("idle-warm", "idle-warm-b"))
            self.assertGreater(high_accents, low_accents)

            # 5. Triggered gestures & aliases + active_clip + smooth mid-idle preemption
            self.assertTrue(bank.trigger_gesture("yes"))  # alias for `nod`
            self.assertEqual(bank.active_clip, "nod")
            pre_frame = bank.current_frame_rgb()
            nod_chunk = bank.next_idle_chunk(24, mood="warm", energy=0.5)
            onset_jump = float(np.abs(nod_chunk[0].astype(np.float32) - pre_frame.astype(np.float32)).mean())
            self.assertLess(onset_jump, 12.0, "mid-idle gesture preemption uses smoothstep bridge with zero jump cut")

            self.assertTrue(bank.trigger_gesture("chuckle"))  # alias for `laugh`
            self.assertEqual(bank.active_clip, "laugh")
            self.assertTrue(bank.trigger_gesture("approve"))  # alias for `thumbs-up`
            self.assertEqual(bank.active_clip, "thumbs-up")
            self.assertFalse(bank.trigger_gesture("unknown-backflip-999"))

            # 6. `reset_to_home(from_rgb=...)` smooth speech-to-idle transition
            talking_end_frame = np.clip(home.astype(np.int16) + 18, 0, 255).astype(np.uint8)
            bank.reset_to_home(from_rgb=talking_end_frame, bridge_frames=5)
            resumed = bank.next_idle_chunk(12, mood="warm", energy=0.5)
            return_jump = float(np.abs(resumed[0].astype(np.float32) - talking_end_frame.astype(np.float32)).mean())
            self.assertLess(return_jump, 6.0)

            # 7. `list_clips()`, `motion_clips_inventory()`, and hot-reload of newly forged clips
            listed = bank.list_clips()
            listed_ids = {c["id"] for c in listed}
            self.assertIn("idle-warm", listed_ids)
            self.assertIn("nod", listed_ids)
            self.assertIn("laugh", listed_ids)
            inv = bank.motion_clips_inventory()
            self.assertTrue(inv["ok"])
            self.assertEqual(inv["entity"], "mira")

            _write_bookended_mp4(pack_dir / "clips" / "wave.mp4", expected_home, n_frames=25, peak_offset_xy=(12, -12))
            self.assertTrue(bank.trigger_gesture("hello"))  # alias for newly added `wave.mp4`!
            self.assertEqual(bank.active_clip, "wave")
            self.assertIn("wave", {c["id"] for c in bank.list_clips()})

    def test_photo_only_avatar_fallback_moves_smoothly_without_mp4s(self):
        with tempfile.TemporaryDirectory(prefix="sparklive-photo-only-") as td:
            pack_dir = Path(td) / "nova-avatar"
            (pack_dir / "identity").mkdir(parents=True, exist_ok=True)
            Image.fromarray(_make_portrait_array(512), mode="RGB").save(pack_dir / "identity" / "home.png")
            (pack_dir / "manifest.json").write_text(json.dumps({"slug": "nova", "name": "Nova"}), encoding="utf-8")

            bank = AvatarMotionBank(pack_dir)
            self.assertFalse(bank.has_filmed_clips)
            self.assertEqual(bank.list_clips(), [])

            c1 = bank.next_idle_chunk(24, mood="warm", energy=0.5)
            self.assertEqual(c1.shape, (24, VIDEO_H, VIDEO_W, 3))
            self.assertGreater(float(np.abs(c1[1:].astype(np.float32) - c1[:-1].astype(np.float32)).mean()), 0.05)

            self.assertTrue(bank.trigger_gesture("nod"))
            self.assertEqual(bank.active_clip, "nod")
            c2 = bank.next_idle_chunk(40, mood="warm", energy=0.5)
            self.assertEqual(c2.shape, (40, VIDEO_H, VIDEO_W, 3))
            self.assertEqual(bank.active_clip, "")

    def test_resample_non_25fps_mp4_to_exact_25fps(self):
        with tempfile.TemporaryDirectory(prefix="sparklive-fps-test-") as td:
            home = _make_portrait_array(512)
            mp4 = Path(td) / "clip30.mp4"
            _write_bookended_mp4(mp4, home, n_frames=30, fps=30)
            frames, dur_s, bookended = decode_mp4_clip_25fps(mp4, home_rgb=home)
            self.assertEqual(len(frames), 25)
            self.assertAlmostEqual(dur_s, 1.0, places=2)
            self.assertTrue(bookended)
            self.assertEqual(canon_clip_id("forged-thumbs_up"), "thumbs-up")

    def test_installed_state_mira_pack_if_present(self):
        state_avatars = REPO_ROOT / "state" / "avatars"
        if not is_starter_avatar_installed(state_avatars):
            self.skipTest("state/avatars/mira-avatar not yet populated from Hugging Face Hub")
        bank = AvatarMotionBank.from_avatars_dir(state_avatars, "mira")
        self.assertTrue(bank.has_filmed_clips)
        self.assertGreaterEqual(len(bank.list_clips()), 15)
        self.assertIsNotNone(bank.voice_ref_wav)
        self.assertGreaterEqual(len(bank.voice_register_wavs), 6)
        chunk = bank.next_idle_chunk(24, mood="warm", energy=0.5)
        self.assertEqual(chunk.shape, (24, VIDEO_H, VIDEO_W, 3))


if __name__ == "__main__":
    unittest.main()
