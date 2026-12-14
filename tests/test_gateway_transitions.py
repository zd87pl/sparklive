# SPDX-License-Identifier: Apache-2.0
import os
import time
import numpy as np

os.environ.setdefault("SPARKLIVE_ENABLE_WEBRTC", "0")

from gateway.webrtc_gateway import (  # noqa: E402
    GlitterMediaHub,
    OPUS_SAMPLES_PER_PKT,
    PreparedFrame,
    VIDEO_H,
    VIDEO_W,
    encode_jpeg_rgb,
    prepare_frame_slice,
)


def _solid_rgb(r: int, g: int, b: int) -> np.ndarray:
    arr = np.empty((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
    arr[:, :, 0] = r
    arr[:, :, 1] = g
    arr[:, :, 2] = b
    return arr


def test_prepare_frame_slice_keeps_rgb_for_crossfade_head_without_webrtc():
    frames = np.stack([_solid_rgb(i * 20, 10, 10) for i in range(6)], axis=0)
    p44 = np.zeros(0, dtype=np.int16)
    p48 = np.zeros(0, dtype=np.int16)

    out = prepare_frame_slice(
        frames,
        p44,
        p48,
        0,
        6,
        is_speaking=False,
        need_jpeg=True,
        need_webrtc=False,
        keep_rgb_until=3,
    )
    assert len(out) == 6
    assert all(f.rgb is not None for f in out[:3])
    assert all(f.rgb is None for f in out[3:])
    assert all(len(f.jpeg) > 0 for f in out)


def test_frame_accurate_transition_arms_from_overlay_without_flashing_base():
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    base_rgb = _solid_rgb(10, 20, 220)  # blue FlashHead face
    hub.last_rgb = base_rgb
    hub.last_jpeg = encode_jpeg_rgb(base_rgb)
    hub.has_live_rgb = True
    hub.has_live_frame = True

    overlay_rgb = _solid_rgb(240, 20, 20)  # red still photo overlay
    hub.set_overlay(overlay_rgb, encode_jpeg_rgb(overlay_rgb), caption="photo", fade_ms=0)
    now = time.monotonic()
    assert hub.is_overlay_pausing_idle_pulls(now) is True

    # 202 async Dream wakes pull loop even while opaque overlay is shown
    hub.note_async_scene_staging()
    assert hub.is_overlay_pausing_idle_pulls(now) is False

    # Popping the tagged live Frame 0 snapshots the red overlay (NOT blue base) and resets overlay
    z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    dream_rgb = _solid_rgb(20, 230, 30)  # green LTX-2.5 world
    frame0 = PreparedFrame(
        rgb=dream_rgb,
        jpeg=encode_jpeg_rgb(dream_rgb),
        pcm44=b"",
        pcm48_pkts=(z48, z48),
        is_speaking=False,
        transition_ms=320,
        clear_overlay_on_show=True,
    )
    hub._arm_frame_transition(frame0, now)
    assert hub._has_overlay_media() is False
    assert hub._trans_from_rgb is not None
    assert int(hub._trans_from_rgb[0, 0, 0]) == 240
    assert int(hub._trans_from_rgb[0, 0, 2]) == 20
    assert abs(hub._trans_dur - 0.32) < 1e-6


def test_begin_scene_transition_dedups_already_pulled_scene_gen():
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    hub._engine_scene_gen = 5
    hub._pending_async_scene = True

    # Pull loop already pulled scene_gen=5 before proxy_post's 200 returned: must NOT re-arm!
    hub.begin_scene_transition(fade_ms=320, live_world=True, engine_scene_gen=5)
    assert hub._pending_async_scene is False
    assert hub._trans_pending_cut is False
    assert hub._force_scene_pull is False
    assert hub._live_world_mode is True

    # Newer scene_gen=6 arms cleanly
    hub.begin_scene_transition(fade_ms=320, live_world=False, engine_scene_gen=6)
    assert hub._trans_pending_cut is True
    assert hub._force_scene_pull is True
    assert hub._live_world_mode is False
