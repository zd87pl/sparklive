# SPDX-License-Identifier: Apache-2.0
"""Tests for WebRTC `/offer` negotiation, SDP edge cases, zero-leak error cleanup, and revoked-PTY (`EIO`) resilience."""

from __future__ import annotations

import asyncio
import errno
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import gateway.webrtc_gateway as _gw_mod  # noqa: E402

if not _gw_mod.ENABLE_WEBRTC and os.environ.get("SPARKLIVE_ENABLE_WEBRTC", "1") != "0":
    _gw_mod = importlib.reload(_gw_mod)

ENABLE_WEBRTC = _gw_mod.ENABLE_WEBRTC
create_app = _gw_mod.create_app
filter_answer_sdp = _gw_mod.filter_answer_sdp


class FilterAnswerSdpUnitTests(unittest.TestCase):
    def test_preserves_rejected_mline_port_zero_while_filtering_unreachable_candidates(self) -> None:
        raw_sdp = (
            "v=0\r\n"
            "o=- 1 1 IN IP4 0.0.0.0\r\n"
            "s=-\r\n"
            "t=0 0\r\n"
            "m=video 50000 UDP/TLS/RTP/SAVPF 102\r\n"
            "c=IN IP4 172.17.0.2\r\n"
            "a=candidate:1 1 udp 2122260223 172.17.0.2 50000 typ host\r\n"
            "a=candidate:2 1 udp 2122260223 192.168.1.42 54321 typ host\r\n"
            "m=audio 0 UDP/TLS/RTP/SAVPF 111\r\n"
            "c=IN IP4 0.0.0.0\r\n"
            "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
        )
        filtered = filter_answer_sdp(raw_sdp)
        self.assertNotIn("172.17.0.2", filtered)
        self.assertIn("c=IN IP4 192.168.1.42", filtered)
        self.assertIn("m=video 54321 UDP/TLS/RTP/SAVPF 102", filtered)
        # Rejected m-line (port 0) must stay 0 per RFC 3264
        self.assertIn("m=audio 0 UDP/TLS/RTP/SAVPF 111", filtered)

    def test_non_bundle_sdp_preserves_distinct_per_media_ports(self) -> None:
        raw_sdp = (
            "v=0\r\n"
            "o=- 2 2 IN IP4 0.0.0.0\r\n"
            "s=-\r\n"
            "t=0 0\r\n"
            "m=video 50010 UDP/TLS/RTP/SAVPF 102\r\n"
            "c=IN IP4 192.168.1.42\r\n"
            "a=candidate:1 1 udp 2122260223 192.168.1.42 50010 typ host\r\n"
            "m=audio 50012 UDP/TLS/RTP/SAVPF 111\r\n"
            "c=IN IP4 192.168.1.42\r\n"
            "a=candidate:2 1 udp 2122260223 192.168.1.42 50012 typ host\r\n"
        )
        filtered = filter_answer_sdp(raw_sdp)
        self.assertIn("m=video 50010 UDP/TLS/RTP/SAVPF 102", filtered)
        self.assertIn("m=audio 50012 UDP/TLS/RTP/SAVPF 111", filtered)


class RevokedPtyResilienceTests(unittest.TestCase):
    def test_closed_pty_master_eio_switches_to_fallback_log_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fallback_log = Path(tmp) / "logs" / "gateway.log"
            gate_file = Path(tmp) / "master_closed.flag"
            master_fd, slave_fd = os.openpty()
            child_code = f"""
import asyncio
from pathlib import Path
import signal
import sys
import time
from aiohttp.test_utils import TestClient, TestServer
from aiortc import RTCPeerConnection
sys.path.insert(0, {str(REPO_ROOT)!r})
from gateway.webrtc_gateway import create_app, install_resilient_stdio

signal.signal(signal.SIGHUP, signal.SIG_IGN)
install_resilient_stdio(Path({str(fallback_log)!r}))
print("READY", flush=True)

gate = Path({str(gate_file)!r})
deadline = time.monotonic() + 5.0
while not gate.exists() and time.monotonic() < deadline:
    time.sleep(0.02)

print("post-revoke stdout line", flush=True)
sys.stderr.write("post-revoke stderr line\\n")
sys.stderr.flush()

async def run():
    app = create_app("http://127.0.0.1:9", Path({str(REPO_ROOT / "web")!r}))
    async with TestClient(TestServer(app)) as client:
        pc = RTCPeerConnection()
        pc.createDataChannel("director")
        pc.addTransceiver("video", direction="recvonly")
        pc.addTransceiver("audio", direction="recvonly")
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        resp = await client.post("/offer", json={{"sdp": pc.localDescription.sdp, "type": "offer"}})
        assert resp.status == 200, f"expected 200, got {{resp.status}}"
        ans = await resp.json()
        assert "m=video" in ans["sdp"]
        await pc.close()

asyncio.run(run())
"""
            proc = subprocess.Popen(
                [sys.executable, "-c", child_code],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
                env={**os.environ, "SPARKLIVE_STATE_DIR": tmp, "SPARKLIVE_ENABLE_WEBRTC": "1"},
            )
            os.close(slave_fd)
            buf = b""
            while b"READY" not in buf:
                chunk = os.read(master_fd, 256)
                if not chunk:
                    break
                buf += chunk
            os.close(master_fd)
            gate_file.write_text("closed", encoding="utf-8")
            rc = proc.wait(timeout=15)
            logged = fallback_log.read_text(encoding="utf-8") if fallback_log.is_file() else "<no fallback log>"
            self.assertEqual(rc, 0, f"Child process crashed on revoked controlling PTY (log={logged!r})")
            self.assertIn("post-revoke stdout line", logged)
            self.assertIn("post-revoke stderr line", logged)
            self.assertIn("[WebRTC #1] answered in", logged)


@unittest.skipUnless(ENABLE_WEBRTC, "WebRTC (aiortc/PyAV) is disabled")
class WebRtcOfferHttpTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_state = os.environ.get("SPARKLIVE_STATE_DIR")
        os.environ["SPARKLIVE_STATE_DIR"] = self._tmp.name

        engine = web.Application()

        async def engine_health(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "ok": True,
                    "state": "ready",
                    "entity": "mira",
                    "available_entities": ["mira"],
                    "capabilities": {"tts": True, "stt": True, "video": True, "llm": True},
                }
            )

        async def engine_ok(_req: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        engine.router.add_get("/health", engine_health)
        engine.router.add_post("/v1/live/barge_in", engine_ok)
        engine.router.add_post("/v1/live/direct", engine_ok)
        self._engine_server = TestServer(engine)
        await self._engine_server.start_server()
        engine_url = str(self._engine_server.make_url("")).rstrip("/")
        return create_app(engine_url, REPO_ROOT / "web")

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self._engine_server.close()
        if self._old_state is None:
            os.environ.pop("SPARKLIVE_STATE_DIR", None)
        else:
            os.environ["SPARKLIVE_STATE_DIR"] = self._old_state
        self._tmp.cleanup()

    async def test_desktop_browser_offers_mic_true_and_mic_false_succeed(self) -> None:
        # 1. mic=true (video recvonly + audio sendrecv + director datachannel)
        pc_mic = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_mic.close)
        pc_mic.createDataChannel("director")
        pc_mic.addTransceiver("video", direction="recvonly")
        pc_mic.addTrack(AudioStreamTrack())
        offer_mic = await pc_mic.createOffer()
        await pc_mic.setLocalDescription(offer_mic)

        r1 = await self.client.post(
            "/offer",
            json={"sdp": pc_mic.localDescription.sdp, "type": pc_mic.localDescription.type},
        )
        self.assertEqual(r1.status, 200)
        ans1 = await r1.json()
        self.assertEqual(ans1["type"], "answer")
        self.assertIn("m=video ", ans1["sdp"])
        self.assertIn("m=audio ", ans1["sdp"])
        self.assertIn("m=application ", ans1["sdp"])
        await pc_mic.setRemoteDescription(RTCSessionDescription(sdp=ans1["sdp"], type=ans1["type"]))

        # 2. mic=false (video recvonly + audio recvonly + director datachannel)
        pc_nomic = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_nomic.close)
        pc_nomic.createDataChannel("director")
        pc_nomic.addTransceiver("video", direction="recvonly")
        pc_nomic.addTransceiver("audio", direction="recvonly")
        offer_nomic = await pc_nomic.createOffer()
        await pc_nomic.setLocalDescription(offer_nomic)

        r2 = await self.client.post(
            "/offer",
            json={"sdp": pc_nomic.localDescription.sdp, "type": pc_nomic.localDescription.type},
        )
        self.assertEqual(r2.status, 200)
        ans2 = await r2.json()
        await pc_nomic.setRemoteDescription(RTCSessionDescription(sdp=ans2["sdp"], type=ans2["type"]))

    async def test_video_only_audio_only_and_audio_first_offers_succeed(self) -> None:
        # Video-only + datachannel (no m=audio)
        pc_vid = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_vid.close)
        pc_vid.createDataChannel("director")
        pc_vid.addTransceiver("video", direction="recvonly")
        await pc_vid.setLocalDescription(await pc_vid.createOffer())
        rv = await self.client.post("/offer", json={"sdp": pc_vid.localDescription.sdp, "type": "offer"})
        self.assertEqual(rv.status, 200)
        ans_v = await rv.json()
        await pc_vid.setRemoteDescription(RTCSessionDescription(sdp=ans_v["sdp"], type=ans_v["type"]))

        # Audio-only (no m=video)
        pc_aud = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_aud.close)
        pc_aud.addTransceiver("audio", direction="recvonly")
        await pc_aud.setLocalDescription(await pc_aud.createOffer())
        ra = await self.client.post("/offer", json={"sdp": pc_aud.localDescription.sdp, "type": "offer"})
        self.assertEqual(ra.status, 200)
        ans_a = await ra.json()
        await pc_aud.setRemoteDescription(RTCSessionDescription(sdp=ans_a["sdp"], type=ans_a["type"]))

        # Audio-first before video
        pc_af = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_af.close)
        pc_af.addTrack(AudioStreamTrack())
        pc_af.addTransceiver("video", direction="recvonly")
        pc_af.createDataChannel("director")
        await pc_af.setLocalDescription(await pc_af.createOffer())
        raf = await self.client.post("/offer", json={"sdp": pc_af.localDescription.sdp, "type": "offer"})
        self.assertEqual(raf.status, 200)

        # sendonly audio + multi-video-transceiver offer (e.g. stage + screen video m-lines)
        pc_multi = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc_multi.close)
        pc_multi.addTransceiver("video", direction="recvonly")
        pc_multi.addTransceiver(VideoStreamTrack(), direction="sendonly")
        pc_multi.addTransceiver(AudioStreamTrack(), direction="sendonly")
        await pc_multi.setLocalDescription(await pc_multi.createOffer())
        rm = await self.client.post("/offer", json={"sdp": pc_multi.localDescription.sdp, "type": "offer"})
        self.assertEqual(rm.status, 200)

    async def test_offer_survives_eio_on_stdout_in_embedded_app(self) -> None:
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.addAsyncCleanup(pc.close)
        pc.createDataChannel("director")
        pc.addTransceiver("video", direction="recvonly")
        pc.addTransceiver("audio", direction="recvonly")
        await pc.setLocalDescription(await pc.createOffer())

        with mock.patch("builtins.print", side_effect=OSError(errno.EIO, "Input/output error")):
            resp = await self.client.post("/offer", json={"sdp": pc.localDescription.sdp, "type": "offer"})
            self.assertEqual(resp.status, 200)
            ws = await self.client.ws_connect("/ws/stream")
            await ws.close()

    async def test_malformed_offer_inputs_return_400_and_leak_zero_peers(self) -> None:
        bad_cases = [
            {"raw": "{not-json", "headers": {"Content-Type": "application/json"}},
            {"json": ["not", "an", "object"]},
            {"json": {}},
            {"json": {"sdp": "", "type": "offer"}},
            {"json": {"sdp": "v=0\r\ns=-\r\n", "type": "offer"}},
            {"json": {"sdp": "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n", "type": "answer"}},
            {"json": {"sdp": "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n", "type": "offer"}},
        ]
        for case in bad_cases:
            if "raw" in case:
                r = await self.client.post("/offer", data=case["raw"], headers=case["headers"])
            else:
                r = await self.client.post("/offer", json=case["json"])
            self.assertEqual(r.status, 400, f"Expected 400 for {case}, got {r.status}")
            body = await r.json()
            self.assertFalse(body.get("ok", True))

        health = await (await self.client.get("/health")).json()
        self.assertEqual(health["webrtc_peers"], 0)
        self.assertFalse(health["video_active"])


if __name__ == "__main__":
    unittest.main()
