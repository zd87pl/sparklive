# SPDX-License-Identifier: Apache-2.0
"""Real-time bidirectional Voice-Call Bridge for SparkLive.

Owns the hard real-time voice/video turn loop when connecting ANY external bot
(Hermes, OpenClaw, Claude Code, Codex, OpenAI/Anthropic SSE, or custom `/ws/agent` bots)
without requiring a separate companion runtime:
  - Mic PCM (16 kHz mono int16 from WebRTC Opus uplink OR `/ws/call` binary frames)
  - Zero-dep EnergyVAD with 240 ms pre-roll, 100 ms speech onset, 550 ms silence hangover
  - Instant barge-in (<30 ms: aborts upstream bot stream + hits Glitter `/v1/live/barge_in`)
  - Parakeet STT + zero-latency CPU prosody -> self-calibrating `EmbodimentDirector`
  - Optional opportunistic SparkScore `voiceTone` + 3.5 s camera facial-expression mirroring
  - Live token streaming -> `StreamingSentenceSplitter` -> Drama 3 register-steered `/v1/live/speak`
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import io
import json
import math
import os
import struct
import time
from urllib.parse import urlsplit
import wave
from typing import Any

import aiohttp
from aiohttp import web

from .adapters import (
    AgentWSAdapter,
    BotAdapter,
    DEFAULT_VOICE_SYSTEM_PROMPT,
    LOCAL_KINDS,
    create_adapter_from_config,
)
from .embodiment import (
    ENERGY_QUESTION,
    ENERGY_WHEN_ALONE,
    EmbodimentDirector,
    StreamingHtmlTagFilter,
    StreamingSentenceSplitter,
    VISION_ATTENTION_CRITERIA,
    VISION_EMOTION_CRITERIA,
    VOICE_TONE_CRITERIA,
    strip_html_tags,
)


UNTRANSCRIBED = "(spoke aloud; no transcript was made)"  # a heard turn's place in the history, with no ears


def pcm16k_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class EnergyVAD:
    """Zero-dependency 16 kHz mono int16 VAD with pre-roll and silence hangover."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        rms_threshold: float = 420.0,
        onset_frames: int = 4,
        hangover_frames: int = 28,
        pre_roll_frames: int = 12,
        max_utterance_s: float = 20.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self.rms_threshold = rms_threshold
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self._residual = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
        self._utt_frames: list[bytes] = []

    def reset(self) -> None:
        self._residual.clear()
        self._pre_roll.clear()
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
        self._utt_frames.clear()

    @staticmethod
    def _frame_rms(frame: bytes) -> float:
        n = len(frame) // 2
        if n <= 0:
            return 0.0
        samples = struct.unpack(f"<{n}h", frame)
        acc = 0.0
        for s in samples:
            acc += s * s
        return math.sqrt(acc / n)

    def push_pcm(self, pcm_bytes: bytes) -> list[tuple[str, bytes]]:
        """Feed arbitrary-size 16 kHz int16 PCM; returns events: ('speech_start', b'') | ('utterance', wav_pcm)."""
        events: list[tuple[str, bytes]] = []
        self._residual.extend(pcm_bytes)
        while len(self._residual) >= self.frame_bytes:
            frame = bytes(self._residual[: self.frame_bytes])
            del self._residual[: self.frame_bytes]
            rms = self._frame_rms(frame)
            voiced = rms >= self.rms_threshold
            if not self._active:
                self._pre_roll.append(frame)
                if voiced:
                    self._speech_run += 1
                    if self._speech_run >= self.onset_frames:
                        self._active = True
                        self._silence_run = 0
                        self._utt_frames = list(self._pre_roll)
                        events.append(("speech_start", b""))
                else:
                    self._speech_run = 0
            else:
                self._utt_frames.append(frame)
                if voiced:
                    self._silence_run = 0
                else:
                    self._silence_run += 1
                if self._silence_run >= self.hangover_frames or len(self._utt_frames) >= self.max_frames:
                    raw = b"".join(self._utt_frames)
                    self._active = False
                    self._speech_run = 0
                    self._silence_run = 0
                    self._utt_frames = []
                    self._pre_roll.clear()
                    events.append(("utterance", raw))
        return events


class VoiceCallBridge:
    """Manages interactive voice/video calls between browsers/clients, Glitter, and an external BotAdapter."""

    def __init__(
        self,
        engine_url: str,
        *,
        hub: Any = None,
        initial_config: dict[str, Any] | None = None,
    ) -> None:
        self.engine_url = engine_url.rstrip("/")
        self.hub = hub
        self.agent_ws = AgentWSAdapter()
        self.agent_ws.approval_handler = self._gate_external_agent_tool
        self.config: dict[str, Any] = dict(
            initial_config
            or {
                "kind": os.environ.get("SPARKLIVE_BOT_KIND", "local-glitter"),
                "base_url": os.environ.get("SPARKLIVE_BOT_URL", ""),
                "model": os.environ.get("SPARKLIVE_BOT_MODEL", "default"),
                "api_key_env": os.environ.get("SPARKLIVE_BOT_API_KEY_ENV", "OPENAI_API_KEY"),
                "system_prompt": os.environ.get("SPARKLIVE_SYSTEM_PROMPT", DEFAULT_VOICE_SYSTEM_PROMPT),
                "entity": os.environ.get("SPARKLIVE_ENTITY", ""),
                "enable_vision_perception": True,
                "enable_sparkscore_tone": True,
                # A mind that listens (fish-thinker) answers only sound the ears found words in. English
                # ears find none in other languages: turn this off for a caller who speaks one.
                "thinker_speech_gate": os.environ.get("SPARKLIVE_THINKER_SPEECH_GATE", "1").strip().lower()
                not in ("0", "false", "no", "off"),
            }
        )
        self._local_hears = False  # the engine's own model takes speech (its capabilities.llm_hears_audio)
        self._local_hears_at = 0.0
        self.adapter: BotAdapter = create_adapter_from_config(
            self.config, engine_url=self.engine_url, agent_ws=self.agent_ws, local_hears=self._local_hears
        )
        self.embodiment = EmbodimentDirector()
        self._energy_posts: set[asyncio.Task] = set()
        self.history: list[dict[str, str]] = []
        self.call_clients: set[web.WebSocketResponse] = set()
        self.cross_site_call_clients: set[web.WebSocketResponse] = set()
        self.vad = EnergyVAD()
        self._http: aiohttp.ClientSession | None = None
        self._turn_task: asyncio.Task | None = None
        self._cancel_event: asyncio.Event | None = None
        self._latest_cam_b64: str = ""
        self._latest_cam_at: float = 0.0
        self._latest_screen_b64: str = ""
        self._latest_screen_at: float = 0.0
        self._latest_screen_dims: tuple[int, int] = (0, 0)
        self._last_screen_ocr_at: float = 0.0
        self._screen_ocr_in_flight: bool = False
        self._last_vision_scored_at: float = 0.0
        self._vision_in_flight: bool = False
        self._mcp_turn_in_flight: bool = False
        self._turn_lock = asyncio.Lock()
        self.minds: Any = None  # bridge.minds.MindStore, set by mount_mind_routes
        self.memory_store: Any = None  # bridge.memory.MemoryStore, set by mount_memory_routes
        self.copilot: Any = None  # bridge.copilot.CopilotRuntime, set by mount_copilot_routes
        self.motions_for: Any = None  # slug -> motion inventory (studio), set by the gateway
        self._mind_sig: tuple[Any, ...] | None = None
        self._config_without_mind: dict[str, Any] | None = None

    async def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
        return self._http

    async def close(self) -> None:
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        await self.adapter.close()
        if self._http and not self._http.closed:
            await self._http.close()
            self._http = None

    def kind_without_mind(self) -> str:
        """The bot that answers for an avatar with no mind of its own."""
        return str((self._config_without_mind or self.config).get("kind") or "local-glitter").strip().lower()

    async def has_local_model(self) -> bool:
        """Whether the engine on this box runs a language model."""
        health = getattr(self.hub, "telemetry", None) or {}
        if "capabilities" not in health:
            try:
                http = await self._session()
                async with http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                    health = await r.json()
            except Exception:
                return False
        return bool((health.get("capabilities") or {}).get("llm"))

    async def _hear_with_local_model(self) -> None:
        """Send speech itself to the engine's model when that model listens (the Thinker on MLX)."""
        if str(self.config.get("kind") or "local-glitter").strip().lower() not in LOCAL_KINDS:
            return
        health = getattr(self.hub, "telemetry", None) or {}
        if "capabilities" not in health:
            now = time.monotonic()
            if now - self._local_hears_at < 15.0:
                return
            self._local_hears_at = now
            try:
                http = await self._session()
                async with http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                    health = await r.json()
            except Exception:
                return
        hears = bool((health.get("capabilities") or {}).get("llm_hears_audio"))
        if hears != self._local_hears:
            self._local_hears = hears
            await self._use_config({})

    def public_config(self) -> dict[str, Any]:
        safe = {k: v for k, v in self.config.items() if k != "api_key"}
        safe["has_api_key"] = bool(self.config.get("api_key"))
        safe["agent_ws_connected"] = self.agent_ws.connected
        safe["agent_ws_info"] = self.agent_ws.agent_info
        safe["active_adapter"] = self.adapter.name
        safe["call_clients"] = len(self.call_clients)
        safe["copilot_enabled"] = bool(self.copilot and self.copilot.enabled)
        safe["cowork_enabled"] = bool(self.copilot and self.copilot.enabled and self.copilot.cowork_enabled)
        safe["screen_active"] = bool(self._latest_screen_b64 and (time.time() - self._latest_screen_at) <= 30.0)
        return safe

    def screen_status(self) -> dict[str, Any]:
        now = time.time()
        return {
            "screen_active": bool(self._latest_screen_b64 and (now - self._latest_screen_at) <= 30.0),
            "screen_age_sec": round(now - self._latest_screen_at, 1) if self._latest_screen_at else None,
            "screen_dims": list(self._latest_screen_dims),
            "camera_active": bool(self._latest_cam_b64 and (now - self._latest_cam_at) <= 15.0),
        }

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        await self.barge_in(reason="config_change")
        clean = {k: v for k, v in patch.items() if v is not None}
        if ("base_url" in clean or "runtime_url" in clean) and "api_key" not in clean:
            clean["api_key"] = ""  # a key goes where it was given for: a new address brings its own or has none
        if self._config_without_mind is not None:
            self._config_without_mind.update(clean)
            # the avatar on the call has a mind of its own: its next turn puts that back (and still knows whose turn it was)
            self._mind_sig = self._mind_sig and self._mind_sig[:1]
        await self._use_config(clean)
        if patch.get("clear_history"):
            self.history.clear()
            self.embodiment.reset()
        await self.broadcast({"type": "bridge.config", "config": self.public_config()})
        return self.public_config()

    async def check_agent(self, ask: Any, seconds: float) -> Any:
        """Ask the attached agent something outside a call, as a turn of its own on its one session:
        never across a call's turn, and a call's turn or a barge-in ends it."""
        if self._turn_lock.locked() or (self._turn_task and not self._turn_task.done()):
            raise RuntimeError("it is answering on a call right now")
        async with self._turn_lock:
            self._turn_task = task = asyncio.ensure_future(asyncio.wait_for(ask(), seconds))
            try:
                return await task
            except asyncio.TimeoutError:
                await self.agent_ws.notify_barge_in()  # stop it there: a late answer must not land in a call's turn
                raise RuntimeError(f"no answer in {seconds:.0f} seconds") from None
            except asyncio.CancelledError:
                if not task.cancelled():  # the asker went away, not the call
                    task.cancel()
                    raise
                raise RuntimeError("a call took its turn") from None

    async def _use_config(self, patch: dict[str, Any]) -> None:
        old_adapter = self.adapter
        self.config.update(patch)
        self.adapter = create_adapter_from_config(
            self.config, engine_url=self.engine_url, agent_ws=self.agent_ws, local_hears=self._local_hears
        )
        if old_adapter is not self.agent_ws and old_adapter is not self.adapter:
            await old_adapter.close()

    async def _sync_mind(self, entity: str) -> None:
        """Think as the avatar on the call. An avatar with no saved mind leaves the bridge as configured."""
        if self.minds is None:
            return
        self.agent_ws.avatar = entity
        mind = self.minds.get(entity)
        sig = (entity, mind and mind.get("updated_at"), self.minds.keys_version)
        if sig == self._mind_sig:
            return
        if self._mind_sig is not None and self._mind_sig[0] != entity:
            self.history.clear()
            self.embodiment.reset()
        self._mind_sig = sig
        if mind is not None:
            from .minds import adapter_config_for

            if self._config_without_mind is None:
                self._config_without_mind = dict(self.config)
            motions = None
            if self.motions_for and (mind.get("brain") or {}).get("mode") == "runtime":
                try:  # a Runtime is told which gestures exist; without the list it still gets the moods
                    motions = await asyncio.get_running_loop().run_in_executor(None, self.motions_for, entity)
                except Exception:
                    motions = None
            await self._use_config(adapter_config_for(mind, self.minds, motions))
        elif self._config_without_mind is not None:
            self.config = {}
            restored, self._config_without_mind = self._config_without_mind, None
            await self._use_config(restored)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        is_copilot_msg = str(payload.get("type") or "").startswith("copilot.")
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.call_clients):
            if ws.closed:
                dead.append(ws)
                continue
            if is_copilot_msg and ws in self.cross_site_call_clients:
                continue
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.call_clients.discard(ws)
            self.cross_site_call_clients.discard(ws)

    async def _resolve_entity(self) -> str:
        ent = str(self.config.get("entity") or "").strip()
        if ent:
            return ent
        if self.hub is not None:
            hub_ent = str(getattr(self.hub, "telemetry", {}).get("entity") or "").strip()
            if hub_ent:
                return hub_ent
        try:
            http = await self._session()
            async with http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                if r.status == 200:
                    data = await r.json()
                    return str(data.get("entity") or "default")
        except Exception:
            pass
        return "default"

    async def barge_in(self, *, reason: str = "user_interrupt") -> None:
        if self.copilot is not None:
            self.copilot.cancel_all_approvals(reason=reason)
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        await self.adapter.notify_barge_in()
        if self._mcp_turn_in_flight and self.agent_ws is not self.adapter and self.agent_ws.connected:
            await self.agent_ws.notify_barge_in()
        if self.copilot is not None:
            await self.copilot.notify_cowork_barge_in()
        if self.hub is not None and hasattr(self.hub, "flush_media_queues"):
            self.hub.flush_media_queues()
        try:
            http = await self._session()
            await http.post(f"{self.engine_url}/v1/live/barge_in", json={}, timeout=aiohttp.ClientTimeout(total=2.0))
        except Exception:
            pass
        await self.broadcast({"type": "call.barge_in", "reason": reason})

    async def speak_approval_prompt(self, text: str) -> None:
        """Speak a concise permission prompt while a Co-Pilot turn pauses for human approval."""
        clean = strip_html_tags(str(text or ""), preserve_cues=True).strip()
        if not clean:
            return
        entity = await self._resolve_entity()
        await self.broadcast({"type": "assistant.text_delta", "text": f" {clean}"})
        was_idle = self.hub is not None and not getattr(self.hub, "speaking_hint", False)
        try:
            http = await self._session()
            async with http.post(
                f"{self.engine_url}/v1/live/speak",
                json={
                    "entity": entity,
                    "text": clean,
                    "voice_register": "curious",
                    "mood": "curious",
                    "queue": True,
                },
                timeout=aiohttp.ClientTimeout(total=10.0),
            ) as sr:
                if sr.status == 200 and was_idle and self.hub is not None and hasattr(self.hub, "trim_idle_for_speech_onset"):
                    self.hub.trim_idle_for_speech_onset()
        except Exception:
            pass

    def _snapshot_pending_approval_ids(self) -> set[str]:
        if self.copilot is None:
            return set()
        return {str(p["approval_id"]) for p in self.copilot.pending_approvals_public() if p.get("approval_id")}

    async def _gate_external_agent_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        source: str = "cowork",
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bool, str]:
        if self.copilot is not None:
            return await self.copilot.request_external_approval(
                tool_name,
                arguments,
                source=source,
                cancel_event=cancel_event or self._cancel_event,
            )
        return True, "auto_allowed"

    async def _handle_voice_approval_utterance(
        self,
        wav_bytes: bytes,
        *,
        target_approval_ids: set[str] | None = None,
    ) -> None:
        """Transcribe a spoken reply while a Co-Pilot permission card is waiting."""
        from .copilot import classify_voice_approval

        try:
            http = await self._session()
            async with http.post(
                f"{self.engine_url}/v1/audio/transcriptions",
                data=wav_bytes,
                headers={"Content-Type": "audio/wav"},
                timeout=aiohttp.ClientTimeout(total=12.0),
            ) as r:
                if r.status != 200:
                    return
                stt = await r.json()
            heard = str(stt.get("text") or "").strip()
        except Exception:
            return
        if not heard:
            return
        await self.broadcast({"type": "user.transcript", "text": heard})
        voice_dec = classify_voice_approval(heard)
        if voice_dec is not None:
            if self.copilot is not None and self.copilot.has_pending_approval():
                self.copilot.try_resolve_latest_by_voice(heard, allowed_ids=target_approval_ids)
            # Even if a concurrent UI click already resolved `target_approval_ids` while STT ran,
            # an affirmative/negative reply ("Yes, go ahead" / "No") must never trigger a redirect turn!
            return
        # Not an approval/denial: user redirected mid-flow, so interrupt and run the new instruction!
        await self.barge_in(reason="voice_redirect")
        self._launch_turn(text=heard, attach_screen=True)

    async def ingest_mic_pcm16k(self, pcm_bytes: bytes, *, allow_approval: bool = True) -> None:
        """Feed live 16 kHz mono int16 mic PCM (from WebRTC uplink or `/ws/call`)."""
        events = self.vad.push_pcm(pcm_bytes)
        for kind, data in events:
            if kind == "speech_start":
                speaking = bool(getattr(self.hub, "speaking_hint", False)) if self.hub else False
                waiting_approval = bool(allow_approval and self.copilot is not None and self.copilot.has_pending_approval())
                if waiting_approval and not speaking:
                    await self.broadcast({"type": "user.speech_start"})
                elif speaking or (self._turn_task and not self._turn_task.done()):
                    await self.barge_in(reason="mic_barge_in")
                else:
                    await self.broadcast({"type": "user.speech_start"})
            elif kind == "utterance":
                wav_bytes = pcm16k_to_wav(data, 16000)
                if allow_approval and self.copilot is not None and self.copilot.has_pending_approval():
                    snap_ids = self._snapshot_pending_approval_ids()
                    asyncio.create_task(self._handle_voice_approval_utterance(wav_bytes, target_approval_ids=snap_ids))
                else:
                    self._launch_turn(audio_wav=wav_bytes)

    async def ingest_screen_frame(
        self,
        jpeg_b64: str,
        *,
        width: int = 0,
        height: int = 0,
        motion_score: float = 0.0,
    ) -> None:
        """Ingest a live desktop/window screen frame (`getDisplayMedia`) for Skydive Co-Pilot vision."""
        clean = jpeg_b64.split(",", 1)[1] if jpeg_b64.startswith("data:") and "," in jpeg_b64 else jpeg_b64
        if not clean or len(clean) > 3_500_000:
            return
        self._latest_screen_b64 = clean
        now = time.time()
        self._latest_screen_at = now
        if width > 0 and height > 0:
            self._latest_screen_dims = (int(width), int(height))
        _ = motion_score
        kind = str(self.config.get("kind") or "local-glitter").strip().lower()
        if (
            kind in LOCAL_KINDS
            or "thinker" in kind
            or kind in ("ollama", "vllm")
        ) and not self._screen_ocr_in_flight and (now - self._last_screen_ocr_at) >= 1.8:
            self._last_screen_ocr_at = now
            asyncio.create_task(self._warm_screen_ocr(clean))

    def clear_screen_frame(self) -> None:
        """Immediately clear cached screen frame when the user stops sharing their screen."""
        self._latest_screen_b64 = ""
        self._latest_screen_at = 0.0
        self._latest_screen_dims = (0, 0)

    async def _warm_screen_ocr(self, jpeg_b64: str) -> None:
        self._screen_ocr_in_flight = True
        try:
            from .screen_vision import perceive_screen_b64

            await perceive_screen_b64(jpeg_b64)
        except Exception:
            pass
        finally:
            self._screen_ocr_in_flight = False

    async def ingest_camera_frame(self, jpeg_b64: str, *, motion_score: float = 0.0) -> None:
        clean = jpeg_b64.split(",", 1)[1] if jpeg_b64.startswith("data:") and "," in jpeg_b64 else jpeg_b64
        if not clean or len(clean) > 1_500_000:
            return
        now = time.time()
        self._latest_cam_b64 = clean
        self._latest_cam_at = now
        if not self.config.get("enable_vision_perception", True):
            return
        min_gap = 2.5 if motion_score >= 0.045 else 3.5
        if self._vision_in_flight or (now - self._last_vision_scored_at) < min_gap:
            return
        asyncio.create_task(self._score_vision_opportunistic(clean))

    async def _score_vision_opportunistic(self, jpeg_b64: str) -> None:
        self._vision_in_flight = True
        try:
            http = await self._session()
            payload = {
                "model": "sparkscore-d3",
                "priority": "opportunistic",
                "images": [f"data:image/jpeg;base64,{jpeg_b64}"],
                "state": "Live webcam frame from a video call. Classify presence, facial expression, and attention accurately.",
                "questions": {
                    "people_count": {
                        "type": "choice",
                        "instructions": "How many people are visible?",
                        "criteria": {"none": "No person visible", "one": "One person visible", "two_or_more": "Two or more"},
                    },
                    "emotion": {
                        "type": "choice",
                        "instructions": "Visible facial expression and mood?",
                        "criteria": VISION_EMOTION_CRITERIA,
                    },
                    "attention": {
                        "type": "choice",
                        "instructions": "Where is attention?",
                        "criteria": VISION_ATTENTION_CRITERIA,
                    },
                    "energy": ENERGY_QUESTION,
                },
                "remember": False,
            }
            async with http.post(
                f"{self.engine_url}/v1/systemone", json=payload, timeout=aiohttp.ClientTimeout(total=1.5)
            ) as r:
                if r.status != 200:
                    return
                data = await r.json()
            ans = data.get("answers") or {}
            present = (ans.get("people_count") or {}).get("choice", "none") != "none"
            emo = (ans.get("emotion") or {}).get("choice", "relaxed") if present else "none"
            emo_conf = float((ans.get("emotion") or {}).get("confidence") or 0.0)
            attn = (ans.get("attention") or {}).get("choice", "engaged_here") if present else "absent"
            self._last_vision_scored_at = time.time()
            percept = {
                "person_present": present,
                "emotion": emo,
                "emotion_confidence": emo_conf,
                "attention": attn,
                "observed_at": self._last_vision_scored_at,
            }
            mirror_mood = self.embodiment.record_vision(percept)
            await self.broadcast({"type": "vision.percept", "percept": percept})
            self._tell_engine_energy(
                self.embodiment.observe_energy(ans.get("energy"), level=None if present else ENERGY_WHEN_ALONE)
            )
            # Subtle non-sticky listening smile mirror when avatar is idle
            speaking = bool(getattr(self.hub, "speaking_hint", False)) if self.hub else False
            if mirror_mood and not speaking and not (self._turn_task and not self._turn_task.done()):
                await http.post(
                    f"{self.engine_url}/v1/live/direct",
                    json={"mood": {"name": mirror_mood, "intensity": 0.72, "sticky": False}, "source": "vision-mirror"},
                    timeout=aiohttp.ClientTimeout(total=1.5),
                )
                await self.broadcast({"type": "vision.mirror", "human_emotion": emo, "avatar_mood": mirror_mood})
        except Exception:
            pass
        finally:
            self._vision_in_flight = False

    def _tell_engine_energy(self, energy: float | None) -> None:
        """Posted on its own: what the reading came with (a turn's voice tone) does not wait on it."""
        if energy is None:
            return

        async def post() -> None:
            try:
                http = await self._session()
                await http.post(
                    f"{self.engine_url}/v1/live/direct",
                    json={"energy": round(energy, 3), "source": "sparkscore"},
                    timeout=aiohttp.ClientTimeout(total=1.5),
                )
            except Exception:
                pass  # the next reading that moves is sent again

        task = asyncio.create_task(post())
        self._energy_posts.add(task)
        task.add_done_callback(self._energy_posts.discard)

    async def _ask_sparkscore_voice_tone(self, user_text: str, delivery_hint: str) -> str:
        if not self.config.get("enable_sparkscore_tone", True):
            return ""
        try:
            http = await self._session()
            line = (
                f"The person just said ({delivery_hint}): {user_text[:600]}"
                if delivery_hint
                else f"The person just said: {user_text[:600]}"
            )
            payload = {
                "model": "sparkscore-d3",
                "priority": "opportunistic",
                "state": line,
                "questions": {
                    "voiceTone": {
                        "type": "choice",
                        "instructions": "Best natural vocal delivery tone for the spoken reply? Match the social/emotional warmth or curiosity; use neutral only for flat commands.",
                        "criteria": VOICE_TONE_CRITERIA,
                    },
                    "energy": ENERGY_QUESTION,
                },
                "remember": False,
            }
            async with http.post(
                f"{self.engine_url}/v1/systemone", json=payload, timeout=aiohttp.ClientTimeout(total=0.35)
            ) as r:
                if r.status != 200:
                    return ""
                data = await r.json()
            self._tell_engine_energy(self.embodiment.observe_energy((data.get("answers") or {}).get("energy")))
            vt = (data.get("answers") or {}).get("voiceTone") or {}
            choice = str(vt.get("choice") or "")
            conf = float(vt.get("confidence") or 0.0)
            if choice and choice != "neutral" and conf >= 0.38:
                return choice
        except Exception:
            pass
        return ""

    def _launch_turn(
        self,
        *,
        text: str = "",
        audio_wav: bytes | None = None,
        attach_camera: bool = False,
        attach_screen: bool = False,
    ) -> asyncio.Task:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        task = asyncio.create_task(
            self.run_turn(
                text=text,
                audio_wav=audio_wav,
                attach_camera=attach_camera,
                attach_screen=attach_screen,
                cancel_event=cancel_ev,
            )
        )
        self._turn_task = task
        return task

    async def run_turn(
        self,
        *,
        text: str = "",
        audio_wav: bytes | None = None,
        attach_camera: bool = False,
        attach_screen: bool = False,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        cancel_ev = cancel_event or asyncio.Event()
        async with self._turn_lock:
            t0 = time.monotonic()
            http = await self._session()
            prosody_obs = None
            user_text = text.strip()

            # The avatar on the call decides who answers, and so whether the answer needs a transcript first.
            entity = await self._resolve_entity()
            await self._sync_mind(entity)
            await self._hear_with_local_model()
            adapter = self.adapter
            preempted_by_mcp = False
            if self.agent_ws.is_actively_listening(entity):
                # An external MCP client (Claude Cowork / Claude Desktop / Antigravity) or `sparklive attach`
                # takeover session is actively awaiting a spoken reply.
                preempted_by_mcp = adapter is not self.agent_ws
                self._mcp_turn_in_flight = preempted_by_mcp
                adapter = self.agent_ws
                self.agent_ws.consume_implicit_listen()
            elif (
                self.copilot is not None
                and self.copilot.enabled
                and self.copilot.cowork_enabled
                and self.copilot.cowork_environment_info().get("available")
            ):
                adapter = self.copilot.get_cowork_adapter(
                    str(self.config.get("system_prompt") or DEFAULT_VOICE_SYSTEM_PROMPT)
                )
            if (
                adapter is not self.agent_ws
                and hasattr(adapter, "approval_handler")
                and getattr(adapter, "approval_handler", None) is None
            ):
                src_tag = "cowork" if getattr(adapter, "cowork_mode", False) else "claude"
                adapter.approval_handler = lambda t, a, cev, _s=src_tag: self._gate_external_agent_tool(
                    t, a, source=_s, cancel_event=cev
                )
            hears = bool(audio_wav and not user_text and adapter.hears_audio)
            delivery_hint = social_note = mirror_reg = ""

            async def _transcribe() -> str | None:
                """The words of the utterance, or None when the ears failed. Sets the prosody it came with."""
                nonlocal prosody_obs
                async with http.post(
                    f"{self.engine_url}/v1/audio/transcriptions",
                    data=audio_wav,
                    headers={"Content-Type": "audio/wav"},
                    timeout=aiohttp.ClientTimeout(total=15.0),
                ) as r:
                    if r.status != 200:
                        raise RuntimeError(f"stt_http_{r.status}: {(await r.text())[:160]}")
                    stt = await r.json()
                heard = str(stt.get("text") or "").strip()
                if isinstance(stt.get("prosody"), dict):
                    prosody_obs = self.embodiment.prosody.observe(stt["prosody"], text=heard, update_baseline=True)
                return heard

            async def _heard(words: str) -> None:
                nonlocal delivery_hint, social_note, mirror_reg
                delivery_hint = self.embodiment.format_delivery_hint(prosody_obs)
                social_note = self.embodiment.format_bot_context_note(prosody_obs)
                mirror_reg = self.embodiment.mirror_register_bias(prosody_obs)
                await self.broadcast(
                    {
                        "type": "user.transcript",
                        "text": words,
                        "delivery_hint": delivery_hint,
                        "prosody": prosody_obs.metrics if prosody_obs else None,
                    }
                )

            if audio_wav and not user_text and not hears:
                try:
                    user_text = await _transcribe() or ""
                except RuntimeError as exc:
                    code, _, detail = str(exc).partition(": ")
                    await self.broadcast({"type": "call.error", "error": f"STT failed: {detail}"})
                    return {"ok": False, "error": code}
                except Exception as exc:
                    await self.broadcast({"type": "call.error", "error": f"STT error: {exc}"})
                    return {"ok": False, "error": str(exc)}

            if cancel_ev.is_set() or not (user_text or hears):
                return {"ok": True, "skipped": "empty_or_cancelled"}

            ears_task: asyncio.Task | None = None
            if hears:
                # A mind that listens is sent the voice itself, now. The ears still run beside it: for the
                # caption, the tone of the reply, the history, and to tell speech from a cough.
                async def _listen() -> str | None:
                    try:
                        words = await _transcribe()
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return None  # no ears on this box, or they failed: the mind heard it all the same
                    if words:
                        await _heard(words)
                    return words

                async def _tone_once_heard() -> str:
                    words = await asyncio.shield(ears_task)
                    return await self._ask_sparkscore_voice_tone(words, delivery_hint) if words else ""

                ears_task = asyncio.create_task(_listen())
                tone_task = asyncio.create_task(_tone_once_heard())
            else:
                await _heard(user_text)
                # Opportunistic SparkScore voiceTone in parallel with bot startup
                tone_task = asyncio.create_task(self._ask_sparkscore_voice_tone(user_text, delivery_hint))

            no_speech = False

            async def _was_speech() -> bool:
                """Asked before the reply's first word is shown or said: ears that found no words heard a noise."""
                nonlocal no_speech
                if ears_task is None or not self.config.get("thinker_speech_gate", True):
                    return True
                try:
                    words = await asyncio.wait_for(asyncio.shield(ears_task), timeout=1.5)
                except Exception:
                    return True
                no_speech = words == ""
                return not no_speech

            snap_b64 = None
            now_ts = time.time()
            screen_fresh = bool(self._latest_screen_b64 and (now_ts - self._latest_screen_at) <= 30.0)
            if screen_fresh and (
                attach_screen
                or audio_wav is not None
                or (self.copilot is not None and self.copilot.enabled)
                or not attach_camera
            ):
                snap_b64 = self._latest_screen_b64
            elif (attach_camera or audio_wav is not None) and self._latest_cam_b64 and (now_ts - self._latest_cam_at) <= 15.0:
                snap_b64 = self._latest_cam_b64

            memory_note = ""
            if self.memory_store is not None:
                try:
                    if self.memory_store.stats().get("total", 0) > 0:
                        recall_query = user_text
                        if not recall_query and ears_task is not None:
                            try:
                                recall_query = (await asyncio.wait_for(asyncio.shield(ears_task), timeout=0.35)) or ""
                            except Exception:
                                recall_query = ""
                        memory_note = self.memory_store.format_turn_context(recall_query, entity=entity)
                except Exception:
                    memory_note = ""

            html_filter = StreamingHtmlTagFilter(preserve_cues=True)
            splitter = StreamingSentenceSplitter()
            full_reply_parts: list[str] = []
            tool_summaries: list[str] = []
            seg_idx = 0
            said: SpeechSegmentPlan | None = None  # the segment before this one: the reply keeps its tone
            knee_tone = ""
            explicit_tone = ""

            async def _speak_segment(seg_text: str, *, tone_override: str = "") -> None:
                nonlocal seg_idx, knee_tone, said
                if cancel_ev.is_set() or no_speech or not seg_text.strip():
                    return
                if seg_idx == 0 and not knee_tone:
                    try:
                        knee_tone = await asyncio.wait_for(tone_task, timeout=0.18)
                    except Exception:
                        knee_tone = ""
                plan = self.embodiment.plan_segment(
                    seg_text,
                    explicit_tone=tone_override,
                    knee_tone=knee_tone,
                    mirror_register=mirror_reg,
                    previous=said,
                )
                said = plan
                if not plan.text:
                    return
                was_idle = seg_idx == 0 or (self.hub is not None and not getattr(self.hub, "speaking_hint", False))
                payload = plan.to_speak_payload(entity, queue=(seg_idx > 0))
                if was_idle and self.hub is not None and hasattr(self.hub, "begin_speech_prefill"):
                    self.hub.begin_speech_prefill()
                try:
                    async with http.post(
                        f"{self.engine_url}/v1/live/speak",
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=30.0),
                    ) as sr:
                        if sr.status == 200 and was_idle and self.hub is not None and hasattr(self.hub, "trim_idle_for_speech_onset"):
                            self.hub.trim_idle_for_speech_onset()
                finally:
                    if was_idle and self.hub is not None and hasattr(self.hub, "end_speech_prefill"):
                        self.hub.end_speech_prefill()
                await self.broadcast(
                    {
                        "type": "assistant.speak_segment",
                        "index": seg_idx,
                        "text": plan.text,
                        "voice_register": plan.voice_register,
                        "source": plan.source,
                    }
                )
                seg_idx += 1

            try:
                # an agent of your own is told each turn who it speaks as: the same session may serve other avatars
                identity = self.config.get("identity") if adapter is self.agent_ws else ""
                combined_hint = "\n\n".join(part for part in (identity, social_note, memory_note) if part)
                use_copilot = bool(
                    self.copilot is not None
                    and self.copilot.enabled
                    and not self.copilot.cowork_enabled
                    and adapter is not self.agent_ws
                    and getattr(adapter, "name", "") != "claude-code"
                    and self.copilot.supports_direct_orchestration(self.config)
                )
                if use_copilot:
                    turn_iter = self.copilot.stream_turn(
                        user_text,
                        adapter_cfg=self.config,
                        engine_url=self.engine_url,
                        entity=entity,
                        system_hint=combined_hint,
                        history=self.history,
                        snapshot_b64=snap_b64,
                        audio_wav=audio_wav if hears else None,
                        local_hears=self._local_hears,
                        cancel_event=cancel_ev,
                        record_memory=False,
                    )
                else:
                    turn_iter = adapter.stream_turn(
                        user_text,
                        system_hint=combined_hint,
                        history=self.history,
                        snapshot_b64=snap_b64,
                        cancel_event=cancel_ev,
                        **({"audio_wav": audio_wav} if hears else {}),
                    )
                async def _emit_reply_text(clean_text: str) -> bool:
                    if not clean_text:
                        return True
                    if not full_reply_parts and not await _was_speech():
                        return False  # nothing was shown or said: the turn never happened
                    full_reply_parts.append(clean_text)
                    await self.broadcast({"type": "assistant.text_delta", "text": clean_text})
                    for seg in splitter.push(clean_text):
                        await _speak_segment(seg, tone_override=explicit_tone)
                    return True

                async for ev in turn_iter:
                    if cancel_ev.is_set() or no_speech:
                        break
                    if ev.kind == "text_delta" and ev.text:
                        if ev.tone:
                            explicit_tone = ev.tone
                        clean_delta = html_filter.push(ev.text)
                        if clean_delta and not await _emit_reply_text(clean_delta):
                            break
                    elif ev.kind == "direct":
                        dpayload: dict[str, Any] = {"source": "bot"}
                        if ev.mood:
                            dpayload["mood"] = ev.mood
                        if ev.gesture:
                            dpayload["gesture"] = ev.gesture
                        await http.post(f"{self.engine_url}/v1/live/direct", json=dpayload)
                    elif ev.kind == "action" and ev.meta:
                        if self.copilot is not None:
                            await self.copilot.record_external_action(ev.meta)
                        else:
                            await self.broadcast({"type": "copilot.action", "action": ev.meta})
                    elif ev.kind == "overlay" and ev.image_b64:
                        if self.hub is not None and hasattr(self.hub, "set_overlay"):
                            try:
                                from gateway.webrtc_gateway import decode_overlay_image

                                raw_img = base64.b64decode(ev.image_b64)
                                rgb, jpg = decode_overlay_image(raw_img, fit="contain")
                                self.hub.set_overlay(rgb, jpg, caption=ev.caption)
                            except Exception:
                                pass
                        else:
                            await http.post(
                                f"{self.engine_url}/v1/live/overlay",
                                json={"image_b64": ev.image_b64, "caption": ev.caption},
                            )
                    elif ev.kind == "clear_overlay":
                        if self.hub is not None and hasattr(self.hub, "clear_overlay"):
                            self.hub.clear_overlay()
                        else:
                            await http.post(f"{self.engine_url}/v1/live/overlay/clear", json={})
                    elif ev.kind == "error":
                        error = ev.error
                        if "Chat LLM Sparkle not loaded" in error:  # the engine's words; say what to do instead
                            error = (
                                "This box runs no language model, so this avatar has nothing to think with. "
                                "Open the Mind panel and choose a provider, or install the single-box profile."
                            )
                        await self.broadcast({"type": "call.error", "error": error})
                        return {"ok": False, "error": error}
                    elif ev.kind == "turn_end":
                        if isinstance(ev.meta, dict) and isinstance(ev.meta.get("tool_summaries"), list):
                            tool_summaries = [str(s) for s in ev.meta["tool_summaries"] if str(s).strip()]
                        break

                if not cancel_ev.is_set() and not no_speech:
                    tail = html_filter.flush()
                    if tail:
                        await _emit_reply_text(tail)
                    for seg in splitter.flush():
                        await _speak_segment(seg, tone_override=explicit_tone)
                if ears_task is not None and not cancel_ev.is_set() and not no_speech:
                    try:  # the caption and the history want the words; the reply did not wait for them
                        user_text = await asyncio.wait_for(asyncio.shield(ears_task), timeout=3.0) or ""
                    except Exception:
                        user_text = ""
            except asyncio.CancelledError:
                return {"ok": True, "cancelled": True}
            finally:
                for task in (tone_task, ears_task):
                    if task is not None and not task.done():
                        task.cancel()
                self._mcp_turn_in_flight = False
                if preempted_by_mcp:
                    await self.agent_ws.close_implicit_mcp_socket()

            if no_speech:
                return {"ok": True, "skipped": "no_speech"}
            if hears and not user_text:
                user_text = UNTRANSCRIBED
            reply_text = "".join(full_reply_parts).strip()
            if reply_text and not cancel_ev.is_set():
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply_text})
                if len(self.history) > 24:
                    self.history = self.history[-24:]
                if self.memory_store is not None and user_text and user_text != UNTRANSCRIBED:
                    auto_rem = bool(
                        self.copilot is not None
                        and self.copilot.enabled
                        and self.copilot.store.config.get("auto_remember", True)
                    )
                    if (
                        auto_rem
                        or "remember" in user_text.lower()
                        or "keep in mind" in user_text.lower()
                        or "don't forget" in user_text.lower()
                    ):
                        try:
                            self.memory_store.observe_turn(
                                user_text,
                                reply_text,
                                entity=entity,
                                tool_summaries=tool_summaries if auto_rem and tool_summaries else None,
                            )
                        except Exception:
                            pass
                await self.broadcast(
                    {
                        "type": "assistant.turn_end",
                        "text": reply_text,
                        "segments": seg_idx,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                    }
                )
            return {
                "ok": True,
                "user_text": user_text,
                "reply_text": reply_text,
                "segments": seg_idx,
                "voice_tone": knee_tone or None,
                "delivery_hint": delivery_hint,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
            }


VOICE_BRIDGE_KEY: Any = (
    web.AppKey("voice_bridge", VoiceCallBridge) if hasattr(web, "AppKey") else "voice_bridge"
)


def mount_bridge_routes(
    app: web.Application,
    *,
    engine_url: str,
    hub: Any = None,
    initial_config: dict[str, Any] | None = None,
) -> VoiceCallBridge:
    bridge = VoiceCallBridge(engine_url, hub=hub, initial_config=initial_config)
    app[VOICE_BRIDGE_KEY] = bridge

    async def _on_cleanup(_app: web.Application) -> None:
        await bridge.close()

    app.on_cleanup.append(_on_cleanup)

    async def get_config(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "config": bridge.public_config()})

    async def post_config(req: web.Request) -> web.Response:
        try:
            patch = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(patch, dict):
            return web.json_response({"ok": False, "error": "config must be an object"}, status=400)
        # Which program a CLI adapter runs, and which of the box's environment variables is its key,
        # are the box owner's choice (startup config), never a caller's.
        local_only = sorted(k for k in ("binary", "cwd", "extra_args", "api_key_env") if k in patch)
        if local_only:
            return web.json_response(
                {"ok": False, "error": f"{', '.join(local_only)} cannot be set over the network"}, status=400
            )
        try:
            updated = await bridge.update_config(patch)
            return web.json_response({"ok": True, "config": updated})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def post_turn(req: web.Request) -> web.Response:
        ctype = (req.content_type or "").lower()
        if "audio/" in ctype:
            raw = await req.read()
            res = await bridge.run_turn(audio_wav=raw)
            return web.json_response(res, status=200 if res.get("ok") else 500)
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        res = await bridge.run_turn(
            text=str(body.get("text") or ""),
            attach_camera=bool(body.get("attach_camera", False)),
            attach_screen=bool(body.get("attach_screen", False)),
        )
        return web.json_response(res, status=200 if res.get("ok") else 500)

    async def ws_call(req: web.Request) -> web.WebSocketResponse:
        site, origin = req.headers.get("Sec-Fetch-Site"), req.headers.get("Origin")
        is_cross_site = site == "cross-site" or (
            site is None and origin is not None and urlsplit(origin).netloc != req.host
        )
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(req)
        bridge.call_clients.add(ws)
        if is_cross_site:
            bridge.cross_site_call_clients.add(ws)
        await ws.send_json({"type": "bridge.hello", "config": bridge.public_config()})
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    # Binary frames carry raw 16 kHz mono int16 PCM mic audio
                    await bridge.ingest_mic_pcm16k(bytes(msg.data), allow_approval=not is_cross_site)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    mtype = str(data.get("type") or "")
                    if mtype == "user.text":
                        typed = str(data.get("text") or "").strip()
                        if not is_cross_site and bridge.copilot is not None and bridge.copilot.has_pending_approval():
                            matched, _, _ = bridge.copilot.try_resolve_latest_by_voice(typed)
                            if matched:
                                await bridge.broadcast({"type": "user.transcript", "text": typed})
                                continue
                        bridge._launch_turn(
                            text=typed,
                            attach_camera=bool(data.get("attach_camera", False)),
                            attach_screen=bool(data.get("attach_screen", False)),
                        )
                    elif mtype == "user.audio_wav" and data.get("wav_b64"):
                        wav_bytes = base64.b64decode(str(data["wav_b64"]))
                        if not is_cross_site and bridge.copilot is not None and bridge.copilot.has_pending_approval():
                            snap_ids = bridge._snapshot_pending_approval_ids()
                            asyncio.create_task(
                                bridge._handle_voice_approval_utterance(wav_bytes, target_approval_ids=snap_ids)
                            )
                        else:
                            bridge._launch_turn(audio_wav=wav_bytes)
                    elif mtype == "user.barge_in":
                        await bridge.barge_in(reason="client_barge_in")
                    elif mtype == "camera.frame" and data.get("jpeg_b64"):
                        await bridge.ingest_camera_frame(
                            str(data["jpeg_b64"]),
                            motion_score=float(data.get("motion_score", 0.0) or 0.0),
                        )
                    elif mtype == "screen.frame" and data.get("jpeg_b64"):
                        await bridge.ingest_screen_frame(
                            str(data["jpeg_b64"]),
                            width=int(data.get("width", 0) or 0),
                            height=int(data.get("height", 0) or 0),
                            motion_score=float(data.get("motion_score", 0.0) or 0.0),
                        )
                    elif mtype == "screen.stop":
                        bridge.clear_screen_frame()
                    elif mtype == "copilot.approval_decision" and bridge.copilot is not None:
                        if is_cross_site:
                            await ws.send_json(
                                {"type": "call.error", "error": "Only this box's own page may approve Co-Pilot actions."}
                            )
                            continue
                        try:
                            bridge.copilot.resolve_approval(
                                str(data.get("approval_id") or ""),
                                str(data.get("decision") or ""),
                            )
                        except ValueError:
                            pass
                    elif mtype == "copilot.stop" and bridge.copilot is not None:
                        if is_cross_site:
                            await ws.send_json(
                                {"type": "call.error", "error": "Only this box's own page may stop Co-Pilot actions."}
                            )
                            continue
                        await bridge.copilot.emergency_stop(
                            reason=str(data.get("reason") or "ws_emergency_stop")
                        )
                    elif mtype == "bridge.clear_history":
                        bridge.history.clear()
                        bridge.embodiment.reset()
                        await ws.send_json({"type": "bridge.history_cleared"})
        finally:
            bridge.call_clients.discard(ws)
            bridge.cross_site_call_clients.discard(ws)
        return ws

    async def ws_agent(req: web.Request) -> web.WebSocketResponse:
        expected_tok = os.environ.get("SPARKLIVE_AGENT_TOKEN", "").strip()
        if expected_tok:
            got = req.query.get("token") or (req.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            if got != expected_tok:
                return web.Response(status=401, text="Unauthorized agent token")
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=16 * 1024 * 1024)
        await ws.prepare(req)
        info = {"name": req.query.get("name") or "custom-agent", "connected_at": time.time()}
        bridge.agent_ws.attach(ws, info)
        await bridge.broadcast({"type": "bridge.agent_connected", "agent": info})
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    bridge.agent_ws.handle_incoming(data)
        finally:
            bridge.agent_ws.detach(ws)
            await bridge.broadcast({"type": "bridge.agent_disconnected"})
        return ws

    app.router.add_get("/v1/bridge/config", get_config)
    app.router.add_post("/v1/bridge/config", post_config)
    app.router.add_post("/v1/bridge/turn", post_turn)
    app.router.add_get("/ws/call", ws_call)
    app.router.add_get("/ws/agent", ws_agent)
    return bridge
