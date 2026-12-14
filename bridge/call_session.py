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
    StreamingSentenceSplitter,
    VISION_ATTENTION_CRITERIA,
    VISION_EMOTION_CRITERIA,
    VOICE_TONE_CRITERIA,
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
        self.vad = EnergyVAD()
        self._http: aiohttp.ClientSession | None = None
        self._turn_task: asyncio.Task | None = None
        self._cancel_event: asyncio.Event | None = None
        self._latest_cam_b64: str = ""
        self._latest_cam_at: float = 0.0
        self._last_vision_scored_at: float = 0.0
        self._vision_in_flight: bool = False
        self._turn_lock = asyncio.Lock()
        self.minds: Any = None  # bridge.minds.MindStore, set by mount_mind_routes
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
        return safe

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
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.call_clients):
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.call_clients.discard(ws)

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
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        await self.adapter.notify_barge_in()
        if self.hub is not None and hasattr(self.hub, "flush_media_queues"):
            self.hub.flush_media_queues()
        try:
            http = await self._session()
            await http.post(f"{self.engine_url}/v1/live/barge_in", json={}, timeout=aiohttp.ClientTimeout(total=2.0))
        except Exception:
            pass
        await self.broadcast({"type": "call.barge_in", "reason": reason})

    async def ingest_mic_pcm16k(self, pcm_bytes: bytes) -> None:
        """Feed live 16 kHz mono int16 mic PCM (from WebRTC uplink or `/ws/call`)."""
        events = self.vad.push_pcm(pcm_bytes)
        for kind, data in events:
            if kind == "speech_start":
                # Instant barge-in if avatar is speaking or a turn is in flight
                speaking = bool(getattr(self.hub, "speaking_hint", False)) if self.hub else False
                if speaking or (self._turn_task and not self._turn_task.done()):
                    await self.barge_in(reason="mic_barge_in")
                else:
                    await self.broadcast({"type": "user.speech_start"})
            elif kind == "utterance":
                wav_bytes = pcm16k_to_wav(data, 16000)
                self._launch_turn(audio_wav=wav_bytes)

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

    def _launch_turn(self, *, text: str = "", audio_wav: bytes | None = None, attach_camera: bool = False) -> asyncio.Task:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        task = asyncio.create_task(
            self.run_turn(text=text, audio_wav=audio_wav, attach_camera=attach_camera, cancel_event=cancel_ev)
        )
        self._turn_task = task
        return task

    async def run_turn(
        self,
        *,
        text: str = "",
        audio_wav: bytes | None = None,
        attach_camera: bool = False,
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
            if attach_camera and self._latest_cam_b64 and (time.time() - self._latest_cam_at) <= 15.0:
                snap_b64 = self._latest_cam_b64

            splitter = StreamingSentenceSplitter()
            full_reply_parts: list[str] = []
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
                payload = plan.to_speak_payload(entity, queue=(seg_idx > 0))
                if seg_idx == 0 and self.hub is not None and hasattr(self.hub, "begin_speech_prefill"):
                    self.hub.begin_speech_prefill()
                try:
                    async with http.post(
                        f"{self.engine_url}/v1/live/speak",
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=30.0),
                    ) as sr:
                        if sr.status == 200 and seg_idx == 0 and self.hub is not None and hasattr(self.hub, "trim_idle_for_speech_onset"):
                            self.hub.trim_idle_for_speech_onset()
                finally:
                    if seg_idx == 0 and self.hub is not None and hasattr(self.hub, "end_speech_prefill"):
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
                async for ev in adapter.stream_turn(
                    user_text,
                    system_hint="\n\n".join(part for part in (identity, social_note) if part),
                    history=self.history,
                    snapshot_b64=snap_b64,
                    cancel_event=cancel_ev,
                    **({"audio_wav": audio_wav} if hears else {}),
                ):
                    if cancel_ev.is_set() or no_speech:
                        break
                    if ev.kind == "text_delta" and ev.text:
                        if not full_reply_parts and not await _was_speech():
                            break  # nothing was shown or said: the turn never happened
                        full_reply_parts.append(ev.text)
                        if ev.tone:
                            explicit_tone = ev.tone
                        await self.broadcast({"type": "assistant.text_delta", "text": ev.text})
                        for seg in splitter.push(ev.text):
                            await _speak_segment(seg, tone_override=explicit_tone)
                    elif ev.kind == "direct":
                        dpayload: dict[str, Any] = {"source": "bot"}
                        if ev.mood:
                            dpayload["mood"] = ev.mood
                        if ev.gesture:
                            dpayload["gesture"] = ev.gesture
                        await http.post(f"{self.engine_url}/v1/live/direct", json=dpayload)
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
                        break

                if not cancel_ev.is_set():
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
        )
        return web.json_response(res, status=200 if res.get("ok") else 500)

    async def ws_call(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(req)
        bridge.call_clients.add(ws)
        await ws.send_json({"type": "bridge.hello", "config": bridge.public_config()})
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    # Binary frames carry raw 16 kHz mono int16 PCM mic audio
                    await bridge.ingest_mic_pcm16k(bytes(msg.data))
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    mtype = str(data.get("type") or "")
                    if mtype == "user.text":
                        bridge._launch_turn(
                            text=str(data.get("text") or ""),
                            attach_camera=bool(data.get("attach_camera", False)),
                        )
                    elif mtype == "user.audio_wav" and data.get("wav_b64"):
                        wav_bytes = base64.b64decode(str(data["wav_b64"]))
                        bridge._launch_turn(audio_wav=wav_bytes)
                    elif mtype == "user.barge_in":
                        await bridge.barge_in(reason="client_barge_in")
                    elif mtype == "camera.frame" and data.get("jpeg_b64"):
                        await bridge.ingest_camera_frame(
                            str(data["jpeg_b64"]),
                            motion_score=float(data.get("motion_score", 0.0) or 0.0),
                        )
                    elif mtype == "bridge.clear_history":
                        bridge.history.clear()
                        bridge.embodiment.reset()
                        await ws.send_json({"type": "bridge.history_cleared"})
        finally:
            bridge.call_clients.discard(ws)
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
