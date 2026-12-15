<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLive HTTP, WebRTC & WebSocket API Reference

Gateway default port: **`:8790`** (proxies engine endpoints to Glitter on **`:8791`**).

## Health & Discovery
- `GET /health` — Combined engine + gateway status (`entity`, `available_entities`, `capabilities`, `webrtc_peers`, `ws_viewers`, `overlay`, `portraits`).
- `GET /v1/live/entities` — Loaded avatars and active entity.
- `GET /v1/models` — Loaded Glitter Sparkle models.
- `GET /v1/sparkles` — Inspect loaded Sparkles; `POST /v1/sparkles/load` & `POST /v1/sparkles/unload` for on-demand Sparkles (`ltx25`, `qwen_image`, `flux2`, `wan_motion`).

## Real-Time Media Streams
- `POST /offer` — Bidirectional WebRTC SDP offer/answer (downlink H.264 video + Opus audio; optional uplink Opus mic automatically resampled to 16 kHz PCM into the Voice-Call Bridge with native browser AEC).
- `GET /ws/stream?entity=<slug>&pcm_rate=44100&paired=1` — Atomic paired `0x03` binary frames (`[0x03:u8][seq:u32 LE][flags:u8][pcm_len:u32 LE][pcm44_int16][jpeg]`), 25 fps sample-locked.

## Live Avatar Control
- `POST /v1/live/speak` — Queue expressive speech + synchronized 25 fps video:
  `{ "entity", "voice_register", "text", "mood", "queue", "reset_conversation", "continue_conversation", "temperature", "top_p", "top_k", "tower_temperature", "tower_top_p", "cfg_gamma" }`
- `POST /v1/live/direct` — Set facial mood and/or trigger gesture (`{ "mood", "gesture", "source" }`), or say how lively the moment is (`{ "energy": 0..1 }`, 0.5 when never set): an avatar at rest plays accents up to 2.5 times sooner when it is lively and as much later when it is quiet. The reply reports it as `direction.energy`, and `/v1/live/speak` as `director.energy`.
- `POST /v1/live/barge_in` — Immediately abort current speech and flush media queues (<30 ms).
- `POST /v1/live/switch` — Hot-switch active avatar (`{ "entity", "mood" }`). If the engine has restarted and forgotten an avatar this studio built, the gateway registers it again and the switch succeeds.
- `POST /v1/live/mode` — Switch between `"voice_and_video"` and `"voice_only"`.
- `POST /v1/live/play_pcm` — Drive FlashHead lip-sync directly from external PCM audio.
- `POST /v1/live/overlay` & `POST /v1/live/overlay/clear` — Smooth crossfade image overlays over the video feed.
- `GET /v1/live/snapshot` — Grab the latest live avatar video frame (JSON base64 or `format=jpeg`).
- `POST /v1/audio/encode` — A WAV recording in (up to 29 seconds; resampled to 44.1 kHz), `{sample_rate, num_frames, codes}` out: the ten codebooks of its voice, in the layout `/v1/audio/speech` answers with for `return_codes`. `501` when the voice pack carries no audio encoder (`capabilities.voice_encode` in `/health`).
- `POST /v1/live/encode_anchor` — Raw 512×512 RGB portrait in, `{latent_b64, shape:[128,5,16,16], dtype:"BF16"}` out: the anchor an avatar bank stores. The live stage is not disturbed.
- `POST /v1/live/register_entity` & `POST /v1/live/warm_voice_registers` — Hot-register new avatars and warm Drama 3 voice-register KV caches with zero restart.

## Speech, Prosody, Vision & LLM
- `POST /v1/audio/transcriptions` — Parakeet 0.6B STT (raw WAV or OpenAI multipart); returns `text`, timings, AND zero-latency CPU `prosody` (`rms_db`, `peak_db`, `dynamic_range_db`, `brightness_db`, `f0_median_hz`, `f0_range_st`, `f0_end_rise_st`, `voicing_pct`, `speech_ratio`, `active_secs`, `words_per_sec`).
- `POST /v1/audio/speech` — OpenAI-compatible 44.1 kHz WAV/PCM Drama 3 TTS. `response_format: "json"` answers `{wav_b64, …}` instead, and with `return_codes: true` also `codes` (the 10 codebooks just spoken): how the studio keeps a rolled voice.
- `POST /v1/systemone` — SparkScore typed multi-question text/vision scoring (`priority: "opportunistic" | "pause"`).
- `POST /v1/chat/completions` — Local Glitter LLM SSE endpoint (when running `single-box` profile). When `/health` reports `capabilities.llm_hears_audio` (the Mac engine started with a Fish Audio Thinker folder as `--llm-model`), a user message may carry `{"type": "input_audio", "input_audio": {"data": <base64>, "format": "wav"}}` parts: 16 kHz mono 16-bit WAV, up to 120 seconds each.
- `POST /v1/embeddings` — Local Qwen3-Embedding endpoint.

## Voice-Call Bridge & External Bots
- `GET /v1/bridge/config` & `POST /v1/bridge/config` — Inspect or switch external bot backend (`local-glitter`, `openai`, `anthropic`, `fish-thinker`, `claude-code`, `codex`, `agent-ws`, `enntity-runtime`, `echo`). `binary`, `cwd`, `extra_args` and `api_key_env` are startup settings and are refused here. A change of `base_url` or `runtime_url` here carries its own `api_key` or goes without one: a key already held is never sent to the new address.
- `POST /v1/bridge/turn` — Run one text or WAV turn through the configured external bot + Embodiment layer. A mind that listens (`fish-thinker`) is sent the WAV itself, whatever its sample rate; the reply's `user_text` is still the transcript, made beside it. `{ok: true, skipped: "no_speech"}` means the ears found no words in the sound and nothing was answered.
- `GET /ws/call` — Interactive client WebSocket (send binary 16 kHz PCM mic frames, `user.text`, `user.barge_in`, `camera.frame`; receive `user.transcript`, `assistant.text_delta`, `assistant.speak_segment`, `assistant.turn_end`, `vision.percept`, `vision.mirror`).
- `GET /ws/agent` — Thin bidirectional WebSocket for external bot daemons (`user.speech_start`, `user.turn` ↔ `assistant.text_delta`, `assistant.direct`, `assistant.overlay`, `assistant.turn_end`).

## Minds (who an avatar is and what it thinks with)
A mind belongs to one avatar slug. The Voice-Call Bridge uses the mind of whichever avatar is on the call; an avatar with no saved mind leaves the bridge as configured above. Keys are stored on the box (`$SPARKLIVE_STATE_DIR/secrets.json`, owner-only) and no endpoint returns them.
- `GET /v1/mind/providers` — Model presets (`local`, `anthropic`, `openai`, `gemini`, `groq`, `openrouter`, `deepseek`, `ollama`, `custom`, `fish-thinker`) with `has_key`, agents of your own (`claude-code`, `codex`: presets with an `attach` name and no key or model), the mood list, Enntity Runtime status, and `agent`: what is attached on `/ws/agent` (`{connected, name, adapter, since, needs_token}`).
- `GET /v1/mind/models?provider=<id>&base_url=<url>` — Model ids from that endpoint's own list.
- `POST /v1/mind/keys` `{provider, api_key, base_url?}` — Save a provider key (`provider: "runtime"` saves an Enntity Runtime token). A cloud provider's key is only ever sent to that provider's own address; a `custom` key only to the `base_url` it was saved with. A key in the gateway's environment is used the same way and no other.
- `POST /v1/mind/test` `{name, persona, brain, api_key?}` — One short streamed turn straight to the model, or to the attached agent when the brain is one: `{ok, reply, first_token_ms, total_ms}`. Does not touch the avatar. An agent is not asked while it is answering a call.
- `GET | PUT | DELETE /v1/mind/{slug}` — Read, save or remove a mind (any avatar name except `providers` and `models`, which are the lists above): `{name, persona, brain: {mode: "direct" | "runtime", provider, model, base_url, temperature, max_tokens, runtime_url}}`.

## Avatar Studio
- `GET /studio` — Browser Avatar Studio UI.
- `GET /v1/studio/avatars` — List local studio & compiled avatars. Each says whether the studio may delete it (`removable`).
- `DELETE /v1/studio/avatars/{slug}` — Delete an avatar the studio built or installed: its folder, bank, voice and filmed clips. `409` while it is in a call, being built, or a clip of it is being made; `403` for a hand-made pack; `503` when the engine does not answer. The engine holds an avatar until it restarts, so `GET /health` leaves a deleted one out of `available_entities`. Its mind is removed with `DELETE /v1/mind/{slug}`.
- `POST /v1/studio/generate-portrait` — On-demand portrait generation with the engine's image model.
- `POST /v1/studio/roll-voice` — Drama 3 synthetic voice seed generation. Send `portrait_b64` (or `kind`: `man` / `woman`) for a voice that suits the face.
- `POST /v1/studio/build` — Build, compile, mint 6 voice registers, and hot-register a new avatar. A recording (`voice_wav_b64` with no `voice_codes`) is made into the avatar's voice by the engine's audio encoder, and refused before anything is built on a box whose voice pack has none; `GET /v1/studio/avatars` says which in `can_record_voice`.
- `POST /v1/studio/mint-voices` — Mint 6 expressive registers for an existing avatar.
- `GET /v1/studio/motions/{slug}` — An avatar's clips, each with its `status` (`ready`, `missing`, `queued` or `generating`) and whether it can be deleted (`removable`).
- `DELETE /v1/studio/motions/{slug}/{clip_id}` — Delete a clip the listing marks `removable`. A standard clip goes back to `missing`; the clips an avatar rests on stay (`409`).
- `POST /v1/studio/motions/generate-stream` — Film clips (`clips`, `custom_clips`, or a `tier` with `only_missing`). `directions` (`{clip_id: words}`) films a clip from your own sentence in place of the standard one; empty words, or the standard ones, film the standard clip. The listing gives each clip's `direction` and `default_direction`. Progress comes over SSE: `start`, then for each clip `clip_start`, a `clip_take` for every take (its number `take`, how many there may be `of`, and what the take before it never did, `missed`) and `clip_done` (`ok`, or `error` saying why no take was kept), then `done`.
- `POST /v1/studio/motions/preview-live` — Play a clip by `id` on the avatar on stage, whatever its kind. With `wait: true` the answer says whether it started (`playing`), or that it waits for the avatar to stop speaking (`waiting: "speaking"`); a clip that never starts is `ok: false`.

## Co-Pilot (Open-Source Skydive Mode, MCP Federation & Permission Gate)
- `GET /v1/copilot/status` — Combined Co-Pilot configuration, Apple Silicon/GPU environment, active built-in & external MCP tools, discovered memory sources, pending approvals, and recent compressed action cards.
- `GET | POST /v1/copilot/config` — Read or update Co-Pilot settings (`enabled`, `permission_mode`: `"supervised" | "strict" | "autonomous"`, `workspace_dir`, `enabled_mcp_servers`, `builtin_workspace`, `builtin_shell`, `builtin_desktop`, `builtin_memory`, `auto_remember`, `stage_project_diffs`, `always_allow_tools`, `clear_session_allows`).
- `POST /v1/copilot/setup` — Complete Avatar-Led Assisted Setup in one atomic call (saves Co-Pilot mode, imports selected external agent memory sources, connects selected MCP servers, and optionally registers SparkLive's MCP server).
- `POST /v1/copilot/stop` `{reason?}` — Instant Emergency Stop (also bound to `Esc × 2` within 400 ms and `#copilotHud` running-card **Stop** buttons, or `/ws/call` `copilot.stop`): aborts active shell/MCP tool executions, cancels pending approvals, halts live speech via barge-in, and records an audit event.
- `GET /v1/copilot/audit?limit=<n>` — Read the tail of the owner-only secret- and path-redacted append-only audit trail (`$SPARKLIVE_STATE_DIR/copilot_audit.jsonl`, `0600`).
- `POST /v1/copilot/stage` `{action_id? | headline?, summary?, detail?, duration_sec?, clear?}` — Render a 512×512 syntax-colored diff/output visual review card and project (or clear) it on the live avatar stage overlay (`/v1/live/overlay`).
- `GET /v1/copilot/mcp/servers` & `POST /v1/copilot/mcp/refresh` — Discover external MCP servers from Claude Desktop, Google Antigravity (including installed Antigravity plugins), Claude Code, OpenAI Codex (`~/.codex/config.toml`), and Cursor (without exposing `env` secrets) and connect enabled servers.
- `POST /v1/copilot/mcp/install` — Register SparkLive's stdio MCP server in Claude Desktop, Google Antigravity, and/or Claude Code.
- `GET /v1/copilot/approvals` & `POST /v1/copilot/approvals/{approval_id}` `{decision: "allow_once" | "allow_session" | "allow_always" | "deny"}` — Inspect or resolve pending tool permission cards (also resolvable over `/ws/call` via `copilot.approval_decision` or by speaking `"Yes, go ahead"` / `"No, skip it"` aloud).

## Local Memory Vault & External Agent Memory Sync
Stored locally in `$SPARKLIVE_STATE_DIR/memory.db` (`0600` owner-only SQLite + FTS5 BM25) with automatic API-key/secret redaction and home-path/encoded-slug username scrubbing.
- `GET /v1/memory?q=<query>&scope=<slug>&source=<src>&limit=<n>` — Search or list local memories and vault statistics.
- `POST /v1/memory` `{content, title?, kind?, scope?, pinned?, tags?}` — Save a local memory or pinned preference.
- `PUT | DELETE /v1/memory/{memory_id}` — Update (e.g. toggle `pinned`) or delete a memory.
- `POST /v1/memory/clear` `{source?, scope?}` — Clear memories (optionally scoped to one imported source).
- `GET /v1/memory/sources` & `POST /v1/memory/import` `{sources: ["claude-code", "antigravity", "hermes", "codex", "cursor", "workspace" | "all"]}` — Preview and idempotently import developer instructions and memories from external coding agents.

## Browser Note (LAN Mic & Camera)
Browsers allow `getUserMedia` (mic/camera) on `http://localhost` or over **HTTPS**. Set `SPARKLIVE_HTTPS_PORT` (the example settings use `8443`) and the gateway also serves HTTPS there, with a self-signed certificate kept in the state folder's `tls/`, or your own `cert.pem` and `key.pem` put in that folder. `GET /health` reports the port as `https_port` (`0` when off). An SSH tunnel to `:8790`, `tailscale serve 8790` or your own TLS proxy work too; `clients/mac-reference` needs none of them.

A page served from another site may place calls and read avatar metadata, but may not change minds, keys or avatars (`403` on cross-site `POST`, `PUT` or `DELETE` under `/v1/mind/` and `/v1/studio/`), and may neither read nor change Co-Pilot settings, approvals, or local memory (`403` on all cross-site requests under `/v1/copilot/` and `/v1/memory`, and cross-site `/ws/call` sockets cannot receive `copilot.*` events or approve tool permissions). Apps that are not browsers are not affected.
