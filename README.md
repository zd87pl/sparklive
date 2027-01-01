<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.gif" alt="SparkLive: live AI avatars with voice and 25 fps video on one NVIDIA DGX Spark." width="100%"></p>

# SparkLive

**Live AI avatars running 100% locally — natively on Apple Silicon (`engine_mlx/`, MLX Metal — measured on Apple M5 Max 128 GB) or on one NVIDIA DGX Spark (GB10 / SM121 via [Glitter](https://github.com/Enntity/glitter)): a face that speaks with 25 fps neural lip-synced video and an expressive voice, listens, and can be interrupted.**

SparkLive gives any AI a face and a voice you can call from a browser or the native macOS SwiftUI app. Make an avatar in the web studio (a face, a voice, a mind), then talk to it. The mind is your choice: an on-device MLX or Glitter model, any cloud model with your key, your own agent, or an Enntity Runtime entity.

## What you get

- **Engine ([Glitter](https://github.com/Enntity/glitter), `:8791`)**: one process holds every model.
  - **Voice**: Drama 3, 44.1 kHz, six voice registers per avatar (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`) and inline cues such as `[laughs]` and `[whispering]`.
  - **Video**: FlashHead 1.3B at 25 fps, lip-synced to the voice. At rest the avatar plays short filmed clips of itself, never a held photograph.
  - **Ears**: Parakeet 0.6B speech recognition, with pitch, loudness and pace measured on the CPU alongside it.
  - **Scorer (optional)**: SparkScore reads the mood and energy of a turn, which paces how lively the avatar is.
  - **Avatar building**: LTX-2.5 films each new avatar's idle and gesture clips, and Qwen-Image draws portraits. Both load when needed and unload afterwards.
- **Gateway (`gateway/webrtc_gateway.py`, `:8790`)**: WebRTC to the browser (H.264 and Opus down, microphone up on one connection, so the browser's echo cancellation works) and paired audio+video WebSocket frames for native apps.
- **Voice-Call Bridge (`bridge/`)**: turn-taking, barge-in, sentence-by-sentence speech, and the choice of voice register and expression for each line, so any streaming text model can hold a spoken conversation.
- **A mind per avatar (`bridge/minds.py`, `/v1/mind/*`)**: each avatar has a name, a short description of who they are, and a brain.
  - **Direct model**: one streaming call per turn. Pick a provider (Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, DeepSeek, Ollama, any OpenAI-compatible endpoint, or the model on this Spark), add your key, choose a model. The avatar knows its name and manner and holds a conversation, and that is all it is.
  - **A model that listens**: Fish Audio Realtime1-Mini Thinker, in the same list. It is sent your voice itself, so it hears how a thing was said, and the avatar speaks its words. You serve the model yourself, or on a Mac the engine runs it natively on MLX (`./bin/sparklive local --llm-model <converted folder>`); see [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md#9-fish-audio-realtime1-mini-thinker-a-mind-that-listens).
  - **Enntity Runtime**: hands the turn to a connected Enntity Runtime entity, which brings its own identity, memory and body language. SparkLive gives it the face and voice. The runtime is not public yet.
  - **Your own agent**: choose Claude Code or Codex in the same list. The panel shows the one command to run where that agent is signed in, and turns green when it has attached and answered. Any other program can speak over the agent WebSocket (`/ws/agent`). See [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md).
- **Avatar Studio (`studio/`, in the web page)**: Face, Voice, Mind, Meet. See [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md).
- **Co-Pilot Mode — Open-Source Skydive (`bridge/copilot.py`, `bridge/memory.py`, `bridge/mcp_client.py`, `bridge/screen_vision.py`)**: talk to your avatar while sharing your screen (`getDisplayMedia` + native macOS `Vision` OCR for local MLX & Thinker minds), recall private local FTS5 memory (plus 1-click sync from Claude Code, Google Antigravity, Hermes, Codex, Cursor, and `AGENTS.md`), and let local MLX or cloud minds run workspace tools and external MCP servers under human-in-the-loop voice/click permissions, instant `Esc × 2` Emergency Stop, and stage diff overlays (`http://localhost:8790/#copilot`). See [docs/SKYDIVE_ROADMAP.md](docs/SKYDIVE_ROADMAP.md).
- **Clients**: the web page (`web/index.html`), a web SDK with a `<spark-live>` element (`sdk/web/`), a Python SDK (`sdk/python/`), and a macOS reference client in SwiftUI (`clients/mac-reference/`).

## Before you start

This is SparkLive 0.4.3. The web studio and the one-command install arrived in 0.4.0, so it is young software: read this first.

- **Hardware**: one NVIDIA DGX Spark (GB10, 128 GB unified memory), with Docker and the NVIDIA container runtime. The default profile holds about 43 GiB of GPU memory at rest and 61 GiB at its peak while an avatar is being built; the [profiles](#profiles) table has the others, including one sized for a 64 GB box.
- **Models install as packs, each under its own license.** `./bin/sparklive install` fetches every model a profile needs from Hugging Face, checks each file against its checksum, and adds a starter avatar. See [Models and licenses](#models-and-licenses) for what each allows: the video pack and the portrait pack are for research use only.
- **No access control.** The gateway and the engine have no authentication and listen on every network interface. Anyone who can reach ports `8790`, `8443` and `8791` can call your avatars, make and change them, and spend the API keys you saved. Keep the box on a network you trust, or put your own authenticated proxy in front.
- **Keys** you save in the studio are stored on the box in the state folder, in a file only its owner can read. They are never sent back to the browser.

## Quick start (Apple Silicon — Native MLX / Metal, no Docker)

Runs 100% natively on Apple Silicon Macs (`engine_mlx/`, tested on **Apple M5 Max 128 GB**) with zero Docker, zero CUDA, zero PyTorch, and zero cloud API keys required:

```bash
# 1. Create a Python 3.12 virtualenv and install the native Apple Silicon MLX stack
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  aiohttp aiortc av pillow numpy pytest scipy soundfile \
  mlx mlx-lm mlx-audio parakeet-mlx huggingface-hub \
  misaki espeakng-loader phonemizer-fork num2words spacy
.venv/bin/python -m spacy download en_core_web_sm

# 2. Launch the native MLX neural engine (:8791) + WebRTC/WS gateway (:8790)
#    On first run, automatically fetches Starter Mira (17 filmed 25 fps clips) and MLX weights
./bin/sparklive local
```

Open **`http://localhost:8790`** and click **Mira** — she enters a live 25 fps WebRTC call immediately using her on-device `LocalMLXMind` (`Qwen3-4B-Instruct-2507-4bit`, or override with `--llm-model mlx-community/Qwen2.5-72B-Instruct-4bit`), `Kokoro-82M-bf16` neural voice across all 6 expressive registers, `parakeet-tdt-0.6b-v2` Metal speech recognition, 17 filmed 25 fps idle/gesture clips, and **1.3B `SoulX-FlashHead-Lite` native MLX Metal** neural lip-sync & facial mimics (`31.8–35.2 fps`).

---

## Quick start (NVIDIA DGX Spark — Docker + Glitter)

```bash
git clone https://github.com/Enntity/sparklive.git && cd sparklive

# 1. Build the two images on the Spark: the engine (from Enntity/glitter main) and the gateway
docker build -f deploy/Dockerfile.glitter -t sparklive-glitter:sm121 deploy
docker build -f deploy/Dockerfile.gateway -t sparklive-gateway:latest .

# 2. Settings. Nothing needs editing: model packs, assets and state go in folders under deploy/,
#    and the page is also served over HTTPS on port 8443
cp deploy/.env.example deploy/.env

# 3. Fetch the model packs (about 77 GB for the default profile) and Mira, the starter avatar
./bin/sparklive install

# 4. Start the engine and the gateway
./bin/sparklive profiles              # what each profile loads and what it fits on
./bin/sparklive up
./bin/sparklive status
```

`up` prints where to go next. On the Spark itself open **`http://localhost:8790`**; from another computer open **`https://<your-spark>:8443`** (see [Talking from another computer](#talking-from-another-computer)).

The first screen is "Who are you calling?", with Mira, the starter avatar, already there. On the default profile the box runs no language model, so she is marked "Needs a mind": click her, choose a provider, paste your key, pick a model, and the same button saves it and starts the call. The `single-box` profile needs no key. Making your own avatar is four steps:

1. **Face**: describe a face, or drop a photo. Portraits are photorealistic unless you name a style.
2. **Voice**: pick one of three voices rolled to suit the face, roll again in another style, or record your own by reading a line aloud. Only record a voice that is yours, or that you have consent to use.
3. **Mind**: a name, a manner, and the brain behind it. The panel shows how long the model takes to say its first word.
4. **Meet**: the avatar is built, the engine films its idle and gesture clips from the portrait (each plays as it lands), and the page becomes the call. Talk, or type.

A fresh build takes about 7 minutes on our test box, most of it filming.

During a call, the ✦ button opens a drawer with four tabs. **Express** sets the mood and plays gestures. **Motion** lists the avatar's clips: play one, delete one, or film one again from a sentence of your own. **Mind** changes the brain behind the face, and **Engine** shows what the box is doing. An avatar you made can be deleted from the first screen; the page asks first.

### Talking from another computer

Browsers give a page the microphone and camera only over `https` or on `localhost`. A Spark usually has no screen of its own, so there are two ways to talk from your laptop. Without either you can still type to an avatar, and the page says so.

- **HTTPS, on by default.** With `SPARKLIVE_HTTPS_PORT=8443` in `deploy/.env` (the example file sets it), the gateway also serves `https://<your-spark>:8443`, with a certificate it makes itself the first time it starts. The certificate is self-signed, so the browser shows a warning once: choose to continue. To use a certificate of your own, put `cert.pem` and `key.pem` in the state folder's `tls/` and restart the gateway; to have a new one made (the name of the box changed, or it ran out after two years), delete both. Leave the setting empty to turn HTTPS off.
- **An SSH tunnel.** Run `ssh -N -L 8790:localhost:8790 you@<your-spark>` on the laptop and open `http://localhost:8790` there. The page travels through the tunnel; video and audio still go straight to the Spark, so the laptop must be able to reach it on the network.

Port `8790` stays plain HTTP for the box itself, native apps and the command line.

### Profiles

`install` and `up` take `--profile`. Every profile except `avatar-only` includes avatar building: the motion and portrait models are installed too, load when the studio asks for them, and unload afterwards.

| Profile | What runs on the box | Mind | Download | GPU memory, at rest / building an avatar |
|---|---|---|---|---|
| `presence` (default) | Voice, video, ears, scorer | A cloud model, your own agent, or an Enntity Runtime | 77 GB | 43 / 61 GiB |
| `compact` | Voice, video, ears | The same, off the box | 60 GB | 26 / 43 GiB |
| `single-box` | Everything in `presence`, plus Qwen4-35B-A3B and an embedding model | On the box ("This Spark" in the Mind panel), or any of the others | 124 GB | 72 / 97 GiB |
| `avatar-only` | Voice and video, for avatars you bring yourself | Yours, over the API | 22 GB | 25 GiB (builds no avatars) |

Measured on a 128 GB DGX Spark. `single-box` needs one; it also reaches 97 GiB for a minute as it loads. `compact` and `avatar-only` are sized for a 64 GB box, but we have only run them on a Spark, and the packs' TensorRT engines are built for the Spark's GB10 with TensorRT 10.13: another GPU needs them rebuilt.

Changing profile later is `install --profile <name>` again: packs already on disk are checked, not fetched twice. `--no-starter` leaves Mira out.

### Updating

```bash
git pull
docker build --no-cache -f deploy/Dockerfile.glitter -t sparklive-glitter:sm121 deploy
docker build -f deploy/Dockerfile.gateway -t sparklive-gateway:latest .
./bin/sparklive install --no-starter
./bin/sparklive up
```

`--no-cache` makes the engine image fetch the current engine. `install` checks the packs already on disk and fetches only what changed, and `--no-starter` leaves the Mira you have alone. Your avatars, minds and keys are kept; the engine restarts, so calls in progress end.

To take a newer Mira instead, leave `--no-starter` off. The engine reads each avatar from its own copy of her files: if nobody changed Mira on this box, that copy is replaced with the new one, and if somebody did (a new voice, a filmed clip) it is kept, so there `--no-starter` is the right choice. A box that has only ever run 0.4.2 or earlier kept no note of the Mira it was given: there, update as above first, open the page once, then run `./bin/sparklive install` and reload the page.

## Models and licenses

SparkLive's code is Apache-2.0. The models are not ours, and each pack carries its upstream license, which `install` prints and saves beside the files.

| Pack | Model | License | In short |
|---|---|---|---|
| `drama3-nvfp4` (voice) | Fish Audio Drama 3 | Fish Audio Community License 1.0 | Free for research and non-commercial use. Commercial use only while annual revenue is under USD 500,000. No hosted text-to-speech service. Do not imitate a real person's voice without their consent. |
| `flashhead-nvfp4` (video) | SoulX-FlashHead 1.3B Lite | Apache-2.0, except the video decoder and encoders: LTX Video 0.9 RAIL-M | **Research use only.** The decoder and encoders come from Lightricks' LTX-Video 0.9, which allows academic and research purposes only. Ask Lightricks before any commercial use. |
| `parakeet-0.6b` (ears) | NVIDIA Parakeet unified English 0.6B | NVIDIA Open Model License | Commercial use allowed. |
| `sparkscore-d3` (scorer) | vLLM Semantic Router d3-ultra | Apache-2.0 | Commercial use allowed. |
| `ltx25-22b-nvfp4` (avatar motion) | Lightricks LTX-2.5, with a Gemma-4-12B prompt encoder | LTX-2.x Community License; Gemma under Apache-2.0 | Free for research, and for commercial use while annual revenue is under USD 10,000,000. Above that, a paid license from Lightricks. |
| `qwen-image-2.1-turbo-nvfp4` (portraits) | Qwen-Image 2.1 Turbo | Qwen Research License | **Research and evaluation only.** No commercial use without a license from Alibaba Cloud. You can skip it by uploading a photo instead of describing a face. |
| `qwen4-35b-a3b` (mind, `single-box`) | Qwen4-35B-A3B, with a RadixArk DFlash2 drafter | Apache-2.0 | Commercial use allowed. |
| `qwen3-embedding-4b` (`single-box`) | Qwen3-Embedding-4B | Apache-2.0 | Commercial use allowed. |
| none: you serve it (optional mind) | Fish Audio Realtime1-Mini Thinker | Fish Audio Community License 1.1 | Not installed by SparkLive. Free for research and non-commercial use, and for commercial use while annual revenue is under USD 500,000. A hosted service needs a written license from Fish Audio. |
| `mira-avatar` (starter avatar) | Made by us with the models above | CC BY 4.0 | Use, change and share with credit to Enntity. Not a real person: face, motion and voice are all generated. |

This table is a summary, not legal advice; the license text in each pack governs. Built with Fish Audio. Built with Qwen.

## Connect your own bot

Instead of a per-avatar mind, the whole bridge can be pointed at one bot:

```bash
# Any OpenAI-compatible server (Ollama, vLLM, LiteLLM, Hermes, OpenClaw)
./bin/sparklive bridge --kind openai --base-url http://127.0.0.1:11434/v1 --model qwen2.5:14b

# Fish Audio Realtime1-Mini Thinker, served by you: it is sent the caller's voice, not a transcript
./bin/sparklive bridge --kind fish-thinker --base-url http://127.0.0.1:8003/v1

# A local Claude Code or Codex session
./bin/sparklive bridge --kind claude-code
./bin/sparklive bridge --kind codex

# Your own program over /ws/agent
./bin/sparklive bridge --kind agent-ws
```

Guides: [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md), [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md), [docs/SKYDIVE_ROADMAP.md](docs/SKYDIVE_ROADMAP.md), [docs/API.md](docs/API.md).

## Embed in a web page

```html
<script type="module" src="http://localhost:8790/sdk/web/spark-live.js"></script>
<spark-live url="http://localhost:8790" entity="nova" mic autoconnect></spark-live>
```

## macOS reference client

```bash
cd clients/mac-reference
swift run SparkLiveMac
```

## Measured on one Apple M5 Max (128 GB, Native MLX Metal)

From [`results/m5_max_128gb_native_mlx_receipt.json`](results/m5_max_128gb_native_mlx_receipt.json) (Apple M5 Max `applegpu_g17s`, 128 GiB unified memory / 107.4 GiB Metal working set, `mlx 0.32.5`, five neural subsystems loaded in one native Python process with zero Docker and zero PyTorch).

| What | Measured | Notes |
|---|---|---|
| **Boot & warm preload** | **`3.89 s`** | Voice, ears, local mind, 1.3B FlashHead DiT/VAE, and 17 filmed clips warmed on Metal |
| **Video** (`SoulX-FlashHead-Lite` 1.3B MLX) | **`681–755 ms per 24-frame chunk`** (`31.8–35.2 fps`, **1.35× real time**) | 4-step compiled `MLXWanAudioDiT` + `MLXWav2Vec2` (`9.9 ms`) + `MLXLtxVAE` (`36.45 dB` PSNR) + 4-frame idle↔speech crossfades |
| **Voice** (`Kokoro-82M-bf16` `mlx-audio`) | **`53.6 ms`** for 1.84 s speech (**34.3× real time**) | Cohesive single-speaker Mira voice across 6 registers + `whisper` + inline cues |
| **Speech recognition** (`parakeet-tdt-0.6b-v2` MLX) | **`23.3–42.0 ms`** in-memory, **`71.8 ms`** HTTP (10 s studio WAV) | Native `mx.bfloat16` Conformer-TDT + zero-latency CPU prosody |
| **Local Mind** (`Qwen3-4B-Instruct-2507-4bit` `mlx-lm`) | **`39.9 ms` first token**, **`176.5 tok/s`** | In-process OpenAI SSE (`/v1/chat/completions`), zero API keys (`Qwen2.5-72B-4bit`: `485 ms` TTFT) |
| **Barge-in interruption** | **`0.8 ms` HTTP flush**, **`<15 ms` LLM abort** | Clears audio/video queues, resets FlashHead motion stream, and cancels active token generation |
| **Audio underruns / console errors** | **`0` / `0`** | Verified live over WebRTC at 25 fps in browser + `206 passed` automated tests |

## Measured on one DGX Spark

From the receipts in [`results/`](results/) (GB10, 1 December 2026, the `single-box` profile with six models loaded unless noted).

| What | Measured | Notes |
|---|---|---|
| **Voice** (Drama 3 NVFP4) | **12.5 ms per frame**, 3.7× real time | A new line starts in 72 ms with the avatar's voice cached (1,055 ms cold) |
| **Video** (FlashHead 1.3B NVFP4) | **424 ms per 24-frame chunk** (0.96 s of video) | 285 ms for the four diffusion steps, 139 ms to decode |
| **Speech recognition** (Parakeet 0.6B) | **39 ms** for 1 s of speech, **60 ms** for 1.7 s | Over HTTP, warm |
| **Scorer** (SparkScore `d3-ultra`) | **173–179 ms** | Three questions in one pass (`presence` receipt) |
| **Switching avatars** | **1.1 ms** to a loaded avatar, 129 ms back | No weights reloaded (`presence` receipt) |
| **Audio underruns** | **0** | 61 samples of live voice and video with a language model answering at the same time |
| **Memory** | **55.6 GiB** of weights, loaded in 152 s | Six models in one process |
| **A spoken turn, local mind** | first token **585 ms**, speech **1.5 s**, first paired audio+video **3.0 s** | Through an Enntity Runtime entity with 20K tokens of context |

## Develop

```bash
python3 -m venv .venv && .venv/bin/pip install aiohttp aiortc av pillow numpy pytest
.venv/bin/python -m pytest tests -q
```

The tests run without a GPU or an engine. To change the cards above, edit `docs/assets/cards.html` and run `python3 docs/assets/render_cards.py`.

## Repository layout

- `engine_mlx/`: the native Apple Silicon MLX Metal inference engine (`flashhead.py` 1.3B `SoulX-FlashHead-Lite`, `starter_pack.py` filmed 25 fps `AvatarMotionBank`, `tts.py` `mlx-audio`, `stt.py` `parakeet-mlx`, `local_mind.py` `mlx-lm` SSE, `prosody.py`, `animator.py`, `server.py`).
- `gateway/webrtc_gateway.py`: the WebRTC and WebSocket media gateway, which also serves the web page and the studio and mind APIs.
- `bridge/`: the Voice-Call Bridge (`call_session.py`, `embodiment.py`, `adapters.py`), per-avatar minds (`minds.py`), and an optional MCP server for desk presence (`mcp_server.py`).
- `studio/`: the avatar builder (`builder.py`, `api.py`) and the clips an avatar is filmed with (`motions.py`).
- `web/`: the page, which is studio and call in one.
- `sdk/web/`, `sdk/python/`: client SDKs.
- `clients/mac-reference/`: the SwiftUI macOS client.
- `tools/`: pack compilation, voice register minting, TensorRT engine export, and optional per-avatar LoRA training.
- `deploy/`: `Dockerfile.glitter`, `Dockerfile.gateway`, `docker-compose.yml`, `.env.example`.
- `results/`: benchmark receipts.
- `docs/assets/`: the banner and social card, and the page that renders them.

The engine and its model plugins (C++ and CUDA) live in [`Enntity/glitter`](https://github.com/Enntity/glitter).

## License

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Enntity Labs. The models SparkLive runs are licensed separately by their authors.

---

## Cloud & Browser Avatar (Phase 1 — Juicer)

Phase 1 adds a self-contained cloud avatar generation pipeline, a browser-based 3D Gaussian Splat avatar app, a stateless Cloudflare Worker proxy/asset host, and deployment/benchmark scripts — without modifying any existing local SparkLive Python, MLX, bridge, gateway, or studio code.

### Architecture

- **`cloud/lam/`** — One-shot 3D Gaussian Head generator using Alibaba `aigc3d/LAM`, Blender 4.0.2, Autodesk FBX SDK, and `sample_oac.tar`. Exports OpenAvatarChat-compatible `avatar.zip` (`avatar/offset.ply`, `avatar/animation.glb`, `avatar/skin.glb`, `avatar/vertex_order.json`, optional `avatar/iris_occlusion.json`).
- **`web/juicer/`** — Vite + TypeScript + Three.js browser app using `@myned-ai/gsplat-flame-avatar-renderer` (`^1.4.0`), `jszip`, and `onnxruntime-web`:
  - Loads avatar ZIP from `?asset=` or `VITE_AVATAR_ASSET_URL` (default `/api/assets/juicer-avatar.zip`) with WebGL2 detection, progress bar, and graceful animated 2D fallback UI driven by the same ARKit-52 blendshapes.
  - **`src/lipsync/wav2arkit.ts`**: runs `wav2arkit_cpu.onnx` (`audio_waveform` `[1, samples]` 16 kHz → `blendshapes` `[1, frames, 52]` 30 fps) with WebGPU first and automatic WASM fallback, plus an immediate deterministic DSP formant/energy fallback (`?lipsync=dsp` or while weights load). Tracks `lipsyncEngine`, exact `lipsyncOffsetMs`, procedural blinks, gaze drift, and idle neck pose.
  - **`src/voice/`**: swappable `VoiceProvider` interface with `XaiRealtimeVoiceProvider` (default when `XAI_API_KEY` is set; xAI Grok Voice `Ara`, active brain model `grok-4.7`, fallback metadata `gemini-helium-xhigh`, via `/api/realtime/token` or `/api/realtime/ws`) and `MockVoiceProvider` (fallback when `XAI_API_KEY` is unset or selected via UI / `?provider=mock`; bilingual PL/EN responses + synthesized 16 kHz WebAudio PCM + optional Web Speech API toggle).
  - **Barge-in**: `Interrupt` button, `Space` key, or mic VAD immediately stops WebAudio playback, clears pending frames, cancels the active turn, switches state to `Listening`, and measures `bargeInMs`.
  - **Metrics mode** (`?metrics=1` or toggle): stores raw `frame` and `turn` JSONL records in `window.__SPARKLIVE_METRICS__` with `Export JSONL` download and Playwright automation hooks (`window.__SPARKLIVE_APP__`).
- **`cloud/worker/`** — Cloudflare Worker (`sparklive-juicer-avatar`) serving `web/juicer/dist` with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` for `SharedArrayBuffer`, plus:
  - `GET /api/health` — reports active provider (`mock` vs `xai`), `hasXaiKey`, `hasAvatarBucket`, primary model, and fallback metadata.
  - `GET|HEAD /api/assets/:key` — streams objects from R2 binding `AVATAR_BUCKET` (`juicer-avatar`) with HTTP Range support and CORS/CORP headers.
  - `POST /api/realtime/token` — mints xAI ephemeral client secret (`501` with mock fallback hint when `XAI_API_KEY` is unset).
  - `GET /api/realtime/ws` — WebSocket proxy to `wss://api.x.ai/v1/realtime` injecting `Authorization: Bearer ${XAI_API_KEY}` server-side (`501` when unset).
- **`scripts/`** — `deploy_cloudflare.sh`, `secret_scan.sh`, and Playwright `benchmark.mjs`.

### Environment Variables

Never hardcode or commit any credentials. Configure via environment variables or Cloudflare Worker secrets:

| Variable | Used by | Description |
|---|---|---|
| `RUNPOD_API_KEY` | `cloud/lam/runpod_generate.sh` | RunPod REST API v2 key for ephemeral GPU pod creation/termination |
| `CLOUDFLARE_API_TOKEN` | `runpod_generate.sh`, `deploy_cloudflare.sh` | Cloudflare API token with R2 write and Workers deploy permissions |
| `CLOUDFLARE_ACCOUNT_ID` | `runpod_generate.sh`, `deploy_cloudflare.sh` | Cloudflare account ID |
| `R2_BUCKET` | `runpod_generate.sh` | Target R2 bucket name (default: `juicer-avatar`) |
| `XAI_API_KEY` | Cloudflare Worker secret (`wrangler secret put XAI_API_KEY`) | Enables live xAI Grok Voice (`Ara`, brain `grok-4.7`) by default without any frontend code changes |
| `VITE_AVATAR_ASSET_URL` | `web/juicer` build (optional) | Overrides default `/api/assets/juicer-avatar.zip` asset URL |
| `VITE_WAV2ARKIT_MODEL_URL` | `web/juicer` build (optional) | Overrides default `/api/assets/wav2arkit_cpu.onnx` model URL |

### Generate the LAM Avatar & Upload to R2

```bash
# Build image (place fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl in cloud/lam/
# or pass --build-arg FBX_WHEEL_URL=<url>)
docker build -t sparklive-lam:latest cloud/lam

# Provision a one-off RunPod GPU pod, export juicer-avatar.zip, upload to R2,
# and always terminate the pod in an EXIT/INT/TERM trap:
export RUNPOD_API_KEY="..."
export CLOUDFLARE_API_TOKEN="..."
export CLOUDFLARE_ACCOUNT_ID="..."
export R2_BUCKET="juicer-avatar"
bash cloud/lam/runpod_generate.sh /path/to/portrait.png
```

### Build, Secret-Scan, and Deploy to Cloudflare

```bash
export CLOUDFLARE_API_TOKEN="..."
export CLOUDFLARE_ACCOUNT_ID="..."
bash scripts/deploy_cloudflare.sh

# Switch from mock voice to live xAI Realtime later with zero code changes:
cd cloud/worker && npx wrangler secret put XAI_API_KEY
```

To inspect locally without deploying:

```bash
cd web/juicer && npm install && npm run build
bash scripts/secret_scan.sh --report /tmp/secret-scan.json web/juicer/dist cloud/worker/src
cd cloud/worker && npm install && npx tsc --noEmit
```

### Benchmark (Desktop & Mobile Emulation)

```bash
# Serve built app locally (or point --url at your deployed Workers URL)
cd web/juicer && npm run preview -- --port 4173 &

# Drive 5 turns + 3 barge-in interrupts across 1280x800 desktop and 390x844 mobile:
# (defaults to the app's active provider — xAI Grok Voice when XAI_API_KEY is set — or pass --provider xai|mock)
node scripts/benchmark.mjs --url http://127.0.0.1:4173 --out ./results/juicer-bench
```

Outputs `desktop-frames.jsonl`, `mobile-frames.jsonl`, `desktop-turns.jsonl`, `mobile-turns.jsonl`, and `summary.json`, explicitly distinguishing measured gates (response latency, barge-in latency, lip-sync clock offset, headless desktop/mobile FPS) from gates not yet measurable (physical iPhone/iPad GPU FPS, real human perceptual lip-sync, ONNX model accuracy when on DSP fallback, and production avatar ZIP asset performance).
