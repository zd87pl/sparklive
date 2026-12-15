<!-- SPDX-License-Identifier: Apache-2.0 -->
# Connecting Any Personal Bot to SparkLive

SparkLive's **Voice-Call Bridge** owns the hard real-time media loop (WebRTC AEC mic → VAD → Parakeet STT + prosody → SparkScore tone/vision → streaming sentence chunker → Drama 3 expressive registers + FlashHead 25 fps video → <30 ms barge-in). Your bot only needs to stream text (and optional mood/overlay hints).

### How a reply is voiced

A reply is spoken in one voice from its first sentence to its last. The bridge picks that voice at the first sentence, from the wording and from how the person sounded, and it changes only when the bot says so:

- **A tone cue** written in the text, such as `[whispering]`, `[excited]`, `[softly]` or one of your own (`[sternly]`), holds from that sentence on. Another cue replaces it, and `[normal]` returns to the main voice. `<whisper>…</whisper>` is read as `[whispering] … [normal]`.
- **A sound or a movement** (`[laughs]`, `[sighs]`, `[nods]`, `[waves]`) happens once, where it is written, and ends no tone.
- **A `tone` from the caller** (`tone` on `assistant.text_delta`, or `avatar_speak(tone=…)`) applies to every sentence of the reply. A cue written in the text outranks it for as long as it holds.

---

## 0. From the Studio: a Mind per Avatar

The quickest route needs no command line. Open the studio, and in the **Mind** panel pick a brain for the avatar:

- **Direct model**: This Spark, Anthropic, OpenAI, **xAI (Grok)**, Google Gemini, Groq, OpenRouter, DeepSeek, Ollama, or any OpenAI-compatible endpoint. Paste a key once (it stays on the box) and press **Hear the first word** to see the model's time to first word; for a live call pick a small, fast model. The model is told the avatar's name and the manner you wrote, and nothing else: it does not remember earlier calls.
- **An agent of your own**: **Claude Code**, **Codex**, **Google Antigravity**, **Hermes Agent**, or **Claude Desktop / MCP Live**. Pick one in the Mind panel to see the exact `sparklive attach` (or `sparklive mcp --install`) command for your box; the status dot turns green as soon as your agent connects.
- **A model that listens**: Fish Audio Realtime1-Mini Thinker. See section 12.
- **Enntity Runtime**: see section 11.

Each avatar keeps its own mind, and the bridge switches minds when you call a different avatar. Avatars with no saved mind use the bridge configuration described in the sections below. The same settings are available over HTTP at `/v1/mind/*` (see `docs/API.md`).

---

## 1. Claude Desktop & Claude Cowork (Live Two-Way Voice, Screen/Webcam Vision & Stage Presence)

SparkLive integrates with **Claude Desktop** and **Claude Cowork** in two ways:

### A. Inside Claude Desktop & Cowork via MCP (`sparklive mcp`)

Register SparkLive's zero-dependency stdio MCP server into **Claude Desktop** (which also bridges all 10 tools into **Claude Cowork** sessions via `localMcpBridge`) with one command:

```bash
# Register in Claude Desktop (macOS & Linux):
./bin/sparklive mcp --install claude-desktop

# Optional: point at a remote Spark box or pin a default avatar slug:
./bin/sparklive mcp --install claude-desktop --url http://127.0.0.1:8790 --entity mira

# Inspect the JSON entry without modifying files, or remove it later:
./bin/sparklive mcp --print-config
./bin/sparklive mcp --uninstall --install claude-desktop
```

Restart Claude Desktop after installing. Claude Desktop then gains both **live two-way voice conversation + webcam vision** and **ambient stage presence**:

- **Live two-way voice conversation & webcam vision**:
  - `avatar_converse` — speaks `text` aloud through the 25 fps avatar and waits (`wait_for_reply=True`) for the human caller's spoken response over `/ws/agent`, returning their transcript (plus an MCP `image/jpeg` content block when `include_camera=True` so Claude Desktop can see the caller through their webcam) while using all of Claude Desktop's other outside-world MCP connectors!
  - `avatar_listen` — connects to `/ws/agent` as `adapter="mcp-agent"` (turning **Claude Desktop / MCP Live** green in the Studio Mind panel) and waits for the next spoken utterance + optional webcam snapshot from the stage.
- **Ambient embodiment & stage direction**:
  - `avatar_speak` — speaks text aloud with automatic sentence chunking, Drama 3 expressive voice registers (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`, `whisper`), inline `[laughs]` / `[whispering]` cues, live stage captions + HUD cards, and optional `interrupt=True`.
  - `avatar_direct` — sets facial `mood` or triggers a subtle physical `gesture`.
  - `avatar_perform` — plays (or lists with `list_only=True`) filmed 25 fps motion/gesture clips on stage.
  - `avatar_overlay` / `avatar_clear_overlay` — fades a local screenshot, chart, or diagram onto the live avatar video stream and fades back cleanly.
  - `avatar_list`, `avatar_switch`, `avatar_status` — inspects loaded avatars, hot-switches the active avatar on stage, and checks engine health.

### B. Face-to-Face Live Voice & Screen Coworker (`./bin/sparklive attach cowork`)

To have every spoken turn in SparkLive answered directly by **Claude Cowork** with live screen-share / webcam vision, access to your workspace + Cowork files (`~/Claude`), live stage Action HUD pills, and SparkLive's spoken/1-click permission gate:

```bash
./bin/sparklive attach --url http://127.0.0.1:8790 cowork
```

Click the **Record** button (`#bRec`) in the Call Dock anytime during a live call to capture a 16:9 HD (`1280×720`) `.mp4`/`.webm` demo recording mixing both the avatar's direct 48 kHz WebRTC voice and your microphone audio (no virtual audio driver needed, even on headphones).

---

## 2. Google Antigravity (MCP Embodiment + Live Search Voice Agent)

SparkLive integrates with **Google Antigravity** in **both directions**:

### A. Give Every Antigravity Agent & Swarm a Face, Voice, and Ears (`sparklive mcp`)

Install SparkLive into Google Antigravity (`~/.gemini/config/mcp_config.json`, preserving all existing MCP entries):

```bash
./bin/sparklive mcp --install antigravity
# Or install into Claude Desktop, Google Antigravity, and Claude Code at once:
./bin/sparklive mcp --install all
```

Every Antigravity IDE agent, `agy` CLI session, subagent, or multi-agent swarm can immediately call `avatar_speak`, `avatar_perform`, `avatar_direct`, `avatar_overlay` (to show live charts, UI screenshots, or diffs on the avatar video stream), and `avatar_converse` / `avatar_listen` (to hold live two-way voice calls with webcam vision).

### B. Talk to a Google Antigravity Voice Agent (`sparklive attach antigravity`)

In the Studio **Mind** panel, pick **Google Antigravity** under *An agent of your own* (or attach directly for the whole bridge). When attached, it reports `adapter="antigravity"` (`name="Google Antigravity"`), turning the Studio Mind panel indicator green, suppressing `<think>…</think>` reasoning blocks before TTS, and streaming with `<30 ms` barge-in:

```bash
# Mode 1 (Live Gemini + Google Search grounding + webcam vision — zero pip deps):
export GEMINI_API_KEY="<your-gemini-api-key>"
./bin/sparklive attach --url http://127.0.0.1:8790 antigravity --live-search

# Mode 2 (Local Antigravity CLI `agy` on PATH, or explicit --binary):
./bin/sparklive attach --url http://127.0.0.1:8790 agy

# Mode 3 (Local/proxy Antigravity or LiteRT OpenAI-compatible SSE endpoint):
ANTIGRAVITY_OPENAI_URL="http://127.0.0.1:8080/v1" \
  ./bin/sparklive attach --url http://127.0.0.1:8790 antigravity
```

Execution priority when running `sparklive attach antigravity` (or alias `agy`):
1. `--bot-url` or `ANTIGRAVITY_OPENAI_URL` — streams over OpenAI-compatible SSE.
2. `agy` CLI (`--binary` or `agy` on `PATH`) — runs per turn with instant subprocess termination on barge-in.
3. `GEMINI_API_KEY` / `GOOGLE_API_KEY` (or the `google-antigravity` Python SDK) — streams via Gemini's `streamGenerateContent` SSE endpoint with **Google Search grounding** (`tools=[{"google_search": {}}]` enabled by default or via `--live-search` / `SPARKLIVE_GEMINI_GROUNDING=1`) and live webcam vision (`snapshot_b64`).

---

## 3. xAI Grok Bot (Live Web + X Search Grounding & Webcam Vision)

Connect **xAI Grok** either directly from the Studio Mind panel or via `sparklive attach` with real-time Web + X (Twitter) outside-world search grounding:

### A. From the Studio Mind Panel
Open the avatar's **Mind** panel, select **xAI (Grok)** under *Direct model*, paste your `XAI_API_KEY` (or export `XAI_API_KEY` / `GROK_API_KEY` in the gateway environment), and pick a fast Grok model (such as `grok-3-fast` or Grok 4).

### B. From Any Laptop (`sparklive attach grok --live-search`, zero `pip install`)

```bash
export XAI_API_KEY="<your-xai-api-key>"

# Attach xAI Grok with live Web + X (Twitter) search grounding and webcam vision:
./bin/sparklive attach --url http://127.0.0.1:8790 grok --live-search

# Auto-discover the fastest chat model from xAI's /v1/models endpoint (alias `xai`):
./bin/sparklive attach --url http://127.0.0.1:8790 xai --model auto --live-search
```

- Resolves your key from `--api-key`, `XAI_API_KEY`, or `GROK_API_KEY` and defaults to `SPARKLIVE_GROK_MODEL` (`grok-3-fast`).
- When `--live-search` (or `SPARKLIVE_GROK_LIVE_SEARCH=1`) is enabled, attaches `"search_parameters": {"mode": "auto"}` so Grok answers spoken questions with live Web and X posts.
- Automatically forwards live caller webcam snapshots (`snapshot_b64`) when camera sharing is enabled and strips `<think>…</think>` reasoning tags before speaking.

---

## 4. Hermes, OpenClaw, Gemini, Ollama, vLLM, or OpenAI API (SSE)

Any bot exposing an OpenAI-compatible `/v1/chat/completions` streaming endpoint works either directly on the gateway (`sparklive bridge`) or from a laptop (`sparklive attach`):

```bash
# Attach a local Hermes Agent (defaults to $HERMES_API_URL or http://127.0.0.1:11434/v1,
# and reports adapter="hermes" so "Hermes Agent" turns green in the Studio Mind panel):
HERMES_API_URL="http://127.0.0.1:8642/v1" \
  ./bin/sparklive attach --url http://127.0.0.1:8790 hermes --model hermes-3

# Attach Google Gemini directly (with optional --live-search Google Search grounding):
GEMINI_API_KEY="<your-gemini-api-key>" \
  ./bin/sparklive attach --url http://127.0.0.1:8790 gemini --live-search

# Or point the gateway directly at Ollama, OpenClaw, vLLM, or LiteLLM:
./bin/sparklive bridge \
  --kind openai \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b
```

For authenticated cloud/proxy endpoints, set `OPENAI_API_KEY` in the gateway environment (or pass `--api-key`).

---

## 5. Anthropic Messages API (Direct Claude SSE)

```bash
export ANTHROPIC_API_KEY="<your-anthropic-api-key>"
./bin/sparklive bridge \
  --kind anthropic \
  --model claude-haiku-5-5
```

---

## 6. Claude Code or Codex Running on Your Laptop (`sparklive attach`, zero `pip install`)

Most people keep `claude` or `codex` authenticated on their Mac/Linux laptop while SparkLive runs on a local Mac or a headless DGX Spark over LAN or Tailscale. Use `sparklive attach` right from your laptop (pure Python stdlib — zero `pip install` needed!) to bridge your laptop's CLI or local HTTP bot into the SparkLive server over `/ws/agent` with live token streaming and `<30 ms` barge-in:

```bash
# On your Mac / laptop — bridge your laptop's Claude Code or Codex to your Spark:
./bin/sparklive attach --url https://<your-spark-host>:8790 claude
./bin/sparklive attach --url https://<your-spark-host>:8790 codex

# Also register SparkLive's MCP tools in Claude Code if you want ambient tools inside coding sessions:
./bin/sparklive mcp --install claude-code

# Or bridge a laptop-local OpenAI-compatible server (Ollama, Hermes, OpenClaw, vLLM, etc.):
./bin/sparklive attach --url https://<your-spark-host>:8790 openai \
  --bot-url http://127.0.0.1:11434/v1 --model qwen3
```

The studio gives you the command. In an avatar's Mind editor, choose **Claude Code**, **Codex**, **Google Antigravity**, or **Hermes Agent** under Provider: it shows the command for your box, waits while you run it, and turns green once the session has attached and answered one line as the avatar. Chosen that way, the session is told the avatar's name and manner on every turn. The studio's command adds `--no-auto-config`, so the session answers only for avatars whose mind is that agent.

Run as above, without that flag, the attached session also speaks through any avatar that has no mind of its own saved in the studio. An avatar whose saved mind is a model keeps using that model.

The session stays open for the whole call, so it remembers the conversation; interrupting it stops the reply, not the session. As started above, Claude Code brings everything it has on your laptop: tools, connectors and your personal instructions. That is the point if you want your own agent on the call, and it costs time: the first reply waits for all of it to load. For a plain conversation, leave them out:

```bash
./bin/sparklive attach --url https://<your-spark-host>:8790 claude --extra-args \
  "--model claude-sonnet-5-5 --tools '' --strict-mcp-config --disable-slash-commands --setting-sources project"
```

Measured from a Mac to a Spark on the same network, from sending a typed line to the first sentence reaching the voice: 1.2 to 1.5 s this way, against 0.8 to 1.4 s for a small cloud model called directly from the Mind panel. With nothing left out, on a laptop with many connectors, the first reply took 9 s and later ones about a second.

---

## 7. Same-Host Claude Code or Codex CLI

If `claude` or `codex` is installed directly on the SparkLive host, the gateway can also spawn it directly:

```bash
./bin/sparklive bridge --kind claude-code
./bin/sparklive bridge --kind codex
```

---

## 8. Custom Outside-World Personal Bot Daemon (Bidirectional `/ws/agent`)

For outside-world agents that maintain their own memory, web/search/browser tools, and multi-step orchestration (e.g. a custom Hermes daemon, OpenClaw agent, LangGraph, or PydanticAI bot), connect outbound to `ws://<host>:8790/ws/agent` using the Python SDK (or any WebSocket client speaking the 5-event JSON protocol below):

```bash
pip install -e "./sdk/python[agent]"
./bin/sparklive bridge --kind agent-ws
```

```python
import asyncio
from sparklive import SparkLiveAgent, TurnContext

agent = SparkLiveAgent("ws://127.0.0.1:8790/ws/agent", name="my-outside-world-bot")

@agent.on_turn
async def handle(ctx: TurnContext):
    # Optional facial reaction while thinking or calling external tools
    await ctx.direct(mood="curious")

    # ctx.text is the user's transcript
    # ctx.social_hint is an optional, sparse natural-language vocal/facial cue
    async for token in my_streaming_bot(ctx.text, hint=ctx.social_hint):
        if ctx.cancelled:  # Instant barge-in cancellation
            return
        await ctx.emit_text(token)

asyncio.run(agent.run_forever())
```

### Wire Protocol (`/ws/agent`)

- **Bridge → Bot:**
  - `{"type": "user.speech_start"}` — user started talking; cancel current generation immediately.
  - `{"type": "user.turn", "turn_id": "...", "text": "...", "social_hint": "...", "snapshot_b64": "..."}`
- **Bot → Bridge:**
  - `{"type": "agent.hello", "name": "My Agent", "adapter": "antigravity"}` — optional handshake identifying the attached agent to the Studio Mind panel.
  - `{"type": "assistant.text_delta", "turn_id": "...", "text": "...", "tone": ""}`
  - `{"type": "assistant.direct", "mood": "smile", "gesture": "nod"}`
  - `{"type": "assistant.overlay", "image_b64": "...", "caption": "..."}`
  - `{"type": "assistant.clear_overlay"}`
  - `{"type": "assistant.turn_end", "turn_id": "..."}`

---

## 9. Manual Stdio MCP Server Configuration

If you prefer editing an MCP client configuration manually (or connecting Cursor, Windsurf, Zed, or another MCP host) rather than running `./bin/sparklive mcp --install ...`, run `./bin/sparklive mcp --print-config` or add:

```json
{
  "mcpServers": {
    "sparklive": {
      "command": "python3",
      "args": ["/path/to/sparklive/bin/sparklive", "mcp"],
      "env": {
        "SPARKLIVE_URL": "http://127.0.0.1:8790"
      }
    }
  }
}
```

Tools exposed: `avatar_speak`, `avatar_direct`, `avatar_perform`, `avatar_overlay`, `avatar_clear_overlay`, `avatar_list`, `avatar_switch`, `avatar_status`, `avatar_listen`, `avatar_converse`.

---

## 10. Direct Engine Compatibility (No Bridge)

If you already run an external runtime (such as a custom ACP/presence runtime), leave the Voice-Call Bridge idle and continue driving `:8790` / `:8791` directly via `/v1/live/speak`, `/v1/live/direct`, `/v1/live/barge_in`, `/v1/audio/transcriptions`, `/v1/systemone`, and `/ws/stream?paired=1`.

---

## 11. Enntity Runtime (a Real Entity Behind the Avatar)

With a direct model the avatar is a convincing voice and face with a name. With an [Enntity Runtime](https://github.com/Enntity) it is an entity: identity, memory and character come from the runtime, and SparkLive performs the speech and body language the runtime sends.

SparkLive joins the runtime as a voice client over the runtime's own client protocol (ACP v1). It keeps no second history, persona or voice profile: each turn carries only what was just said, and the runtime's replies and avatar actions (mood, gesture) are played as they arrive. Barge-in cancels the turn at the runtime.

Set the avatar's brain to **Enntity Runtime** in the Mind panel, then connect one of three ways:

1. **Dial a runtime gateway**: enter its `ws://` or `wss://` address and an access token in the panel.
2. **Run the runtime on this box**: start the gateway with `SPARKLIVE_ENNTITY_RUNTIME_CMD="enn acp"` (and `ENNTITY_RUNTIME_TOKEN` if it needs one). The command is read from the environment only; it cannot be set from the browser or the API.
3. **Let it call in**: leave the address empty and the avatar waits for a runtime, or any agent, on `/ws/agent` (section 8).

When SparkLive reaches out to the runtime (a `runtime_url`, or the local command) it tells it on connect which moods and ready gestures this avatar has. A runtime that calls in on `/ws/agent` is not told.

---

## 12. Fish Audio Realtime1-Mini Thinker (a Mind That Listens)

[`fishaudio/realtime1-mini-thinker`](https://huggingface.co/fishaudio/realtime1-mini-thinker) is a speech-in, text-out model: it takes the caller's audio and answers in text. Every other mind here reads a transcript. This one is sent the utterance itself, so it hears tone, hesitation and emphasis, and the avatar says its words in its own Drama 3 voice.

There are two ways to run it. On a Mac, the engine can run it itself (see "On Apple Silicon" below). Anywhere else, **you serve the model and SparkLive calls it.** It is 35B parameters (72 GB of weights) and is not one of SparkLive's packs: nothing here downloads it. Serve it with [SGLang-Omni](https://sgl-project.github.io/sglang-omni/cookbook/fishaudio_realtime1_mini.html), whose cookbook starts the Thinker on port `8003`. Only that one service is needed: SparkLive brings its own turn-taking and voice, so the cookbook's session server and S2-Pro are not used.

```bash
# The whole bridge
./bin/sparklive bridge --kind fish-thinker --base-url http://<gpu-box>:8003/v1

# Or per avatar: Mind panel, Provider "Fish Audio Realtime1-Mini Thinker", and the same address
```

What happens in a turn:

1. The bridge's VAD closes the utterance (16 kHz mono, at most 20 s, which is also the model's audio window).
2. It goes to the Thinker at once, as one `input_audio` WAV part on `POST /v1/chat/completions`. Earlier turns go as text. The request carries `model`, `messages`, `max_tokens`, `temperature` and `stream` and nothing else, because SGLang-Omni refuses a request with any other field. That service answers whole replies only: the bridge asks it to stream once, is refused, and from then on asks for whole replies. A server that does stream is read as it arrives.
3. Parakeet transcribes the same audio beside it. The reply does not wait for that: the transcript is for the caption (`user.transcript`), the history, and the tone of the reply.
4. The Thinker's text streams into the same sentence splitter and voice as any other mind. `<think>` and `<tool_call>` blocks are never spoken. Barge-in works as it does everywhere.

Settings (the gateway's environment, or `POST /v1/bridge/config`):

| Setting | Default | What it does |
|---|---|---|
| `SPARKLIVE_THINKER_THINKING` / `thinking` | off | Says the model reasons before each reply, and gives the turn 1,024 tokens of room for it on top of the reply's own (2,048 at most in all). Whether it reasons is decided where the model runs: SGLang-Omni's `enable_thinking` in its launch file (`false` in its own `examples/fish_realtime/thinker.yaml`, and the first word comes sooner that way), or this same variable in the environment of `sparklive local`. Set it on the bridge only when the server reasons. |
| `SPARKLIVE_THINKER_SPEECH_GATE` / `thinker_speech_gate` | on | A sound Parakeet finds no words in (a cough, a door) is not answered. Parakeet reads English only, so turn this off for a caller who speaks Chinese, the Thinker's other language. |
| `FISH_THINKER_API_KEY` | none | Sent as a bearer token if your server asks for one. A key saved in the Mind panel goes only to the address it was saved for. |

Limits to know:

- **Turn by turn, not full duplex.** Fish Audio's own product pairs the Thinker with its ATD turn detector for 320 ms turn-taking. Here turns end on the bridge's 550 ms of silence.
- **No tools.** The bridge offers the model none, and drops any tool call it writes.
- **No camera.** `attach_camera` is ignored for this mind.
- **License.** Fish Audio Community License 1.1: free for research and non-commercial use, and for commercial use while annual revenue is under USD 500,000. A hosted service needs a written license from Fish Audio whatever the revenue.
- **Tested against the reference code, not the weights.** The adapter sends what SGLang-Omni's request model accepts (read from its source) and is covered by tests against a stand-in server that refuses what that model refuses. No box here has run the 35B model.

### On Apple Silicon (MLX)

`engine_mlx/thinker.py` runs the Thinker inside the Mac engine, with no second server. The audio encoder is a port of Fish Audio's reference encoder to MLX; the language model is `mlx-lm`'s own Qwen3.5 MoE, which reads the checkpoint's weights as they are.

```bash
# 1. The checkpoint (72 GB), and an 8-bit MLX copy of it (about 39 GB by arithmetic; --bits 4 is about 21 GB)
hf download fishaudio/realtime1-mini-thinker --local-dir ~/models/thinker-src
.venv/bin/python -m engine_mlx.thinker convert --src ~/models/thinker-src --out ~/models/thinker-mlx-8bit

# 2. Run the demo with it as the mind on this Mac
./bin/sparklive local --llm-model ~/models/thinker-mlx-8bit
```

Nothing else changes. The engine's `/health` then reports `capabilities.llm_hears_audio`, and the bridge sends speech itself to the engine's `/v1/chat/completions` for every avatar whose mind is "This Spark" (the default). The speech gate, captions and barge-in work as above. `SPARKLIVE_THINKER_THINKING=1` in the engine's environment makes it reason first.

- **Memory.** The model has to fit in unified memory beside the avatar's face and voice models. By the sizes above, that points to a 64 GB Mac for the 8-bit copy and 48 GB for 4-bit; these are estimates, not measurements. The audio encoder is always kept at full precision. `--bits 0` keeps the language model in bfloat16 (72 GB) for a 128 GB machine.
- **Needs `mlx-lm` 0.32 or later**, the first with Qwen3.5 MoE. The original checkpoint folder also works as `--llm-model`, unconverted, if it fits.
- **What has been checked, and what has not.** On a Linux build of MLX (CPU): the audio frontend and encoder, loaded with Fish Audio's real encoder weights, match a PyTorch implementation of the same encoder on real speech (cosine 0.9999998 over clips from 1 to 24 seconds). That PyTorch implementation was written here from Fish Audio's published source; their code itself was not run. The prompt, the weight loading and the converter match `transformers`' Qwen3.5 MoE token for token on a small random model in the checkpoint's exact layout with the real tokenizer and chat template. **Not checked:** the real 35B language-model weights (they were never loaded), anything on Metal, speed, memory use, and how much 8-bit or 4-bit costs in answer quality. Expect to be the first to run it, and treat the first run as the test.
- `mlx-lm` keeps each normalization gain as `bfloat16(1 + gain)`, as it does for every Qwen3.5 model. That rounds the gain to about three decimal places, a little coarser than PyTorch's arithmetic.
