<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLive Co-Pilot: Open-Source Skydive Architecture & Roadmap

OpenAI **Skydive** introduced a collaborative computer-use paradigm: instead of typing long prompts into a chat box, you speak naturally to an audio-visual partner that sees your screen continuously, acts across tools and applications in real time, lets you interrupt or redirect mid-sentence, and keeps you in control through explicit permissions.

**SparkLive Co-Pilot** brings that collaborative voice-and-screen workflow to an **open-source, local-first stack** running natively on **Apple Silicon MLX** (`engine_mlx/`, measured on Apple M5 Max 128 GB) and **NVIDIA DGX Spark** (`Glitter`), while connecting to any local or cloud brain and every MCP tool ecosystem you already use.

---

## 1. Design Pillars

1. **Knowledge Compression (High Signal, Zero Wall-of-Text)**
   - **Spoken channel**: 1–3 concise spoken sentences conveying the insight, decision, or outcome—never reading raw JSON, stack traces, or long file paths aloud.
   - **Visual channel**: Compact 1-line live **Action HUD** pills on stage (`Reading gateway/webrtc_gateway.py`, `Running pytest -q · Exit 0`, `MCP github · list_issues`) that expand when clicked and include 1-click **Stage** projection onto `/v1/live/overlay` (or auto-projection of code-edit diffs via `stage_project_diffs`).
   - **Context window**: Tool outputs (`<= 2.1 KB` head+tail digest), recalled memories (`<= 1.4 KB` BM25 + pinned brief), and macOS native Apple `Vision` (`VNRecognizeTextRequest`) screen-text digests (`<= 1.1 KB`) stay compressed so local MLX models retain `<150 ms` first-token latency across multi-step builds.
2. **Remaining in Control (Dual Voice & Click Permission Gate + Instant `Esc × 2` Emergency Stop)**
   - **Three autonomy modes**:
     - `supervised` (*Ask Before Acting*, default): safe read-only inspections (including unchained read-only `git status`, `git diff`, `git log`, `git show`, `git branch` listing) run immediately; file edits, mutating/test terminal commands, and mutating external MCP tools pause for explicit approval.
     - `strict` (*Ask for Everything*): every tool invocation asks first.
     - `autonomous` (*Trusted Co-Pilot*): runs workspace reads, edits, and non-destructive test/build commands hands-free while still forcing single-use confirmation on high-hazard commands (`sudo`, `rm -rf`, `git push --force`, `git reset --hard`, `.env` / `secrets.json`) and obeying `<30 ms` voice barge-in.
   - **Approve by voice or 1 click**: When a permission card appears, click **Allow once / Allow for session / Deny** *or* simply say *“Yes, go ahead”*, *“No, skip it”*, or speak a new instruction to redirect mid-turn.
   - **Instant Emergency Stop & Redacted Audit Trail**: Press `Esc × 2` within 400 ms during a call, click **Stop** on any running HUD card, or `POST /v1/copilot/stop` to immediately kill active shell/MCP executions, cancel pending approvals, and halt speech. All approvals, tool outcomes, and stops are logged to `$SPARKLIVE_STATE_DIR/copilot_audit.jsonl` (`0600`, secrets and local usernames scrubbed).
3. **Private Local Memory + Cross-Agent Memory Ingestion (`bridge/memory.py`)**
   - Stored locally in `<state_dir>/memory.db` (`0600` owner-only SQLite + FTS5 BM25 ranking).
   - Automatic secret redaction scrubs API keys, bearer tokens, private keys, and raw/encoded local home directory usernames before storage or prompt injection.
   - Selective, idempotent 1-click ingestion of developer instructions and notes from **Claude Code** (`~/.claude/CLAUDE.md`, `~/.claude/projects/*/memory/*.md`), **Google Antigravity** (`~/.gemini/GEMINI.md`, `~/.gemini/antigravity/knowledge/**/*.md`, `~/.gemini/antigravity/brain/*/{walkthrough.md,implementation_plan.md}`, `~/.gemini/config/plugins/*/rules/*.md`, `<workspace>/{.agent,.agents}/rules/*.md`), **Hermes** (`~/.hermes/SOUL.md`, `~/.hermes/memories/*.md`), **Codex** (`~/.codex/AGENTS.md`, `~/.codex/memories/*.md`), **Cursor** (`.cursorrules`), and **Workspace `AGENTS.md`**.
4. **External MCP & Workspace Tool Federation (`bridge/mcp_client.py`, `bridge/copilot.py`)**
   - Automatically discovers MCP servers configured in **Claude Desktop**, **Google Antigravity** (including installed plugin `mcp_config.json` / `mcp.json`), **Claude Code**, **OpenAI Codex** (`~/.codex/config.toml`), and **Cursor** (excluding SparkLive's own MCP server to prevent recursion, and never exposing `env` secrets over HTTP).
   - Connects enabled stdio and streamable-HTTP MCP servers alongside built-in workspace-confined developer tools (`workspace_overview`, `workspace_read_file`, `workspace_search`, `workspace_write_file`, `workspace_run_command`, `memory_remember`, `memory_recall`, `desktop_inspect`, `desktop_open`).
   - Works across **OpenAI/Grok/Gemini native `tool_calls`**, **Anthropic `tool_use`**, and **Local Apple Silicon MLX `<tool_call>{...}</tool_call>`** (`Qwen3`, `Qwen2.5`, `Fish Audio Realtime1-Mini Thinker`).
5. **Avatar-Led Assisted Setup (`#copilot`)**
   - A 4-step guided onboarding flow led by the live avatar on stage:
     1. *Hardware & Brain* (auto-detecting Apple Silicon Metal MLX or Glitter + cloud/attached minds)
     2. *Memory Vault* (selective sync from Claude Code, Antigravity, Codex, Cursor, Workspace)
     3. *Tools & MCP Connectors* (built-in workspace tools + discovered external MCP servers + 1-click SparkLive MCP registration)
     4. *Permission & Autonomy Level* → launches straight into a live voice + screen Co-Pilot call.

---

## 2. OpenAI Skydive vs. SparkLive Co-Pilot

| Capability | OpenAI Skydive (ChatGPT macOS) | SparkLive Co-Pilot (Open Source) |
|---|---|---|
| **Voice + Interruptibility** | Cloud voice mode with mid-speech action | Local Parakeet/Thinker ears + Drama 3 / Kokoro MLX 6-register voice + `<30 ms` barge-in & voice redirect |
| **Visual Presence** | Sidebar indicator + screen overlays | 25 fps neural lip-synced avatar (`SoulX-FlashHead-Lite` 1.3B MLX / Glitter) + stage overlays & Action HUD |
| **Screen Vision** | Continuous macOS screen capture | Live `getDisplayMedia` WebSocket `screen.frame` stream (`1024px` motion-adaptive) + webcam PiP |
| **Model Choice** | Proprietary GPT-6 cloud only | **100% Local Apple Silicon MLX**, DGX Spark Glitter, Anthropic, OpenAI, xAI Grok, Gemini, Ollama, or attached Claude Code / Antigravity |
| **Tool Ecosystem** | Built-in OS GUI clicking/typing | **Any MCP server** (Claude Desktop, Antigravity, Claude Code, Cursor) + confined workspace/git/terminal tools |
| **Memory** | Proprietary cloud memory | Private on-device `0600` SQLite FTS5 vault + Claude Code / Antigravity / `AGENTS.md` import + secret scrubbing |
| **Human Control** | OS Screen Recording + Accessibility prompts | `supervised` / `strict` / `autonomous` modes, voice or click approvals, session allowlists, destructive command blocks |

---

## 3. Realistic Iteration Roadmap

### Phase 1 — Shipped Today (`v0.5` Core Co-Pilot Foundation)
- [x] **Local SQLite + FTS5 Memory Engine (`bridge/memory.py`)**: owner-only `0600` storage, secret redaction, compressed turn recall, auto-preference capture, and idempotent import from Claude Code, Google Antigravity, Codex, Cursor, and Workspace `AGENTS.md`.
- [x] **External MCP Discovery & Client Hub (`bridge/mcp_client.py`)**: zero-dependency stdio (`newline` + `Content-Length` JSON-RPC 2.0, async `stderr` draining) and streamable HTTP MCP client discovering tools from Claude Desktop, Antigravity, Claude Code, and Cursor.
- [x] **Multi-Step Autonomous Co-Pilot & Permission Gate (`bridge/copilot.py`)**: `supervised`, `strict`, and `autonomous` modes; high-hazard command guardrails; **both 1-click UI and spoken voice approval / denial / redirect**; multi-step tool loop across Local MLX `<tool_call>` XML, OpenAI `tool_calls`, and Anthropic `tool_use`.
- [x] **Live Screen Stream & Knowledge-Compressed Stage UX (`web/index.html`, `sdk/web/spark-live.js`)**: Call Dock screen share (`#bScreen`), Co-Pilot mode drawer, live expandable Action HUD pills, floating Approval Card, and 4-step **Avatar-Led Assisted Setup** (`http://localhost:8790/#copilot`).
- [x] **CLI Parity (`bin/sparklive`)**: `./bin/sparklive memory` and `./bin/sparklive copilot` commands working both live against `:8790` and offline against `state/`.

### Phase 2 — Native macOS Overlay & Continuous Local VLM Screen Perception (Next)
- [ ] **Floating Always-on-Top `SparkLiveMac` SwiftUI HUD (`clients/mac-reference/`)**: translucent picture-in-picture avatar + native `ScreenCaptureKit` window stream + on-screen pointer annotations (drawing non-intrusive callout rings directly over target macOS UI controls, matching Skydive's "point without clicking" coaching mode).
- [ ] **Local MLX-VLM Delta Observer**: lightweight on-device `Qwen2.5-VL-3B-MLX` screen-change watcher on Apple Silicon unified memory so local MLX minds can read live IDE/browser screen frames directly without routing screenshots to a cloud VLM.
- [ ] **macOS Accessibility GUI Action Opt-In**: optional `AXUIElement` button-click / keystroke bridge inside `clients/mac-reference/` gated by macOS Accessibility permission and Co-Pilot's `exec` Permission Gate for non-MCP desktop apps.

### Phase 3 — Overnight Autonomous Workflows & Morning Avatar Briefing
- [ ] **Queued Overnight Goal Runner (`sparklive copilot queue`)**: define bounded multi-step developer goals (e.g., *"run test suite across modules, fix failing lints in a dedicated git worktree, record benchmark receipts"*) confined to an isolated git branch/worktree (`git worktree add`) so `autonomous` mode never mutates `main` directly overnight.
- [ ] **60-Second Spoken Morning Briefing**: when you open SparkLive in the morning and click your avatar, Co-Pilot synthesizes overnight worktree commits, passing/failing test counts, and pending high-hazard approvals into a 3-sentence spoken briefing with a diff overlay on stage.

### Phase 4 — Hybrid Local + Cloud Routing & Multi-Avatar Specialist Handoff
- [ ] **Fast Local Reflex + Deep Cloud Planner**: let Local MLX (`Qwen3-4B` / `Fish Thinker` at `<50 ms` TTFT) handle conversational back-and-forth, memory recall, and quick workspace reads while delegating heavy multi-file refactors to an attached Claude Code / Antigravity / Codex worker in the background—streaming spoken progress updates without blocking live conversation.

---

## 4. Quick Start

```bash
# 1. Start SparkLive natively on Apple Silicon (M5 Max / M-series)
./bin/sparklive local

# 2. Open Assisted Setup in your browser — the avatar leads you through 4 quick steps:
open "http://localhost:8790/#copilot"

# Or configure and sync memory directly from the CLI:
./bin/sparklive memory sources
./bin/sparklive memory import --source all
./bin/sparklive copilot --enable --mode supervised
```
