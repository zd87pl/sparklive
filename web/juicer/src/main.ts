// SPDX-License-Identifier: Apache-2.0
// SparkLive Cloud & Browser Avatar (Juicer) entrypoint.

import { AvatarStage } from "./avatar/stage";
import { Wav2ArkitLipSync } from "./lipsync/wav2arkit";
import { MetricsRecorder, type ChatState } from "./metrics";
import { AudioPipeline } from "./voice/audioPipeline";
import { MockVoiceProvider } from "./voice/mockProvider";
import type { TurnMetricsEvent, VoiceProvider, VoiceProviderId } from "./voice/types";
import { XaiRealtimeVoiceProvider } from "./voice/xaiProvider";

interface HealthResponse {
  ok: boolean;
  voiceProvider: VoiceProviderId;
  hasXaiKey: boolean;
  hasAvatarBucket?: boolean;
  model?: string;
  fallbackModels?: string[];
}

interface SparkLiveAppApi {
  triggerUserTurn: (text: string) => Promise<void>;
  triggerBargeIn: () => number;
  getRawJsonl: () => string;
  getStatus: () => {
    provider: VoiceProviderId;
    chatState: ChatState;
    lipsyncEngine: string;
    avatarLoaded: boolean;
    webgl2Supported: boolean;
    assetUrl: string;
    metricsCount: { total: number; frames: number; turns: number };
    lastTurn: TurnMetricsEvent | null;
  };
  setProvider: (id: VoiceProviderId) => Promise<void>;
  loadOnnxModel: (url?: string) => Promise<string>;
}

declare global {
  interface Window {
    __SPARKLIVE_APP__?: SparkLiveAppApi;
  }
}

const params = new URLSearchParams(window.location.search);
const metricsEnabledByQuery = params.get("metrics") === "1";
const providerOverride = params.get("provider")?.toLowerCase() as VoiceProviderId | undefined;
const lipsyncOverride = params.get("lipsync")?.toLowerCase();
const onnxModelUrl =
  params.get("onnx")?.trim() ||
  (import.meta.env.VITE_WAV2ARKIT_MODEL_URL as string | undefined)?.trim() ||
  "/api/assets/wav2arkit_cpu.onnx";

const appRoot = document.getElementById("app") as HTMLDivElement;
appRoot.innerHTML = `
  <div class="layout">
    <header class="topbar">
      <div class="brand">
        <span class="brand-dot" aria-hidden="true"></span>
        <div>
          <div class="brand-title">SparkLive · Juicer</div>
          <div class="brand-sub">3DGS FLAME Avatar · Cloud &amp; Browser Phase 1</div>
        </div>
      </div>
      <div class="pills">
        <span class="pill pill-state" id="pill-state" data-state="Idle">Idle</span>
        <span class="pill" id="pill-provider">Voice: mock</span>
        <span class="pill" id="pill-lipsync">Lip-Sync: dsp-fallback</span>
        <span class="pill" id="pill-fps">FPS: --</span>
        <span class="pill" id="pill-offset">Offset: 0.0 ms</span>
      </div>
    </header>

    <main class="stage-area">
      <div id="avatar-container" class="avatar-container"></div>
      <canvas id="fallback-canvas" class="fallback-canvas" aria-label="Avatar fallback stage"></canvas>

      <div id="status-banner" class="status-banner">
        <div id="status-text">Initializing Juicer stage...</div>
        <div id="progress-track" class="progress-track" hidden>
          <div id="progress-fill" class="progress-fill"></div>
        </div>
      </div>

      <aside id="metrics-panel" class="metrics-panel" ${metricsEnabledByQuery ? "" : "hidden"}>
        <div class="metrics-row"><span class="metrics-label">Provider</span><span class="metrics-val" id="m-provider">mock</span></div>
        <div class="metrics-row"><span class="metrics-label">Lip-Sync Engine</span><span class="metrics-val" id="m-engine">dsp-fallback</span></div>
        <div class="metrics-row"><span class="metrics-label">3DGS Loaded</span><span class="metrics-val" id="m-avatar">false</span></div>
        <div class="metrics-row"><span class="metrics-label">FPS / Frame</span><span class="metrics-val" id="m-fps">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Lip-Sync Offset</span><span class="metrics-val" id="m-offset">0.0 ms</span></div>
        <div class="metrics-row"><span class="metrics-label">Response Latency</span><span class="metrics-val" id="m-latency">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Last Barge-In</span><span class="metrics-val" id="m-bargein">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Recorded Rows</span><span class="metrics-val" id="m-rows">0</span></div>
      </aside>

      <div id="caption-box" class="caption-box" aria-live="polite"></div>
    </main>

    <footer class="dock">
      <form id="chat-form" class="input-row">
        <input
          id="text-input"
          class="text-input"
          type="text"
          placeholder="Ask Juicer in Polish or English... (Space to interrupt)"
          autocomplete="off"
        />
        <button type="submit" class="btn btn-primary" id="btn-send">Send</button>
        <button type="button" class="btn btn-danger" id="btn-interrupt">Interrupt</button>
      </form>
      <div class="toolbar-row">
        <select id="select-provider" class="btn btn-sm" aria-label="Voice provider">
          <option value="xai">Voice: xAI (Ara)</option>
          <option value="mock">Voice: Mock</option>
        </select>
        <button type="button" class="btn btn-sm" id="btn-mic">Mic Off</button>
        <button type="button" class="btn btn-sm" id="btn-prompt-pl">PL Prompt</button>
        <button type="button" class="btn btn-sm" id="btn-prompt-en">EN Prompt</button>
        <button type="button" class="btn btn-sm" id="btn-onnx">Load ONNX</button>
        <label class="toggle">
          <input type="checkbox" id="toggle-speech" />
          Web Speech
        </label>
        <label class="toggle">
          <input type="checkbox" id="toggle-metrics" ${metricsEnabledByQuery ? "checked" : ""} />
          Metrics
        </label>
        <button type="button" class="btn btn-sm" id="btn-export">Export JSONL</button>
      </div>
    </footer>
  </div>
`;

const pillState = document.getElementById("pill-state") as HTMLSpanElement;
const pillProvider = document.getElementById("pill-provider") as HTMLSpanElement;
const pillLipsync = document.getElementById("pill-lipsync") as HTMLSpanElement;
const pillFps = document.getElementById("pill-fps") as HTMLSpanElement;
const pillOffset = document.getElementById("pill-offset") as HTMLSpanElement;

const statusBanner = document.getElementById("status-banner") as HTMLDivElement;
const statusText = document.getElementById("status-text") as HTMLDivElement;
const progressTrack = document.getElementById("progress-track") as HTMLDivElement;
const progressFill = document.getElementById("progress-fill") as HTMLDivElement;
const captionBox = document.getElementById("caption-box") as HTMLDivElement;
const metricsPanel = document.getElementById("metrics-panel") as HTMLElement;

const mProvider = document.getElementById("m-provider") as HTMLSpanElement;
const mEngine = document.getElementById("m-engine") as HTMLSpanElement;
const mAvatar = document.getElementById("m-avatar") as HTMLSpanElement;
const mFps = document.getElementById("m-fps") as HTMLSpanElement;
const mOffset = document.getElementById("m-offset") as HTMLSpanElement;
const mLatency = document.getElementById("m-latency") as HTMLSpanElement;
const mBargeIn = document.getElementById("m-bargein") as HTMLSpanElement;
const mRows = document.getElementById("m-rows") as HTMLSpanElement;

const chatForm = document.getElementById("chat-form") as HTMLFormElement;
const textInput = document.getElementById("text-input") as HTMLInputElement;
const btnInterrupt = document.getElementById("btn-interrupt") as HTMLButtonElement;
const selectProvider = document.getElementById("select-provider") as HTMLSelectElement;
const btnMic = document.getElementById("btn-mic") as HTMLButtonElement;
const btnPromptPl = document.getElementById("btn-prompt-pl") as HTMLButtonElement;
const btnPromptEn = document.getElementById("btn-prompt-en") as HTMLButtonElement;
const btnOnnx = document.getElementById("btn-onnx") as HTMLButtonElement;
const toggleSpeech = document.getElementById("toggle-speech") as HTMLInputElement;
const toggleMetrics = document.getElementById("toggle-metrics") as HTMLInputElement;
const btnExport = document.getElementById("btn-export") as HTMLButtonElement;

const avatarContainer = document.getElementById("avatar-container") as HTMLDivElement;
const fallbackCanvas = document.getElementById("fallback-canvas") as HTMLCanvasElement;

const metrics = new MetricsRecorder(metricsEnabledByQuery);
let chatState: ChatState = "Idle";
let lastTurn: TurnMetricsEvent | null = null;
let lastHudUpdateMs = 0;
let liveAssistantEl: HTMLDivElement | null = null;

function setChatState(next: ChatState): void {
  chatState = next;
  pillState.textContent = next;
  pillState.dataset.state = next;
}

function appendCaption(role: "user" | "assistant", text: string): HTMLDivElement {
  const card = document.createElement("div");
  card.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;
  const label = document.createElement("div");
  label.className = "msg-role";
  label.textContent = role === "user" ? "You" : "Juicer";
  const body = document.createElement("div");
  body.textContent = text;
  card.appendChild(label);
  card.appendChild(body);
  captionBox.appendChild(card);

  while (captionBox.children.length > 5) {
    captionBox.firstElementChild?.remove();
  }
  captionBox.scrollTop = captionBox.scrollHeight;
  return card;
}

function updateBanner(text: string, progress: number | null = null): void {
  statusText.textContent = text;
  if (progress !== null && progress > 0 && progress < 1) {
    progressTrack.hidden = false;
    progressFill.style.width = `${Math.round(progress * 100)}%`;
  } else {
    progressTrack.hidden = true;
  }
  statusBanner.style.opacity = "1";
}

const lipSync = new Wav2ArkitLipSync((engine, msg) => {
  pillLipsync.textContent = `Lip-Sync: ${engine}`;
  mEngine.textContent = engine;
  updateBanner(msg);
});

const audio = new AudioPipeline(lipSync);

const providerCallbacks = {
  onStateChange: (state: ChatState) => setChatState(state),
  onUserTranscript: (text: string) => {
    liveAssistantEl = null;
    appendCaption("user", text);
  },
  onAssistantText: (text: string, isFinal: boolean) => {
    if (!liveAssistantEl) {
      liveAssistantEl = appendCaption("assistant", text);
    } else {
      const body = liveAssistantEl.lastElementChild;
      if (body) body.textContent = text;
      captionBox.scrollTop = captionBox.scrollHeight;
    }
    if (isFinal) {
      liveAssistantEl = null;
    }
  },
  onTurnComplete: (turn: TurnMetricsEvent) => {
    lastTurn = turn;
    metrics.recordTurn(turn);
    if (turn.responseLatencyMs !== null) {
      mLatency.textContent = `${turn.responseLatencyMs.toFixed(1)} ms`;
    }
    if (turn.bargeInMs !== null) {
      mBargeIn.textContent = `${turn.bargeInMs.toFixed(2)} ms`;
    }
    mRows.textContent = String(metrics.count().total);
  },
  onStatus: (msg: string) => {
    updateBanner(msg);
  },
  onError: (msg: string) => {
    updateBanner(`Error: ${msg}`);
  },
};

let activeProvider: VoiceProvider = new MockVoiceProvider(audio, lipSync, providerCallbacks);

async function setProvider(id: VoiceProviderId): Promise<void> {
  activeProvider.disconnect();
  if (id === "xai") {
    const preferProxy = params.get("xaiMode") === "proxy";
    activeProvider = new XaiRealtimeVoiceProvider(audio, lipSync, providerCallbacks, preferProxy);
  } else {
    activeProvider = new MockVoiceProvider(audio, lipSync, providerCallbacks);
  }
  activeProvider.setSpeechApiEnabled(toggleSpeech.checked);
  pillProvider.textContent = `Voice: ${activeProvider.id}`;
  mProvider.textContent = activeProvider.id;
  selectProvider.value = activeProvider.id;
  try {
    await activeProvider.connect();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    updateBanner(`Error: ${msg}`);
  }
}

const stage = new AvatarStage(avatarContainer, fallbackCanvas, lipSync, {
  getChatState: () => chatState,
  getClockSec: () => audio.getClockSec(),
  onStatusChange: (status) => {
    mAvatar.textContent = String(status.avatarLoaded);
    updateBanner(status.message, status.mode === "loading" ? status.progress : null);
  },
  onFrame: (stats) => {
    metrics.recordFrame(stats);

    const now = performance.now();
    if (now - lastHudUpdateMs >= 160) {
      lastHudUpdateMs = now;
      pillFps.textContent = `FPS: ${stats.fps.toFixed(0)}`;
      pillOffset.textContent = `Offset: ${stats.lipsyncOffsetMs.toFixed(1)} ms`;
      pillLipsync.textContent = `Lip-Sync: ${stats.lipsyncEngine}`;

      mFps.textContent = `${stats.fps.toFixed(1)} / ${stats.frameMs.toFixed(1)} ms`;
      mOffset.textContent = `${stats.lipsyncOffsetMs.toFixed(1)} ms`;
      mEngine.textContent = stats.lipsyncEngine;
      mAvatar.textContent = String(stats.avatarLoaded);
      mRows.textContent = String(metrics.count().total);
    }
  },
});

async function detectHealth(): Promise<HealthResponse | null> {
  try {
    const resp = await fetch("/api/health", { cache: "no-store" });
    const ct = resp.headers.get("Content-Type") ?? "";
    if (!resp.ok || !ct.includes("application/json")) return null;
    return (await resp.json()) as HealthResponse;
  } catch {
    return null;
  }
}

async function triggerUserTurn(text: string): Promise<void> {
  audio.ensureContext();
  await activeProvider.sendText(text);
}

function triggerBargeIn(): number {
  audio.ensureContext();
  const ms = activeProvider.interrupt();
  mBargeIn.textContent = `${ms.toFixed(2)} ms`;
  return ms;
}

// UI Bindings
chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  textInput.value = "";
  void triggerUserTurn(text);
});

btnInterrupt.addEventListener("click", () => {
  triggerBargeIn();
});

selectProvider.addEventListener("change", () => {
  const next = selectProvider.value === "xai" ? "xai" : "mock";
  void setProvider(next);
});

btnMic.addEventListener("click", async () => {
  audio.ensureContext();
  if (activeProvider.isMicActive()) {
    activeProvider.stopMic();
    btnMic.textContent = "Mic Off";
    btnMic.classList.remove("btn-active");
  } else {
    try {
      await activeProvider.startMic();
      btnMic.textContent = "Mic On";
      btnMic.classList.add("btn-active");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      updateBanner(`Mic error: ${msg}`);
    }
  }
});

btnPromptPl.addEventListener("click", () => {
  void triggerUserTurn("Cześć Juicer! Jak się dzisiaj masz?");
});

btnPromptEn.addEventListener("click", () => {
  void triggerUserTurn("Hey Juicer, give me a quick status check on lip-sync and latency.");
});

btnOnnx.addEventListener("click", async () => {
  btnOnnx.disabled = true;
  btnOnnx.textContent = "Loading...";
  const engine = await lipSync.loadOnnxModel(onnxModelUrl);
  btnOnnx.textContent = engine === "dsp-fallback" ? "Load ONNX" : engine;
  btnOnnx.disabled = false;
});

toggleSpeech.addEventListener("change", () => {
  activeProvider.setSpeechApiEnabled(toggleSpeech.checked);
});

toggleMetrics.addEventListener("change", () => {
  metrics.enabled = toggleMetrics.checked;
  metricsPanel.hidden = !toggleMetrics.checked;
});

btnExport.addEventListener("click", () => {
  metrics.downloadJsonl();
});

window.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  const activeTag = document.activeElement?.tagName;
  if (activeTag === "INPUT" || activeTag === "TEXTAREA") return;
  event.preventDefault();
  triggerBargeIn();
});

// Expose deterministic automation hooks for Playwright benchmarking.
window.__SPARKLIVE_APP__ = {
  triggerUserTurn,
  triggerBargeIn,
  getRawJsonl: () => metrics.toJsonl(),
  getStatus: () => {
    const s = stage.getStatus();
    return {
      provider: activeProvider.id,
      chatState,
      lipsyncEngine: lipSync.getEngine(),
      avatarLoaded: s.avatarLoaded,
      webgl2Supported: s.webgl2Supported,
      assetUrl: s.assetUrl,
      metricsCount: metrics.count(),
      lastTurn,
    };
  },
  setProvider,
  loadOnnxModel: (url?: string) => lipSync.loadOnnxModel(url ?? onnxModelUrl),
};

// Bootstrap
async function bootstrap(): Promise<void> {
  const health = await detectHealth();
  let chosenProvider: VoiceProviderId = "mock";
  if (providerOverride === "mock" || providerOverride === "xai") {
    chosenProvider = providerOverride;
  } else if (health?.hasXaiKey) {
    chosenProvider = "xai";
  }

  await setProvider(chosenProvider);
  await stage.init();

  // Only auto-fetch the ~400 MB ONNX model when explicitly requested via ?lipsync=onnx or ?onnx=.
  if (lipsyncOverride === "onnx" || params.has("onnx")) {
    void lipSync.loadOnnxModel(onnxModelUrl);
  }
}

void bootstrap();

window.addEventListener("beforeunload", () => {
  activeProvider.disconnect();
  stage.dispose();
  audio.dispose();
});
