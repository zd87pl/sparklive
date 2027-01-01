// SPDX-License-Identifier: Apache-2.0
// SparkLive Cloud & Browser Avatar (Juicer) entrypoint.
//
// Phase 1.1:
//   - Starts DISCONNECTED ($0 idle cost) with prominent Talk button + Push-to-Talk mode toggle.
//   - Auto-disconnects on 60 s silence (?idleTimeoutSec=), 10 min hard limit (?maxSessionSec=),
//     document visibilitychange -> "hidden", pagehide, and beforeunload.
//   - Lazy-loads quantized /api/assets/wav2arkit_q4.onnx in background AFTER stage init
//     with Cache API persistence ("sparklive-models-v1") and weak-device DSP guard.
//   - Honest FPS, honest barge-in (onset -> output RMS < 0.003), honest response latency,
//     A/V cross-correlation playTestAudio(url), and mobile Export/Copy Metrics JSON buttons.

import { AvatarStage } from "./avatar/stage";
import {
  Wav2ArkitLipSync,
  resolveOnnxModelUrl,
  shouldAutoLoadOnnx,
} from "./lipsync/wav2arkit";
import {
  MetricsRecorder,
  computeAvCrossCorrelation,
  type AvCrossCorrelation,
  type AvSample,
  type ChatState,
  type MetricsSummary,
} from "./metrics";
import { AudioPipeline, LIPSYNC_SAMPLE_RATE } from "./voice/audioPipeline";
import { MockVoiceProvider } from "./voice/mockProvider";
import type {
  ConnectionState,
  TurnMetricsEvent,
  VoiceProvider,
  VoiceProviderId,
} from "./voice/types";
import { XaiRealtimeVoiceProvider } from "./voice/xaiProvider";

interface HealthResponse {
  ok: boolean;
  voiceProvider: VoiceProviderId;
  hasXaiKey: boolean;
  hasAvatarBucket?: boolean;
  model?: string;
  fallbackModels?: string[];
}

interface PlayTestAudioResult {
  sampleCount: number;
  durationMs: number;
  crossCorrelation: AvCrossCorrelation;
  samples: AvSample[];
}

interface SparkLiveAppApi {
  connect: () => Promise<void>;
  disconnect: (reason?: string) => void;
  triggerUserTurn: (text: string) => Promise<void>;
  sendAudioTurn: (pcm16kBase64: string, sampleRate?: number) => Promise<void>;
  playTestAudio: (url: string) => Promise<PlayTestAudioResult>;
  triggerBargeIn: (userSpeechOnsetMs?: number) => Promise<number | null>;
  getRawJsonl: () => string;
  getMetricsReport: () => string;
  getMetricsSummary: () => MetricsSummary;
  getStatus: () => {
    provider: VoiceProviderId;
    connected: boolean;
    connectionState: ConnectionState;
    sessionElapsedSec: number;
    idleTimeoutSec: number;
    maxSessionSec: number;
    chatState: ChatState;
    lipsyncEngine: string;
    lastInferenceMs: number;
    modelCacheHit: boolean;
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

function parsePositiveParam(params: URLSearchParams, name: string, fallback: number): number {
  const raw = params.get(name);
  if (!raw) return fallback;
  const parsed = Number.parseFloat(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function formatTimer(sec: number): string {
  const clamped = Math.max(0, Math.floor(sec));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

const params = new URLSearchParams(window.location.search);
const metricsEnabledByQuery = params.get("metrics") === "1";
const providerOverride = params.get("provider")?.toLowerCase() as VoiceProviderId | undefined;
const idleTimeoutSec = parsePositiveParam(params, "idleTimeoutSec", 60);
const maxSessionSec = parsePositiveParam(params, "maxSessionSec", 600);
const onnxModelUrl = resolveOnnxModelUrl();

const appRoot = document.getElementById("app") as HTMLDivElement;
appRoot.innerHTML = `
  <div class="layout">
    <header class="topbar">
      <div class="brand">
        <span class="brand-dot" aria-hidden="true"></span>
        <div>
          <div class="brand-title">SparkLive · Juicer</div>
          <div class="brand-sub">3DGS FLAME Avatar · Phase 1.1</div>
        </div>
      </div>
      <div class="pills">
        <span class="pill pill-conn" id="pill-conn" data-conn="disconnected">Disconnected · 00:00</span>
        <span class="pill pill-state" id="pill-state" data-state="Idle">Idle</span>
        <span class="pill" id="pill-provider">Voice: mock</span>
        <span class="pill" id="pill-lipsync">Lip-Sync: dsp-fallback</span>
        <span class="pill" id="pill-fps">FPS: --</span>
        <span class="pill" id="pill-offset">Jitter: 0.0 ms</span>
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
        <div class="metrics-row"><span class="metrics-label">Connection</span><span class="metrics-val" id="m-conn">disconnected</span></div>
        <div class="metrics-row"><span class="metrics-label">Provider</span><span class="metrics-val" id="m-provider">mock</span></div>
        <div class="metrics-row"><span class="metrics-label">Lip-Sync Engine</span><span class="metrics-val" id="m-engine">dsp-fallback</span></div>
        <div class="metrics-row"><span class="metrics-label">Inference</span><span class="metrics-val" id="m-infer">--</span></div>
        <div class="metrics-row"><span class="metrics-label">3DGS Loaded</span><span class="metrics-val" id="m-avatar">false</span></div>
        <div class="metrics-row"><span class="metrics-label">FPS / Frame</span><span class="metrics-val" id="m-fps">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Sched. Jitter</span><span class="metrics-val" id="m-offset">0.0 ms</span></div>
        <div class="metrics-row"><span class="metrics-label">A/V Offset</span><span class="metrics-val" id="m-av-offset">not measured</span></div>
        <div class="metrics-row"><span class="metrics-label">Response Latency</span><span class="metrics-val" id="m-latency">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Last Barge-In</span><span class="metrics-val" id="m-bargein">--</span></div>
        <div class="metrics-row"><span class="metrics-label">Recorded Rows</span><span class="metrics-val" id="m-rows">0</span></div>
        <div class="metrics-actions">
          <button type="button" class="btn btn-sm" id="btn-export-json">Export Metrics JSON</button>
          <button type="button" class="btn btn-sm" id="btn-copy-json">Copy JSON</button>
        </div>
      </aside>

      <div id="caption-box" class="caption-box" aria-live="polite"></div>
    </main>

    <footer class="dock">
      <div class="talk-row">
        <button type="button" class="btn btn-talk" id="btn-talk">Talk</button>
        <button type="button" class="btn btn-ptt" id="btn-ptt" hidden>Hold to Talk</button>
        <label class="toggle">
          <input type="checkbox" id="toggle-ptt" />
          Push-to-Talk
        </label>
        <button type="button" class="btn btn-danger" id="btn-interrupt">Interrupt</button>
      </div>
      <form id="chat-form" class="input-row">
        <input
          id="text-input"
          class="text-input"
          type="text"
          placeholder="Ask Juicer in Polish or English... (Space to interrupt)"
          autocomplete="off"
        />
        <button type="submit" class="btn btn-primary" id="btn-send">Send</button>
      </form>
      <div class="toolbar-row">
        <select id="select-provider" class="btn btn-sm" aria-label="Voice provider">
          <option value="xai">Voice: xAI (Ara)</option>
          <option value="mock">Voice: Mock</option>
        </select>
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

const pillConn = document.getElementById("pill-conn") as HTMLSpanElement;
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

const mConn = document.getElementById("m-conn") as HTMLSpanElement;
const mProvider = document.getElementById("m-provider") as HTMLSpanElement;
const mEngine = document.getElementById("m-engine") as HTMLSpanElement;
const mInfer = document.getElementById("m-infer") as HTMLSpanElement;
const mAvatar = document.getElementById("m-avatar") as HTMLSpanElement;
const mFps = document.getElementById("m-fps") as HTMLSpanElement;
const mOffset = document.getElementById("m-offset") as HTMLSpanElement;
const mAvOffset = document.getElementById("m-av-offset") as HTMLSpanElement;
const mLatency = document.getElementById("m-latency") as HTMLSpanElement;
const mBargeIn = document.getElementById("m-bargein") as HTMLSpanElement;
const mRows = document.getElementById("m-rows") as HTMLSpanElement;
const btnExportJson = document.getElementById("btn-export-json") as HTMLButtonElement;
const btnCopyJson = document.getElementById("btn-copy-json") as HTMLButtonElement;

const btnTalk = document.getElementById("btn-talk") as HTMLButtonElement;
const btnPtt = document.getElementById("btn-ptt") as HTMLButtonElement;
const togglePtt = document.getElementById("toggle-ptt") as HTMLInputElement;
const btnInterrupt = document.getElementById("btn-interrupt") as HTMLButtonElement;

const chatForm = document.getElementById("chat-form") as HTMLFormElement;
const textInput = document.getElementById("text-input") as HTMLInputElement;
const selectProvider = document.getElementById("select-provider") as HTMLSelectElement;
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
let connectionState: ConnectionState = "disconnected";
let lastTurn: TurnMetricsEvent | null = null;
let lastHudUpdateMs = 0;
let liveAssistantEl: HTMLDivElement | null = null;

function setChatState(next: ChatState): void {
  chatState = next;
  pillState.textContent = next;
  pillState.dataset.state = next;
}

function updateConnectionUi(state: ConnectionState): void {
  connectionState = state;
  pillConn.dataset.conn = state;
  mConn.textContent = state;
  if (state === "connected") {
    btnTalk.textContent = "End Call";
    btnTalk.classList.add("btn-active");
    btnTalk.disabled = false;
  } else if (state === "connecting") {
    btnTalk.textContent = "Connecting...";
    btnTalk.classList.remove("btn-active");
    btnTalk.disabled = true;
  } else {
    btnTalk.textContent = "Talk";
    btnTalk.classList.remove("btn-active");
    btnTalk.disabled = false;
  }
  refreshSessionTimerPill();
}

function refreshSessionTimerPill(): void {
  const elapsed = activeProvider.getSessionElapsedSec();
  if (connectionState === "connected") {
    pillConn.textContent = `Live · ${formatTimer(elapsed)} / ${formatTimer(maxSessionSec)}`;
  } else if (connectionState === "connecting") {
    pillConn.textContent = "Connecting...";
  } else {
    pillConn.textContent = "Disconnected · 00:00";
  }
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
  if (engine !== "dsp-fallback") {
    btnOnnx.textContent = engine;
  }
  updateBanner(msg);
});

const audio = new AudioPipeline(lipSync);

const providerCallbacks = {
  onStateChange: (state: ChatState) => setChatState(state),
  onConnectionChange: (state: ConnectionState) => updateConnectionUi(state),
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
      mBargeIn.textContent = `${turn.bargeInMs.toFixed(1)} ms`;
    } else if (turn.interrupted && turn.bargeInMethod) {
      mBargeIn.textContent = turn.bargeInMethod;
    }
    mRows.textContent = String(metrics.count().total);
  },
  onStatus: (msg: string) => updateBanner(msg),
  onError: (msg: string) => updateBanner(`Error: ${msg}`),
};

function createProvider(id: VoiceProviderId): VoiceProvider {
  const instance =
    id === "xai"
      ? new XaiRealtimeVoiceProvider(audio, lipSync, providerCallbacks, params.get("xaiMode") === "proxy")
      : new MockVoiceProvider(audio, lipSync, providerCallbacks);
  instance.setTimeouts({ idleTimeoutSec, maxSessionSec });
  instance.setSpeechApiEnabled(toggleSpeech.checked);
  instance.setPushToTalkMode(togglePtt.checked);
  return instance;
}

let activeProvider: VoiceProvider = createProvider("mock");

async function setProvider(id: VoiceProviderId): Promise<void> {
  if (activeProvider.isConnected()) {
    activeProvider.disconnect("Switched voice provider");
  }
  activeProvider = createProvider(id);
  pillProvider.textContent = `Voice: ${activeProvider.id}`;
  mProvider.textContent = activeProvider.id;
  selectProvider.value = activeProvider.id;
  updateConnectionUi("disconnected");
  updateBanner(
    id === "xai"
      ? "Disconnected ($0 idle). Click Talk to connect to Grok Voice."
      : "Disconnected. Click Talk to start local mock voice."
  );
}

async function connectActiveProvider(): Promise<void> {
  audio.ensureContext();
  await activeProvider.connect();
}

function disconnectActiveProvider(reason = "Disconnected ($0 idle)"): void {
  activeProvider.disconnect(reason);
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
      pillOffset.textContent = `Jitter: ${stats.schedulerJitterMs.toFixed(1)} ms`;
      pillLipsync.textContent = `Lip-Sync: ${stats.lipsyncEngine}`;

      mFps.textContent = `${stats.fps.toFixed(1)} / ${stats.frameMs.toFixed(1)} ms`;
      mOffset.textContent = `${stats.schedulerJitterMs.toFixed(1)} ms`;
      mInfer.textContent = stats.lastInferenceMs > 0 ? `${stats.lastInferenceMs.toFixed(1)} ms` : "--";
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
  if (!activeProvider.isConnected()) {
    await activeProvider.connect();
  }
  await activeProvider.sendText(text);
}

async function sendAudioTurn(pcm16kBase64: string, sampleRate = LIPSYNC_SAMPLE_RATE): Promise<void> {
  audio.ensureContext();
  if (!activeProvider.isConnected()) {
    await activeProvider.connect();
  }
  await activeProvider.sendAudioTurn(pcm16kBase64, sampleRate);
}

async function triggerBargeIn(userSpeechOnsetMs?: number): Promise<number | null> {
  audio.ensureContext();
  const ms = await activeProvider.interrupt(userSpeechOnsetMs);
  if (ms !== null) {
    mBargeIn.textContent = `${ms.toFixed(1)} ms`;
  }
  return ms;
}

/**
 * Play a WAV/audio URL through AudioPipeline + Wav2ArkitLipSync and record 60 Hz
 * { tMs, audioRms, jawOpen, mouthClose, mouthFunnel, mouthPucker, mouthSmile, mouthRollLower }
 * samples for real A/V cross-correlation.
 */
async function playTestAudio(url: string): Promise<PlayTestAudioResult> {
  audio.ensureContext();
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading test audio ${url}`);
  }
  const buf = await resp.arrayBuffer();
  const pcm16k = await audio.decodeAndResampleTo16k(buf);
  const durationMs = Math.round((pcm16k.length / LIPSYNC_SAMPLE_RATE) * 1000);

  const chunkSamples = Math.floor(LIPSYNC_SAMPLE_RATE * 0.2);
  let firstStartSec = audio.getClockSec();
  for (let i = 0; i < pcm16k.length; i += chunkSamples) {
    const startSec = audio.enqueuePcm16k(
      pcm16k.subarray(i, Math.min(pcm16k.length, i + chunkSamples))
    );
    if (i === 0) firstStartSec = startSec;
  }

  const audioSource: "analyser-rms" | "scheduled-pcm" = audio.isOutputContextRunning()
    ? "analyser-rms"
    : "scheduled-pcm";
  const samples: AvSample[] = [];
  const tStartMs = performance.now();
  const endWaitMs = durationMs + 240;

  await new Promise<void>((resolve) => {
    const intervalId = window.setInterval(() => {
      const elapsedMs = performance.now() - tStartMs;
      let audioRms = 0;
      if (audioSource === "analyser-rms") {
        audioRms = audio.getOutputRms();
      } else {
        const relSec = audio.getClockSec() - firstStartSec;
        const center = Math.floor(relSec * LIPSYNC_SAMPLE_RATE);
        const halfWin = 256;
        let sumSq = 0;
        let count = 0;
        for (let idx = Math.max(0, center - halfWin); idx < Math.min(pcm16k.length, center + halfWin); idx++) {
          sumSq += pcm16k[idx] * pcm16k[idx];
          count++;
        }
        audioRms = count > 0 ? Math.sqrt(sumSq / count) : 0;
      }

      const expr = stage.getLatestExpressions();
      samples.push({
        tMs: Number(elapsedMs.toFixed(2)),
        audioRms: Number(audioRms.toFixed(5)),
        jawOpen: Number((expr.jawOpen ?? 0).toFixed(4)),
        mouthClose: Number((expr.mouthClose ?? 0).toFixed(4)),
        mouthFunnel: Number((expr.mouthFunnel ?? 0).toFixed(4)),
        mouthPucker: Number((expr.mouthPucker ?? 0).toFixed(4)),
        mouthSmile: Number((0.5 * ((expr.mouthSmileLeft ?? 0) + (expr.mouthSmileRight ?? 0))).toFixed(4)),
        mouthRollLower: Number((expr.mouthRollLower ?? 0).toFixed(4)),
      });

      if (elapsedMs >= endWaitMs) {
        window.clearInterval(intervalId);
        resolve();
      }
    }, 1000 / 60);
  });

  const crossCorrelation = computeAvCrossCorrelation(samples, audioSource);
  metrics.recordAvRun(samples, crossCorrelation);
  if (crossCorrelation.bestLagMs !== null) {
    mAvOffset.textContent = `${crossCorrelation.bestLagMs.toFixed(1)} ms (r=${crossCorrelation.maxCorr?.toFixed(2)})`;
  }

  return {
    sampleCount: samples.length,
    durationMs,
    crossCorrelation,
    samples,
  };
}

function getStatusSnapshot() {
  const s = stage.getStatus();
  return {
    provider: activeProvider.id,
    connected: activeProvider.isConnected(),
    connectionState,
    sessionElapsedSec: Number(activeProvider.getSessionElapsedSec().toFixed(1)),
    idleTimeoutSec,
    maxSessionSec,
    chatState,
    lipsyncEngine: lipSync.getEngine(),
    lastInferenceMs: lipSync.getLastInferenceMs(),
    modelCacheHit: lipSync.wasCacheHit(),
    avatarLoaded: s.avatarLoaded,
    webgl2Supported: s.webgl2Supported,
    assetUrl: s.assetUrl,
    metricsCount: metrics.count(),
    lastTurn,
  };
}

function getMetricsReportString(): string {
  return metrics.toJsonReport({ status: getStatusSnapshot() });
}

// Session timer display tick (1 Hz)
window.setInterval(() => {
  refreshSessionTimerPill();
}, 1000);

// UI Bindings
btnTalk.addEventListener("click", async () => {
  if (activeProvider.isConnected()) {
    disconnectActiveProvider("Ended call ($0 idle).");
    return;
  }
  try {
    await connectActiveProvider();
    if (!togglePtt.checked) {
      await activeProvider.startMic();
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    updateBanner(`Connect error: ${msg}`);
  }
});

togglePtt.addEventListener("change", () => {
  const pttOn = togglePtt.checked;
  activeProvider.setPushToTalkMode(pttOn);
  btnPtt.hidden = !pttOn;
  if (pttOn && activeProvider.isMicActive()) {
    activeProvider.stopMic();
  }
});

const startPttHold = async (event: Event) => {
  event.preventDefault();
  btnPtt.classList.add("btn-active");
  try {
    audio.ensureContext();
    if (!activeProvider.isConnected()) {
      await activeProvider.connect();
    }
    await activeProvider.startMic();
  } catch (err) {
    btnPtt.classList.remove("btn-active");
    const msg = err instanceof Error ? err.message : String(err);
    updateBanner(`Mic error: ${msg}`);
  }
};

const endPttHold = () => {
  if (!btnPtt.classList.contains("btn-active")) return;
  btnPtt.classList.remove("btn-active");
  activeProvider.commitPushToTalk();
};

btnPtt.addEventListener("pointerdown", startPttHold);
btnPtt.addEventListener("pointerup", endPttHold);
btnPtt.addEventListener("pointercancel", endPttHold);
btnPtt.addEventListener("pointerleave", endPttHold);

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  textInput.value = "";
  void triggerUserTurn(text);
});

btnInterrupt.addEventListener("click", () => {
  void triggerBargeIn();
});

selectProvider.addEventListener("change", () => {
  const next = selectProvider.value === "xai" ? "xai" : "mock";
  void setProvider(next);
});

btnPromptPl.addEventListener("click", () => {
  void triggerUserTurn("Cześć Juicer! Jak się dzisiaj masz?");
});

btnPromptEn.addEventListener("click", () => {
  void triggerUserTurn("Hey Juicer, give me a quick status check on lip-sync and latency?");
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

btnExportJson.addEventListener("click", () => {
  metrics.downloadJson({ status: getStatusSnapshot() });
});

btnCopyJson.addEventListener("click", async () => {
  const payload = getMetricsReportString();
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(payload);
    } else {
      const ta = document.createElement("textarea");
      ta.value = payload;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    const prev = btnCopyJson.textContent;
    btnCopyJson.textContent = "Copied!";
    window.setTimeout(() => {
      btnCopyJson.textContent = prev || "Copy JSON";
    }, 1400);
  } catch {
    updateBanner("Unable to copy JSON — use Export Metrics JSON instead.");
  }
});

window.addEventListener("keydown", (event) => {
  if (event.code !== "Space") return;
  const activeTag = document.activeElement?.tagName;
  if (activeTag === "INPUT" || activeTag === "TEXTAREA") return;
  event.preventDefault();
  void triggerBargeIn();
});

// Cost guards: disconnect immediately on hidden tab, pagehide, and beforeunload.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden" && activeProvider.isConnected()) {
    disconnectActiveProvider("Disconnected when tab became hidden ($0 idle).");
  }
});

window.addEventListener("pagehide", () => {
  if (activeProvider.isConnected()) {
    disconnectActiveProvider("Disconnected on pagehide.");
  }
});

window.addEventListener("beforeunload", () => {
  activeProvider.disconnect("Disconnected on unload.");
  stage.dispose();
  audio.dispose();
});

// Expose deterministic automation hooks for Playwright benchmarking.
window.__SPARKLIVE_APP__ = {
  connect: connectActiveProvider,
  disconnect: disconnectActiveProvider,
  triggerUserTurn,
  sendAudioTurn,
  playTestAudio,
  triggerBargeIn,
  getRawJsonl: () => metrics.toJsonl(),
  getMetricsReport: getMetricsReportString,
  getMetricsSummary: () => metrics.summarize(),
  getStatus: getStatusSnapshot,
  setProvider,
  loadOnnxModel: (url?: string) => lipSync.loadOnnxModel(url ?? onnxModelUrl),
};

// Bootstrap: initialize stage FIRST (non-blocking), keep voice DISCONNECTED ($0 idle),
// then lazy-load wav2arkit_q4.onnx in the background (unless weak device or ?lipsync=dsp).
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

  if (shouldAutoLoadOnnx()) {
    window.setTimeout(() => {
      void lipSync.loadOnnxModel(onnxModelUrl);
    }, 300);
  }
}

void bootstrap();
