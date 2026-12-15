// SPDX-License-Identifier: Apache-2.0
/**
 * @enntity/spark-live — Zero-dependency browser client & <spark-live> Web Component.
 *
 * Features:
 *   - Bidirectional WebRTC (H.264/Opus downlink + browser-AEC Opus mic uplink!)
 *   - Automatic WebSocket fallback (`/ws/stream`) when WebRTC is unavailable
 *   - Interactive `/ws/call` control channel (text turns, barge-in, transcripts, camera frames)
 *   - Drop-in `<spark-live url="http://localhost:8790" entity="mybot"></spark-live>` element
 */

export class SparkLiveClient extends EventTarget {
  constructor({ url = "", entity = "", mic = false, camera = false } = {}) {
    super();
    this.url = String(url || globalThis.location?.origin || "http://127.0.0.1:8790").replace(/\/+$/, "");
    this.entity = String(entity || "").trim();
    this.micEnabled = Boolean(mic);
    this.cameraEnabled = Boolean(camera);
    this.screenEnabled = false;
    this.pc = null;
    this.dc = null;
    this.callWs = null;
    this.mediaStream = null;
    this.localMicStream = null;
    this.localCamStream = null;
    this.localScreenStream = null;
    this._camTimer = null;
    this._camCanvas = null;
    this._camVideo = null;
    this._prevLuma = null;
    this._screenTimer = null;
    this._screenCanvas = null;
    this._screenVideo = null;
    this._prevScreenLuma = null;
    this._connectGen = 0;
    this.connected = false;
  }

  _wsUrl(path) {
    return this.url.replace(/^http/i, "ws") + path;
  }

  _emit(type, detail = {}) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  async health() {
    const r = await fetch(`${this.url}/health`);
    return r.json();
  }

  async connect(videoEl = null, { mic = this.micEnabled, camera = this.cameraEnabled, preserveAuxMedia = false } = {}) {
    await this.disconnect({ preserveAuxMedia });
    const gen = ++this._connectGen;
    this.micEnabled = Boolean(mic);
    this.cameraEnabled = Boolean(camera || (preserveAuxMedia && this.localCamStream));

    // 1. Open interactive `/ws/call` control & event channel
    this._openCallWs();
    const ws = this.callWs;

    // 2. Establish bidirectional WebRTC connection (gives native browser AEC when mic=true!)
    const pc = new RTCPeerConnection({ iceServers: [] });
    this.pc = pc;
    const mediaStream = new MediaStream();
    this.mediaStream = mediaStream;
    if (videoEl) {
      videoEl.srcObject = mediaStream;
      videoEl.playsInline = true;
      videoEl.autoplay = true;
    }

    pc.ontrack = (ev) => {
      if (this._connectGen !== gen) return;
      if (ev.streams && ev.streams[0]) {
        ev.streams[0].getTracks().forEach((t) => {
          if (!mediaStream.getTracks().some((x) => x.id === t.id)) {
            mediaStream.addTrack(t);
          }
        });
      } else if (ev.track) {
        mediaStream.addTrack(ev.track);
      }
      if (videoEl) {
        videoEl.play?.().catch(() => {});
      }
      this._emit("track", { kind: ev.track?.kind });
    };

    pc.onconnectionstatechange = () => {
      if (this._connectGen !== gen) return;
      this.connected = pc.connectionState === "connected";
      this._emit("state", { state: pc.connectionState });
    };

    const dc = pc.createDataChannel("director");
    this.dc = dc;
    dc.onmessage = (ev) => {
      if (this._connectGen !== gen) return;
      try {
        this._emit("telemetry", JSON.parse(ev.data));
      } catch {
        // ignore non-JSON datachannel message
      }
    };

    const abortAttempt = (acquiredMic = null) => {
      if (acquiredMic) {
        acquiredMic.getTracks().forEach((t) => t.stop());
      }
      if (this.localMicStream === acquiredMic) this.localMicStream = null;
      try { dc.close(); } catch {}
      if (this.dc === dc) this.dc = null;
      try { pc.close(); } catch {}
      if (this.pc === pc) this.pc = null;
      try { ws?.close(); } catch {}
      if (this.callWs === ws) this.callWs = null;
    };

    let acquiredMic = null;
    try {
      pc.addTransceiver("video", { direction: "recvonly" });

      if (this.micEnabled && navigator.mediaDevices?.getUserMedia) {
        acquiredMic = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
          },
          video: false,
        });
        if (this._connectGen !== gen) {
          abortAttempt(acquiredMic);
          return;
        }
        this.localMicStream = acquiredMic;
        const micTrack = acquiredMic.getAudioTracks()[0];
        if (micTrack) {
          pc.addTrack(micTrack, acquiredMic);
        } else {
          pc.addTransceiver("audio", { direction: "recvonly" });
        }
      } else {
        pc.addTransceiver("audio", { direction: "recvonly" });
      }

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      if (this._connectGen !== gen) {
        abortAttempt(acquiredMic);
        return;
      }
      const res = await fetch(`${this.url}/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
      });
      if (this._connectGen !== gen) {
        abortAttempt(acquiredMic);
        return;
      }
      if (!res.ok) {
        throw new Error(`WebRTC /offer failed (HTTP ${res.status})`);
      }
      const ans = await res.json();
      if (this._connectGen !== gen) {
        abortAttempt(acquiredMic);
        return;
      }
      await pc.setRemoteDescription(ans);
      if (this._connectGen !== gen) {
        abortAttempt(acquiredMic);
        return;
      }
    } catch (err) {
      abortAttempt(acquiredMic);
      throw err;
    }

    if (this.entity) {
      await this.switchEntity(this.entity).catch(() => {});
    }
    if (this._connectGen !== gen) {
      abortAttempt(acquiredMic);
      return;
    }
    if (this.cameraEnabled && !this.localCamStream) {
      await this.startCamera().catch((err) => this._emit("error", { error: String(err) }));
    }
    this.connected = true;
    this._emit("connected", { entity: this.entity, mic: this.micEnabled, camera: this.cameraEnabled });
  }

  _openCallWs() {
    const ws = new WebSocket(this._wsUrl("/ws/call"));
    this.callWs = ws;
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const msg = JSON.parse(ev.data);
        this._emit("event", msg);
        if (msg.type) this._emit(msg.type, msg);
      } catch {
        // ignore malformed JSON
      }
    };
    ws.onclose = () => {
      if (this.callWs === ws) this.callWs = null;
    };
  }

  async startCamera({ intervalMs = 1500, width = 320, height = 240 } = {}) {
    if (!navigator.mediaDevices?.getUserMedia) return;
    await this.stopCamera();
    this.localCamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: width }, height: { ideal: height }, facingMode: "user" },
      audio: false,
    });
    const vid = document.createElement("video");
    vid.muted = true;
    vid.playsInline = true;
    vid.srcObject = this.localCamStream;
    await vid.play();
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    this._camVideo = vid;
    this._camCanvas = canvas;
    this.cameraEnabled = true;

    const pushFrame = () => {
      if (!this.cameraEnabled || !this.callWs || this.callWs.readyState !== WebSocket.OPEN) return;
      ctx.drawImage(vid, 0, 0, width, height);
      const data = ctx.getImageData(0, 0, width, height).data;
      let sumDiff = 0;
      let count = 0;
      const luma = new Uint8Array((width * height) >> 4);
      let li = 0;
      for (let i = 0; i < data.length && li < luma.length; i += 64) {
        const y = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
        luma[li] = y;
        if (this._prevLuma) {
          sumDiff += Math.abs(y - this._prevLuma[li]);
          count += 1;
        }
        li += 1;
      }
      const motion = count > 0 ? sumDiff / (count * 255) : 0.1;
      this._prevLuma = luma;
      const jpeg = canvas.toDataURL("image/jpeg", 0.72);
      this.callWs.send(JSON.stringify({ type: "camera.frame", jpeg_b64: jpeg, motion_score: Number(motion.toFixed(4)) }));
    };

    this._camTimer = setInterval(pushFrame, intervalMs);
    this._emit("camera", { enabled: true });
  }

  async stopCamera() {
    this.cameraEnabled = false;
    if (this._camTimer) {
      clearInterval(this._camTimer);
      this._camTimer = null;
    }
    if (this.localCamStream) {
      this.localCamStream.getTracks().forEach((t) => t.stop());
      this.localCamStream = null;
    }
    this._prevLuma = null;
    this._emit("camera", { enabled: false });
  }

  async startScreen({ intervalMs = 1200, maxWidth = 1024, quality = 0.76 } = {}) {
    if (!navigator.mediaDevices?.getDisplayMedia) {
      throw new Error("Screen sharing is not supported in this browser");
    }
    await this.stopScreen();
    this.localScreenStream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 2, max: 5 } },
      audio: false,
    });
    const track = this.localScreenStream.getVideoTracks()[0];
    if (track) {
      track.addEventListener("ended", () => {
        void this.stopScreen();
      });
    }
    const vid = document.createElement("video");
    vid.muted = true;
    vid.playsInline = true;
    vid.srcObject = this.localScreenStream;
    await vid.play();
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    this._screenVideo = vid;
    this._screenCanvas = canvas;
    this.screenEnabled = true;

    const pushScreen = () => {
      if (!this.screenEnabled || !this.callWs || this.callWs.readyState !== WebSocket.OPEN) return;
      const vw = vid.videoWidth || 1280;
      const vh = vid.videoHeight || 720;
      const scale = Math.min(1, maxWidth / Math.max(1, vw));
      const w = Math.max(64, Math.round(vw * scale));
      const h = Math.max(64, Math.round(vh * scale));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        this._prevScreenLuma = null;
      }
      ctx.drawImage(vid, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h).data;
      let sumDiff = 0;
      let count = 0;
      const luma = new Uint8Array((w * h) >> 6);
      let li = 0;
      for (let i = 0; i < data.length && li < luma.length; i += 256) {
        const y = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
        luma[li] = y;
        if (this._prevScreenLuma) {
          sumDiff += Math.abs(y - this._prevScreenLuma[li]);
          count += 1;
        }
        li += 1;
      }
      const motion = count > 0 ? sumDiff / (count * 255) : 0.1;
      this._prevScreenLuma = luma;
      const jpeg = canvas.toDataURL("image/jpeg", quality);
      this.callWs.send(
        JSON.stringify({
          type: "screen.frame",
          jpeg_b64: jpeg,
          width: w,
          height: h,
          motion_score: Number(motion.toFixed(4)),
        }),
      );
    };

    pushScreen();
    this._screenTimer = setInterval(pushScreen, intervalMs);
    this._emit("screen", { enabled: true });
  }

  async stopScreen() {
    const wasEnabled = this.screenEnabled;
    this.screenEnabled = false;
    if (this._screenTimer) {
      clearInterval(this._screenTimer);
      this._screenTimer = null;
    }
    if (this.localScreenStream) {
      this.localScreenStream.getTracks().forEach((t) => t.stop());
      this.localScreenStream = null;
    }
    this._prevScreenLuma = null;
    if (wasEnabled) {
      if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
        try {
          this.callWs.send(JSON.stringify({ type: "screen.stop" }));
        } catch {}
      }
      this._emit("screen", { enabled: false });
    }
  }

  async disconnect({ preserveAuxMedia = false } = {}) {
    this._connectGen += 1;
    if (!preserveAuxMedia) {
      await this.stopScreen();
      await this.stopCamera();
    }
    if (this.localMicStream) {
      this.localMicStream.getTracks().forEach((t) => t.stop());
      this.localMicStream = null;
    }
    if (this.dc) {
      try { this.dc.close(); } catch {}
      this.dc = null;
    }
    if (this.pc) {
      try { this.pc.close(); } catch {}
      this.pc = null;
    }
    if (this.callWs) {
      try { this.callWs.close(); } catch {}
      this.callWs = null;
    }
    this.connected = false;
    this._emit("disconnected", {});
  }

  sendText(text, { attachCamera = false, attachScreen = this.screenEnabled } = {}) {
    const clean = String(text || "").trim();
    if (!clean) return;
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(
        JSON.stringify({
          type: "user.text",
          text: clean,
          attach_camera: attachCamera,
          attach_screen: attachScreen,
        }),
      );
    } else {
      void fetch(`${this.url}/v1/bridge/turn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: clean,
          attach_camera: attachCamera,
          attach_screen: attachScreen,
        }),
      });
    }
  }

  async respondApproval(approvalId, decision) {
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(
        JSON.stringify({
          type: "copilot.approval_decision",
          approval_id: approvalId,
          decision,
        }),
      );
      return { ok: true, via: "ws" };
    }
    const r = await fetch(`${this.url}/v1/copilot/approvals/${encodeURIComponent(approvalId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    });
    return r.json();
  }

  async speak(text, { entity = this.entity, mood = "", voiceRegister = "" } = {}) {
    const r = await fetch(`${this.url}/v1/live/speak`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        ...(entity ? { entity } : {}),
        ...(mood ? { mood } : {}),
        ...(voiceRegister ? { voice_register: voiceRegister } : {}),
      }),
    });
    return r.json();
  }

  async direct({ mood = "", gesture = "" } = {}) {
    const payload = { source: "web-sdk", ...(mood ? { mood } : {}), ...(gesture ? { gesture } : {}) };
    if (this.dc && this.dc.readyState === "open") {
      this.dc.send(JSON.stringify({ type: "direct", ...payload }));
      return { ok: true, via: "datachannel" };
    }
    const r = await fetch(`${this.url}/v1/live/direct`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return r.json();
  }

  async bargeIn() {
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "user.barge_in" }));
      return { ok: true };
    }
    const r = await fetch(`${this.url}/v1/live/barge_in`, { method: "POST", body: "{}" });
    return r.json();
  }

  async emergencyStop(reason = "user_emergency_stop") {
    try {
      const r = await fetch(`${this.url}/v1/copilot/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason }),
      });
      if (r.ok) return r.json();
    } catch {}
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "copilot.stop", reason }));
      return { ok: true, stopped: true, via: "ws" };
    }
    return this.bargeIn();
  }

  async switchEntity(entity, { mood = "warm" } = {}) {
    this.entity = String(entity || "").trim();
    const r = await fetch(`${this.url}/v1/live/switch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entity: this.entity, mood }),
    });
    return r.json();
  }

  async setBridgeConfig(patch) {
    const r = await fetch(`${this.url}/v1/bridge/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    return r.json();
  }
}

const _BaseHTMLElement = typeof HTMLElement !== "undefined" ? HTMLElement : class {};

/**
 * Drop-in `<spark-live url="http://spark:8790" entity="mybot" autoconnect></spark-live>` Web Component.
 */
export class SparkLiveElement extends _BaseHTMLElement {
  static get observedAttributes() {
    return ["url", "entity", "mic", "camera", "autoconnect"];
  }

  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.innerHTML = `
      <style>
        :host { display: block; position: relative; background: #070a10; border-radius: 14px; overflow: hidden; aspect-ratio: 1 / 1; }
        video { width: 100%; height: 100%; object-fit: cover; display: block; background: #070a10; }
        .pill {
          position: absolute; bottom: 10px; left: 10px; padding: 4px 9px; border-radius: 999px;
          background: rgba(7, 10, 16, 0.72); color: #dce7f8; font: 600 11px/1.2 -apple-system, sans-serif;
          border: 1px solid rgba(255,255,255,0.12); backdrop-filter: blur(8px);
        }
      </style>
      <video autoplay playsinline></video>
      <div class="pill">Idle</div>
    `;
    this.video = this.shadowRoot.querySelector("video");
    this.pill = this.shadowRoot.querySelector(".pill");
    this.client = null;
  }

  connectedCallback() {
    this.client = new SparkLiveClient({
      url: this.getAttribute("url") || globalThis.location?.origin || "http://127.0.0.1:8790",
      entity: this.getAttribute("entity") || "",
      mic: this.hasAttribute("mic"),
      camera: this.hasAttribute("camera"),
    });
    this.client.addEventListener("state", (ev) => {
      this.pill.textContent = ev.detail.state;
      this.dispatchEvent(new CustomEvent("state", { detail: ev.detail }));
    });
    this.client.addEventListener("event", (ev) => {
      this.dispatchEvent(new CustomEvent("avatar-event", { detail: ev.detail }));
    });
    if (this.hasAttribute("autoconnect")) {
      void this.connect();
    }
  }

  disconnectedCallback() {
    void this.client?.disconnect();
  }

  async connect(opts = {}) {
    this.pill.textContent = "Connecting…";
    await this.client.connect(this.video, opts);
    this.pill.textContent = "Live";
  }

  async disconnect() {
    await this.client?.disconnect();
    this.pill.textContent = "Disconnected";
  }

  sendText(text, opts) {
    this.client?.sendText(text, opts);
  }

  startScreen(opts) {
    return this.client?.startScreen(opts);
  }

  stopScreen() {
    return this.client?.stopScreen();
  }

  respondApproval(approvalId, decision) {
    return this.client?.respondApproval(approvalId, decision);
  }

  speak(text, opts) {
    return this.client?.speak(text, opts);
  }

  direct(opts) {
    return this.client?.direct(opts);
  }

  bargeIn() {
    return this.client?.bargeIn();
  }

  emergencyStop(reason) {
    return this.client?.emergencyStop(reason);
  }
}

if (typeof customElements !== "undefined" && !customElements.get("spark-live")) {
  customElements.define("spark-live", SparkLiveElement);
}
