#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Playwright benchmark harness for SparkLive Cloud & Browser Avatar (Juicer) Phase 1.1.
// Supports:
//   - Disconnected-by-default Talk button / explicit window.__SPARKLIVE_APP__.connect()
//   - Real voice WAV input via --voice-wav <path> (calls sendAudioTurn + playTestAudio)
//   - Honest FPS computed directly from frameMs (never emits 10000 fps)
//   - Honest barge-in latency (onset -> output AnalyserNode RMS < 0.003)
//   - Honest response latency (end of user speech -> first audible output frame)
//   - Checks that no 404 occurs for wav2arkit_q4.onnx
//
// Usage:
//   node scripts/benchmark.mjs --url http://127.0.0.1:4173 --out ./results/juicer-bench [--voice-wav ./sample.wav]

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

function parseArgs(argv) {
  const args = {
    url: "",
    out: "./results/juicer-bench",
    provider: "",
    voiceWav: "",
    turns: 5,
    bargeIns: 3,
    settleMs: 1800,
    turnTimeoutMs: 15000,
    bargeInAfterFirstAudioMs: 400,
    headless: true,
  };
  for (let i = 2; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "--url" && argv[i + 1]) {
      args.url = argv[++i];
    } else if (flag === "--out" && argv[i + 1]) {
      args.out = argv[++i];
    } else if (flag === "--provider" && argv[i + 1]) {
      args.provider = argv[++i].toLowerCase();
    } else if (flag === "--voice-wav" && argv[i + 1]) {
      args.voiceWav = argv[++i];
    } else if (flag === "--turns" && argv[i + 1]) {
      args.turns = Number.parseInt(argv[++i], 10);
    } else if (flag === "--barge-ins" && argv[i + 1]) {
      args.bargeIns = Number.parseInt(argv[++i], 10);
    } else if (flag === "--settle-ms" && argv[i + 1]) {
      args.settleMs = Number.parseInt(argv[++i], 10);
    } else if (flag === "--turn-timeout-ms" && argv[i + 1]) {
      args.turnTimeoutMs = Number.parseInt(argv[++i], 10);
    } else if (flag === "--headed") {
      args.headless = false;
    } else if (flag === "--help" || flag === "-h") {
      console.log(
        "Usage: node scripts/benchmark.mjs --url <url> --out <dir> [--provider xai|mock] [--voice-wav <wav>] [--turns 5] [--barge-ins 3] [--settle-ms 1800] [--turn-timeout-ms 15000] [--headed]"
      );
      process.exit(0);
    }
  }
  if (!args.url) {
    console.error("ERROR: --url <url> is required.");
    process.exit(2);
  }
  if (args.provider && args.provider !== "xai" && args.provider !== "mock") {
    console.error("ERROR: --provider must be 'xai' or 'mock'.");
    process.exit(2);
  }
  if (args.voiceWav && !fs.existsSync(args.voiceWav)) {
    console.error(`ERROR: --voice-wav file not found: ${args.voiceWav}`);
    process.exit(2);
  }
  return args;
}

function readWavAsPcm16Base64(wavPath) {
  const buf = fs.readFileSync(wavPath);
  if (buf.byteLength < 44 || buf.toString("ascii", 0, 4) !== "RIFF") {
    throw new Error(`Invalid WAV file: ${wavPath}`);
  }
  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = 16000;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (offset + 8 <= buf.byteLength) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (id === "fmt " && size >= 16) {
      audioFormat = buf.readUInt16LE(body);
      numChannels = buf.readUInt16LE(body + 2);
      sampleRate = buf.readUInt32LE(body + 4);
      bitsPerSample = buf.readUInt16LE(body + 14);
    } else if (id === "data") {
      dataOffset = body;
      dataLength = Math.min(size, buf.byteLength - body);
      break;
    }
    offset = body + size + (size % 2);
  }
  if (dataOffset < 0 || dataLength <= 0) {
    throw new Error(`WAV missing data chunk: ${wavPath}`);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameCount = Math.floor(dataLength / (bytesPerSample * numChannels));
  const monoPcm16 = Buffer.alloc(frameCount * 2);

  for (let i = 0; i < frameCount; i++) {
    let acc = 0;
    for (let c = 0; c < numChannels; c++) {
      const pos = dataOffset + (i * numChannels + c) * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        acc += buf.readFloatLE(pos);
      } else if (bitsPerSample === 16) {
        acc += buf.readInt16LE(pos) / 32768;
      } else if (bitsPerSample === 8) {
        acc += (buf.readUInt8(pos) - 128) / 128;
      }
    }
    const sample = Math.max(-1, Math.min(1, acc / numChannels));
    monoPcm16.writeInt16LE(sample < 0 ? Math.round(sample * 32768) : Math.round(sample * 32767), i * 2);
  }

  return {
    sampleRate,
    pcm16Base64: monoPcm16.toString("base64"),
    wavDataUrl: `data:audio/wav;base64,${buf.toString("base64")}`,
  };
}

async function loadPlaywright() {
  try {
    return await import("playwright");
  } catch {
    try {
      const require = createRequire(import.meta.url);
      return require("playwright-core");
    } catch {
      console.error(
        "ERROR: Playwright is not installed. Run `npm install --no-save playwright` or set NODE_PATH to a Playwright install."
      );
      process.exit(1);
    }
  }
}

function percentile(values, p) {
  const valid = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (valid.length === 0) return null;
  const rank = (p / 100) * (valid.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  if (low === high) return Number(valid[low].toFixed(3));
  return Number((valid[low] + (valid[high] - valid[low]) * (rank - low)).toFixed(3));
}

function median(values) {
  return percentile(values, 50);
}

function appendMetricsUrl(baseUrl, provider) {
  const url = new URL(baseUrl);
  if (!url.searchParams.has("metrics")) {
    url.searchParams.set("metrics", "1");
  }
  if (provider) {
    url.searchParams.set("provider", provider);
  }
  return url.toString();
}

const CONVERSATION_PROMPTS = [
  "Cześć Juicer! Jak się dzisiaj masz?",
  "Tell me briefly what your architecture looks like in the browser?",
  "Jak działa synchronizacja ust z dźwiękiem w trybie lokalnym?",
  "Give me a quick status check on latency and barge-in readiness.",
  "Dzięki, wracamy zaraz do testu przerywania!",
];

const BARGE_IN_PROMPTS = [
  "Opowiedz mi dłuższą historię o tym, jak renderujesz Gaussian Splats w WebGL2.",
  "Walk me step by step through how WebGPU ONNX runs wav2arkit_q4.",
  "Wyjaśnij szczegółowo różnicę między trybem mock a xAI Realtime.",
];

async function runProfile(browser, profile, args, voiceWavData) {
  const context = await browser.newContext({
    viewport: profile.viewport,
    isMobile: profile.isMobile,
    hasTouch: profile.hasTouch,
    deviceScaleFactor: profile.deviceScaleFactor,
    userAgent: profile.userAgent,
  });
  const page = await context.newPage();

  const consoleErrors = [];
  const pageErrors = [];
  const onnxAssetResponses = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => {
    pageErrors.push(String(err));
  });
  page.on("response", (resp) => {
    const url = resp.url();
    if (url.includes("wav2arkit_q4.onnx") || url.includes("wav2arkit")) {
      onnxAssetResponses.push({ url, status: resp.status() });
    }
  });

  const targetUrl = appendMetricsUrl(args.url, args.provider);
  console.log(`[bench:${profile.name}] Opening ${targetUrl} (${profile.viewport.width}x${profile.viewport.height})`);
  await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 45000 });

  await page.waitForFunction(
    () => Boolean(window.__SPARKLIVE_APP__ && typeof window.__SPARKLIVE_APP__.connect === "function"),
    { timeout: 20000 }
  );

  await page.waitForTimeout(args.settleMs);

  // Verify cost guard: page MUST start disconnected ($0 idle cost).
  const initialStatus = await page.evaluate(() => window.__SPARKLIVE_APP__.getStatus());
  const startedDisconnected = initialStatus.connected === false;
  const talkButtonVisible = await page.locator("#btn-talk").isVisible();

  let activeProvider = initialStatus.provider ?? "mock";
  if (args.provider && activeProvider !== args.provider) {
    await page.evaluate((id) => window.__SPARKLIVE_APP__.setProvider(id), args.provider);
    activeProvider = args.provider;
  }
  const isXai = activeProvider === "xai";

  // Explicitly connect (simulates clicking Talk without requiring browser mic hardware).
  console.log(`[bench:${profile.name}] Started disconnected=${startedDisconnected}, connecting provider=${activeProvider}`);
  await page.evaluate(() => window.__SPARKLIVE_APP__.connect());

  // Optional real WAV A/V cross-correlation measurement.
  let avCorrelation = null;
  if (voiceWavData) {
    console.log(`[bench:${profile.name}] Running playTestAudio for A/V cross-correlation...`);
    const avResult = await page.evaluate((url) => window.__SPARKLIVE_APP__.playTestAudio(url), voiceWavData.wavDataUrl);
    avCorrelation = avResult.crossCorrelation;
    fs.writeFileSync(
      path.join(args.out, `${profile.name}-av-samples.jsonl`),
      avResult.samples.map((s) => JSON.stringify(s)).join("\n") + (avResult.samples.length ? "\n" : ""),
      "utf-8"
    );
  }

  // Standard conversation turns.
  for (let i = 0; i < args.turns; i++) {
    const prevTurnCount = await page.evaluate(() => window.__SPARKLIVE_APP__.getStatus().metricsCount.turns);
    if (voiceWavData && i === 0) {
      console.log(`[bench:${profile.name}] Turn ${i + 1}/${args.turns}: real WAV via sendAudioTurn()`);
      await page.evaluate(
        ({ b64, sr }) => window.__SPARKLIVE_APP__.sendAudioTurn(b64, sr),
        { b64: voiceWavData.pcm16Base64, sr: voiceWavData.sampleRate }
      );
    } else {
      const prompt = CONVERSATION_PROMPTS[i % CONVERSATION_PROMPTS.length];
      console.log(`[bench:${profile.name}] Turn ${i + 1}/${args.turns}: "${prompt}"`);
      await page.evaluate((text) => window.__SPARKLIVE_APP__.triggerUserTurn(text), prompt);
    }

    if (isXai) {
      try {
        await page.waitForFunction(
          (prev) => window.__SPARKLIVE_APP__.getStatus().metricsCount.turns > prev,
          prevTurnCount,
          { timeout: args.turnTimeoutMs }
        );
      } catch {
        console.warn(
          `[bench:${profile.name}] Turn ${i + 1} timed out waiting for response.done after ${args.turnTimeoutMs}ms`
        );
      }
      await page.waitForTimeout(300);
    } else {
      await page.waitForTimeout(2200);
    }
  }

  // Barge-in interrupt turns measuring real onset -> output AnalyserNode RMS < 0.003.
  for (let i = 0; i < args.bargeIns; i++) {
    const prompt = BARGE_IN_PROMPTS[i % BARGE_IN_PROMPTS.length];
    console.log(`[bench:${profile.name}] Barge-in ${i + 1}/${args.bargeIns}`);
    await page.evaluate((text) => window.__SPARKLIVE_APP__.triggerUserTurn(text), prompt);
    if (isXai) {
      try {
        await page.waitForFunction(
          () => window.__SPARKLIVE_APP__.getStatus().chatState === "Responding",
          { timeout: args.turnTimeoutMs }
        );
        await page.waitForTimeout(args.bargeInAfterFirstAudioMs);
      } catch {
        console.warn(`[bench:${profile.name}] Barge-in ${i + 1} timed out waiting for Responding state`);
      }
    } else {
      await page.waitForTimeout(650);
    }
    const onsetMs = await page.evaluate(() => performance.now());
    await page.evaluate((ts) => window.__SPARKLIVE_APP__.triggerBargeIn(ts), onsetMs);
    await page.waitForTimeout(500);
  }

  await page.waitForTimeout(400);

  const rawJsonl = await page.evaluate(() => window.__SPARKLIVE_APP__.getRawJsonl());
  const statusSnapshot = await page.evaluate(() => window.__SPARKLIVE_APP__.getStatus());

  const rows = rawJsonl
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line));

  const frames = rows.filter((r) => r.type === "frame");
  const turns = rows.filter((r) => r.type === "turn");

  fs.writeFileSync(
    path.join(args.out, `${profile.name}-frames.jsonl`),
    frames.map((r) => JSON.stringify(r)).join("\n") + (frames.length ? "\n" : ""),
    "utf-8"
  );
  fs.writeFileSync(
    path.join(args.out, `${profile.name}-turns.jsonl`),
    turns.map((r) => JSON.stringify(r)).join("\n") + (turns.length ? "\n" : ""),
    "utf-8"
  );

  // Honest FPS strictly from frameMs > 0 (never emit 10000 fps).
  const frameMsValues = frames
    .map((f) => f.frameMs)
    .filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
  const fpsValues = frameMsValues.map((ms) => 1000 / ms);
  const p50FrameMs = percentile(frameMsValues, 50);

  const jitterAbs = frames
    .map((f) => Math.abs(f.schedulerJitterMs ?? f.lipsyncOffsetMs ?? 0))
    .filter((v) => Number.isFinite(v));
  const responseLatencies = turns
    .map((t) => t.responseLatencyMs)
    .filter((v) => typeof v === "number" && Number.isFinite(v));
  const responseMethods = [...new Set(turns.map((t) => t.responseLatencyMethod).filter(Boolean))];
  const bargeInValues = turns
    .filter((t) => t.interrupted && typeof t.bargeInMs === "number" && Number.isFinite(t.bargeInMs))
    .map((t) => t.bargeInMs);
  const bargeInMethods = [
    ...new Set(turns.filter((t) => t.interrupted).map((t) => t.bargeInMethod).filter(Boolean)),
  ];
  const enginesUsed = [...new Set(frames.map((f) => f.lipsyncEngine).filter(Boolean))];
  const providersUsed = [...new Set(turns.map((t) => t.provider).filter(Boolean))];
  const onnxAsset404 = onnxAssetResponses.some((r) => r.status === 404);

  await context.close();

  return {
    profile: profile.name,
    viewport: profile.viewport,
    isMobile: profile.isMobile,
    hasTouch: profile.hasTouch,
    startedDisconnected,
    talkButtonVisible,
    frameCount: frames.length,
    turnCount: turns.length,
    interruptedTurnCount: bargeInValues.length,
    fps: {
      p50: p50FrameMs !== null && p50FrameMs > 0 ? Number((1000 / p50FrameMs).toFixed(3)) : null,
      p95: percentile(fpsValues, 95),
      min: fpsValues.length ? Number(Math.min(...fpsValues).toFixed(3)) : null,
      max: fpsValues.length ? Number(Math.max(...fpsValues).toFixed(3)) : null,
      source: "1000/frameMs",
    },
    frameMs: {
      p50: p50FrameMs,
      p95: percentile(frameMsValues, 95),
    },
    responseLatencyMs: {
      median: median(responseLatencies),
      p95: percentile(responseLatencies, 95),
      methods: responseMethods,
    },
    bargeInMs: {
      median: median(bargeInValues),
      p95: percentile(bargeInValues, 95),
      methods: bargeInMethods,
    },
    schedulerJitterMs: {
      medianAbs: median(jitterAbs),
      p95Abs: percentile(jitterAbs, 95),
    },
    avCorrelation,
    onnxAssetResponses,
    onnxAsset404,
    enginesUsed,
    providersUsed,
    avatarLoadedAny: frames.some((f) => Boolean(f.avatarLoaded)),
    statusSnapshot,
    consoleErrors,
    pageErrors,
  };
}

async function main() {
  const args = parseArgs(process.argv);
  fs.mkdirSync(args.out, { recursive: true });
  const voiceWavData = args.voiceWav ? readWavAsPcm16Base64(args.voiceWav) : null;

  const pw = await loadPlaywright();
  const browser = await pw.chromium.launch({
    headless: args.headless,
    args: [
      "--use-gl=angle",
      "--use-angle=swiftshader-webgl",
      "--enable-unsafe-swiftshader",
      "--ignore-gpu-blocklist",
      "--autoplay-policy=no-user-gesture-required",
    ],
  });

  const profiles = [
    {
      name: "desktop",
      viewport: { width: 1280, height: 800 },
      isMobile: false,
      hasTouch: false,
      deviceScaleFactor: 1,
    },
    {
      name: "mobile",
      viewport: { width: 390, height: 844 },
      isMobile: true,
      hasTouch: true,
      deviceScaleFactor: 2,
      userAgent:
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1",
    },
  ];

  const results = {};
  try {
    for (const profile of profiles) {
      results[profile.name] = await runProfile(browser, profile, args, voiceWavData);
    }
  } finally {
    await browser.close();
  }

  const allStartedDisconnected = Object.values(results).every((r) => r.startedDisconnected);
  const anyOnnx404 = Object.values(results).some((r) => r.onnxAsset404);
  const anyBogusFps = Object.values(results).some(
    (r) => typeof r.fps.max === "number" && r.fps.max >= 1000
  );
  const usesRealXai = Object.values(results).some((r) => r.providersUsed.includes("xai"));
  const hasRealXaiLatency = Object.values(results).some(
    (r) => r.providersUsed.includes("xai") && r.responseLatencyMs.median !== null
  );
  const hasRealBargeIn = Object.values(results).some((r) => r.bargeInMs.median !== null);

  const summary = {
    generatedAt: new Date().toISOString(),
    url: args.url,
    config: {
      provider: args.provider || "auto",
      voiceWav: args.voiceWav || null,
      turns: args.turns,
      bargeIns: args.bargeIns,
      settleMs: args.settleMs,
      turnTimeoutMs: args.turnTimeoutMs,
      bargeInAfterFirstAudioMs: args.bargeInAfterFirstAudioMs,
      headless: args.headless,
    },
    profiles: results,
    gates: {
      startedDisconnected: allStartedDisconnected,
      noOnnxAsset404: !anyOnnx404,
      honestFpsNo10000Bug: !anyBogusFps,
      measured: {
        responseLatencyMs: hasRealXaiLatency ? "xai-realtime" : "mock-or-unmeasured",
        bargeInMs: hasRealBargeIn ? "analyser-rms" : "unmeasured",
        avCrossCorrelation: Boolean(voiceWavData),
      },
      notMeasurableYet: {
        realXaiEndToEndLatency: !hasRealXaiLatency
          ? usesRealXai
            ? "NOT MEASURED — xAI provider active, no audible responseLatencyMs recorded"
            : "NOT MEASURED — ran without live xAI Realtime"
          : false,
        realHumanPerceptualLipSync:
          "NOT MEASURED — automated correlation cannot substitute for human perceptual evaluation",
        physicalDeviceGpuFps:
          "NOT MEASURED — headless Chromium cannot substitute for physical iPhone/iPad GPU FPS",
      },
    },
  };

  const summaryPath = path.join(args.out, "summary.json");
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + "\n", "utf-8");
  console.log(`[bench] Summary written to ${summaryPath}`);
  console.log(JSON.stringify(summary, null, 2));

  if (anyOnnx404) {
    console.error("FAIL: Detected 404 response for wav2arkit_q4.onnx");
    process.exit(1);
  }
  if (!allStartedDisconnected) {
    console.error("FAIL: App did not start disconnected ($0 idle cost guard)");
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
