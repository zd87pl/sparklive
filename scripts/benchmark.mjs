#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Playwright benchmark harness for SparkLive Cloud & Browser Avatar (Juicer).
// Drives 5 conversation turns + 3 barge-in interrupts across desktop (1280x800)
// and mobile emulation (390x844, isMobile: true, hasTouch: true).
//
// Usage:
//   node scripts/benchmark.mjs --url http://127.0.0.1:4173 --out ./results/juicer-bench
//
// Requires playwright (either installed globally/locally or resolvable via NODE_PATH / npx).

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

function parseArgs(argv) {
  const args = {
    url: "",
    out: "./results/juicer-bench",
    provider: "",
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
        "Usage: node scripts/benchmark.mjs --url <url> --out <dir> [--provider xai|mock] [--turns 5] [--barge-ins 3] [--settle-ms 1800] [--turn-timeout-ms 15000] [--headed]"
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
  return args;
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
  const interpolated = valid[low] + (valid[high] - valid[low]) * (rank - low);
  return Number(interpolated.toFixed(3));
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
  "Tell me briefly what your architecture looks like in the browser.",
  "Jak działa synchronizacja ust z dźwiękiem w trybie lokalnym?",
  "Give me a quick status check on latency and barge-in readiness.",
  "Dzięki, wracamy zaraz do testu przerywania!",
];

const BARGE_IN_PROMPTS = [
  "Opowiedz mi dłuższą historię o tym, jak renderujesz Gaussian Splats w WebGL2.",
  "Walk me step by step through how WebGPU ONNX runs wav2arkit.",
  "Wyjaśnij szczegółowo różnicę między trybem mock a xAI Realtime.",
];

async function runProfile(browser, profile, args) {
  const contextOptions = {
    viewport: profile.viewport,
    isMobile: profile.isMobile,
    hasTouch: profile.hasTouch,
    deviceScaleFactor: profile.deviceScaleFactor,
    userAgent: profile.userAgent,
  };
  const context = await browser.newContext(contextOptions);
  const page = await context.newPage();

  const consoleErrors = [];
  const pageErrors = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => {
    pageErrors.push(String(err));
  });

  const targetUrl = appendMetricsUrl(args.url, args.provider);
  console.log(`[bench:${profile.name}] Opening ${targetUrl} (${profile.viewport.width}x${profile.viewport.height})`);
  await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 45000 });

  await page.waitForFunction(
    () => Boolean(window.__SPARKLIVE_APP__ && typeof window.__SPARKLIVE_APP__.triggerUserTurn === "function"),
    { timeout: 20000 }
  );

  // Let bootstrap, health check, initial frames, and audio/lip-sync fallback warm up.
  await page.waitForTimeout(args.settleMs);

  let activeProvider = await page.evaluate(() => {
    if (typeof window.__SPARKLIVE_APP__.getStatus === "function") {
      return window.__SPARKLIVE_APP__.getStatus().provider ?? "mock";
    }
    return "mock";
  });
  if (args.provider && activeProvider !== args.provider) {
    await page.evaluate((id) => window.__SPARKLIVE_APP__.setProvider(id), args.provider);
    activeProvider = args.provider;
  }
  const isXai = activeProvider === "xai";
  console.log(`[bench:${profile.name}] Active voice provider: ${activeProvider}`);

  // Standard conversation turns.
  for (let i = 0; i < args.turns; i++) {
    const prompt = CONVERSATION_PROMPTS[i % CONVERSATION_PROMPTS.length];
    console.log(`[bench:${profile.name}] Turn ${i + 1}/${args.turns}: "${prompt}"`);
    const prevTurnCount = await page.evaluate(
      () => window.__SPARKLIVE_APP__.getStatus().metricsCount.turns
    );
    await page.evaluate((text) => window.__SPARKLIVE_APP__.triggerUserTurn(text), prompt);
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

  // Barge-in interrupt turns.
  for (let i = 0; i < args.bargeIns; i++) {
    const prompt = BARGE_IN_PROMPTS[i % BARGE_IN_PROMPTS.length];
    console.log(`[bench:${profile.name}] Barge-in ${i + 1}/${args.bargeIns}: starting long reply then interrupting`);
    await page.evaluate((text) => window.__SPARKLIVE_APP__.triggerUserTurn(text), prompt);
    if (isXai) {
      try {
        await page.waitForFunction(
          () => window.__SPARKLIVE_APP__.getStatus().chatState === "Responding",
          { timeout: args.turnTimeoutMs }
        );
        await page.waitForTimeout(args.bargeInAfterFirstAudioMs);
      } catch {
        console.warn(
          `[bench:${profile.name}] Barge-in ${i + 1} timed out waiting for first audio after ${args.turnTimeoutMs}ms`
        );
      }
    } else {
      await page.waitForTimeout(650);
    }
    await page.evaluate(() => window.__SPARKLIVE_APP__.triggerBargeIn());
    await page.waitForTimeout(500);
  }

  await page.waitForTimeout(400);

  const rawJsonl = await page.evaluate(() => window.__SPARKLIVE_APP__.getRawJsonl());
  const statusSnapshot = await page.evaluate(() => {
    if (typeof window.__SPARKLIVE_APP__.getStatus === "function") {
      return window.__SPARKLIVE_APP__.getStatus();
    }
    return null;
  });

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

  const fpsValues = frames.map((f) => f.fps).filter((v) => typeof v === "number" && v > 0);
  const frameMsValues = frames.map((f) => f.frameMs).filter((v) => typeof v === "number" && v > 0);
  const frameOffsets = frames.map((f) => Math.abs(f.lipsyncOffsetMs ?? 0)).filter((v) => Number.isFinite(v));
  const responseLatencies = turns.map((t) => t.responseLatencyMs).filter((v) => typeof v === "number");
  const turnOffsets = turns.map((t) => Math.abs(t.lipsyncOffsetMs ?? 0)).filter((v) => Number.isFinite(v));
  const bargeInValues = turns
    .filter((t) => t.interrupted && typeof t.bargeInMs === "number")
    .map((t) => t.bargeInMs);
  const enginesUsed = [...new Set(frames.map((f) => f.lipsyncEngine).filter(Boolean))];
  const providersUsed = [...new Set(turns.map((t) => t.provider).filter(Boolean))];

  await context.close();

  return {
    profile: profile.name,
    viewport: profile.viewport,
    isMobile: profile.isMobile,
    hasTouch: profile.hasTouch,
    frameCount: frames.length,
    turnCount: turns.length,
    interruptedTurnCount: bargeInValues.length,
    fps: {
      p50: percentile(fpsValues, 50),
      p95: percentile(fpsValues, 95),
      min: fpsValues.length ? Number(Math.min(...fpsValues).toFixed(3)) : null,
      max: fpsValues.length ? Number(Math.max(...fpsValues).toFixed(3)) : null,
    },
    frameMs: {
      p50: percentile(frameMsValues, 50),
      p95: percentile(frameMsValues, 95),
    },
    responseLatencyMs: {
      median: median(responseLatencies),
      p95: percentile(responseLatencies, 95),
    },
    lipsyncOffsetMs: {
      medianFrameAbs: median(frameOffsets),
      p95FrameAbs: percentile(frameOffsets, 95),
      medianTurnAbs: median(turnOffsets),
    },
    bargeInMs: {
      median: median(bargeInValues),
      p95: percentile(bargeInValues, 95),
    },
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

  const pw = await loadPlaywright();
  const chromium = pw.chromium;

  const browser = await chromium.launch({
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
      results[profile.name] = await runProfile(browser, profile, args);
    }
  } finally {
    await browser.close();
  }

  const usesRealXai = Object.values(results).some((r) => r.providersUsed.includes("xai"));
  const hasRealXaiResponseLatency = Object.values(results).some(
    (r) => r.providersUsed.includes("xai") && r.responseLatencyMs.median !== null
  );
  const hasRealXaiBargeIn = Object.values(results).some(
    (r) => r.providersUsed.includes("xai") && r.bargeInMs.median !== null
  );
  const usesOnnx = Object.values(results).some((r) =>
    r.enginesUsed.some((e) => e === "onnx-webgpu" || e === "onnx-wasm")
  );
  const avatarLoaded = Object.values(results).every((r) => r.avatarLoadedAny);

  const summary = {
    generatedAt: new Date().toISOString(),
    url: args.url,
    config: {
      provider: args.provider || "auto",
      turns: args.turns,
      bargeIns: args.bargeIns,
      settleMs: args.settleMs,
      turnTimeoutMs: args.turnTimeoutMs,
      bargeInAfterFirstAudioMs: args.bargeInAfterFirstAudioMs,
      headless: args.headless,
    },
    profiles: results,
    gates: {
      measured: {
        medianResponseLatencyMs: true,
        responseLatencySource: hasRealXaiResponseLatency ? "xai-realtime" : "mock",
        realXaiMedianResponseLatencyMs: hasRealXaiResponseLatency,
        bargeInLatencyMs: true,
        bargeInSource: hasRealXaiBargeIn ? "xai-realtime" : "mock",
        realXaiBargeInLatencyMs: hasRealXaiBargeIn,
        lipsyncClockOffsetMs: true,
        headlessDesktopAndMobileFps: true,
        consoleAndPageErrors: true,
      },
      notMeasurableYet: {
        realXaiEndToEndLatency: !hasRealXaiResponseLatency
          ? usesRealXai
            ? "NOT MEASURED — xAI provider active, but no completed turn recorded responseLatencyMs"
            : "NOT MEASURED — ran without live xAI Realtime (mock voice provider active)"
          : false,
        realXaiBargeInLatency: !hasRealXaiBargeIn
          ? usesRealXai
            ? "NOT MEASURED — xAI provider active, but no interrupted turn recorded bargeInMs"
            : "NOT MEASURED — ran without live xAI Realtime (mock voice provider active)"
          : false,
        physicalDeviceGpuFps:
          "NOT MEASURED — headless Chromium with software WebGL/viewport emulation cannot substitute for physical iPhone/iPad GPU FPS",
        realHumanPerceptualLipSync:
          "NOT MEASURED — automated audio-clock offset cannot substitute for real human perceptual lip-sync evaluation",
        onnxModelLipSyncAccuracy: !usesOnnx
          ? "NOT MEASURED — ran on DSP fallback (wav2arkit_cpu.onnx weights not loaded)"
          : false,
        productionAvatarAssetPerf: !avatarLoaded
          ? "NOT MEASURED — avatar ZIP asset was not loaded (fallback stage active)"
          : false,
      },
    },
  };

  const summaryPath = path.join(args.out, "summary.json");
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + "\n", "utf-8");
  console.log(`[bench] Summary written to ${summaryPath}`);
  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
