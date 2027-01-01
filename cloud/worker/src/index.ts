// SPDX-License-Identifier: Apache-2.0
// Cloudflare Worker proxy + static asset host for SparkLive Cloud & Browser Avatar (Juicer).

import { verifyCloudflareAccessJwt } from "./access";

export interface Env {
  ASSETS: Fetcher;
  AVATAR_BUCKET?: R2Bucket;
  XAI_API_KEY?: string;
  CF_ACCESS_TEAM_DOMAIN?: string;
  CF_ACCESS_AUD?: string;
  CF_ACCESS_ALLOWED_EMAIL?: string;
}

const DEFAULT_MODEL = "grok-4.7";
const DEFAULT_VOICE_MODEL = "grok-voice-latest";
const ALLOWED_MODELS = new Set<string>(["grok-4.7", "grok-voice-latest"]);
const ALLOWED_ASSET_KEYS = new Set<string>(["juicer-avatar.zip", "wav2arkit_q4.onnx"]);
const FALLBACK_MODELS = ["gemini-helium-xhigh"] as const;
const XAI_CLIENT_SECRETS_URL = "https://api.x.ai/v1/realtime/client_secrets";
const XAI_REALTIME_UPSTREAM_URL = "https://api.x.ai/v1/realtime";
const ASSET_CACHE_CONTROL = "private, max-age=86400";

const RATE_LIMIT_WINDOW_MS = 60_000;
const TOKEN_RATE_LIMIT_PER_MIN = 15;
const WS_RATE_LIMIT_PER_MIN = 10;

interface RateBucket {
  timestamps: number[];
}

// Per-isolate sliding-window rate limiter (pair with Cloudflare WAF/DO for global limits).
const rateLimitBuckets = new Map<string, RateBucket>();

export function resetRateLimits(): void {
  rateLimitBuckets.clear();
}

const ASSET_HEADERS: Record<string, string> = {
  "Cross-Origin-Resource-Policy": "same-origin",
  "Cache-Control": ASSET_CACHE_CONTROL,
};

const COOP_COEP_HEADERS: Record<string, string> = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

function jsonResponse(
  body: unknown,
  status = 200,
  extraHeaders: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...extraHeaders,
      "Cache-Control": "no-store",
    },
  });
}

function getIdentityKey(request: Request, verifiedEmail: string): string {
  const email = verifiedEmail.trim();
  if (email) return `email:${email}`;
  const ip = request.headers.get("CF-Connecting-IP")?.trim();
  if (ip) return `ip:${ip}`;
  return "ip:unknown";
}

function checkRateLimit(
  bucketName: string,
  identity: string,
  limit: number,
  windowMs = RATE_LIMIT_WINDOW_MS
): { allowed: true } | { allowed: false; retryAfterSec: number } {
  const now = Date.now();
  const cutoff = now - windowMs;
  const key = `${bucketName}:${identity}`;

  // Opportunistic cleanup to keep bucket map bounded.
  if (rateLimitBuckets.size > 512) {
    for (const [k, b] of rateLimitBuckets) {
      b.timestamps = b.timestamps.filter((t) => t > cutoff);
      if (b.timestamps.length === 0) rateLimitBuckets.delete(k);
    }
  }

  let bucket = rateLimitBuckets.get(key);
  if (!bucket) {
    bucket = { timestamps: [] };
    rateLimitBuckets.set(key, bucket);
  }
  bucket.timestamps = bucket.timestamps.filter((t) => t > cutoff);

  if (bucket.timestamps.length >= limit) {
    const oldest = bucket.timestamps[0];
    const retryAfterSec = Math.max(1, Math.ceil((oldest + windowMs - now) / 1000));
    return { allowed: false, retryAfterSec };
  }

  bucket.timestamps.push(now);
  return { allowed: true };
}

function checkSameOrigin(request: Request): boolean {
  const origin = request.headers.get("Origin");
  if (!origin) return false;
  try {
    const expectedOrigin = new URL(request.url).origin;
    return origin === expectedOrigin;
  } catch {
    return false;
  }
}

function guessContentType(key: string): string {
  const lower = key.toLowerCase();
  if (lower.endsWith(".zip")) return "application/zip";
  if (lower.endsWith(".onnx")) return "application/octet-stream";
  if (lower.endsWith(".json")) return "application/json; charset=utf-8";
  if (lower.endsWith(".ply")) return "application/octet-stream";
  if (lower.endsWith(".glb")) return "model/gltf-binary";
  if (lower.endsWith(".wasm")) return "application/wasm";
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
  if (lower.endsWith(".webp")) return "image/webp";
  return "application/octet-stream";
}

function parseByteRange(
  rangeHeader: string,
  totalSize: number
): { offset: number; length: number } | null {
  const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
  if (!match || totalSize <= 0) return null;

  const [, startRaw, endRaw] = match;
  if (startRaw === "" && endRaw === "") return null;

  if (startRaw === "") {
    const suffixLength = Number.parseInt(endRaw, 10);
    if (!Number.isFinite(suffixLength) || suffixLength <= 0) return null;
    const length = Math.min(suffixLength, totalSize);
    return { offset: totalSize - length, length };
  }

  const start = Number.parseInt(startRaw, 10);
  if (!Number.isFinite(start) || start < 0 || start >= totalSize) return null;

  if (endRaw === "") {
    return { offset: start, length: totalSize - start };
  }

  const end = Number.parseInt(endRaw, 10);
  if (!Number.isFinite(end) || end < start) return null;
  const clampedEnd = Math.min(end, totalSize - 1);
  return { offset: start, length: clampedEnd - start + 1 };
}

function sanitizeAssetKey(rawKey: string): string | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(rawKey);
  } catch {
    return null;
  }
  const trimmed = decoded.replace(/^\/+/, "");
  if (!trimmed || trimmed.includes("..") || trimmed.includes("\\") || trimmed.includes("\0")) {
    return null;
  }
  return trimmed;
}

async function handleHealth(env: Env): Promise<Response> {
  const hasXaiKey = Boolean(env.XAI_API_KEY && env.XAI_API_KEY.trim().length > 0);
  const hasAvatarBucket = Boolean(env.AVATAR_BUCKET);
  return jsonResponse({
    ok: true,
    voiceProvider: hasXaiKey ? "xai" : "mock",
    hasXaiKey,
    hasAvatarBucket,
    model: DEFAULT_MODEL,
    fallbackModels: [...FALLBACK_MODELS],
  });
}

async function handleAssetRequest(request: Request, env: Env, rawKey: string): Promise<Response> {
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: ASSET_HEADERS });
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    return jsonResponse({ error: "Method not allowed" }, 405, ASSET_HEADERS);
  }

  const key = sanitizeAssetKey(rawKey);
  if (!key || !ALLOWED_ASSET_KEYS.has(key)) {
    return jsonResponse({ error: "Asset not found" }, 404, ASSET_HEADERS);
  }

  if (!env.AVATAR_BUCKET) {
    return jsonResponse(
      { error: "AVATAR_BUCKET R2 binding not configured" },
      503,
      ASSET_HEADERS
    );
  }

  if (request.method === "HEAD") {
    const head = await env.AVATAR_BUCKET.head(key);
    if (!head) {
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_HEADERS);
    }
    const headers = new Headers(ASSET_HEADERS);
    headers.set("Content-Type", head.httpMetadata?.contentType ?? guessContentType(key));
    headers.set("Content-Length", String(head.size));
    headers.set("Accept-Ranges", "bytes");
    headers.set("ETag", head.httpEtag);
    return new Response(null, { status: 200, headers });
  }

  const rangeHeader = request.headers.get("Range");
  if (rangeHeader) {
    const head = await env.AVATAR_BUCKET.head(key);
    if (!head) {
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_HEADERS);
    }
    const parsedRange = parseByteRange(rangeHeader, head.size);
    if (!parsedRange) {
      const headers = new Headers(ASSET_HEADERS);
      headers.set("Content-Range", `bytes */${head.size}`);
      return new Response(null, { status: 416, headers });
    }

    const rangedObject = await env.AVATAR_BUCKET.get(key, {
      range: { offset: parsedRange.offset, length: parsedRange.length },
    });
    if (!rangedObject) {
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_HEADERS);
    }

    const headers = new Headers(ASSET_HEADERS);
    rangedObject.writeHttpMetadata(headers);
    headers.set("Cache-Control", ASSET_CACHE_CONTROL);
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    if (!headers.has("Content-Type")) {
      headers.set("Content-Type", guessContentType(key));
    }
    const endByte = parsedRange.offset + parsedRange.length - 1;
    headers.set("Content-Range", `bytes ${parsedRange.offset}-${endByte}/${head.size}`);
    headers.set("Content-Length", String(parsedRange.length));
    headers.set("Accept-Ranges", "bytes");
    headers.set("ETag", rangedObject.httpEtag);
    return new Response(rangedObject.body, { status: 206, headers });
  }

  const object = await env.AVATAR_BUCKET.get(key);
  if (!object) {
    return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_HEADERS);
  }

  const headers = new Headers(ASSET_HEADERS);
  object.writeHttpMetadata(headers);
  headers.set("Cache-Control", ASSET_CACHE_CONTROL);
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  if (!headers.has("Content-Type")) {
    headers.set("Content-Type", guessContentType(key));
  }
  headers.set("Content-Length", String(object.size));
  headers.set("Accept-Ranges", "bytes");
  headers.set("ETag", object.httpEtag);
  return new Response(object.body, { status: 200, headers });
}

async function handleRealtimeToken(
  request: Request,
  env: Env,
  identity: string
): Promise<Response> {
  if (!checkSameOrigin(request)) {
    return jsonResponse({ error: "Forbidden: invalid origin" }, 403);
  }
  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed" }, 405);
  }

  const rate = checkRateLimit("token", identity, TOKEN_RATE_LIMIT_PER_MIN);
  if (!rate.allowed) {
    return jsonResponse(
      { error: "Too many requests" },
      429,
      { "Retry-After": String(rate.retryAfterSec) }
    );
  }

  const incomingUrl = new URL(request.url);
  const queryModel = incomingUrl.searchParams.get("model");
  if (queryModel !== null && !ALLOWED_MODELS.has(queryModel)) {
    return jsonResponse({ error: "Disallowed model" }, 400);
  }

  const rawBody = await request.text();
  if (rawBody.trim().length > 0) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawBody);
    } catch {
      return jsonResponse({ error: "Invalid JSON body" }, 400);
    }
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      return jsonResponse({ error: "Invalid JSON body" }, 400);
    }
    const bodyModel = (parsed as Record<string, unknown>).model;
    if (bodyModel !== undefined) {
      if (typeof bodyModel !== "string" || !ALLOWED_MODELS.has(bodyModel)) {
        return jsonResponse({ error: "Disallowed model" }, 400);
      }
    }
  }

  const apiKey = env.XAI_API_KEY?.trim();
  if (!apiKey) {
    return jsonResponse({ error: "XAI_API_KEY not configured", fallback: "mock" }, 501);
  }

  const upstream = await fetch(XAI_CLIENT_SECRETS_URL, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ expires_after: { seconds: 300 } }),
  });

  const text = await upstream.text();
  return new Response(text, {
    status: upstream.status,
    headers: {
      "Content-Type": upstream.headers.get("Content-Type") ?? "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function handleRealtimeWebSocket(
  request: Request,
  env: Env,
  identity: string
): Promise<Response> {
  if (!checkSameOrigin(request)) {
    return jsonResponse({ error: "Forbidden: invalid origin" }, 403);
  }

  const upgradeHeader = request.headers.get("Upgrade");
  if (!upgradeHeader || upgradeHeader.toLowerCase() !== "websocket") {
    return jsonResponse({ error: "Expected Upgrade: websocket" }, 426);
  }

  const rate = checkRateLimit("ws", identity, WS_RATE_LIMIT_PER_MIN);
  if (!rate.allowed) {
    return jsonResponse(
      { error: "Too many requests" },
      429,
      { "Retry-After": String(rate.retryAfterSec) }
    );
  }

  const incomingUrl = new URL(request.url);
  const modelParam = incomingUrl.searchParams.get("model");
  const selectedModel = modelParam ?? DEFAULT_VOICE_MODEL;
  if (!ALLOWED_MODELS.has(selectedModel)) {
    return jsonResponse({ error: "Disallowed model" }, 400);
  }

  const apiKey = env.XAI_API_KEY?.trim();
  if (!apiKey) {
    return jsonResponse({ error: "XAI_API_KEY not configured", fallback: "mock" }, 501);
  }

  const upstreamUrl = new URL(XAI_REALTIME_UPSTREAM_URL);
  upstreamUrl.searchParams.set("model", selectedModel);

  const upstreamResponse = await fetch(upstreamUrl.toString(), {
    headers: {
      Upgrade: "websocket",
      Authorization: `Bearer ${apiKey}`,
    },
  });

  const upstreamWs = upstreamResponse.webSocket;
  if (!upstreamWs) {
    const errText = await upstreamResponse.text().catch(() => "Upstream WebSocket upgrade failed");
    return jsonResponse(
      {
        error: "Failed to upgrade upstream xAI Realtime socket",
        status: upstreamResponse.status,
        detail: errText.slice(0, 300),
      },
      502
    );
  }

  const pair = new WebSocketPair();
  const [clientWs, serverWs] = Object.values(pair);

  serverWs.accept();
  upstreamWs.accept();

  const safeClose = (ws: WebSocket, code = 1000, reason = "") => {
    try {
      ws.close(code, reason);
    } catch {
      // Socket already closed.
    }
  };

  serverWs.addEventListener("message", (event) => {
    try {
      upstreamWs.send(event.data);
    } catch {
      safeClose(serverWs, 1011, "upstream send failed");
    }
  });
  upstreamWs.addEventListener("message", (event) => {
    try {
      serverWs.send(event.data);
    } catch {
      safeClose(upstreamWs, 1011, "client send failed");
    }
  });

  serverWs.addEventListener("close", (event) => {
    safeClose(upstreamWs, event.code || 1000, event.reason || "");
  });
  upstreamWs.addEventListener("close", (event) => {
    safeClose(serverWs, event.code || 1000, event.reason || "");
  });

  serverWs.addEventListener("error", () => {
    safeClose(upstreamWs, 1011, "client socket error");
  });
  upstreamWs.addEventListener("error", () => {
    safeClose(upstreamWs, 1011, "upstream socket error");
  });

  return new Response(null, {
    status: 101,
    webSocket: clientWs,
  });
}

async function handleStaticAsset(request: Request, env: Env): Promise<Response> {
  const response = await env.ASSETS.fetch(request);
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(COOP_COEP_HEADERS)) {
    headers.set(key, value);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const { pathname } = url;

    let identity = "ip:unknown";
    if (pathname === "/api" || pathname.startsWith("/api/")) {
      const access = await verifyCloudflareAccessJwt(request, env);
      if (!access.ok) {
        return jsonResponse({ error: "Forbidden" }, 403);
      }
      identity = getIdentityKey(request, access.email);
    }

    if (pathname === "/api/health") {
      return handleHealth(env);
    }
    if (pathname.startsWith("/api/assets/")) {
      const key = pathname.slice("/api/assets/".length);
      return handleAssetRequest(request, env, key);
    }
    if (pathname === "/api/realtime/token") {
      return handleRealtimeToken(request, env, identity);
    }
    if (pathname === "/api/realtime/ws") {
      return handleRealtimeWebSocket(request, env, identity);
    }
    if (pathname === "/api" || pathname.startsWith("/api/")) {
      return jsonResponse({ error: "Not found" }, 404, {
        "Cross-Origin-Resource-Policy": "same-origin",
      });
    }

    return handleStaticAsset(request, env);
  },
} satisfies ExportedHandler<Env>;
