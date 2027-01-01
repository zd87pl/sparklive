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
const FALLBACK_MODELS = ["gemini-helium-xhigh"] as const;
const XAI_CLIENT_SECRETS_URL = "https://api.x.ai/v1/realtime/client_secrets";
const XAI_REALTIME_UPSTREAM_URL = "https://api.x.ai/v1/realtime";
const ASSET_CACHE_CONTROL = "private, max-age=86400";

const ASSET_CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Range, Content-Type, Authorization",
  "Access-Control-Expose-Headers": "Content-Length, Content-Range, Accept-Ranges, ETag",
  "Cross-Origin-Resource-Policy": "cross-origin",
  "Cache-Control": ASSET_CACHE_CONTROL,
};

const COOP_COEP_HEADERS: Record<string, string> = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

function jsonResponse(body: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...extraHeaders,
      "Cache-Control": "no-store",
    },
  });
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

function parseByteRange(rangeHeader: string, totalSize: number): { offset: number; length: number } | null {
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
    return new Response(null, { status: 204, headers: ASSET_CORS_HEADERS });
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    return jsonResponse({ error: "Method not allowed" }, 405, ASSET_CORS_HEADERS);
  }

  if (!env.AVATAR_BUCKET) {
    return jsonResponse(
      { error: "AVATAR_BUCKET R2 binding not configured" },
      503,
      ASSET_CORS_HEADERS
    );
  }

  const key = sanitizeAssetKey(rawKey);
  if (!key) {
    return jsonResponse({ error: "Invalid asset key" }, 400, ASSET_CORS_HEADERS);
  }

  if (request.method === "HEAD") {
    const head = await env.AVATAR_BUCKET.head(key);
    if (!head) {
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_CORS_HEADERS);
    }
    const headers = new Headers(ASSET_CORS_HEADERS);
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
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_CORS_HEADERS);
    }
    const parsedRange = parseByteRange(rangeHeader, head.size);
    if (!parsedRange) {
      const headers = new Headers(ASSET_CORS_HEADERS);
      headers.set("Content-Range", `bytes */${head.size}`);
      return new Response(null, { status: 416, headers });
    }

    const rangedObject = await env.AVATAR_BUCKET.get(key, {
      range: { offset: parsedRange.offset, length: parsedRange.length },
    });
    if (!rangedObject) {
      return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_CORS_HEADERS);
    }

    const headers = new Headers(ASSET_CORS_HEADERS);
    rangedObject.writeHttpMetadata(headers);
    headers.set("Cache-Control", ASSET_CACHE_CONTROL);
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
    return jsonResponse({ error: `Asset not found: ${key}` }, 404, ASSET_CORS_HEADERS);
  }

  const headers = new Headers(ASSET_CORS_HEADERS);
  object.writeHttpMetadata(headers);
  headers.set("Cache-Control", ASSET_CACHE_CONTROL);
  if (!headers.has("Content-Type")) {
    headers.set("Content-Type", guessContentType(key));
  }
  headers.set("Content-Length", String(object.size));
  headers.set("Accept-Ranges", "bytes");
  headers.set("ETag", object.httpEtag);
  return new Response(object.body, { status: 200, headers });
}

async function handleRealtimeToken(request: Request, env: Env): Promise<Response> {
  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed" }, 405);
  }
  const apiKey = env.XAI_API_KEY?.trim();
  if (!apiKey) {
    return jsonResponse(
      { error: "XAI_API_KEY not configured", fallback: "mock" },
      501
    );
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

async function handleRealtimeWebSocket(request: Request, env: Env): Promise<Response> {
  const apiKey = env.XAI_API_KEY?.trim();
  if (!apiKey) {
    return jsonResponse(
      { error: "XAI_API_KEY not configured", fallback: "mock" },
      501
    );
  }

  const upgradeHeader = request.headers.get("Upgrade");
  if (!upgradeHeader || upgradeHeader.toLowerCase() !== "websocket") {
    return jsonResponse({ error: "Expected Upgrade: websocket" }, 426);
  }

  const incomingUrl = new URL(request.url);
  const upstreamUrl = new URL(XAI_REALTIME_UPSTREAM_URL);
  const modelParam = incomingUrl.searchParams.get("model");
  if (modelParam) {
    upstreamUrl.searchParams.set("model", modelParam);
  } else {
    upstreamUrl.searchParams.set("model", "grok-voice-latest");
  }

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
      { error: "Failed to upgrade upstream xAI Realtime socket", status: upstreamResponse.status, detail: errText.slice(0, 300) },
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
    safeClose(serverWs, 1011, "upstream socket error");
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

    if (pathname === "/api" || pathname.startsWith("/api/")) {
      const access = await verifyCloudflareAccessJwt(request, env);
      if (!access.ok) {
        return jsonResponse({ error: "Forbidden" }, 403);
      }
    }

    if (pathname === "/api/health") {
      return handleHealth(env);
    }
    if (pathname.startsWith("/api/assets/")) {
      const key = pathname.slice("/api/assets/".length);
      return handleAssetRequest(request, env, key);
    }
    if (pathname === "/api/realtime/token") {
      return handleRealtimeToken(request, env);
    }
    if (pathname === "/api/realtime/ws") {
      return handleRealtimeWebSocket(request, env);
    }

    return handleStaticAsset(request, env);
  },
} satisfies ExportedHandler<Env>;
