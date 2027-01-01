// SPDX-License-Identifier: Apache-2.0
// Local unit & integration tests for Cloudflare Access JWT verification and Worker API guards.

import assert from "node:assert/strict";
import { File } from "node:buffer";
import { execFileSync } from "node:child_process";
import { webcrypto } from "node:crypto";
import { dirname, join } from "node:path";
import { afterEach, before, beforeEach, describe, it } from "node:test";
import { fileURLToPath } from "node:url";

if (!globalThis.File) {
  Object.defineProperty(globalThis, "File", {
    value: File,
    configurable: true,
  });
}
if (!String.prototype.toWellFormed) {
  // Ubuntu Node 18.19.1 ships an undici build that calls String.prototype.toWellFormed.
  Object.defineProperty(String.prototype, "toWellFormed", {
    value() {
      return String(this);
    },
    configurable: true,
  });
}
if (!globalThis.crypto) {
  Object.defineProperty(globalThis, "crypto", {
    value: webcrypto,
    configurable: true,
  });
}

const TEST_DIR = dirname(fileURLToPath(import.meta.url));
const WORKER_DIR = join(TEST_DIR, "..");
const ESBUILD_BIN = join(WORKER_DIR, "node_modules", ".bin", "esbuild");

const TEAM_DOMAIN = "https://0x7d0.cloudflareaccess.com";
const CERTS_URL = `${TEAM_DOMAIN}/cdn-cgi/access/certs`;
const AUD = "cb9bde3c1454822ca37d6ace6505c42edcf19ea147dd53254a9cb02d69b3cd4c";
const ALLOWED_EMAIL = "zd@pm.me";
const ACCESS_HEADER = "Cf-Access-Jwt-Assertion";
const WORKER_ORIGIN = "https://worker.example";

function base64UrlEncodeBytes(bytes) {
  return Buffer.from(bytes)
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

function base64UrlEncodeJson(obj) {
  return base64UrlEncodeBytes(Buffer.from(JSON.stringify(obj), "utf8"));
}

async function generateSigningKeyPair(kid) {
  const keyPair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"]
  );
  const publicJwk = await crypto.subtle.exportKey("jwk", keyPair.publicKey);
  return {
    kid,
    privateKey: keyPair.privateKey,
    publicKey: keyPair.publicKey,
    jwk: {
      kid,
      kty: publicJwk.kty,
      alg: "RS256",
      use: "sig",
      n: publicJwk.n,
      e: publicJwk.e,
    },
  };
}

async function signJwt(key, payload, headerOverrides = {}) {
  const header = { alg: "RS256", typ: "JWT", kid: key.kid, ...headerOverrides };
  const headerB64 = base64UrlEncodeJson(header);
  const payloadB64 = base64UrlEncodeJson(payload);
  const signingInput = new TextEncoder().encode(`${headerB64}.${payloadB64}`);
  const signature = new Uint8Array(
    await crypto.subtle.sign({ name: "RSASSA-PKCS1-v1_5" }, key.privateKey, signingInput)
  );
  return `${headerB64}.${payloadB64}.${base64UrlEncodeBytes(signature)}`;
}

function validPayload(overrides = {}) {
  const nowSec = Math.floor(Date.now() / 1000);
  return {
    iss: TEAM_DOMAIN,
    aud: [AUD],
    email: ALLOWED_EMAIL,
    iat: nowSec - 10,
    exp: nowSec + 300,
    ...overrides,
  };
}

function makeEnv(overrides = {}) {
  const r2Body = new TextEncoder().encode("0123456789abcdef");
  const onnxBody = new TextEncoder().encode("onnx-q4-stub-bytes");
  const store = new Map([
    ["juicer-avatar.zip", { body: r2Body, contentType: "application/zip", etag: '"etag-1"' }],
    ["wav2arkit_q4.onnx", { body: onnxBody, contentType: "application/octet-stream", etag: '"etag-2"' }],
  ]);
  return {
    CF_ACCESS_TEAM_DOMAIN: TEAM_DOMAIN,
    CF_ACCESS_AUD: AUD,
    CF_ACCESS_ALLOWED_EMAIL: ALLOWED_EMAIL,
    ASSETS: {
      async fetch(req) {
        return new Response(`static:${new URL(req.url).pathname}`, {
          status: 200,
          headers: { "Content-Type": "text/plain" },
        });
      },
    },
    AVATAR_BUCKET: {
      async head(key) {
        const entry = store.get(key);
        if (!entry) return null;
        return {
          size: entry.body.byteLength,
          httpEtag: entry.etag,
          httpMetadata: { contentType: entry.contentType, cacheControl: "public, max-age=31536000" },
        };
      },
      async get(key, options) {
        const entry = store.get(key);
        if (!entry) return null;
        const slice = options?.range
          ? entry.body.slice(options.range.offset, options.range.offset + options.range.length)
          : entry.body;
        return {
          body: slice,
          size: entry.body.byteLength,
          httpEtag: entry.etag,
          writeHttpMetadata(headers) {
            headers.set("Content-Type", entry.contentType);
            headers.set("Cache-Control", "public, max-age=31536000");
          },
        };
      },
    },
    ...overrides,
  };
}

async function assertForbiddenNoStore(response, leakedToken) {
  assert.equal(response.status, 403);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.match(response.headers.get("Content-Type") ?? "", /application\/json/);
  const text = await response.text();
  assert.deepEqual(JSON.parse(text), { error: "Forbidden" });
  if (leakedToken) {
    assert.equal(text.includes(leakedToken), false);
    for (const value of response.headers.values()) {
      assert.equal(value.includes(leakedToken), false);
    }
  }
}

class FakeWebSocket {
  accept() {}
  send() {}
  close() {}
  addEventListener() {}
}

describe("Cloudflare Access JWT verification", () => {
  let worker;
  let resetAccessCertCache;
  let resetRateLimits;
  let primaryKey;
  let rotatedKey;
  let foreignKey;
  let originalFetch;
  let originalDateNow;
  let originalWebSocketPair;
  let originalResponse;

  before(async () => {
    const bundled = execFileSync(
      ESBUILD_BIN,
      ["--bundle", "--format=esm", "--platform=neutral", "--sourcefile=test-entry.ts", "--loader=ts"],
      {
        cwd: WORKER_DIR,
        input: [
          'export { default as worker, resetRateLimits } from "./src/index.ts";',
          'export { resetAccessCertCache } from "./src/access.ts";',
        ].join("\n"),
        encoding: "utf8",
        maxBuffer: 8 * 1024 * 1024,
      }
    );
    const mod = await import(`data:text/javascript;base64,${Buffer.from(bundled, "utf8").toString("base64")}`);
    worker = mod.worker;
    resetAccessCertCache = mod.resetAccessCertCache;
    resetRateLimits = mod.resetRateLimits;

    [primaryKey, rotatedKey, foreignKey] = await Promise.all([
      generateSigningKeyPair("kid-primary"),
      generateSigningKeyPair("kid-rotated"),
      generateSigningKeyPair("kid-primary"),
    ]);
  });

  beforeEach(() => {
    originalFetch = globalThis.fetch;
    originalDateNow = Date.now;
    originalWebSocketPair = globalThis.WebSocketPair;
    originalResponse = globalThis.Response;
    resetAccessCertCache();
    resetRateLimits();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    Date.now = originalDateNow;
    globalThis.Response = originalResponse;
    if (originalWebSocketPair === undefined) {
      delete globalThis.WebSocketPair;
    } else {
      globalThis.WebSocketPair = originalWebSocketPair;
    }
    resetAccessCertCache();
    resetRateLimits();
  });

  function mockCerts(jwks = { keys: [primaryKey.jwk] }, onFetch) {
    let calls = 0;
    globalThis.fetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url === CERTS_URL) {
        calls += 1;
        if (onFetch) {
          return onFetch(calls, url, init);
        }
        return new Response(JSON.stringify(jwks), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };
    return () => calls;
  }

  it("allows valid tokens across protected API endpoints and preserves WebSocket 101", async () => {
    const token = await signJwt(primaryKey, validPayload());
    const stringAudToken = await signJwt(
      primaryKey,
      validPayload({ aud: AUD, nbf: Math.floor(Date.now() / 1000) - 5 })
    );
    const getCertCalls = mockCerts();
    const env = makeEnv({ XAI_API_KEY: "stub-key" });

    // /api/health
    const healthRes = await worker.fetch(
      new Request("https://worker.example/api/health", {
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(healthRes.status, 200);
    const healthJson = await healthRes.json();
    assert.equal(healthJson.ok, true);
    assert.equal(healthJson.voiceProvider, "xai");

    // String aud + valid past nbf
    const stringAudRes = await worker.fetch(
      new Request("https://worker.example/api/health", {
        headers: { [ACCESS_HEADER]: stringAudToken },
      }),
      env
    );
    assert.equal(stringAudRes.status, 200);

    // OPTIONS /api/assets/*
    const optionsRes = await worker.fetch(
      new Request("https://worker.example/api/assets/juicer-avatar.zip", {
        method: "OPTIONS",
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(optionsRes.status, 204);
    assert.equal(optionsRes.headers.get("Cache-Control"), "private, max-age=86400");
    assert.equal(optionsRes.headers.get("Access-Control-Allow-Origin"), null);
    assert.equal(optionsRes.headers.get("Cross-Origin-Resource-Policy"), "same-origin");

    // HEAD /api/assets/*
    const headRes = await worker.fetch(
      new Request("https://worker.example/api/assets/juicer-avatar.zip", {
        method: "HEAD",
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(headRes.status, 200);
    assert.equal(headRes.headers.get("Cache-Control"), "private, max-age=86400");
    assert.equal(headRes.headers.get("Access-Control-Allow-Origin"), null);
    assert.equal(headRes.headers.get("Cross-Origin-Resource-Policy"), "same-origin");

    // Full GET /api/assets/* overrides R2 public metadata with private cache control & same-origin CORP
    const getAssetRes = await worker.fetch(
      new Request("https://worker.example/api/assets/juicer-avatar.zip", {
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(getAssetRes.status, 200);
    assert.equal(getAssetRes.headers.get("Cache-Control"), "private, max-age=86400");
    assert.equal(getAssetRes.headers.get("Access-Control-Allow-Origin"), null);
    assert.equal(getAssetRes.headers.get("Cross-Origin-Resource-Policy"), "same-origin");
    assert.equal(await getAssetRes.text(), "0123456789abcdef");

    // Allowlisted quantized ONNX model asset succeeds with no wildcard CORS
    const onnxRes = await worker.fetch(
      new Request("https://worker.example/api/assets/wav2arkit_q4.onnx", {
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(onnxRes.status, 200);
    assert.equal(onnxRes.headers.get("Access-Control-Allow-Origin"), null);
    assert.equal(onnxRes.headers.get("Cross-Origin-Resource-Policy"), "same-origin");
    assert.equal(await onnxRes.text(), "onnx-q4-stub-bytes");

    // Ranged GET /api/assets/* overrides R2 public metadata with private cache control
    const rangeAssetRes = await worker.fetch(
      new Request("https://worker.example/api/assets/juicer-avatar.zip", {
        headers: { [ACCESS_HEADER]: token, Range: "bytes=0-3" },
      }),
      env
    );
    assert.equal(rangeAssetRes.status, 206);
    assert.equal(rangeAssetRes.headers.get("Cache-Control"), "private, max-age=86400");
    assert.equal(rangeAssetRes.headers.get("Content-Range"), "bytes 0-3/16");
    assert.equal(await rangeAssetRes.text(), "0123");

    // Non-allowlisted asset keys return 404
    const notFoundRes = await worker.fetch(
      new Request("https://worker.example/api/assets/missing.zip", {
        headers: { [ACCESS_HEADER]: token },
      }),
      env
    );
    assert.equal(notFoundRes.status, 404);
    assert.equal(notFoundRes.headers.get("Cache-Control"), "no-store");

    // POST /api/realtime/token with matching Origin
    globalThis.fetch = async (input) => {
      const url = typeof input === "string" ? input : input.url;
      if (url === "https://api.x.ai/v1/realtime/client_secrets") {
        return new Response(JSON.stringify({ value: "ephemeral" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };
    const tokenRes = await worker.fetch(
      new Request("https://worker.example/api/realtime/token", {
        method: "POST",
        headers: {
          [ACCESS_HEADER]: token,
          Origin: WORKER_ORIGIN,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ model: "grok-voice-latest" }),
      }),
      env
    );
    assert.equal(tokenRes.status, 200);
    assert.deepEqual(await tokenRes.json(), { value: "ephemeral" });

    // GET /api/realtime/ws with matching Origin preserves 101 and webSocket object.
    const pairClient = new FakeWebSocket();
    const pairServer = new FakeWebSocket();
    const upstreamWs = new FakeWebSocket();
    globalThis.WebSocketPair = class {
      constructor() {
        this[0] = pairClient;
        this[1] = pairServer;
      }
    };
    const NativeResponse = originalResponse;
    globalThis.Response = class extends NativeResponse {
      constructor(body, init) {
        if (init?.status === 101 && init?.webSocket) {
          return { status: 101, webSocket: init.webSocket, headers: new Headers(init.headers) };
        }
        super(body, init);
      }
    };
    globalThis.fetch = async (input) => {
      const url = typeof input === "string" ? input : input.url;
      if (url.startsWith("https://api.x.ai/v1/realtime")) {
        return {
          status: 101,
          webSocket: upstreamWs,
          text: async () => "",
        };
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };
    const wsRes = await worker.fetch(
      new Request("https://worker.example/api/realtime/ws?model=grok-voice-latest", {
        headers: {
          [ACCESS_HEADER]: token,
          Origin: WORKER_ORIGIN,
          Upgrade: "websocket",
        },
      }),
      env
    );
    assert.equal(wsRes.status, 101);
    assert.equal(wsRes.webSocket, pairClient);

    // Certs were fetched only once and reused from cache.
    assert.equal(getCertCalls(), 1);
  });

  it("rejects missing header on all /api and /api/* routes with no bypasses", async () => {
    const getCertCalls = mockCerts();
    const env = makeEnv();
    const token = await signJwt(primaryKey, validPayload());

    const cases = [
      new Request("https://worker.example/api"),
      new Request("https://worker.example/api/"),
      new Request("https://worker.example/api/health"),
      new Request("https://worker.example/api/health", { method: "OPTIONS" }),
      new Request("https://worker.example/api/assets/juicer-avatar.zip"),
      new Request("https://worker.example/api/assets/juicer-avatar.zip", { method: "OPTIONS" }),
      new Request("https://worker.example/api/realtime/token", { method: "POST" }),
      new Request("https://worker.example/api/realtime/ws", { headers: { Upgrade: "websocket" } }),
      new Request("https://worker.example/api/unknown"),
      new Request("http://localhost:8787/api/health"),
      new Request(`https://worker.example/api/health?cf_access_jwt_assertion=${token}&token=${token}&bypass=1`),
    ];

    for (const req of cases) {
      const res = await worker.fetch(req, env);
      await assertForbiddenNoStore(res, token);
    }
    assert.equal(getCertCalls(), 0);
  });

  it("leaves static frontend asset requests untouched", async () => {
    const getCertCalls = mockCerts();
    const env = makeEnv();
    const res = await worker.fetch(new Request("https://worker.example/"), env);
    assert.equal(res.status, 200);
    assert.equal(await res.text(), "static:/");
    assert.equal(res.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
    assert.equal(res.headers.get("Cross-Origin-Embedder-Policy"), "credentialless");
    assert.equal(getCertCalls(), 0);
  });

  it("rejects malformed tokens", async () => {
    const getCertCalls = mockCerts();
    const env = makeEnv();
    const valid = await signJwt(primaryKey, validPayload());
    const [h, p, s] = valid.split(".");
    const noKidToken = await signJwt(primaryKey, validPayload(), { kid: "" });
    const critToken = await signJwt(primaryKey, validPayload(), { crit: ["exp"] });
    const nonJsonToken = `${base64UrlEncodeBytes(Buffer.from("{bad"))}.${p}.${s}`;
    const badBase64Token = `${h}.${p}.invalid+sig=`;
    const nonCanonicalToken = `${h}.${p}.${s.slice(0, -1)}B`;

    const badTokens = [
      "",
      "not-a-jwt",
      "a.b",
      "a.b.c.d",
      "..",
      `${h}.${p}.`,
      `Bearer ${valid}`,
      noKidToken,
      critToken,
      nonJsonToken,
      badBase64Token,
      nonCanonicalToken,
      `a.${"b".repeat(17000)}.c`,
    ];

    for (const token of badTokens) {
      const res = await worker.fetch(
        new Request("https://worker.example/api/health", {
          headers: { [ACCESS_HEADER]: token },
        }),
        env
      );
      await assertForbiddenNoStore(res, token || undefined);
    }
    assert.equal(getCertCalls(), 0);
  });

  it("rejects bad signatures and tampered payloads", async () => {
    mockCerts();
    const env = makeEnv();

    const wrongKeyToken = await signJwt(foreignKey, validPayload());
    await assertForbiddenNoStore(
      await worker.fetch(
        new Request("https://worker.example/api/health", {
          headers: { [ACCESS_HEADER]: wrongKeyToken },
        }),
        env
      ),
      wrongKeyToken
    );

    const valid = await signJwt(primaryKey, validPayload());
    const [h, , s] = valid.split(".");
    const tamperedPayload = base64UrlEncodeJson(validPayload({ exp: Math.floor(Date.now() / 1000) + 9999 }));
    const tamperedToken = `${h}.${tamperedPayload}.${s}`;
    await assertForbiddenNoStore(
      await worker.fetch(
        new Request("https://worker.example/api/health", {
          headers: { [ACCESS_HEADER]: tamperedToken },
        }),
        env
      ),
      tamperedToken
    );
  });

  it("rejects wrong algorithms", async () => {
    const getCertCalls = mockCerts();
    const env = makeEnv();

    for (const alg of ["none", "HS256", "RS384", "ES256"]) {
      const token = await signJwt(primaryKey, validPayload(), { alg });
      await assertForbiddenNoStore(
        await worker.fetch(
          new Request("https://worker.example/api/health", {
            headers: { [ACCESS_HEADER]: token },
          }),
          env
        ),
        token
      );
    }
    assert.equal(getCertCalls(), 0);
  });

  it("rejects wrong issuer, wrong audience, expired, invalid nbf, and wrong email", async () => {
    const getCertCalls = mockCerts();
    const env = makeEnv();
    const nowSec = Math.floor(Date.now() / 1000);

    const invalidPayloads = [
      validPayload({ iss: "https://other.cloudflareaccess.com" }),
      validPayload({ iss: `${TEAM_DOMAIN}/` }),
      validPayload({ aud: ["wrong-aud"] }),
      validPayload({ aud: "wrong-aud" }),
      validPayload({ aud: [AUD, 123] }),
      validPayload({ exp: nowSec - 1 }),
      validPayload({ exp: nowSec }),
      validPayload({ exp: String(nowSec + 300) }),
      validPayload({ exp: undefined }),
      validPayload({ nbf: nowSec + 60 }),
      validPayload({ nbf: null }),
      validPayload({ nbf: String(nowSec - 10) }),
      validPayload({ email: "other@pm.me" }),
      validPayload({ email: "ZD@pm.me" }),
      validPayload({ email: undefined }),
    ];

    for (const payload of invalidPayloads) {
      const token = await signJwt(primaryKey, payload);
      await assertForbiddenNoStore(
        await worker.fetch(
          new Request("https://worker.example/api/health", {
            headers: { [ACCESS_HEADER]: token },
          }),
          env
        ),
        token
      );
    }
    assert.equal(getCertCalls(), 0);
  });

  it("fails closed when configuration is missing or invalid", async () => {
    const getCertCalls = mockCerts();
    const token = await signJwt(primaryKey, validPayload());

    const badEnvs = [
      makeEnv({ CF_ACCESS_TEAM_DOMAIN: undefined }),
      makeEnv({ CF_ACCESS_TEAM_DOMAIN: "" }),
      makeEnv({ CF_ACCESS_TEAM_DOMAIN: "http://0x7d0.cloudflareaccess.com" }),
      makeEnv({ CF_ACCESS_TEAM_DOMAIN: `${TEAM_DOMAIN}/` }),
      makeEnv({ CF_ACCESS_AUD: undefined }),
      makeEnv({ CF_ACCESS_AUD: "   " }),
      makeEnv({ CF_ACCESS_ALLOWED_EMAIL: undefined }),
      makeEnv({ CF_ACCESS_ALLOWED_EMAIL: "" }),
    ];

    for (const env of badEnvs) {
      await assertForbiddenNoStore(
        await worker.fetch(
          new Request("https://worker.example/api/health", {
            headers: { [ACCESS_HEADER]: token },
          }),
          env
        ),
        token
      );
    }
    assert.equal(getCertCalls(), 0);
  });

  it("fails closed when certificate fetch fails, returns empty keys, or has duplicate kid", async () => {
    const env = makeEnv();
    const token = await signJwt(primaryKey, validPayload());

    mockCerts(undefined, () => new Response("error", { status: 500 }));
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: token } }), env),
      token
    );

    mockCerts(undefined, () => {
      throw new Error("network down");
    });
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: token } }), env),
      token
    );

    mockCerts({ keys: [] });
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: token } }), env),
      token
    );

    mockCerts({ keys: [primaryKey.jwk, { ...foreignKey.jwk, kid: primaryKey.kid }] });
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: token } }), env),
      token
    );
  });

  it("caches keys, rate-limits unknown kid refreshes, rotates keys, and fails closed after TTL expiry", async () => {
    const baseMs = Date.now();
    let fakeNow = baseMs;
    Date.now = () => fakeNow;

    let phase = "primary";
    const getCertCalls = mockCerts(undefined, () => {
      if (phase === "primary") {
        return new Response(JSON.stringify({ keys: [primaryKey.jwk] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (phase === "rotated") {
        return new Response(JSON.stringify({ keys: [primaryKey.jwk, rotatedKey.jwk] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("down", { status: 503 });
    });

    const env = makeEnv();
    const primaryToken = await signJwt(primaryKey, validPayload({ exp: Math.floor(baseMs / 1000) + 3600 }));
    const rotatedToken = await signJwt(rotatedKey, validPayload({ exp: Math.floor(baseMs / 1000) + 3600 }));

    // Initial fetch populates cache.
    assert.equal(
      (await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: primaryToken } }), env)).status,
      200
    );
    assert.equal(getCertCalls(), 1);

    // Unknown kid inside 30s rate-limit window does not trigger a refetch.
    phase = "rotated";
    fakeNow = baseMs + 5_000;
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: rotatedToken } }), env),
      rotatedToken
    );
    assert.equal(getCertCalls(), 1);

    // Unknown kid after 30s triggers refresh and succeeds with rotated key.
    fakeNow = baseMs + 31_000;
    assert.equal(
      (await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: rotatedToken } }), env)).status,
      200
    );
    assert.equal(getCertCalls(), 2);

    // Cached rotated key avoids extra fetches before TTL expires.
    fakeNow = baseMs + 120_000;
    assert.equal(
      (await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: rotatedToken } }), env)).status,
      200
    );
    assert.equal(getCertCalls(), 2);

    // After 10m TTL expiry, cert fetch failure fails closed rather than reusing expired key.
    phase = "fail";
    fakeNow = baseMs + 31_000 + 10 * 60 * 1000 + 1000;
    await assertForbiddenNoStore(
      await worker.fetch(new Request("https://worker.example/api/health", { headers: { [ACCESS_HEADER]: rotatedToken } }), env),
      rotatedToken
    );
    assert.equal(getCertCalls(), 3);
  });

  it("accepts CF_Authorization cookie for realtime token and WS upgrades, but never falls back when header is invalid", async () => {
    const token = await signJwt(primaryKey, validPayload());
    const env = makeEnv({ XAI_API_KEY: "stub-key" });
    const pairClient = new FakeWebSocket();
    const pairServer = new FakeWebSocket();
    const upstreamWs = new FakeWebSocket();

    globalThis.WebSocketPair = class {
      constructor() {
        this[0] = pairClient;
        this[1] = pairServer;
      }
    };
    const NativeResponse = originalResponse;
    globalThis.Response = class extends NativeResponse {
      constructor(body, init) {
        if (init?.status === 101 && init?.webSocket) {
          return { status: 101, webSocket: init.webSocket, headers: new Headers(init.headers) };
        }
        super(body, init);
      }
    };
    globalThis.fetch = async (input) => {
      const url = typeof input === "string" ? input : input.url;
      if (url === CERTS_URL) {
        return new Response(JSON.stringify({ keys: [primaryKey.jwk] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "https://api.x.ai/v1/realtime/client_secrets") {
        return new Response(JSON.stringify({ value: "cookie-ephemeral" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("https://api.x.ai/v1/realtime")) {
        return { status: 101, webSocket: upstreamWs, text: async () => "" };
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };

    const cookieTokenRes = await worker.fetch(
      new Request("https://worker.example/api/realtime/token", {
        method: "POST",
        headers: {
          Cookie: `other=1; CF_Authorization=${token}`,
          Origin: WORKER_ORIGIN,
        },
      }),
      env
    );
    assert.equal(cookieTokenRes.status, 200);

    const cookieWsRes = await worker.fetch(
      new Request("https://worker.example/api/realtime/ws", {
        headers: {
          Cookie: `CF_Authorization=${token}`,
          Origin: WORKER_ORIGIN,
          Upgrade: "websocket",
        },
      }),
      env
    );
    assert.equal(cookieWsRes.status, 101);
    assert.equal(cookieWsRes.webSocket, pairClient);

    // Invalid explicit header must NOT fall back to a valid cookie.
    const badHeaderRes = await worker.fetch(
      new Request("https://worker.example/api/realtime/token", {
        method: "POST",
        headers: {
          [ACCESS_HEADER]: "invalid.jwt.value",
          Cookie: `CF_Authorization=${token}`,
          Origin: WORKER_ORIGIN,
        },
      }),
      env
    );
    await assertForbiddenNoStore(badHeaderRes, token);

    // Conflicting duplicate CF_Authorization cookies fail closed.
    const dupCookieRes = await worker.fetch(
      new Request("https://worker.example/api/health", {
        headers: {
          Cookie: `CF_Authorization=${token}; CF_Authorization=other.jwt.value`,
        },
      }),
      env
    );
    await assertForbiddenNoStore(dupCookieRes, token);
  });

  it("enforces strict same-origin Origin checks on /api/realtime/token and /api/realtime/ws", async () => {
    const token = await signJwt(primaryKey, validPayload());
    const env = makeEnv({ XAI_API_KEY: "stub-key" });
    mockCerts();

    const badOrigins = [null, "https://evil.example", "http://worker.example", "null"];
    for (const origin of badOrigins) {
      const tokenHeaders = { [ACCESS_HEADER]: token };
      const wsHeaders = { [ACCESS_HEADER]: token, Upgrade: "websocket" };
      if (origin !== null) {
        tokenHeaders.Origin = origin;
        wsHeaders.Origin = origin;
      }

      const tokenRes = await worker.fetch(
        new Request("https://worker.example/api/realtime/token", {
          method: "POST",
          headers: tokenHeaders,
        }),
        env
      );
      assert.equal(tokenRes.status, 403);

      const wsRes = await worker.fetch(
        new Request("https://worker.example/api/realtime/ws", {
          headers: wsHeaders,
        }),
        env
      );
      assert.equal(wsRes.status, 403);
    }
  });

  it("enforces per-identity rate limits on /api/realtime/token (15/min) and /api/realtime/ws (10/min)", async () => {
    const token = await signJwt(primaryKey, validPayload());
    const env = makeEnv({ XAI_API_KEY: "stub-key" });
    const pairClient = new FakeWebSocket();
    const pairServer = new FakeWebSocket();
    const upstreamWs = new FakeWebSocket();

    globalThis.WebSocketPair = class {
      constructor() {
        this[0] = pairClient;
        this[1] = pairServer;
      }
    };
    const NativeResponse = originalResponse;
    globalThis.Response = class extends NativeResponse {
      constructor(body, init) {
        if (init?.status === 101 && init?.webSocket) {
          return { status: 101, webSocket: init.webSocket, headers: new Headers(init.headers) };
        }
        super(body, init);
      }
    };
    globalThis.fetch = async (input) => {
      const url = typeof input === "string" ? input : input.url;
      if (url === CERTS_URL) {
        return new Response(JSON.stringify({ keys: [primaryKey.jwk] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "https://api.x.ai/v1/realtime/client_secrets") {
        return new Response(JSON.stringify({ value: "ephemeral" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("https://api.x.ai/v1/realtime")) {
        return { status: 101, webSocket: upstreamWs, text: async () => "" };
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };

    for (let i = 0; i < 15; i++) {
      const res = await worker.fetch(
        new Request("https://worker.example/api/realtime/token", {
          method: "POST",
          headers: { [ACCESS_HEADER]: token, Origin: WORKER_ORIGIN },
        }),
        env
      );
      assert.equal(res.status, 200, `token request ${i + 1} should succeed`);
    }
    const tokenLimited = await worker.fetch(
      new Request("https://worker.example/api/realtime/token", {
        method: "POST",
        headers: { [ACCESS_HEADER]: token, Origin: WORKER_ORIGIN },
      }),
      env
    );
    assert.equal(tokenLimited.status, 429);
    assert.ok(Number(tokenLimited.headers.get("Retry-After")) >= 1);

    for (let i = 0; i < 10; i++) {
      const res = await worker.fetch(
        new Request("https://worker.example/api/realtime/ws", {
          headers: {
            [ACCESS_HEADER]: token,
            Origin: WORKER_ORIGIN,
            Upgrade: "websocket",
          },
        }),
        env
      );
      assert.equal(res.status, 101, `ws upgrade ${i + 1} should succeed`);
    }
    const wsLimited = await worker.fetch(
      new Request("https://worker.example/api/realtime/ws", {
        headers: {
          [ACCESS_HEADER]: token,
          Origin: WORKER_ORIGIN,
          Upgrade: "websocket",
        },
      }),
      env
    );
    assert.equal(wsLimited.status, 429);
    assert.ok(Number(wsLimited.headers.get("Retry-After")) >= 1);
  });

  it("enforces model allowlist [grok-4.7, grok-voice-latest] and asset key allowlist", async () => {
    const token = await signJwt(primaryKey, validPayload());
    const env = makeEnv({ XAI_API_KEY: "stub-key" });
    globalThis.fetch = async (input) => {
      const url = typeof input === "string" ? input : input.url;
      if (url === CERTS_URL) {
        return new Response(JSON.stringify({ keys: [primaryKey.jwk] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url === "https://api.x.ai/v1/realtime/client_secrets") {
        return new Response(JSON.stringify({ value: "ephemeral" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    };

    // Allowed models on /api/realtime/token
    for (const model of ["grok-4.7", "grok-voice-latest"]) {
      const res = await worker.fetch(
        new Request("https://worker.example/api/realtime/token", {
          method: "POST",
          headers: {
            [ACCESS_HEADER]: token,
            Origin: WORKER_ORIGIN,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ model }),
        }),
        env
      );
      assert.equal(res.status, 200);
    }

    // Disallowed models on /api/realtime/token (body + query) and /api/realtime/ws
    const badBodyModel = await worker.fetch(
      new Request("https://worker.example/api/realtime/token", {
        method: "POST",
        headers: {
          [ACCESS_HEADER]: token,
          Origin: WORKER_ORIGIN,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ model: "gpt-4o-realtime" }),
      }),
      env
    );
    assert.equal(badBodyModel.status, 400);

    const badQueryModel = await worker.fetch(
      new Request("https://worker.example/api/realtime/token?model=unauthorized-model", {
        method: "POST",
        headers: { [ACCESS_HEADER]: token, Origin: WORKER_ORIGIN },
      }),
      env
    );
    assert.equal(badQueryModel.status, 400);

    const badWsModel = await worker.fetch(
      new Request("https://worker.example/api/realtime/ws?model=unauthorized-model", {
        headers: {
          [ACCESS_HEADER]: token,
          Origin: WORKER_ORIGIN,
          Upgrade: "websocket",
        },
      }),
      env
    );
    assert.equal(badWsModel.status, 400);

    // Asset key allowlist: only juicer-avatar.zip and wav2arkit_q4.onnx allowed.
    for (const disallowedKey of [
      "wav2arkit_cpu.onnx",
      "secrets.json",
      "../juicer-avatar.zip",
      "sub/juicer-avatar.zip",
      "%2e%2e/juicer-avatar.zip",
    ]) {
      const res = await worker.fetch(
        new Request(`https://worker.example/api/assets/${disallowedKey}`, {
          headers: { [ACCESS_HEADER]: token },
        }),
        env
      );
      assert.equal(res.status, 404, `expected 404 for asset key ${disallowedKey}`);
      assert.equal(res.headers.get("Access-Control-Allow-Origin"), null);
      assert.equal(res.headers.get("Cross-Origin-Resource-Policy"), "same-origin");
    }
  });
});
