// SPDX-License-Identifier: Apache-2.0
// Defense-in-depth Cloudflare Access JWT verification using Web Crypto.

export const CF_ACCESS_JWT_HEADER = "Cf-Access-Jwt-Assertion";
export const CF_ACCESS_COOKIE_NAME = "CF_Authorization";

export interface AccessEnv {
  CF_ACCESS_TEAM_DOMAIN?: string;
  CF_ACCESS_AUD?: string;
  CF_ACCESS_ALLOWED_EMAIL?: string;
}

export type AccessVerificationResult =
  | { ok: true; email: string }
  | { ok: false; reason: string };

interface AccessConfig {
  teamDomain: string;
  certsUrl: string;
  aud: string;
  allowedEmail: string;
}

interface ParsedJwks {
  keys: Map<string, CryptoKey>;
  ambiguousKids: Set<string>;
}

interface CachedJwks extends ParsedJwks {
  expiresAt: number;
  lastFetchAttemptAt: number;
}

const JWKS_CACHE_TTL_MS = 10 * 60 * 1000;
const JWKS_REFRESH_MIN_INTERVAL_MS = 30 * 1000;
const JWKS_FETCH_TIMEOUT_MS = 5000;
const MAX_JWT_LENGTH = 16384;
const MIN_RSA_MODULUS_LENGTH = 2048;

const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const utf8Decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: false });
const utf8Encoder = new TextEncoder();

const jwksCache = new Map<string, CachedJwks>();
const inFlightFetches = new Map<string, Promise<ParsedJwks | null>>();

export function resetAccessCertCache(): void {
  jwksCache.clear();
  inFlightFetches.clear();
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function base64UrlEncode(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlDecode(segment: string): Uint8Array | null {
  if (!segment || segment.length % 4 === 1 || !BASE64URL_RE.test(segment)) {
    return null;
  }
  const base64 = segment.replace(/-/g, "+").replace(/_/g, "/");
  const padded = base64.padEnd(Math.ceil(base64.length / 4) * 4, "=");
  let binary: string;
  try {
    binary = atob(padded);
  } catch {
    return null;
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  if (base64UrlEncode(bytes) !== segment) {
    return null;
  }
  return bytes;
}

function parseJsonObject(bytes: Uint8Array): Record<string, unknown> | null {
  let text: string;
  try {
    text = utf8Decoder.decode(bytes);
  } catch {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  return isPlainObject(parsed) ? parsed : null;
}

function parseAccessConfig(env: AccessEnv): AccessConfig | null {
  const teamDomain = env.CF_ACCESS_TEAM_DOMAIN?.trim();
  const aud = env.CF_ACCESS_AUD?.trim();
  const allowedEmail = env.CF_ACCESS_ALLOWED_EMAIL?.trim();
  if (!teamDomain || !aud || !allowedEmail) {
    return null;
  }

  let parsedUrl: URL;
  try {
    parsedUrl = new URL(teamDomain);
  } catch {
    return null;
  }
  if (parsedUrl.protocol !== "https:" || parsedUrl.origin !== teamDomain) {
    return null;
  }

  return {
    teamDomain,
    certsUrl: `${teamDomain}/cdn-cgi/access/certs`,
    aud,
    allowedEmail,
  };
}

function hasMatchingAudience(aud: unknown, expectedAud: string): boolean {
  if (typeof aud === "string") {
    return aud === expectedAud;
  }
  if (Array.isArray(aud)) {
    return aud.every((entry) => typeof entry === "string") && aud.includes(expectedAud);
  }
  return false;
}

async function importRs256Key(jwk: Record<string, unknown>): Promise<CryptoKey | null> {
  if (jwk.kty !== "RSA") {
    return null;
  }
  if (jwk.alg !== undefined && jwk.alg !== "RS256") {
    return null;
  }
  if (jwk.use !== undefined && jwk.use !== "sig") {
    return null;
  }
  if (typeof jwk.n !== "string" || jwk.n.length === 0 || typeof jwk.e !== "string" || jwk.e.length === 0) {
    return null;
  }

  const publicJwk: JsonWebKey = {
    kty: "RSA",
    n: jwk.n,
    e: jwk.e,
    alg: "RS256",
    key_ops: ["verify"],
  };

  try {
    const key = await crypto.subtle.importKey(
      "jwk",
      publicJwk,
      { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
      false,
      ["verify"]
    );
    const algo = key.algorithm as { modulusLength?: number };
    if (typeof algo.modulusLength !== "number" || algo.modulusLength < MIN_RSA_MODULUS_LENGTH) {
      return null;
    }
    return key;
  } catch {
    return null;
  }
}

async function fetchJwks(certsUrl: string): Promise<ParsedJwks | null> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), JWKS_FETCH_TIMEOUT_MS);
  let body: unknown;
  try {
    const response = await fetch(certsUrl, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!response.ok) {
      return null;
    }
    body = await response.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timeoutId);
  }

  if (!isPlainObject(body) || !Array.isArray(body.keys)) {
    return null;
  }

  const keys = new Map<string, CryptoKey>();
  const seenKids = new Set<string>();
  const ambiguousKids = new Set<string>();

  for (const entry of body.keys) {
    if (!isPlainObject(entry) || typeof entry.kid !== "string" || entry.kid.length === 0) {
      continue;
    }
    if (seenKids.has(entry.kid)) {
      ambiguousKids.add(entry.kid);
      keys.delete(entry.kid);
      continue;
    }
    seenKids.add(entry.kid);

    const key = await importRs256Key(entry);
    if (key) {
      keys.set(entry.kid, key);
    }
  }

  if (keys.size === 0) {
    return null;
  }
  return { keys, ambiguousKids };
}

function refreshJwks(certsUrl: string, startedAt: number, preserveOnError: boolean): Promise<ParsedJwks | null> {
  const existing = inFlightFetches.get(certsUrl);
  if (existing) {
    return existing;
  }

  const promise = (async (): Promise<ParsedJwks | null> => {
    const parsed = await fetchJwks(certsUrl);
    if (parsed) {
      jwksCache.set(certsUrl, {
        keys: parsed.keys,
        ambiguousKids: parsed.ambiguousKids,
        expiresAt: startedAt + JWKS_CACHE_TTL_MS,
        lastFetchAttemptAt: startedAt,
      });
      return parsed;
    }
    if (!preserveOnError) {
      jwksCache.delete(certsUrl);
    }
    return null;
  })().finally(() => {
    inFlightFetches.delete(certsUrl);
  });

  inFlightFetches.set(certsUrl, promise);
  return promise;
}

function lookupKey(jwks: ParsedJwks, kid: string): CryptoKey | null {
  if (jwks.ambiguousKids.has(kid)) {
    return null;
  }
  return jwks.keys.get(kid) ?? null;
}

async function getSigningKey(certsUrl: string, kid: string): Promise<CryptoKey | null> {
  const now = Date.now();
  const cached = jwksCache.get(certsUrl);

  if (cached && now < cached.expiresAt) {
    if (cached.ambiguousKids.has(kid)) {
      return null;
    }
    const cachedKey = cached.keys.get(kid);
    if (cachedKey) {
      return cachedKey;
    }
    if (inFlightFetches.has(certsUrl)) {
      const refreshed = await inFlightFetches.get(certsUrl)!;
      return refreshed ? lookupKey(refreshed, kid) : null;
    }
    if (now - cached.lastFetchAttemptAt < JWKS_REFRESH_MIN_INTERVAL_MS) {
      return null;
    }
    cached.lastFetchAttemptAt = now;
    const refreshed = await refreshJwks(certsUrl, now, true);
    return refreshed ? lookupKey(refreshed, kid) : null;
  }

  const fetched = await refreshJwks(certsUrl, now, false);
  return fetched ? lookupKey(fetched, kid) : null;
}

function extractAccessCookie(cookieHeader: string | null): string | null {
  if (!cookieHeader) {
    return null;
  }
  const segments = cookieHeader.split(";");
  let found: string | null = null;
  for (const segment of segments) {
    const eqIdx = segment.indexOf("=");
    if (eqIdx === -1) continue;
    const name = segment.slice(0, eqIdx).trim();
    if (name !== CF_ACCESS_COOKIE_NAME) continue;
    const value = segment.slice(eqIdx + 1).trim();
    if (!value) {
      return null;
    }
    if (found !== null && found !== value) {
      // Fail closed on conflicting duplicate CF_Authorization cookies.
      return null;
    }
    found = value;
  }
  return found;
}

export async function verifyCloudflareAccessJwt(
  request: Request,
  env: AccessEnv
): Promise<AccessVerificationResult> {
  const config = parseAccessConfig(env);
  if (!config) {
    return { ok: false, reason: "missing_or_invalid_config" };
  }

  // Prefer Cf-Access-Jwt-Assertion header strictly when present; only fall back to
  // CF_Authorization cookie when the header is absent (e.g., browser WebSocket upgrades).
  const hasHeader = request.headers.has(CF_ACCESS_JWT_HEADER);
  const token = hasHeader
    ? request.headers.get(CF_ACCESS_JWT_HEADER)
    : extractAccessCookie(request.headers.get("Cookie"));
  if (!token || token.length === 0 || token.length > MAX_JWT_LENGTH) {
    return { ok: false, reason: "missing_or_oversized_token" };
  }

  const parts = token.split(".");
  if (parts.length !== 3) {
    return { ok: false, reason: "malformed_token" };
  }
  const [headerB64, payloadB64, signatureB64] = parts;

  const headerBytes = base64UrlDecode(headerB64);
  const payloadBytes = base64UrlDecode(payloadB64);
  const signatureBytes = base64UrlDecode(signatureB64);
  if (!headerBytes || !payloadBytes || !signatureBytes || signatureBytes.length === 0) {
    return { ok: false, reason: "invalid_encoding" };
  }

  const header = parseJsonObject(headerBytes);
  const payload = parseJsonObject(payloadBytes);
  if (!header || !payload) {
    return { ok: false, reason: "invalid_json" };
  }

  if (header.alg !== "RS256") {
    return { ok: false, reason: "invalid_alg" };
  }
  if (header.crit !== undefined) {
    return { ok: false, reason: "unsupported_crit" };
  }
  if (typeof header.kid !== "string" || header.kid.length === 0) {
    return { ok: false, reason: "missing_kid" };
  }

  if (payload.iss !== config.teamDomain) {
    return { ok: false, reason: "invalid_iss" };
  }
  if (!hasMatchingAudience(payload.aud, config.aud)) {
    return { ok: false, reason: "invalid_aud" };
  }

  const nowSeconds = Date.now() / 1000;
  if (typeof payload.exp !== "number" || !Number.isFinite(payload.exp) || payload.exp <= nowSeconds) {
    return { ok: false, reason: "expired_or_invalid_exp" };
  }
  if (Object.prototype.hasOwnProperty.call(payload, "nbf") && payload.nbf !== undefined) {
    if (typeof payload.nbf !== "number" || !Number.isFinite(payload.nbf) || payload.nbf > nowSeconds) {
      return { ok: false, reason: "not_yet_valid_or_invalid_nbf" };
    }
  }

  if (typeof payload.email !== "string" || payload.email !== config.allowedEmail) {
    return { ok: false, reason: "unauthorized_email" };
  }

  const signingKey = await getSigningKey(config.certsUrl, header.kid);
  if (!signingKey) {
    return { ok: false, reason: "signing_key_unavailable" };
  }

  const signingInput = utf8Encoder.encode(`${headerB64}.${payloadB64}`);
  let signatureValid = false;
  try {
    signatureValid = await crypto.subtle.verify(
      { name: "RSASSA-PKCS1-v1_5" },
      signingKey,
      signatureBytes,
      signingInput
    );
  } catch {
    return { ok: false, reason: "signature_error" };
  }

  if (!signatureValid) {
    return { ok: false, reason: "invalid_signature" };
  }

  return { ok: true, email: payload.email };
}
