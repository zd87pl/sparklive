#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Provision a one-off RunPod GPU pod, generate juicer-avatar.zip via Alibaba LAM,
# upload it to Cloudflare R2, and ALWAYS terminate the RunPod pod on exit.
#
# Required environment variables (never hardcoded):
#   RUNPOD_API_KEY
#   CLOUDFLARE_API_TOKEN
#   CLOUDFLARE_ACCOUNT_ID
#
# Optional environment variables:
#   R2_BUCKET          (default: juicer-avatar)
#   R2_KEY             (default: juicer-avatar.zip)
#   GPU_ID             (default: NVIDIA GeForce RTX 4090)
#   GPU_COUNT          (default: 1)
#   DISK_GB            (default: 60)
#   CONTAINER_IMAGE    (default: ghcr.io/zd87pl/sparklive-lam:latest)
#   POD_NAME           (default: sparklive-lam-<unix-ts>)
#   HOURLY_COST_USD    (default: 0.44 fallback if API omits costPerHr)
#   POD_TIMEOUT_SEC    (default: 900)
#   SSH_KEY_PATH       (optional private key path for scp/ssh into the pod)
#   OUTPUT_LOCAL       (default: ./juicer-avatar.zip)
#   DRY_RUN            (set to 1 to validate args/payloads without calling APIs)

set -euo pipefail

IMAGE_PATH="${1:-}"
if [[ "${IMAGE_PATH}" == "--image" ]]; then
  IMAGE_PATH="${2:-}"
fi

if [[ -z "${IMAGE_PATH}" ]]; then
  echo "Usage: $0 <portrait-image-path>" >&2
  exit 2
fi
if [[ ! -f "${IMAGE_PATH}" ]]; then
  echo "ERROR: Input portrait image not found: ${IMAGE_PATH}" >&2
  exit 2
fi

R2_BUCKET="${R2_BUCKET:-juicer-avatar}"
R2_KEY="${R2_KEY:-juicer-avatar.zip}"
GPU_ID="${GPU_ID:-NVIDIA GeForce RTX 4090}"
GPU_COUNT="${GPU_COUNT:-1}"
DISK_GB="${DISK_GB:-60}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-ghcr.io/zd87pl/sparklive-lam:latest}"
POD_NAME="${POD_NAME:-sparklive-lam-$(date +%s)}"
HOURLY_COST_USD="${HOURLY_COST_USD:-0.44}"
POD_TIMEOUT_SEC="${POD_TIMEOUT_SEC:-900}"
OUTPUT_LOCAL="${OUTPUT_LOCAL:-./juicer-avatar.zip}"
DRY_RUN="${DRY_RUN:-0}"

RUNPOD_API_BASE="${RUNPOD_API_BASE:-https://api.runpod.io/v2}"
CF_API_BASE="${CF_API_BASE:-https://api.cloudflare.com/client/v4}"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: Required command not found: $1" >&2
    exit 1
  fi
}

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: Required environment variable is unset or empty: ${name}" >&2
    exit 1
  fi
}

require_cmd curl
require_cmd jq
require_cmd awk
require_cmd sha256sum

START_EPOCH="$(date +%s)"
POD_ID=""
POD_COST_PER_HR="${HOURLY_COST_USD}"

terminate_pod() {
  local exit_code="$?"
  local end_epoch duration_sec est_cost

  if [[ -n "${POD_ID}" && "${DRY_RUN}" != "1" ]]; then
    echo "[runpod] Terminating pod ${POD_ID} ..."
    local http_status
    http_status="$(
      curl -sS -o /dev/null -w "%{http_code}" \
        -X DELETE "${RUNPOD_API_BASE}/pods/${POD_ID}" \
        -H "Authorization: Bearer ${RUNPOD_API_KEY}" || echo "000"
    )"
    if [[ "${http_status}" == "200" || "${http_status}" == "204" || "${http_status}" == "404" ]]; then
      echo "[runpod] Pod ${POD_ID} terminated (HTTP ${http_status})."
    else
      echo "[runpod] WARNING: Pod ${POD_ID} termination returned HTTP ${http_status}. Verify manually in RunPod console." >&2
    fi
  fi

  end_epoch="$(date +%s)"
  duration_sec="$((end_epoch - START_EPOCH))"
  est_cost="$(awk -v sec="${duration_sec}" -v rate="${POD_COST_PER_HR}" 'BEGIN { printf "%.4f", (sec / 3600.0) * rate }')"

  echo "[summary] pod_id=${POD_ID:-none} duration_sec=${duration_sec} hourly_rate_usd=${POD_COST_PER_HR} estimated_cost_usd=${est_cost} exit_code=${exit_code}"
  exit "${exit_code}"
}

trap terminate_pod EXIT INT TERM

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] Validated portrait=${IMAGE_PATH} bucket=${R2_BUCKET} key=${R2_KEY} gpu='${GPU_ID}' count=${GPU_COUNT} image=${CONTAINER_IMAGE}"
  jq -n \
    --arg name "${POD_NAME}" \
    --arg image "${CONTAINER_IMAGE}" \
    --arg gpu_id "${GPU_ID}" \
    --argjson gpu_count "${GPU_COUNT}" \
    --argjson disk "${DISK_GB}" \
    '{name: $name, image: $image, gpu: {id: $gpu_id, count: $gpu_count}, disk: $disk, ports: ["22/tcp"]}'
  exit 0
fi

require_env RUNPOD_API_KEY
require_env CLOUDFLARE_API_TOKEN
require_env CLOUDFLARE_ACCOUNT_ID
require_cmd ssh
require_cmd scp

echo "[runpod] Creating pod '${POD_NAME}' (${GPU_COUNT}x ${GPU_ID}, image=${CONTAINER_IMAGE}) ..."
CREATE_PAYLOAD="$(
  jq -n \
    --arg name "${POD_NAME}" \
    --arg image "${CONTAINER_IMAGE}" \
    --arg gpu_id "${GPU_ID}" \
    --argjson gpu_count "${GPU_COUNT}" \
    --argjson disk "${DISK_GB}" \
    '{name: $name, image: $image, gpu: {id: $gpu_id, count: $gpu_count}, disk: $disk, ports: ["22/tcp"]}'
)"

CREATE_RESP="$(
  curl -sS -X POST "${RUNPOD_API_BASE}/pods" \
    -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
    -H "Content-Type: application/json" \
    --data "${CREATE_PAYLOAD}"
)"

POD_ID="$(echo "${CREATE_RESP}" | jq -r '.id // empty')"
if [[ -z "${POD_ID}" ]]; then
  echo "ERROR: Failed to create RunPod pod. Response:" >&2
  echo "${CREATE_RESP}" | jq . >&2 || echo "${CREATE_RESP}" >&2
  exit 1
fi

API_RATE="$(echo "${CREATE_RESP}" | jq -r '.costPerHr // .cost_per_hr // empty')"
if [[ -n "${API_RATE}" && "${API_RATE}" != "null" ]]; then
  POD_COST_PER_HR="${API_RATE}"
fi
echo "[runpod] Created pod_id=${POD_ID} (hourly_rate_usd=${POD_COST_PER_HR})"

echo "[runpod] Waiting for pod ${POD_ID} to become RUNNING with SSH access ..."
DEADLINE="$((START_EPOCH + POD_TIMEOUT_SEC))"
SSH_HOST=""
SSH_PORT=""
while true; do
  if [[ "$(date +%s)" -ge "${DEADLINE}" ]]; then
    echo "ERROR: Timed out after ${POD_TIMEOUT_SEC}s waiting for pod ${POD_ID}." >&2
    exit 1
  fi

  POD_JSON="$(
    curl -sS "${RUNPOD_API_BASE}/pods/${POD_ID}" \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}"
  )"
  STATUS="$(echo "${POD_JSON}" | jq -r '.status // .desiredStatus // "UNKNOWN"')"
  SSH_HOST="$(echo "${POD_JSON}" | jq -r '.runtime.ports[]? | select(.privatePort == 22) | .ip // empty' | head -n1)"
  SSH_PORT="$(echo "${POD_JSON}" | jq -r '.runtime.ports[]? | select(.privatePort == 22) | .publicPort // empty' | head -n1)"
  if [[ -z "${SSH_HOST}" ]]; then
    SSH_HOST="$(echo "${POD_JSON}" | jq -r '.ssh.host // empty')"
  fi
  if [[ -z "${SSH_PORT}" ]]; then
    SSH_PORT="$(echo "${POD_JSON}" | jq -r '.ssh.port // empty')"
  fi

  if [[ "${STATUS}" == "RUNNING" && -n "${SSH_HOST}" && -n "${SSH_PORT}" ]]; then
    echo "[runpod] Pod ${POD_ID} is RUNNING (ssh root@${SSH_HOST}:${SSH_PORT})."
    break
  fi
  if [[ "${STATUS}" == "FAILED" || "${STATUS}" == "TERMINATED" || "${STATUS}" == "ERROR" ]]; then
    echo "ERROR: Pod ${POD_ID} entered unexpected status: ${STATUS}" >&2
    exit 1
  fi
  sleep 5
done

SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -p "${SSH_PORT}")
SCP_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -P "${SSH_PORT}")
if [[ -n "${SSH_KEY_PATH:-}" ]]; then
  SSH_OPTS+=(-i "${SSH_KEY_PATH}")
  SCP_OPTS+=(-i "${SSH_KEY_PATH}")
fi

IMAGE_EXT="${IMAGE_PATH##*.}"
REMOTE_IMAGE="/tmp/juicer_input.${IMAGE_EXT}"
REMOTE_ZIP="/tmp/juicer-avatar.zip"

echo "[runpod] Uploading portrait image to pod ..."
scp "${SCP_OPTS[@]}" "${IMAGE_PATH}" "root@${SSH_HOST}:${REMOTE_IMAGE}"

echo "[runpod] Running LAM avatar export on GPU pod ..."
ssh "${SSH_OPTS[@]}" "root@${SSH_HOST}" \
  "python3 /opt/LAM/export_lam_avatar.py --image '${REMOTE_IMAGE}' --output '${REMOTE_ZIP}' --blender-path /usr/local/bin/blender"

echo "[runpod] Downloading ${REMOTE_ZIP} -> ${OUTPUT_LOCAL} ..."
mkdir -p "$(dirname "${OUTPUT_LOCAL}")"
scp "${SCP_OPTS[@]}" "root@${SSH_HOST}:${REMOTE_ZIP}" "${OUTPUT_LOCAL}"

ZIP_SIZE="$(wc -c < "${OUTPUT_LOCAL}" | tr -d ' ')"
ZIP_SHA="$(sha256sum "${OUTPUT_LOCAL}" | awk '{print $1}')"
echo "[artifact] ${OUTPUT_LOCAL} size=${ZIP_SIZE} bytes sha256=${ZIP_SHA}"

# Cloudflare R2 REST PUT supports objects up to 300 MiB directly using CLOUDFLARE_API_TOKEN.
MAX_REST_BYTES="$((300 * 1024 * 1024))"
if [[ "${ZIP_SIZE}" -gt "${MAX_REST_BYTES}" ]]; then
  echo "ERROR: ${OUTPUT_LOCAL} exceeds Cloudflare R2 REST PUT 300 MiB limit (${ZIP_SIZE} bytes)." >&2
  echo "Upload via S3-compatible endpoint or: npx wrangler r2 object put ${R2_BUCKET}/${R2_KEY} --file ${OUTPUT_LOCAL}" >&2
  exit 1
fi

echo "[r2] Uploading to r2://${R2_BUCKET}/${R2_KEY} via Cloudflare API ..."
UPLOAD_RESP="$(
  curl -sS -w "\n%{http_code}" -X PUT \
    "${CF_API_BASE}/accounts/${CLOUDFLARE_ACCOUNT_ID}/r2/buckets/${R2_BUCKET}/objects/${R2_KEY}" \
    -H "Authorization: Bearer ${CLOUDFLARE_API_TOKEN}" \
    -H "Content-Type: application/zip" \
    --data-binary "@${OUTPUT_LOCAL}"
)"
UPLOAD_STATUS="$(echo "${UPLOAD_RESP}" | tail -n1)"
UPLOAD_BODY="$(echo "${UPLOAD_RESP}" | sed '$d')"

if [[ "${UPLOAD_STATUS}" -lt 200 || "${UPLOAD_STATUS}" -ge 300 ]]; then
  echo "ERROR: Cloudflare R2 upload failed (HTTP ${UPLOAD_STATUS}): ${UPLOAD_BODY}" >&2
  exit 1
fi

echo "[r2] Upload complete: r2://${R2_BUCKET}/${R2_KEY} (HTTP ${UPLOAD_STATUS})"
