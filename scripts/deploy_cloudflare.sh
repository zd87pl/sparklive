#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build web/juicer, run secret_scan.sh, and deploy cloud/worker via Wrangler.
#
# Required environment variables (unless DRY_RUN=1):
#   CLOUDFLARE_API_TOKEN
#   CLOUDFLARE_ACCOUNT_ID
#
# Optional environment variables:
#   SECRET_SCAN_REPORT (default: <repo>/secret-scan-report.json)
#   DRY_RUN=1          (builds and scans, validates wrangler config without deploying)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="${REPO_ROOT}/web/juicer"
WORKER_DIR="${REPO_ROOT}/cloud/worker"
SECRET_SCAN_SCRIPT="${REPO_ROOT}/scripts/secret_scan.sh"
SECRET_SCAN_REPORT="${SECRET_SCAN_REPORT:-${REPO_ROOT}/secret-scan-report.json}"
DRY_RUN="${DRY_RUN:-0}"

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: Required environment variable is unset or empty: ${name}" >&2
    exit 1
  fi
}

if [[ "${DRY_RUN}" != "1" ]]; then
  require_env CLOUDFLARE_API_TOKEN
  require_env CLOUDFLARE_ACCOUNT_ID
fi

echo "[deploy] Building web/juicer ..."
(
  cd "${WEB_DIR}"
  npm run build
)

echo "[deploy] Running secret scan ..."
bash "${SECRET_SCAN_SCRIPT}" \
  --report "${SECRET_SCAN_REPORT}" \
  "${WEB_DIR}/dist" \
  "${WORKER_DIR}/src"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[deploy] DRY_RUN=1 — running wrangler deploy --dry-run ..."
  (
    cd "${WORKER_DIR}"
    npx wrangler deploy --dry-run
  )
  exit 0
fi

echo "[deploy] Deploying cloud/worker to Cloudflare ..."
(
  cd "${WORKER_DIR}"
  CLOUDFLARE_API_TOKEN="${CLOUDFLARE_API_TOKEN}" \
  CLOUDFLARE_ACCOUNT_ID="${CLOUDFLARE_ACCOUNT_ID}" \
    npx wrangler deploy
)
echo "[deploy] Done."
