#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Scan built browser bundle and Worker source for leaked API keys, tokens, or private keys.
# Writes a JSON report (never printing raw secret values) and exits non-zero on any finding.
#
# Usage:
#   scripts/secret_scan.sh [--report <path>] [dir...]
# Defaults:
#   report: ${SECRET_SCAN_REPORT:-./secret-scan-report.json}
#   dirs:   web/juicer/dist web/juicer/src cloud/worker/src

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPORT_PATH="${SECRET_SCAN_REPORT:-${REPO_ROOT}/secret-scan-report.json}"
TARGETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --report)
      REPORT_PATH="${2:-}"
      shift 2
      ;;
    *)
      TARGETS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("${REPO_ROOT}/web/juicer/dist" "${REPO_ROOT}/web/juicer/src" "${REPO_ROOT}/cloud/worker/src")
fi

python3 - "${REPORT_PATH}" "${TARGETS[@]}" <<'PY'
import datetime
import json
import os
import re
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
targets = [Path(p) for p in sys.argv[2:]]

PATTERNS = [
    ("xai_api_key", re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b")),
    ("runpod_api_key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    (
        "hardcoded_bearer_token",
        re.compile(r"Authorization\s*[:=]\s*[\"']Bearer\s+([A-Za-z0-9._~-]{24,})[\"']"),
    ),
    (
        "hardcoded_env_secret",
        re.compile(
            r"\b(?:XAI_API_KEY|RUNPOD_API_KEY|CLOUDFLARE_API_TOKEN|OPENAI_API_KEY)\s*[:=]\s*[\"']([A-Za-z0-9._-]{16,})[\"']"
        ),
    ),
]

IGNORE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".woff", ".woff2", ".wasm", ".zip", ".glb", ".ply", ".onnx"}

def redact(value: str) -> str:
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"

findings = []
scanned_files = 0
missing_dirs = []

for target in targets:
    if not target.exists():
        missing_dirs.append(str(target))
        continue
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    for fp in files:
        if fp.suffix.lower() in IGNORE_SUFFIXES:
            continue
        try:
            content = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned_files += 1
        for lineno, line in enumerate(content.splitlines(), start=1):
            for rule, regex in PATTERNS:
                for match in regex.finditer(line):
                    token = match.group(1) if match.groups() else match.group(0)
                    # Ignore template placeholders like ${env.XAI_API_KEY} or YOUR_KEY_HERE
                    if "${" in token or "YOUR_" in token.upper() or "REPLACE_" in token.upper() or "EXAMPLE" in token.upper():
                        continue
                    findings.append(
                        {
                            "rule": rule,
                            "file": str(fp),
                            "line": lineno,
                            "preview": redact(token),
                        }
                    )

ok = len(findings) == 0 and scanned_files > 0 and len(missing_dirs) == 0

report = {
    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "targets": [str(t) for t in targets],
    "missingTargets": missing_dirs,
    "scannedFiles": scanned_files,
    "findingCount": len(findings),
    "ok": ok,
    "findings": findings,
}

report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

print(
    f"[secret-scan] scanned={scanned_files} missing={len(missing_dirs)} findings={len(findings)} ok={str(ok).lower()} report={report_path}"
)
if missing_dirs:
    for missing in missing_dirs:
        print(f"[secret-scan] FAIL missing target directory/file: {missing}", file=sys.stderr)
if scanned_files == 0:
    print("[secret-scan] FAIL scanned 0 files", file=sys.stderr)
if findings:
    for item in findings:
        print(
            f"[secret-scan] FAIL rule={item['rule']} file={item['file']}:{item['line']} preview={item['preview']}",
            file=sys.stderr,
        )
if not ok:
    sys.exit(1)
PY
