# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon (MLX / Metal) inference engine for SparkLive.

Implements the Glitter `:8791` HTTP contract (`SAL1` 25 fps paired audio+video chunks,
MLX STT via Parakeet, MLX/macOS TTS, avatar management, prosody, and studio endpoints)
so the full SparkLive gateway, bridge, studio, web UI, and macOS client run natively on
Apple Silicon Macs without Docker or NVIDIA CUDA.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from typing import Any

_CACHED_HARDWARE_INFO: dict[str, Any] | None = None


def _probe_mlx_metal() -> dict[str, Any]:
    """Safely probe MLX Metal device info without risking C++ SIGABRT in headless sandboxes."""
    out: dict[str, Any] = {
        "metal_available": False,
        "mlx_version": "",
        "device_name": "",
        "memory_size": 0,
        "max_recommended_working_set_size": 0,
    }
    try:
        out["mlx_version"] = importlib.metadata.version("mlx")
    except Exception:
        pass

    # If mlx.core is already loaded in-process, query it only when Metal is available.
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            if hasattr(mx, "metal") and bool(mx.metal.is_available()):
                out["metal_available"] = True
                dev = mx.device_info()
                if isinstance(dev, dict):
                    out["device_name"] = str(dev.get("device_name") or "")
                    out["memory_size"] = int(dev.get("memory_size") or 0)
                    out["max_recommended_working_set_size"] = int(
                        dev.get("max_recommended_working_set_size") or 0
                    )
        except Exception:
            out["metal_available"] = False
        return out

    # Otherwise probe in an isolated child process so any C++/ObjC Metal assertion (SIGABRT)
    # in a headless or sandboxed session cannot terminate the caller.
    probe_code = (
        "import json, mlx.core as mx\n"
        "ok = bool(hasattr(mx, 'metal') and mx.metal.is_available())\n"
        "d = mx.device_info() if ok else {}\n"
        "print(json.dumps({\n"
        "  'ok': ok,\n"
        "  'device_name': str(d.get('device_name') or ''),\n"
        "  'memory_size': int(d.get('memory_size') or 0),\n"
        "  'max_recommended_working_set_size': int(d.get('max_recommended_working_set_size') or 0),\n"
        "}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            out["metal_available"] = bool(parsed.get("ok"))
            out["device_name"] = str(parsed.get("device_name") or "")
            out["memory_size"] = int(parsed.get("memory_size") or 0)
            out["max_recommended_working_set_size"] = int(
                parsed.get("max_recommended_working_set_size") or 0
            )
    except Exception:
        out["metal_available"] = False
    return out


def detect_apple_silicon(*, refresh: bool = False) -> dict[str, Any]:
    """Safely detect Apple Silicon chip, unified memory, and MLX Metal availability."""
    global _CACHED_HARDWARE_INFO
    if _CACHED_HARDWARE_INFO is not None and not refresh:
        return dict(_CACHED_HARDWARE_INFO)

    info: dict[str, Any] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip": platform.processor() or platform.machine(),
        "memory_gb": 0.0,
        "metal_available": False,
        "mlx_version": "",
        "max_working_set_gb": 0.0,
    }
    if info["os"] == "Darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            if chip:
                info["chip"] = chip
        except Exception:
            pass
        try:
            mem_bytes = int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                ).strip()
            )
            info["memory_gb"] = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass

    probe = _probe_mlx_metal()
    info["mlx_version"] = probe["mlx_version"]
    info["metal_available"] = probe["metal_available"]
    if probe["device_name"]:
        info["chip"] = probe["device_name"]
    if probe["memory_size"]:
        info["memory_gb"] = round(float(probe["memory_size"]) / (1024**3), 1)
    if probe["max_recommended_working_set_size"]:
        info["max_working_set_gb"] = round(
            float(probe["max_recommended_working_set_size"]) / (1024**3), 1
        )

    _CACHED_HARDWARE_INFO = dict(info)
    return info
