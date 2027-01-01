#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and package an OpenAvatarChat-compatible 3DGS avatar ZIP via Alibaba LAM.

Expected output ZIP layout (consumed by @myned-ai/gsplat-flame-avatar-renderer):
    avatar/offset.ply
    avatar/animation.glb
    avatar/skin.glb
    avatar/vertex_order.json
    avatar/iris_occlusion.json   (optional, included when emitted by LAM)

Usage:
    python3 export_lam_avatar.py \\
        --image /path/to/portrait.png \\
        --output /path/to/juicer-avatar.zip \\
        --blender-path /usr/local/bin/blender
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

REQUIRED_FILES = (
    "offset.ply",
    "animation.glb",
    "skin.glb",
    "vertex_order.json",
)
OPTIONAL_FILES = ("iris_occlusion.json",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Alibaba LAM single-view inference and export an OpenAvatarChat avatar.zip."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Input portrait image (single front-facing photo, PNG/JPG/WEBP).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output ZIP path (e.g. juicer-avatar.zip).",
    )
    parser.add_argument(
        "--blender-path",
        required=True,
        type=Path,
        help="Path to Blender 4.0+ executable (e.g. /usr/local/bin/blender).",
    )
    parser.add_argument(
        "--lam-dir",
        type=Path,
        default=Path(os.environ.get("LAM_DIR", "/opt/LAM")),
        help="Path to cloned aigc3d/LAM repository (default: /opt/LAM or $LAM_DIR).",
    )
    parser.add_argument(
        "--model-name",
        default=os.environ.get(
            "LAM_MODEL_NAME",
            "./model_zoo/lam_models/releases/lam/lam-20k/step_045500/",
        ),
        help="LAM checkpoint path relative to --lam-dir or Hugging Face repo path.",
    )
    parser.add_argument(
        "--infer-config",
        default=os.environ.get(
            "LAM_INFER_CONFIG",
            "./configs/inference/lam-20k-8gpu.yaml",
        ),
        help="LAM inference YAML config path relative to --lam-dir.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional working directory for intermediate LAM/Blender artifacts.",
    )
    parser.add_argument(
        "--from-export-dir",
        type=Path,
        default=None,
        help="Skip inference and package an already-exported LAM avatar directory.",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Preserve intermediate working directory after export.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=600,
        help="Maximum seconds to allow LAM inference and Blender export (default: 600).",
    )
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    if not args.image.is_file() or args.image.stat().st_size == 0:
        raise FileNotFoundError(f"Input image missing or empty: {args.image}")

    if args.from_export_dir is None:
        if not args.blender_path.is_file():
            raise FileNotFoundError(f"Blender binary not found: {args.blender_path}")
        if not os.access(args.blender_path, os.X_OK):
            raise PermissionError(f"Blender binary is not executable: {args.blender_path}")
        if not args.lam_dir.is_dir():
            raise FileNotFoundError(
                f"LAM directory not found: {args.lam_dir}. Run inside the cloud/lam container "
                "or pass --lam-dir /path/to/LAM."
            )
    elif not args.from_export_dir.is_dir():
        raise FileNotFoundError(f"Export directory not found: {args.from_export_dir}")


def run_lam_headless(
    image_path: Path,
    export_dir: Path,
    blender_path: Path,
    lam_dir: Path,
    model_name: str,
    infer_config: str,
    timeout_sec: int,
) -> Path:
    """Invoke aigc3d/LAM inference + OpenAvatarChat export in a headless subprocess."""
    export_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "APP_ENABLED": "1",
            "APP_MODEL_NAME": model_name,
            "APP_INFER": infer_config,
            "APP_TYPE": "infer.lam",
            "NUMBA_THREADING_LAYER": "omp",
            "LAM_EXPORT_IMAGE": str(image_path.resolve()),
            "LAM_EXPORT_OUT_DIR": str(export_dir.resolve()),
            "LAM_BLENDER_PATH": str(blender_path.resolve()),
            "PYTHONPATH": str(lam_dir.resolve())
            + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        }
    )

    # Probe LAM's bundled export runner / app_lam.py API inside the container.
    driver_code = r'''
import os
import shutil
import sys
import zipfile
from pathlib import Path

image_path = Path(os.environ["LAM_EXPORT_IMAGE"])
out_dir = Path(os.environ["LAM_EXPORT_OUT_DIR"])
blender_path = os.environ["LAM_BLENDER_PATH"]
lam_dir = Path.cwd()
sys.path.insert(0, str(lam_dir))

# 1) Load LAM config & model using the same entry point as app_lam.py.
from lam.runners.infer.lam import InferLAM
from omegaconf import OmegaConf

cfg_path = Path(os.environ["APP_INFER"])
model_path = Path(os.environ["APP_MODEL_NAME"])
if not cfg_path.exists():
    raise FileNotFoundError(f"LAM config not found: {cfg_path}")

# Resolve optional Blender exporter helper from aigc3d/LAM tools/.
export_zip = None
def _run_export(ply_path: Path):
    for mod_name in (
        "tools.export_avatar",
        "lam.utils.export_avatar",
        "tools.gen_oac_avatar",
    ):
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for fn_name in ("export_avatar", "export_oac_avatar", "convert_to_oac"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn(str(ply_path), str(out_dir), blender_path=blender_path)
    return None

# Prefer app_lam.py's core_fn / create_zip pipeline when present so output matches upstream exactly.
if (lam_dir / "app_lam.py").is_file():
    import app_lam  # type: ignore

    infer_cfg = OmegaConf.load(str(cfg_path))
    infer_cfg.model_name = str(model_path)
    infer_cfg.dump_video = False
    if hasattr(app_lam, "create_inference_fn"):
        core_fn = app_lam.create_inference_fn(infer_cfg, blender_path=blender_path)
        result = core_fn(str(image_path))
        if isinstance(result, (str, Path)) and Path(result).exists():
            export_zip = Path(result)
        elif isinstance(result, (list, tuple)):
            for item in result:
                if item and str(item).endswith(".zip") and Path(str(item)).exists():
                    export_zip = Path(str(item))
                    break

if export_zip is None:
    # Fallback: run InferLAM directly and invoke the Blender exporter on the generated ply.
    infer_cfg = OmegaConf.load(str(cfg_path))
    infer_cfg.model_name = str(model_path)
    infer_cfg.image_input = str(image_path)
    infer_cfg.export_video = False
    infer_cfg.save_tmp_dump = True
    infer_cfg.dump_dir = str(out_dir)
    runner = InferLAM(infer_cfg)
    runner.infer()

    candidates = list(out_dir.rglob("offset.ply")) + list(out_dir.rglob("*.ply"))
    if not candidates:
        raise RuntimeError(f"LAM inference finished without producing any .ply in {out_dir}")
    ply_path = candidates[0]
    _run_export(ply_path)

if export_zip is not None:
    with zipfile.ZipFile(export_zip, "r") as zf:
        zf.extractall(out_dir)
'''

    cmd = [sys.executable, "-c", driver_code]
    print(f"[lam-export] Running LAM headless inference in {lam_dir} ...")
    print(f"[lam-export]   image        = {image_path}")
    print(f"[lam-export]   blender_path = {blender_path}")
    print(f"[lam-export]   model_name   = {model_name}")

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(lam_dir),
        env=env,
        timeout=timeout_sec,
        check=False,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"LAM headless inference failed with exit code {proc.returncode} after {elapsed:.1f}s. "
            "Check that LAM weights, sample_oac.tar (assets/), FBX SDK, and Blender 4.0+ are installed."
        )
    print(f"[lam-export] LAM inference + export completed in {elapsed:.1f}s")
    return export_dir


def find_avatar_files(search_root: Path) -> Dict[str, Path]:
    """Locate required and optional OpenAvatarChat files under search_root."""
    found: Dict[str, Path] = {}
    for name in (*REQUIRED_FILES, *OPTIONAL_FILES):
        direct = search_root / "avatar" / name
        flat = search_root / name
        if direct.is_file():
            found[name] = direct
        elif flat.is_file():
            found[name] = flat
        else:
            matches: List[Path] = sorted(search_root.rglob(name))
            if matches:
                found[name] = matches[0]
    missing = [name for name in REQUIRED_FILES if name not in found]
    if missing:
        raise FileNotFoundError(
            f"Missing required OpenAvatarChat asset(s) under {search_root}: {', '.join(missing)}"
        )
    return found


def validate_asset_file(name: str, path: Path) -> None:
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"Asset file is empty: {name} ({path})")
    if name.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, (list, dict)):
            raise ValueError(f"Expected JSON object or array in {name}, got {type(data).__name__}")
    elif name.endswith(".glb"):
        with path.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"glTF":
            raise ValueError(f"Invalid GLB header in {name}: expected b'glTF', got {magic!r}")
    elif name.endswith(".ply"):
        with path.open("rb") as fh:
            header = fh.read(3)
        if header != b"ply":
            raise ValueError(f"Invalid PLY header in {name}: expected b'ply', got {header!r}")


def package_avatar_zip(files: Dict[str, Path], output_zip: Path) -> Dict[str, int]:
    """Write deterministic avatar.zip with avatar/<filename> entries."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    sizes: Dict[str, int] = {}

    fd, tmp_name = tempfile.mkstemp(prefix=".lam-avatar-", suffix=".zip", dir=output_zip.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(
            tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            for name in (*REQUIRED_FILES, *OPTIONAL_FILES):
                src = files.get(name)
                if src is None:
                    continue
                validate_asset_file(name, src)
                arcname = f"avatar/{name}"
                # Fixed timestamp keeps output archives reproducible.
                info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                payload = src.read_bytes()
                zf.writestr(info, payload)
                sizes[arcname] = len(payload)
        verify_zip(tmp_path)
        os.replace(tmp_path, output_zip)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return sizes


def verify_zip(zip_path: Path) -> None:
    expected = {f"avatar/{name}" for name in REQUIRED_FILES}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        missing = sorted(expected - names)
        if missing:
            raise ValueError(f"Output ZIP missing required entries: {', '.join(missing)}")
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupted ZIP member detected: {bad}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    validate_inputs(args)

    # Ensure optional runtime module imports fail nicely only when running inference.
    if args.from_export_dir is None:
        try:
            importlib.import_module("fbx")
        except ImportError as exc:
            print(
                f"[lam-export] WARNING: Autodesk FBX SDK ('fbx') not importable ({exc}). "
                "Export to OpenAvatarChat GLB may fail.",
                file=sys.stderr,
            )

    created_tmp = False
    if args.from_export_dir is not None:
        search_root = args.from_export_dir
    else:
        if args.work_dir is not None:
            search_root = args.work_dir
            search_root.mkdir(parents=True, exist_ok=True)
        else:
            search_root = Path(tempfile.mkdtemp(prefix="lam-export-"))
            created_tmp = True

    try:
        if args.from_export_dir is None:
            run_lam_headless(
                image_path=args.image,
                export_dir=search_root,
                blender_path=args.blender_path,
                lam_dir=args.lam_dir,
                model_name=args.model_name,
                infer_config=args.infer_config,
                timeout_sec=args.timeout_sec,
            )

        files = find_avatar_files(search_root)
        sizes = package_avatar_zip(files, args.output)
        zip_bytes = args.output.stat().st_size
        digest = sha256_file(args.output)
        print(f"[lam-export] Wrote {args.output} ({zip_bytes / (1024 * 1024):.2f} MiB, sha256={digest})")
        for arcname, size in sorted(sizes.items()):
            print(f"[lam-export]   {arcname}: {size} bytes")
        return 0
    finally:
        if created_tmp and not args.keep_work and search_root.exists():
            shutil.rmtree(search_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
