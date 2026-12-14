# SPDX-License-Identifier: Apache-2.0
"""HTTP & SSE routes for Avatar Studio (`/studio` and `/v1/studio/*`) mounted on the SparkLive gateway."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
from typing import Any, Callable

from aiohttp import web

from .builder import (
    adopt_shipped_avatars,
    can_clone_voice,
    DEFAULT_VOICE_SEED_TEXT,
    MOTION_CLIP_SPECS,
    PORTRAIT_VARIATIONS,
    VOICE_STYLE_PRESETS,
    build_avatar_pack,
    generate_local_motion_clips,
    generate_portrait,
    list_studio_avatars,
    mint_expressive_voice_registers,
    roll_voice_seed,
    register_avatar_live,
    register_forgotten_avatars,
    removed_avatars,
    slugify_avatar,
    voice_kind_for_portrait,
)
from .motions import (
    STANDARD_MOTION_CATALOG,
    MotionForgeManager,
    _http_json,
    canon_motion_id,
    compose_open_video_sync,
    render_avatar_video_sync,
)

MOTION_MANAGER_KEY: Any = (
    web.AppKey("sparklive_motion_manager", MotionForgeManager)
    if hasattr(web, "AppKey")
    else "sparklive_motion_manager"
)
# A clip asked for by hand is watched until it shows on the engine's stage. The engine drops, without a
# word, a repeat of the gesture it last took within its own guard time (8 s), so the clip is asked for
# again until the engine takes it.
PLAY_WAIT = 10.0
PLAY_ASK_EVERY = 2.0

AVATAR_RESTORE_KEY: Any = (
    web.AppKey("sparklive_avatar_restore", Callable[[str], Any]) if hasattr(web, "AppKey") else "sparklive_avatar_restore"
)
AVATARS_GONE_KEY: Any = (
    web.AppKey("sparklive_avatars_gone", Callable[[], set]) if hasattr(web, "AppKey") else "sparklive_avatars_gone"
)


def _decode_b64_payload(val: str) -> bytes:
    clean = str(val or "").strip()
    if clean.startswith("data:") and "," in clean:
        clean = clean.split(",", 1)[1]
    return base64.b64decode(clean)


async def _sse_write(resp: web.StreamResponse, payload: dict[str, Any]) -> None:
    await resp.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))


def mount_studio_routes(
    app: web.Application,
    *,
    engine_url: str,
    web_root: Path,
    packs_root: Path | None = None,
    banks_dir: Path | None = None,
    is_live_active: Callable[[], bool] | None = None,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    eff_packs = Path(packs_root or os.environ.get("SPARKLIVE_PACKS_DIR") or (repo_root / "avatars")).resolve()
    eff_banks = Path(banks_dir or os.environ.get("SPARKLIVE_BANKS_DIR") or (repo_root / "banks")).resolve()
    eff_packs.mkdir(parents=True, exist_ok=True)
    eff_banks.mkdir(parents=True, exist_ok=True)
    motion_mgr = MotionForgeManager(
        engine_url=engine_url,
        packs_root=eff_packs,
        banks_dir=eff_banks,
        is_live_active=is_live_active,
    )
    app[MOTION_MANAGER_KEY] = motion_mgr

    renewed: set[str] = set()  # avatars that arrived in a newer version the engine has yet to be given
    adopting = threading.Lock()  # two looks at once would copy the same file over each other

    def adopt_avatars() -> None:
        """Take in the avatars that arrived from elsewhere, and give a running engine those that came
        in a newer version. Not during a call: taking an avatar's files again restarts her on stage."""
        with adopting:
            renewed.update(adopt_shipped_avatars(eff_packs, eff_banks))
            if is_live_active is not None and is_live_active():
                return
            for slug in sorted(renewed):
                try:
                    register_avatar_live(engine_url.rstrip("/"), slug, eff_banks, switch_to=False)
                except Exception:
                    continue  # the engine is still starting: the next look asks again
                renewed.discard(slug)

    def restore_avatar(slug: str) -> dict[str, Any] | None:
        """Re-register an avatar this studio built with an engine that no longer knows it (it restarted)."""
        slug = slugify_avatar(slug)
        adopt_avatars()
        if not (eff_banks / f"{slug}_wander_bank.safetensors").is_file():
            return None
        return register_avatar_live(engine_url.rstrip("/"), slug, eff_banks, switch_to=True)

    app[AVATAR_RESTORE_KEY] = restore_avatar

    avatars_gone = app[AVATARS_GONE_KEY] = lambda: removed_avatars(eff_packs, eff_banks)
    building: set[str] = set()  # avatars a build is writing now: not deleted under it

    def delete_avatar(slug: str) -> tuple[int, dict[str, Any]]:
        avatar = next((a for a in list_studio_avatars(eff_packs, eff_banks) if a["slug"] == slug), None)
        if avatar is None:
            return 404, {"ok": False, "error": "There is no avatar of that name here."}
        name = avatar["name"]
        if not avatar["removable"]:
            return 403, {"ok": False, "error": f"{name} was not made in this studio, so it is not the studio's to delete."}
        try:
            stage = _http_json(f"{engine_url.rstrip('/')}/health", timeout=5.0)
        except Exception:  # it may be busy, with this avatar in a call
            return 503, {"ok": False, "error": f"The engine is not answering, so {name} stays for now. Try again."}
        on_stage = stage.get("entity") == slug
        if on_stage and is_live_active is not None and is_live_active():
            return 409, {"ok": False, "error": f"{name} is in a call. End the call, then delete."}
        if slug in building:
            return 409, {"ok": False, "error": f"{name} is still being built. Delete when it is done."}
        busy = 409, {"ok": False, "error": f"A clip is being made for {name}. Delete when it is done."}
        if motion_mgr.making(slug):
            return busy
        gone = avatars_gone() | {slug}
        stays = next((e for e in stage.get("available_entities") or [] if e not in gone), "") if on_stage else ""
        if stays:  # nobody is watching: the stage goes to an avatar who is still here
            try:
                _http_json(f"{engine_url.rstrip('/')}/v1/live/switch", {"entity": stays}, timeout=15.0)
            except Exception:
                stays = ""
        if not motion_mgr.remove_avatar(slug):
            return busy
        return 200, {"ok": True, "deleted": slug, "on_stage": stays}

    async def api_delete_avatar(req: web.Request) -> web.Response:
        """Delete an avatar the studio built or installed, with everything it keeps on this box."""
        slug = slugify_avatar(req.match_info["slug"])
        status, answer = await asyncio.get_running_loop().run_in_executor(None, delete_avatar, slug)
        return web.json_response(answer, status=status)

    async def api_delete_motion(req: web.Request) -> web.Response:
        """Delete one clip of an avatar. A standard clip can be made again."""
        slug = slugify_avatar(req.match_info["slug"])
        answer = await asyncio.get_running_loop().run_in_executor(
            None, motion_mgr.remove_clip, slug, req.match_info["clip_id"]
        )
        return web.json_response(answer, status=answer.pop("status"))

    async def studio_ui(_req: web.Request) -> web.StreamResponse:
        studio_html = web_root / "studio.html"
        target = studio_html if studio_html.is_file() else (web_root / "index.html")
        return web.FileResponse(target, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

    async def list_avatars(_req: web.Request) -> web.Response:
        def avatars_here() -> tuple[list[dict[str, Any]], bool]:
            adopt_avatars()
            avatars = list_studio_avatars(eff_packs, eff_banks)
            register_forgotten_avatars(engine_url.rstrip("/"), avatars, eff_banks)
            return avatars, can_clone_voice(engine_url)

        # copying a starter avatar's files and registering it can take seconds: not on the loop that carries live calls
        avatars, can_record = await asyncio.get_running_loop().run_in_executor(None, avatars_here)
        return web.json_response(
            {
                "ok": True,
                "avatars": avatars,
                "voice_styles": {k: {"label": v["label"], "text": v["text"]} for k, v in VOICE_STYLE_PRESETS.items()},
                "can_record_voice": can_record,  # the page offers a recording only where it works
                "motion_clips": [
                    {
                        "id": s["id"],
                        "title": s["title"],
                        "category": s["category"],
                        "mood": s["mood"],
                        "tier": s.get("tier", "core"),
                        "one_shot": s.get("one_shot", True),
                        "prompt": s.get("prompt", ""),
                    }
                    for s in STANDARD_MOTION_CATALOG
                ],
            }
        )

    async def api_generate_portrait(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return web.json_response({"ok": False, "error": "prompt is required"}, status=400)
        flux2_pack = str(body.get("flux2_pack") or os.environ.get("SPARKLIVE_FLUX2_PACK", ""))
        size = str(body.get("size") or "768x768")
        seed = int(body.get("seed") or 0)
        loop = asyncio.get_running_loop()
        with tempfile.TemporaryDirectory(prefix="sparklive-portrait-") as td:
            out_png = Path(td) / "preview.png"
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda: generate_portrait(
                        engine_url, prompt, out_png, flux2_pack_path=flux2_pack, size=size, seed=seed
                    ),
                )
                img_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
                return web.json_response(
                    {
                        "ok": True,
                        "image_b64": img_b64,
                        "bytes": res["bytes"],
                        "seed": res.get("seed", 0),
                        "source": res["source"],
                    }
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_generate_portraits_stream(req: web.Request) -> web.StreamResponse:
        """Stream a batch of portraits (default 3) over SSE as each image finishes on GPU."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return web.json_response({"ok": False, "error": "prompt is required"}, status=400)
        count = max(1, min(6, int(body.get("count") or 3)))
        size = str(body.get("size") or "768x768")
        flux2_pack = str(body.get("flux2_pack") or os.environ.get("SPARKLIVE_FLUX2_PACK", ""))

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        await _sse_write(resp, {"type": "start", "count": count})

        loop = asyncio.get_running_loop()
        rng = random.SystemRandom()
        var_offset = rng.randint(0, len(PORTRAIT_VARIATIONS) - 1)
        generated = 0
        with tempfile.TemporaryDirectory(prefix="sparklive-portraits-") as td:
            for idx in range(count):
                if req.transport is None or req.transport.is_closing():
                    break
                out_png = Path(td) / f"portrait_{idx}.png"
                variation = PORTRAIT_VARIATIONS[(var_offset + idx) % len(PORTRAIT_VARIATIONS)]
                seed = rng.randint(1, 2_147_483_646)
                t0 = time.monotonic()
                try:
                    res = await loop.run_in_executor(
                        None,
                        lambda p=out_png, v=variation, sd=seed: generate_portrait(
                            engine_url,
                            prompt,
                            p,
                            flux2_pack_path=flux2_pack,
                            size=size,
                            seed=sd,
                            variation=v,
                        ),
                    )
                    img_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
                    generated += 1
                    await _sse_write(
                        resp,
                        {
                            "type": "portrait",
                            "index": idx,
                            "seed": res.get("seed", seed),
                            "bytes": res["bytes"],
                            "elapsed_s": round(time.monotonic() - t0, 2),
                            "image_b64": img_b64,
                        },
                    )
                except Exception as exc:
                    await _sse_write(resp, {"type": "error", "index": idx, "error": str(exc)})
                    if idx == 0:
                        break
        await _sse_write(resp, {"type": "done", "count": generated})
        await resp.write_eof()
        return resp

    async def _voice_kind(body: dict[str, Any]) -> str:
        """The kind of voice to roll: the caller's `kind`, else whatever suits the portrait it sent."""
        if body.get("kind") or not body.get("portrait_b64"):
            return str(body.get("kind") or "")
        portrait = _decode_b64_payload(body["portrait_b64"])
        return await asyncio.get_running_loop().run_in_executor(None, voice_kind_for_portrait, engine_url, portrait)

    async def api_roll_voice(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            body = {}
        style_key = str(body.get("style") or "").strip().lower()
        preset = VOICE_STYLE_PRESETS.get(style_key)
        seed_text = str(body.get("text") or (preset["text"] if preset else DEFAULT_VOICE_SEED_TEXT)).strip()
        cue = preset["cue"] if preset and not body.get("text") else ""  # a style directs its own text, nobody else's
        temp = float(body.get("temperature") or (preset["temperature"] if preset else 1.02))
        seed = int(body.get("seed") or 0)
        kind = await _voice_kind(body)
        loop = asyncio.get_running_loop()
        with tempfile.TemporaryDirectory(prefix="sparklive-voice-") as td:
            out_wav = Path(td) / "seed.wav"
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda: roll_voice_seed(
                        engine_url, out_wav, seed_text=seed_text, cue=cue, seed=seed, temperature=temp, kind=kind
                    ),
                )
                wav_b64 = base64.b64encode(out_wav.read_bytes()).decode("ascii")
                return web.json_response(
                    {
                        "ok": True,
                        "wav_b64": wav_b64,
                        "text": res["text"],
                        "duration_s": res["duration_s"],
                        "rms_db": res["rms_db"],
                        "seed": res.get("seed", 0),
                        **({"voice_codes": res["codes"]} if res.get("codes") else {}),
                    }
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_roll_voices_stream(req: web.Request) -> web.StreamResponse:
        """Stream a batch of distinct Drama 3 voice previews (default 3) over SSE as each finishes."""
        try:
            body = await req.json()
        except Exception:
            body = {}
        count = max(1, min(6, int(body.get("count") or 3)))
        style_key = str(body.get("style") or "warm").strip().lower()
        preset = VOICE_STYLE_PRESETS.get(style_key, VOICE_STYLE_PRESETS["warm"])
        custom_text = str(body.get("text") or "").strip()
        seed_text = custom_text or str(preset["text"])
        cue = "" if custom_text else preset["cue"]
        temp = float(body.get("temperature") or preset["temperature"])
        kind = await _voice_kind(body)

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        await _sse_write(resp, {"type": "start", "count": count, "style": style_key})

        loop = asyncio.get_running_loop()
        rng = random.SystemRandom()
        rolled_count = 0
        with tempfile.TemporaryDirectory(prefix="sparklive-voices-") as td:
            for idx in range(count):
                if req.transport is None or req.transport.is_closing():
                    break
                out_wav = Path(td) / f"voice_{idx}.wav"
                seed = rng.randint(1, 2_147_483_646)
                t0 = time.monotonic()
                try:
                    res = await loop.run_in_executor(
                        None,
                        lambda p=out_wav, sd=seed: roll_voice_seed(
                            engine_url, p, seed_text=seed_text, cue=cue, seed=sd, temperature=temp, kind=kind
                        ),
                    )
                    wav_b64 = base64.b64encode(out_wav.read_bytes()).decode("ascii")
                    rolled_count += 1
                    await _sse_write(
                        resp,
                        {
                            "type": "voice",
                            "index": idx,
                            "seed": res.get("seed", seed),
                            "style": style_key,
                            "label": f"{preset['label']} #{idx + 1}",
                            "text": res["text"],
                            "duration_s": res["duration_s"],
                            "rms_db": res["rms_db"],
                            "elapsed_s": round(time.monotonic() - t0, 2),
                            "wav_b64": wav_b64,
                            **({"voice_codes": res["codes"]} if res.get("codes") else {}),
                        },
                    )
                except Exception as exc:
                    await _sse_write(resp, {"type": "error", "index": idx, "error": str(exc)})
                    if idx == 0:
                        break
        await _sse_write(resp, {"type": "done", "count": rolled_count})
        await resp.write_eof()
        return resp

    def build(body: dict[str, Any], name: str, portrait: bytes | None, voice_wav: bytes | None, on_progress=None):
        """Build the avatar a request describes. While it is written, it is not deleted."""
        slug = slugify_avatar(name)
        building.add(slug)
        try:
            return build_avatar_pack(
                name=name,
                packs_root=eff_packs,
                banks_dir=eff_banks,
                glitter_url=engine_url,
                portrait_bytes=portrait,
                portrait_prompt=str(body.get("portrait_prompt") or ""),
                voice_wav_bytes=voice_wav,
                voice_ref_text=str(body.get("voice_ref_text") or ""),
                voice_codes=body.get("voice_codes") if isinstance(body.get("voice_codes"), list) else None,
                flux2_pack_path=str(body.get("flux2_pack") or ""),
                wan_pack_path=str(body.get("wan_pack") or ""),
                mint_registers=bool(body.get("mint_registers", True)),
                generate_motion=bool(body.get("generate_motion", False)),
                compile_bank=bool(body.get("compile_bank", True)),
                register_live=bool(body.get("register_live", True)),
                activate=bool(body.get("activate", True)),
                on_progress=on_progress,
            )
        finally:
            building.discard(slug)

    async def api_build(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        name = str(body.get("name") or "").strip()
        if not name:
            return web.json_response({"ok": False, "error": "name is required"}, status=400)
        portrait_bytes = _decode_b64_payload(body["portrait_b64"]) if body.get("portrait_b64") else None
        voice_wav_bytes = _decode_b64_payload(body["voice_wav_b64"]) if body.get("voice_wav_b64") else None
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: build(body, name, portrait_bytes, voice_wav_bytes),
            )
            if bool(body.get("auto_forge_motions", True)) and motion_mgr.auto_forge_enabled:
                inv = await loop.run_in_executor(None, lambda: motion_mgr.inspect_entity_motions(res.slug))
                if inv.get("motion_forge") and inv.get("missing_core_ids"):
                    await motion_mgr.ensure_standard_motions(res.slug, background=True)
            return web.json_response({"ok": True, "avatar": res.__dict__})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_build_stream(req: web.Request) -> web.StreamResponse:
        """Stream real-time build progress (anchor encode -> 6-register voice mint -> warmup) over SSE."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        name = str(body.get("name") or "").strip()
        if not name:
            return web.json_response({"ok": False, "error": "name is required"}, status=400)

        portrait_bytes = _decode_b64_payload(body["portrait_b64"]) if body.get("portrait_b64") else None
        voice_wav_bytes = _decode_b64_payload(body["voice_wav_b64"]) if body.get("voice_wav_b64") else None

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _on_progress(stage: str, label: str, pct: int) -> None:
            loop.call_soon_threadsafe(q.put_nowait, {"type": "progress", "stage": stage, "label": label, "pct": pct})

        def _run() -> None:
            try:
                res = build(body, name, portrait_bytes, voice_wav_bytes, _on_progress)
                loop.call_soon_threadsafe(q.put_nowait, {"type": "done", "ok": True, "avatar": res.__dict__})
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "error", "ok": False, "error": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        fut = loop.run_in_executor(None, _run)
        built_slug = ""
        while True:
            item = await q.get()
            if item is None:
                break
            if item.get("type") == "done" and item.get("ok"):
                built_slug = str((item.get("avatar") or {}).get("slug") or "")
            await _sse_write(resp, item)
        await fut
        if built_slug and bool(body.get("auto_forge_motions", True)) and motion_mgr.auto_forge_enabled:
            inv = await loop.run_in_executor(None, lambda: motion_mgr.inspect_entity_motions(built_slug))
            if inv.get("motion_forge") and inv.get("missing_core_ids"):
                await motion_mgr.ensure_standard_motions(built_slug, background=True)
        await resp.write_eof()
        return resp

    async def api_mint_voices(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        slug = slugify_avatar(str(body.get("entity") or body.get("slug") or ""))
        if not slug:
            return web.json_response({"ok": False, "error": "entity slug is required"}, status=400)
        pack_dir = eff_packs / f"{slug}-avatar"
        seed_wav = pack_dir / "voice" / "reference.wav"
        if not seed_wav.is_file():
            return web.json_response({"ok": False, "error": f"seed voice not found for '{slug}'"}, status=404)
        try:  # what the seed says is on record in its pack; the default text is only what new voices say
            said = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))["voice"]["refText"]
        except (OSError, ValueError, KeyError, TypeError):
            said = ""
        seed_text = str(body.get("ref_text") or said or DEFAULT_VOICE_SEED_TEXT)
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: mint_expressive_voice_registers(
                    engine_url, slug, seed_wav, seed_text, pack_dir / "voice" / "registers"
                ),
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_serve_clip(req: web.Request) -> web.StreamResponse:
        slug = slugify_avatar(req.match_info.get("slug", ""))
        cid = canon_motion_id(req.match_info.get("clip_id", "").strip())
        if not slug or not cid or "/" in cid or ".." in cid:
            return web.Response(status=400, text="invalid clip path")
        clip_path = eff_packs / f"{slug}-avatar" / "clips" / f"{cid}.mp4"
        if not clip_path.is_file():
            raw_cid = req.match_info.get("clip_id", "").strip()
            alt_path = eff_packs / f"{slug}-avatar" / "clips" / f"{raw_cid}.mp4"
            if re.fullmatch(r"[A-Za-z0-9_-]+", raw_cid) and alt_path.is_file():
                clip_path = alt_path
            else:
                return web.Response(status=404, text="clip not found")
        return web.FileResponse(clip_path, headers={"Cache-Control": "no-cache"})

    async def api_list_motions(req: web.Request) -> web.Response:
        slug = slugify_avatar(req.match_info.get("slug", "") or req.query.get("entity", ""))
        if not slug:
            return web.json_response({"ok": False, "error": "entity slug is required"}, status=400)
        loop = asyncio.get_running_loop()
        inv = await loop.run_in_executor(None, lambda: motion_mgr.inspect_entity_motions(slug))
        return web.json_response(inv)

    async def api_ensure_motions(req: web.Request) -> web.Response:
        """Automatically forge any missing standard idles & gestures for an entity."""
        try:
            body = await req.json()
        except Exception:
            body = {}
        slug = slugify_avatar(str(body.get("entity") or body.get("slug") or ""))
        if not slug:
            return web.json_response({"ok": False, "error": "entity slug is required"}, status=400)
        tier = str(body.get("tier") or "core").strip().lower()
        clip_ids = body.get("clips") if isinstance(body.get("clips"), list) else None
        background = bool(body.get("background", True))
        force = bool(body.get("force", False))
        try:
            res = await motion_mgr.ensure_standard_motions(
                slug,
                tier=tier,
                clip_ids=clip_ids,
                only_missing=not force,
                background=background,
                force=force,
            )
            return web.json_response(res, status=202 if (background and res.get("queued")) else 200)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_preview_motion_live(req: web.Request) -> web.Response:
        """Play a clip on the avatar on stage: by name, whatever its kind. With `wait`, the answer says
        whether it started (`playing`), or that it waits for the avatar to stop speaking (`waiting`).
        A `mood` without an id sets the mood."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        cid = canon_motion_id(str(body.get("id") or body.get("gesture") or ""))
        mood = str(body.get("mood") or "").strip().lower()
        if not cid and not mood:
            return web.json_response({"ok": False, "error": "id or mood is required"}, status=400)
        direct_body: dict[str, Any] = {"source": "avatar-studio", **({"gesture": cid} if cid else {"mood": mood})}
        loop = asyncio.get_running_loop()
        base = engine_url.rstrip("/")

        def ask() -> Any:
            return loop.run_in_executor(None, lambda: _http_json(f"{base}/v1/live/direct", direct_body, timeout=15.0))

        def stage() -> Any:
            return loop.run_in_executor(None, lambda: _http_json(f"{base}/health", timeout=5.0))

        def showing(now: dict[str, Any]) -> bool:
            return canon_motion_id(str(now.get("active_clip") or "")) in (cid, f"forged-{cid}")

        try:
            watch = bool(cid and body.get("wait"))
            started = time.monotonic()
            # the engine leaves out a clip that is on its stage already: ask when that showing is over
            while watch and showing(await stage()) and time.monotonic() - started < PLAY_WAIT:
                await asyncio.sleep(min(0.25, PLAY_ASK_EVERY))
            out: dict[str, Any] = {"ok": True, "directed": direct_body, "engine": await ask()}
            started = asked = time.monotonic()
            while watch:
                now_on = await stage()
                if now_on.get("active_clip") is None:  # an engine that does not say what is on its stage
                    break
                if showing(now_on):
                    out["playing"] = True
                    break
                if now_on.get("state") == "speaking":  # the engine holds the clip until the speech is over
                    out["waiting"] = "speaking"
                    break
                now = time.monotonic()
                if now - started > PLAY_WAIT:
                    out = {"ok": False, "error": f"{cid.replace('-', ' ').title()} did not start."}
                    break
                if now - asked >= PLAY_ASK_EVERY:
                    asked = now
                    await ask()
                await asyncio.sleep(min(0.25, PLAY_ASK_EVERY))
            return web.json_response(out)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_generate_motion_stream(req: web.Request) -> web.StreamResponse:
        """Stream live LTX-2.5 (or Wan2.2 fallback) bookended idle/emotion/gesture generation over SSE."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        slug = slugify_avatar(str(body.get("entity") or body.get("slug") or ""))
        if not slug:
            return web.json_response({"ok": False, "error": "entity slug is required"}, status=400)
        clip_ids = body.get("clips") if isinstance(body.get("clips"), list) else None
        custom_clips = body.get("custom_clips") if isinstance(body.get("custom_clips"), list) else None
        tier = str(body.get("tier") or "core").strip().lower()
        only_missing = bool(body.get("only_missing", False))
        force = bool(body.get("force", False))
        seed = int(body.get("seed") or 0)
        engine = str(body.get("engine") or "auto").strip().lower()
        wan_pack = str(body.get("wan_pack") or os.environ.get("SPARKLIVE_WAN_PACK", ""))

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(req)
        try:
            async for ev in motion_mgr.stream_generate_motions(
                slug,
                tier=tier,
                clip_ids=clip_ids,
                custom_clips=custom_clips,
                only_missing=only_missing,
                force=force,
                directions=body.get("directions") if isinstance(body.get("directions"), dict) else None,
                seed=seed,
                engine=engine,
                wan_pack_path=wan_pack,
            ):
                if req.transport is None or req.transport.is_closing():
                    break
                await _sse_write(resp, ev)
        except Exception as exc:
            await _sse_write(resp, {"type": "error", "ok": False, "error": str(exc)})
        await resp.write_eof()
        return resp

    async def api_render_avatar_video(req: web.Request) -> web.Response:
        """Render an integrated FlashHead + LTX-2.5 spoken avatar video (with gestures & optional scene)."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None, lambda: render_avatar_video_sync(engine_url, body, packs_root=eff_packs)
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_compose_open_video(req: web.Request) -> web.Response:
        """Compose an open-ended prompted video (full-body, vlog, surreal, home, multi-ref, optional voice)."""
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None, lambda: compose_open_video_sync(engine_url, body, packs_root=eff_packs)
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    app.router.add_get("/studio", studio_ui)
    app.router.add_get("/v1/studio/avatars", list_avatars)
    app.router.add_delete("/v1/studio/avatars/{slug}", api_delete_avatar)
    app.router.add_delete("/v1/studio/motions/{slug}/{clip_id}", api_delete_motion)
    app.router.add_get("/v1/studio/clip/{slug}/{clip_id}.mp4", api_serve_clip)
    app.router.add_get("/v1/studio/motions/{slug}", api_list_motions)
    app.router.add_post("/v1/studio/motions/ensure", api_ensure_motions)
    app.router.add_post("/v1/studio/motions/generate-stream", api_generate_motion_stream)
    app.router.add_post("/v1/studio/motions/preview-live", api_preview_motion_live)
    app.router.add_post("/v1/live/motion_clips/ensure", api_ensure_motions)
    app.router.add_post("/v1/videos/avatar", api_render_avatar_video)
    app.router.add_post("/v1/videos/compose", api_compose_open_video)
    app.router.add_post("/v1/studio/generate-portrait", api_generate_portrait)
    app.router.add_post("/v1/studio/generate-portraits-stream", api_generate_portraits_stream)
    app.router.add_post("/v1/studio/roll-voice", api_roll_voice)
    app.router.add_post("/v1/studio/roll-voices-stream", api_roll_voices_stream)
    app.router.add_post("/v1/studio/build", api_build)
    app.router.add_post("/v1/studio/build-stream", api_build_stream)
    app.router.add_post("/v1/studio/generate-motion-stream", api_generate_motion_stream)
    app.router.add_post("/v1/studio/mint-voices", api_mint_voices)
