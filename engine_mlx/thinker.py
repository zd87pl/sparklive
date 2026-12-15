# SPDX-License-Identifier: Apache-2.0
"""Fish Audio Realtime1-Mini Thinker on Apple Silicon (MLX).

The Thinker is a speech-in, text-out model: a causal audio encoder whose output rows take the place of
`<|audio_pad|>` embeddings in a Qwen3.5 MoE language model. This module runs it natively:

  - `log_mel` / `ThinkerAudioEncoder`: the audio frontend and encoder, ported from the reference
    PyTorch code Fish Audio publishes (Apache-2.0) with the turn detector, `fishaudio/realtime1-mini-atd`
    (`audio_mel.py`, `audio_encoder_fish_atd.py`).
  - the language model is `mlx-lm`'s own `qwen3_5_moe`, which reads the checkpoint's weight names as they are.
  - `build_prompt` follows SGLang-Omni's reference service (`sglang_omni/models/fish_realtime/thinker.py`):
    one `<|audio_start|>…<|audio_end|>` span per 13 encoder rows, inside the checkpoint's chat template.
  - `convert` writes a quantized MLX copy of the 72 GB checkpoint: `python -m engine_mlx.thinker convert`.
  - `MLXThinkerMind` serves it on the engine's `/v1/chat/completions`, taking `input_audio` WAV parts.

The weights are Fish Audio's, under the Fish Audio Community License 1.1; nothing here downloads them.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any
import wave

import numpy as np

from .local_mind import LocalMLXMind

THINKER_REPO = "fishaudio/realtime1-mini-thinker"
THINKER_META = "thinker.json"  # marks a converted folder, and holds what the audio half needs
ENCODER_WEIGHTS = "thinker_audio_encoder.safetensors"  # not `model*.safetensors`: mlx-lm must not read it as text
AUDIO_PAD, AUDIO_START, AUDIO_END = "<|audio_pad|>", "<|audio_start|>", "<|audio_end|>"
ROWS_PER_SPAN = 13  # encoder rows for one 100-frame (1 s) block, and so per audio span in the prompt
BLOCK_FRAMES = 100
PAD_MULTIPLE = 640
MAX_AUDIO_SECONDS = 120  # per recording, as the reference service
MAX_HISTORY_SECONDS = 600
THINKER_TEMPERATURE = 0.6  # the model card's setting for live calls
THINKING_TOKENS = 1024

# The frontend the checkpoint was trained with (its `fish_audio_frontend`, and the companion
# `mel_calibration.json`). A checkpoint that names another is refused rather than fed the wrong features.
MEL = {"sample_rate": 16000, "n_fft": 400, "win_length": 400, "hop_length": 160, "n_mels": 128,
       "pad_multiple": PAD_MULTIPLE, "mel_center": False}
MEL_F_MIN, MEL_F_MAX = 0.0, 8000.0
MEL_FLOOR, MEL_OFFSET, MEL_SCALE = -6.558402478694916, 4.0, 4.0


# ---- audio frontend (numpy) ---------------------------------------------------------------------


def pcm_from_wav(wav: bytes) -> np.ndarray:
    """16 kHz mono 16-bit WAV bytes as float32 in [-1, 1). Anything else is refused, as the reference does."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as src:
            shape = (src.getframerate(), src.getsampwidth(), src.getnchannels())
            count = src.getnframes()
            pcm = src.readframes(count)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a PCM WAV recording: {exc}") from None
    if shape != (MEL["sample_rate"], 2, 1):
        raise ValueError("expected 16 kHz mono 16-bit WAV audio")
    if not 0 < count <= MEL["sample_rate"] * MAX_AUDIO_SECONDS or len(pcm) != count * 2:
        raise ValueError(f"expected up to {MAX_AUDIO_SECONDS} seconds of audio")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def slaney_mel_filterbank(n_freqs: int = 201, n_mels: int = 128, sample_rate: int = 16000,
                          f_min: float = MEL_F_MIN, f_max: float = MEL_F_MAX) -> np.ndarray:
    """Slaney-scale, area-normalized mel filters, `[n_freqs, n_mels]` (torchaudio's `melscale_fbanks`)."""
    f_sp, min_log_hz = 200.0 / 3.0, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        return min_log_mel + math.log(freq / min_log_hz) / logstep if freq >= min_log_hz else freq / f_sp

    all_freqs = np.linspace(0, sample_rate // 2, n_freqs, dtype=np.float32)
    m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=np.float32)
    f_pts = (f_sp * m_pts).astype(np.float32)
    above = m_pts >= min_log_mel
    f_pts[above] = min_log_hz * np.exp(logstep * (m_pts[above] - min_log_mel))
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / f_diff[:-1], slopes[:, 2:] / f_diff[1:]))
    return (fb * (2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]))[None, :]).astype(np.float32)


_MEL_FB: np.ndarray | None = None


def log_mel(pcm: np.ndarray) -> np.ndarray:
    """Normalized log-mel features `[128, frames]` of 16 kHz float PCM: an uncentred 400/160 STFT,
    Slaney mel, log10 power, a fixed floor, then `(x + 4) / 4`. The PCM is first zero-padded to a
    multiple of 640 samples, as the reference service does."""
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = slaney_mel_filterbank()
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    pcm = np.pad(pcm, (0, (-len(pcm)) % PAD_MULTIPLE))
    n_fft, hop = MEL["n_fft"], MEL["hop_length"]
    if len(pcm) < n_fft:
        return np.zeros((MEL["n_mels"], 0), dtype=np.float32)
    frames = (len(pcm) - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)  # periodic Hann
    power = np.abs(np.fft.rfft(pcm[idx] * window, axis=1)).astype(np.float32) ** 2  # [frames, 201]
    spec = np.log10(np.maximum(power @ _MEL_FB, 1e-10)).T  # [128, frames]
    return ((np.maximum(spec, MEL_FLOOR) + MEL_OFFSET) / MEL_SCALE).astype(np.float32)


def encoder_rows_for(frames: int) -> int:
    """How many rows the encoder gives for `frames` mel frames: 13 per full 100-frame block."""
    leave = frames % BLOCK_FRAMES
    tail = (((leave - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1 if leave else 0
    return tail + (frames // BLOCK_FRAMES) * ROWS_PER_SPAN


def _as_bf16(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to the nearest bfloat16 (ties to even), kept as float32.
    The reference stores its rotary table in bfloat16; rounding the same way keeps the phases equal."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


# ---- audio encoder (MLX) ------------------------------------------------------------------------


def _encoder_classes():
    """The encoder's modules, defined on first use so that importing this file needs no MLX."""
    import mlx.core as mx
    import mlx.nn as nn

    class Attention(nn.Module):
        def __init__(self, dim: int, heads: int) -> None:
            super().__init__()
            self.heads, self.head_dim = heads, dim // heads
            self.q_proj, self.k_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.v_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)

        def __call__(self, x, rope, mask):
            length = x.shape[0]

            def rotate(t):  # interleaved pairs, in float32
                t = t.reshape(length, self.heads, self.head_dim // 2, 2).astype(mx.float32)
                a, b = t[..., 0], t[..., 1]
                cos, sin = rope[:, None, :, 0], rope[:, None, :, 1]
                return mx.stack([a * cos - b * sin, b * cos + a * sin], axis=-1).reshape(length, self.heads, self.head_dim)

            q = rotate(self.q_proj(x)).transpose(1, 0, 2)  # [heads, length, head_dim]
            k = rotate(self.k_proj(x)).transpose(1, 0, 2)
            v = self.v_proj(x).reshape(length, self.heads, self.head_dim).transpose(1, 0, 2).astype(mx.float32)
            scores = (q @ k.transpose(0, 2, 1)) * (self.head_dim**-0.5) + mask
            out = (mx.softmax(scores, axis=-1) @ v).transpose(1, 0, 2).reshape(length, -1)
            return self.out_proj(out.astype(x.dtype))

    class Layer(nn.Module):
        def __init__(self, dim: int, heads: int, ffn: int) -> None:
            super().__init__()
            self.self_attn = Attention(dim, heads)
            self.self_attn_layer_norm = nn.LayerNorm(dim)
            self.fc1, self.fc2 = nn.Linear(dim, ffn), nn.Linear(ffn, dim)
            self.final_layer_norm = nn.LayerNorm(dim)

        def __call__(self, x, rope, mask):
            x = x + self.self_attn(self.self_attn_layer_norm(x), rope, mask)
            return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))

    class Encoder(nn.Module):
        """Three stride-2 convolutions over 100-frame blocks, a causal rotary transformer, a 2-layer projection."""

        def __init__(self, cfg: dict[str, Any]) -> None:
            super().__init__()
            if cfg.get("n_window") != BLOCK_FRAMES // 2 or cfg.get("pe_mode") != "rope" or cfg.get("attention_segment_mode", "sample") != "sample":
                raise ValueError("unsupported Thinker audio encoder layout")
            if cfg.get("activation_function", "gelu") != "gelu" or cfg.get("scale_embedding"):
                raise ValueError("unsupported Thinker audio encoder activation or embedding scale")
            dim, ds = cfg["d_model"], cfg["downsample_hidden_size"]
            self.dim, self.heads = dim, cfg["encoder_attention_heads"]
            self.rope_base = float(cfg.get("rope_base", 10000.0))
            window = cfg.get("attention_window_size")
            self.window = None if window is None or tuple(window) == (-1, -1) else (int(window[0]), int(window[1]))
            self.conv2d1 = nn.Conv2d(1, ds, 3, 2, padding=1)
            self.conv2d2 = nn.Conv2d(ds, ds, 3, 2, padding=1)
            self.conv2d3 = nn.Conv2d(ds, ds, 3, 2, padding=1)
            mels = cfg["num_mel_bins"]
            self.conv_out = nn.Linear(ds * ((((mels + 1) // 2 + 1) // 2 + 1) // 2), dim, bias=False)
            self.layers = [Layer(dim, self.heads, cfg["encoder_ffn_dim"]) for _ in range(cfg["encoder_layers"])]
            self.ln_post = nn.LayerNorm(dim)
            self.proj1 = nn.Linear(dim, cfg.get("proj_hidden_dim") or dim)
            self.proj2 = nn.Linear(cfg.get("proj_hidden_dim") or dim, cfg["output_dim"])

        def _rope(self, length: int):
            half = (self.dim // self.heads) // 2
            freqs = (1.0 / (self.rope_base ** (np.arange(0, 2 * half, 2, dtype=np.float32) / (2 * half)))).astype(np.float32)
            angles = np.outer(np.arange(length, dtype=np.float32), freqs).astype(np.float32)
            return mx.array(_as_bf16(np.stack([np.cos(angles), np.sin(angles)], axis=-1)))  # [length, half, 2]

        def _mask(self, length: int):
            if self.window is None:
                return mx.zeros((length, length), dtype=mx.float32)
            left, right = self.window
            i, j = np.arange(length)[:, None], np.arange(length)[None, :]
            seen = np.ones((length, length), dtype=bool)
            if left >= 0:
                seen &= j >= i - left
            if right >= 0:
                seen &= j <= i + right
            return mx.array(np.where(seen, 0.0, -np.inf).astype(np.float32))

        def __call__(self, features: np.ndarray):
            """`features`: `[n_mels, frames]` of one recording. Returns `[rows, output_dim]`."""
            frames = features.shape[1]
            if frames == 0:
                return mx.zeros((0, self.proj2.weight.shape[0]), dtype=self.proj2.weight.dtype)
            blocks = -(-frames // BLOCK_FRAMES)
            width = BLOCK_FRAMES if blocks > 1 else frames
            padded = np.zeros((blocks, features.shape[0], width), dtype=np.float32)
            lengths = []
            for b in range(blocks):
                piece = features[:, b * BLOCK_FRAMES : (b + 1) * BLOCK_FRAMES]
                padded[b, :, : piece.shape[1]] = piece
                lengths.append(encoder_rows_for(piece.shape[1]))
            dtype = self.conv2d1.weight.dtype
            x = mx.array(padded)[..., None].astype(dtype)  # [blocks, mels, frames, 1]
            x = nn.gelu(self.conv2d3(nn.gelu(self.conv2d2(nn.gelu(self.conv2d1(x))))))  # [blocks, f, t, c]
            b, f, t, c = x.shape
            x = self.conv_out(x.transpose(0, 2, 3, 1).reshape(b, t, c * f))  # channel-major, as the reference flattens
            x = mx.concatenate([x[i, :n] for i, n in enumerate(lengths)], axis=0)
            rope, mask = self._rope(x.shape[0]), self._mask(x.shape[0])
            for layer in self.layers:
                x = layer(x, rope, mask)
            return self.proj2(nn.gelu(self.proj1(self.ln_post(x))))

    return Encoder


def ThinkerAudioEncoder(cfg: dict[str, Any]):
    return _encoder_classes()(cfg)


def encoder_weights_from_checkpoint(weights: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's `audio_encoder.*` tensors under the encoder's own names, convolutions laid out for MLX."""
    out = {}
    for name, value in weights.items():
        if not name.startswith("audio_encoder."):
            continue
        key = name.removeprefix("audio_encoder.")
        if key.startswith("conv2d") and key.endswith(".weight") and value.ndim == 4:
            value = value.transpose(0, 2, 3, 1)  # [out, in, kh, kw] -> [out, kh, kw, in]
        out[key] = value
    return out


def _load_encoder(cfg: dict[str, Any], weights: dict[str, Any], *, dtype: Any = None):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    encoder = ThinkerAudioEncoder(cfg)
    wanted = dict(tree_flatten(encoder.parameters()))
    missing, extra = sorted(set(wanted) - set(weights)), sorted(set(weights) - set(wanted))
    wrong = sorted(k for k in set(wanted) & set(weights) if tuple(wanted[k].shape) != tuple(weights[k].shape))
    if missing or extra or wrong:
        raise ValueError(f"Thinker audio encoder weights do not fit: missing {missing[:3]}, unexpected {extra[:3]}, misshapen {wrong[:3]}")
    encoder.load_weights([(k, v.astype(dtype) if dtype is not None else v) for k, v in weights.items()])
    mx.eval(encoder.parameters())
    encoder.eval()
    return encoder


# ---- the checkpoint -----------------------------------------------------------------------------


def text_config_for_mlx(raw: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's `fish_omni_text` config as `mlx-lm`'s `qwen3_5_moe` reads it. What that model
    hard-codes is checked here, so a checkpoint laid out another way is refused, not misread."""
    if raw.get("audio_decoder_config") is not None or (raw.get("audio_encoder_config") or {}).get("model_type") != "fish_qwen3_audio_encoder":
        raise ValueError("expected a Fish Audio Realtime1 Thinker checkpoint")
    frontend = raw.get("fish_audio_frontend") or {}
    if {k: frontend.get(k) for k in MEL} != MEL or frontend.get("schema") != 1:
        raise ValueError("unsupported Thinker audio frontend")
    text = dict(raw["text_config"])
    types, layers = text.get("layer_types"), text.get("num_hidden_layers")
    if not isinstance(types, list) or len(types) != layers or "full_attention" not in types:
        raise ValueError("text_config.layer_types must name every layer")
    interval = types.index("full_attention") + 1
    if any((t == "full_attention") != ((i + 1) % interval == 0) for i, t in enumerate(types)):
        raise ValueError("text_config.layer_types is not periodic")
    if text.get("mlp_layer_types") != ["moe"] * layers:
        raise ValueError("every text layer must be a mixture of experts")
    for field, default, required in (("rotary_interleaved", False, False), ("use_qk_norm", True, True),
                                     ("attn_output_gate", True, True), ("layernorm_zero_centered_gamma", False, True),
                                     ("shared_expert_gate", True, True)):
        if text.get(field, default) is not required:
            raise ValueError(f"text_config.{field} must be {required}")
    rope = dict(text.get("rope_parameters") or {})
    if rope.get("rope_type", rope.get("type", "default")) != "default" or "mrope_section" in rope:
        raise ValueError("unsupported text rope")
    for drop in ("layer_types", "mlp_layer_types", "rotary_interleaved", "use_qk_norm", "layernorm_zero_centered_gamma",
                 "shared_expert_gate", "id2label", "label2id", "mtp_num_hidden_layers", "mamba_ssm_dtype"):
        text.pop(drop, None)
    if text.get("norm_topk_prob", True) is not True:
        raise ValueError("text_config.norm_topk_prob must be True")  # the reference always renormalises the chosen experts
    text.update(model_type="qwen3_5_moe_text", full_attention_interval=interval, tie_word_embeddings=False, norm_topk_prob=True,
                rope_parameters={"type": "default", "rope_theta": rope["rope_theta"],
                                 "partial_rotary_factor": rope.get("partial_rotary_factor", 1.0)})
    out: dict[str, Any] = {
        "model_type": "qwen3_5_moe",
        "text_config": text,
        "eos_token_id": raw["eos_token_id"],
        "pad_token_id": raw["pad_token_id"],
    }
    for quant_key in ("quantization", "quantization_config"):
        if raw.get(quant_key) is not None:
            out[quant_key] = raw[quant_key]
    return out


def _thinker_meta(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": 1,
        "source": THINKER_REPO,
        "audio_encoder_config": {k: v for k, v in raw["audio_encoder_config"].items() if k not in ("id2label", "label2id")},
        "fish_audio_frontend": raw["fish_audio_frontend"],
        "audio_pad_token_id": raw["audio_pad_token_id"],
        "eos_token_id": raw["eos_token_id"],
        "hidden_size": raw["text_config"]["hidden_size"],
    }


def _text_model_classes(config: dict[str, Any]):
    from mlx_lm.models import qwen3_5_moe

    class ThinkerText(qwen3_5_moe.Model):
        def sanitize(self, weights):  # the audio half is loaded apart; the MTP head is not used
            return super().sanitize({k: v for k, v in weights.items() if not k.startswith(("audio_encoder.", "mtp."))})

    return ThinkerText, qwen3_5_moe.ModelArgs


def is_thinker_checkpoint(path: Path | str) -> bool:
    """A folder holding the Thinker: a converted one, or Fish Audio's own checkpoint."""
    path = Path(str(path)).expanduser()
    if not path.is_dir():
        return False
    if (path / THINKER_META).is_file():
        return True
    try:
        return json.loads((path / "config.json").read_text()).get("model_type") == "fish_omni"
    except (OSError, ValueError):
        return False


def resolve_thinker_path(model_id: str) -> Path | None:
    """Where the Thinker named by `model_id` is on this disk: a folder, or the repo id of one already fetched."""
    if not model_id:
        return None
    wanted = model_id.strip()
    path = Path(wanted).expanduser()
    if path.is_dir():
        return path if is_thinker_checkpoint(path) else None
    repo = THINKER_REPO if wanted.lower().rstrip("/") == THINKER_REPO else wanted.rstrip("/")
    if "/" not in repo or repo.startswith((".", "/")):
        return None
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id=repo, local_files_only=True))
    except Exception:
        return None
    return snap if is_thinker_checkpoint(snap) else None


def _load_tokenizer(path: Path, eos_token_id: int):
    """The checkpoint's `tokenizer.json` exactly as written. `AutoTokenizer` would pick a tokenizer class from
    the folder's model type, which a converted folder and the original do not share."""
    from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, NaiveStreamingDetokenizer, TokenizerWrapper
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(path))
    template = path / "chat_template.jinja"
    if template.is_file():
        tokenizer.chat_template = template.read_text(encoding="utf-8")
    if not tokenizer.chat_template:
        raise ValueError("the Thinker checkpoint has no chat template")
    decoder = json.loads((path / "tokenizer.json").read_text(encoding="utf-8")).get("decoder") or {}
    detokenizer = BPEStreamingDetokenizer if decoder.get("type") == "ByteLevel" else NaiveStreamingDetokenizer
    return TokenizerWrapper(tokenizer, detokenizer, eos_token_ids=[eos_token_id])


def load_thinker(path: Path | str, *, lazy: bool = False, as_stored: bool = False) -> tuple[Any, Any, Any, dict[str, Any], dict[str, Any]]:
    """`(text_model, tokenizer, audio_encoder, meta, text_config)` from a converted folder or the original checkpoint.

    `as_stored` keeps the language model's weights in the dtype they are stored in, for writing them out again.
    """
    import mlx.core as mx
    from mlx_lm.utils import load_model

    path = Path(str(path)).expanduser()
    if (path / THINKER_META).is_file():
        meta = json.loads((path / THINKER_META).read_text())
        if meta.get("schema") != 1:
            raise ValueError(f"unknown {THINKER_META} schema: {meta.get('schema')!r}")
        text, config = load_model(path, lazy=lazy)
        enc_weights = mx.load(str(path / ENCODER_WEIGHTS))
    else:
        raw = json.loads((path / "config.json").read_text())
        meta, config = _thinker_meta(raw), text_config_for_mlx(raw)
        text, config = load_model(path, lazy=lazy, model_config=config, get_model_classes=_text_model_classes)
        standalone_enc = next(
            (path / name for name in (ENCODER_WEIGHTS, "audio_encoder.safetensors") if (path / name).is_file()),
            None,
        )
        if standalone_enc is not None:
            raw_enc = mx.load(str(standalone_enc))
            enc_weights = (
                encoder_weights_from_checkpoint(raw_enc)
                if any(k.startswith("audio_encoder.") for k in raw_enc)
                else raw_enc
            )
        else:
            index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
            shards = sorted({shard for name, shard in index.items() if name.startswith("audio_encoder.")})
            if any(Path(s).name != s for s in shards):
                raise ValueError("invalid shard path in the checkpoint index")
            enc_weights = {}
            for shard in shards:
                enc_weights.update(encoder_weights_from_checkpoint(mx.load(str(path / shard))))
    # float32 for the encoder: the checkpoint's bfloat16 values are kept exactly, and it is 1% of the model
    encoder = _load_encoder(meta["audio_encoder_config"], enc_weights, dtype=mx.float32)
    tokenizer = _load_tokenizer(path, meta["eos_token_id"])
    if tokenizer.convert_tokens_to_ids(AUDIO_PAD) != meta["audio_pad_token_id"]:
        raise ValueError("the tokenizer's audio placeholder does not match the checkpoint")
    if not as_stored and not mx.metal.is_available():
        text.set_dtype(mx.float32)  # MLX off Metal runs the expert layers in float32 only
    text.eval()
    return text, tokenizer, encoder, meta, config


def convert(src: Path | str, out: Path | str, *, bits: int = 8, group_size: int = 64) -> Path:
    """Write a quantized MLX copy of the Thinker checkpoint at `src` into `out`.

    `bits=0` keeps the language model in bfloat16. The audio encoder is always kept at full precision.
    """
    src, out = Path(str(src)).expanduser(), Path(str(out)).expanduser()
    if not (src / "config.json").is_file() or (src / THINKER_META).is_file():
        raise ValueError(f"{src} is not Fish Audio's original Thinker checkpoint")
    if json.loads((src / "config.json").read_text()).get("quantization") is not None:
        raise ValueError(f"{src} is already a quantized MLX checkpoint")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")

    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import quantize_model, save_config, save_model

    text, _tok, encoder, meta, config = load_thinker(src, lazy=True, as_stored=True)
    if bits:
        text, config = quantize_model(text, config, group_size, bits)
    out.mkdir(parents=True, exist_ok=True)
    save_model(out, text, donate_model=True)
    save_config(config, config_path=out / "config.json")
    # bfloat16 is what the checkpoint holds: nothing is lost, and the encoder is read back as float32
    mx.save_safetensors(str(out / ENCODER_WEIGHTS), {k: v.astype(mx.bfloat16) for k, v in tree_flatten(encoder.parameters())})
    meta["quantization"] = {"bits": bits, "group_size": group_size} if bits else None
    (out / THINKER_META).write_text(json.dumps(meta, indent=2, sort_keys=True))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE"):
        if (src / name).is_file():
            shutil.copy(src / name, out / name)
    return out


# ---- prompt -------------------------------------------------------------------------------------


def _text_of(value: str) -> str:
    """Text as the model may be given it: nothing in it may read as one of its control tokens."""
    return value.replace("<|", "<​|")


def build_prompt(messages: Any, tokenizer: Any, encoder: Any, meta: dict[str, Any], *,
                 thinking: bool = False, default_system: str = "") -> tuple[list[int], Any]:
    """Token ids for the turn and the encoder rows that replace its `<|audio_pad|>` tokens (or None)."""
    import mlx.core as mx

    turns: list[dict[str, str]] = []
    rows: list[Any] = []
    seconds = 0.0
    for item in messages if isinstance(messages, list) else []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip().lower()
        role = "system" if role == "developer" else role
        if role not in ("system", "user", "assistant"):
            continue
        content = item.get("content")
        if isinstance(content, str):
            text = _text_of(content.strip())
        else:
            spans: list[str] = []
            for part in content if isinstance(content, list) else []:
                kind = str(part.get("type") or "").lower() if isinstance(part, dict) else ""
                if kind in ("text", "input_text") and part.get("text"):
                    spans.append(_text_of(str(part["text"])))
                elif kind in ("image_url", "input_image", "image"):
                    img_val = part.get("image_url")
                    url = img_val.get("url", "") if isinstance(img_val, dict) else str(img_val or part.get("data") or "")
                    if url.startswith("data:") or (url and not url.startswith(("http://", "https://"))):
                        try:
                            from bridge.screen_vision import perceive_screen_b64_sync

                            digest = perceive_screen_b64_sync(url)
                            if digest:
                                prefix = "\n" if spans else ""
                                spans.append(f"{prefix}{_text_of(digest)}\n")
                        except Exception:
                            pass
                elif kind == "input_audio":
                    if role != "user":
                        raise ValueError("only user messages accept audio")
                    audio = part.get("input_audio") or {}
                    if str(audio.get("format") or "wav").lower() != "wav":
                        raise ValueError("input_audio must be a WAV recording")
                    try:
                        pcm = pcm_from_wav(base64.b64decode(str(audio.get("data") or ""), validate=True))
                    except binascii.Error:
                        raise ValueError("input_audio is not valid base64") from None
                    seconds += len(pcm) / MEL["sample_rate"]
                    if seconds > MAX_HISTORY_SECONDS:
                        raise ValueError("the audio in this conversation exceeds 10 minutes")
                    out = encoder(log_mel(pcm))
                    rows.append(out)
                    for start in range(0, out.shape[0], ROWS_PER_SPAN):
                        spans.append(AUDIO_START + AUDIO_PAD * min(ROWS_PER_SPAN, out.shape[0] - start) + AUDIO_END)
            text = "".join(spans)
        if not text:
            continue
        if role == "system":
            if turns:
                continue  # the template takes one system message, first
        turns.append({"role": role, "content": text})
    if not any(t["role"] == "user" for t in turns):
        raise ValueError("expected a user message")
    if turns[0]["role"] != "system" and default_system:
        turns.insert(0, {"role": "system", "content": _text_of(default_system)})
    rendered = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    if not thinking and not rendered.rstrip().endswith("</think>"):
        raise ValueError("the Thinker's chat template did not close the reasoning block")
    ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    stacked = mx.concatenate(rows, axis=0) if rows else None
    if ids.count(meta["audio_pad_token_id"]) != (stacked.shape[0] if stacked is not None else 0):
        raise ValueError("audio placeholder count does not match the encoder output")
    return ids, stacked


def prompt_embeddings(text_model: Any, ids: list[int], rows: Any, audio_pad_id: int):
    """The prompt's token embeddings with the encoder rows written over the audio placeholders."""
    import mlx.core as mx

    embeds = text_model.language_model.model.embed_tokens(mx.array(ids))
    if rows is None:
        return embeds
    where = np.flatnonzero(np.asarray(ids) == audio_pad_id)
    embeds[mx.array(where)] = rows.astype(embeds.dtype)
    return embeds


# ---- the engine's mind --------------------------------------------------------------------------


class _Loaded:
    """What `mlx_lm.generate_step` is given as the model, with the audio half riding along."""

    def __init__(self, text: Any, encoder: Any, meta: dict[str, Any]) -> None:
        self.text, self.encoder, self.meta = text, encoder, meta


class MLXThinkerMind(LocalMLXMind):
    """The Thinker as the engine's local mind: `/v1/chat/completions` that takes `input_audio` WAV parts."""

    hears_audio = True

    def __init__(self, model_id: str, *, thinking: bool = False, **kwargs: Any) -> None:
        super().__init__(model_id=model_id, allow_model_hotswap=False, **kwargs)
        self.model_id = self.source = model_id.strip()
        self.thinking = bool(thinking)
        self._parts: _Loaded | None = None

    def _select_loadable_model_id(self, requested: str | None = None) -> str:
        return self.model_id  # one model: a request that names the Thinker by its repo id means this one

    def _load_weights(self, model_id: str) -> tuple[Any, Any]:
        path = resolve_thinker_path(self.source)  # this mind is the Thinker, whatever model a request names
        if path is None:
            raise FileNotFoundError(
                f"no Thinker at '{self.source}'. Convert the checkpoint first: python -m engine_mlx.thinker convert --src <checkpoint> --out <folder>"
            )
        text, tokenizer, encoder, meta, _config = load_thinker(path)
        self._parts = _Loaded(text, encoder, meta)
        return text, tokenizer

    def _sampling(self, payload: dict[str, Any]) -> dict[str, Any]:
        temp = max(0.0, min(2.0, float(payload.get("temperature", THINKER_TEMPERATURE))))
        budget = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or self.default_max_tokens)
        return {"temperature": temp, "top_p": max(0.05, min(1.0, float(payload.get("top_p", 1.0)))),
                "max_tokens": max(1, min(2048, budget + (THINKING_TOKENS if self.thinking else 0))),
                "repetition_penalty": float(payload.get("repetition_penalty", 1.0))}

    def _prepare_prompt(self, model: Any, tok: Any, payload: dict[str, Any], messages: list[dict[str, str]]) -> tuple[list[int], Any]:
        assert self._parts is not None
        raw_tok = getattr(tok, "_tokenizer", tok)
        ids, rows = build_prompt(payload.get("messages"), raw_tok, self._parts.encoder, self._parts.meta,
                                 thinking=self.thinking, default_system=self.default_system_prompt)
        return ids, prompt_embeddings(model, ids, rows, self._parts.meta["audio_pad_token_id"])

    def _reply_filter(self) -> Any:
        from bridge.adapters import SpokenTextFilter  # the same rule as the bridge: thought and tool calls are not said

        return SpokenTextFilter(thinking=self.thinking)

    def _warm_messages(self) -> list[dict[str, Any]]:
        return [{"role": "user", "content": "Hi"}]

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": mid, "object": "model", "created": 1740000000, "owned_by": "local-mlx"} for mid in ("default", THINKER_REPO)]


def make_local_mind(model_id: str, **kwargs: Any) -> LocalMLXMind:
    """The engine's mind for `model_id`: the Thinker when it names one on this disk, else a text model."""
    wanted = (model_id or "").strip()
    if wanted and (resolve_thinker_path(wanted) is not None or wanted.lower().rstrip("/") == THINKER_REPO):
        return MLXThinkerMind(wanted, **kwargs)
    kwargs.pop("thinking", None)
    return LocalMLXMind(model_id=model_id, **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m engine_mlx.thinker", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("convert", help="Write a quantized MLX copy of the Thinker checkpoint")
    cv.add_argument("--src", required=True, help="Fish Audio's checkpoint folder (hf download fishaudio/realtime1-mini-thinker)")
    cv.add_argument("--out", required=True, help="An empty folder for the MLX copy")
    cv.add_argument("--bits", type=int, default=8, choices=(0, 4, 5, 6, 8), help="Bits per weight; 0 keeps bfloat16 (default 8)")
    cv.add_argument("--group-size", type=int, default=64)
    args = ap.parse_args(argv)
    try:
        out = convert(args.src, args.out, bits=args.bits, group_size=args.group_size)
    except ImportError as exc:
        print(f"convert needs mlx and mlx-lm 0.32 or later: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"convert failed: {exc}", file=sys.stderr)
        return 1
    print(f"Thinker written to {out}. Run it with: ./bin/sparklive local --llm-model {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
