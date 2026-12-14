# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon Metal (MLX) SoulX-FlashHead-Lite streaming talking-head generator.

Executes the complete 1.3B SoulX-FlashHead-Lite pipeline natively on Apple Silicon
Metal GPU via MLX (`mlx.core` / `mlx.nn` + `mx.fast` fused kernels + `mx.compile`)
with zero PyTorch dependency:
  1. `MLXWav2Vec2` (12-layer Wav2Vec2-Base speech encoder at 16 kHz -> 25 fps features)
  2. `MLXWanAudioDiT` (30-layer 1.3B `WanModelAudioProject` 3D-RoPE audio-conditioned DiT,
     distilled flow sampler over `5 x 16 x 16 = 1280` spatiotemporal tokens)
  3. `MLXLtxVAE` (3D spatiotemporal `CausalVideoAutoencoder` LTX-Video VAE encoder/decoder
     mapping `33 x 512 x 512 x 3` <-> `5 x 16 x 16 x 128` + 9-frame motion context latents)
  4. CIE Lab GPU color matching locked to the avatar's anchor portrait to prevent drift
     across arbitrarily long live calls.

Native streaming recurrence (`25 fps`, `512x512` RGB):
  - `frame_num = 33`, `motion_frames_num = 9` -> `24` new output frames per native pass
  - Rolling 8-second (128,000-sample) 16 kHz audio context buffer
  - Arbitrary `n_frames` requests handled seamlessly without jump cuts or desync
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
from scipy.signal import resample_poly

try:
    import mlx.core as mx
    import mlx.nn as nn

    MLX_METAL_AVAILABLE = True
    _MLX_IMPORT_ERROR: Exception | None = None
    _BaseModule: Any = nn.Module
except Exception as _exc:  # pragma: no cover - headless/sandboxed macOS without IOKit Metal
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    MLX_METAL_AVAILABLE = False
    _MLX_IMPORT_ERROR = _exc
    _BaseModule = object

logger = logging.getLogger("sparklive.flashhead")

VIDEO_W = 512
VIDEO_H = 512
VIDEO_FPS = 25
AUDIO_SR = 16000
SAMPLES_PER_VIDEO_FRAME_16K = AUDIO_SR // VIDEO_FPS  # 640 samples/frame at 16 kHz

FRAME_NUM = 33
MOTION_LATENT_NUM = 2
VAE_STRIDE = (8, 32, 32)
MOTION_FRAMES_NUM = (MOTION_LATENT_NUM - 1) * VAE_STRIDE[0] + 1  # 9 frames
NATIVE_SLICE_FRAMES = FRAME_NUM - MOTION_FRAMES_NUM  # 24 frames/chunk at 25 fps
CACHED_AUDIO_SECONDS = 8
CACHED_AUDIO_SAMPLES = AUDIO_SR * CACHED_AUDIO_SECONDS  # 128,000 samples
CACHED_AUDIO_FRAMES = VIDEO_FPS * CACHED_AUDIO_SECONDS  # 200 frames
AUDIO_START_IDX = CACHED_AUDIO_FRAMES - FRAME_NUM  # 167
AUDIO_END_IDX = CACHED_AUDIO_FRAMES  # 200

DEFAULT_REPO_ID = "Avdpro/FlashHead-Lite-MLX"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "state" / "models" / "FlashHead-Lite-MLX"


def is_metal_available() -> bool:
    """Return True when Apple Silicon Metal GPU is accessible to MLX in this process."""
    return MLX_METAL_AVAILABLE


def _require_metal() -> None:
    if not MLX_METAL_AVAILABLE:
        raise RuntimeError(
            f"Apple Silicon Metal GPU is unavailable in this session: {_MLX_IMPORT_ERROR}"
        )


# Diffusers -> LTX CausalVideoAutoencoder key mapping (matches upstream diffusers_config_mapping.py)
VAE_KEYS_RENAME_DICT: tuple[tuple[str, str], ...] = (
    ("decoder.up_blocks.3.conv_in", "decoder.up_blocks.7"),
    ("decoder.up_blocks.3.upsamplers.0", "decoder.up_blocks.8"),
    ("decoder.up_blocks.3", "decoder.up_blocks.9"),
    ("decoder.up_blocks.2.upsamplers.0", "decoder.up_blocks.5"),
    ("decoder.up_blocks.2.conv_in", "decoder.up_blocks.4"),
    ("decoder.up_blocks.2", "decoder.up_blocks.6"),
    ("decoder.up_blocks.1.upsamplers.0", "decoder.up_blocks.2"),
    ("decoder.up_blocks.1", "decoder.up_blocks.3"),
    ("decoder.up_blocks.0", "decoder.up_blocks.1"),
    ("decoder.mid_block", "decoder.up_blocks.0"),
    ("encoder.down_blocks.3", "encoder.down_blocks.8"),
    ("encoder.down_blocks.2.downsamplers.0", "encoder.down_blocks.7"),
    ("encoder.down_blocks.2", "encoder.down_blocks.6"),
    ("encoder.down_blocks.1.downsamplers.0", "encoder.down_blocks.4"),
    ("encoder.down_blocks.1.conv_out", "encoder.down_blocks.5"),
    ("encoder.down_blocks.1", "encoder.down_blocks.3"),
    ("encoder.down_blocks.0.conv_out", "encoder.down_blocks.2"),
    ("encoder.down_blocks.0.downsamplers.0", "encoder.down_blocks.1"),
    ("encoder.down_blocks.0", "encoder.down_blocks.0"),
    ("encoder.mid_block", "encoder.down_blocks.9"),
    ("conv_shortcut.conv", "conv_shortcut"),
    ("resnets", "res_blocks"),
    ("norm3", "norm3.norm"),
    ("latents_mean", "per_channel_statistics.mean-of-means"),
    ("latents_std", "per_channel_statistics.std-of-means"),
)

OURS_VAE_BLOCKS: tuple[tuple[str, int], ...] = (
    ("res_x", 4),
    ("compress_all", 1),
    ("res_x_y", 1),
    ("res_x", 3),
    ("compress_all", 1),
    ("res_x_y", 1),
    ("res_x", 3),
    ("compress_all", 1),
    ("res_x", 3),
    ("res_x", 4),
)


# ---------------------------------------------------------------------------
# CIE Lab GPU Color Matching (prevents color drift across streaming chunks)
# ---------------------------------------------------------------------------

_COLOR_MATS: tuple[mx.array, mx.array, mx.array] | None = None


def _get_color_mats() -> tuple[mx.array, mx.array, mx.array]:
    global _COLOR_MATS
    if _COLOR_MATS is None:
        _require_metal()
        xyz_from_rgb = mx.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            dtype=mx.float32,
        )
        rgb_from_xyz = mx.array(
            [
                [3.2404542, -1.5371385, -0.4985314],
                [-0.9692660, 1.8760108, 0.0415560],
                [0.0556434, -0.2040259, 1.0572252],
            ],
            dtype=mx.float32,
        )
        xyz_ref = mx.array([0.95047, 1.0, 1.08883], dtype=mx.float32)
        mx.eval(xyz_from_rgb, rgb_from_xyz, xyz_ref)
        _COLOR_MATS = (xyz_from_rgb, rgb_from_xyz, xyz_ref)
    return _COLOR_MATS


def _rgb01_to_lab(rgb: mx.array) -> mx.array:
    """Convert `[0, 1]` sRGB `(..., 3)` float32 tensor to CIE Lab `(..., 3)`."""
    xyz_from_rgb, _, xyz_ref = _get_color_mats()
    rgb = mx.clip(rgb.astype(mx.float32), 0.0, 1.0)
    hi = mx.maximum((rgb + 0.055) / 1.055, 0.0) ** 2.4
    linear_rgb = mx.where(rgb > 0.04045, hi, rgb / 12.92)
    xyz = (linear_rgb @ xyz_from_rgb.T) / xyz_ref
    xyz = mx.clip(xyz, 1e-8, 1.0)
    eps = 0.008856
    kappa = 903.3
    f_xyz = mx.where(xyz > eps, xyz ** (1.0 / 3.0), (kappa * xyz + 16.0) / 116.0)
    fx, fy, fz = f_xyz[..., 0], f_xyz[..., 1], f_xyz[..., 2]
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return mx.stack([L, a, b], axis=-1)


def _lab_to_rgb01(lab: mx.array) -> mx.array:
    """Convert CIE Lab `(..., 3)` float32 tensor back to `[0, 1]` sRGB `(..., 3)`."""
    _, rgb_from_xyz, xyz_ref = _get_color_mats()
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = (a / 500.0) + fy
    fz = fy - (b / 200.0)
    eps = 0.008856
    kappa = 903.3
    fx3 = fx * fx * fx
    fz3 = fz * fz * fz
    x = mx.where(fx3 > eps, fx3, (116.0 * fx - 16.0) / kappa)
    y = mx.where(L > kappa * eps, fy * fy * fy, L / kappa)
    z = mx.where(fz3 > eps, fz3, (116.0 * fz - 16.0) / kappa)
    xyz = mx.stack([x, y, z], axis=-1) * xyz_ref
    linear_rgb = xyz @ rgb_from_xyz.T
    hi = 1.055 * (mx.maximum(linear_rgb, 0.0) ** (1.0 / 2.4)) - 0.055
    rgb = mx.where(linear_rgb > 0.0031308, hi, 12.92 * linear_rgb)
    return mx.clip(rgb, 0.0, 1.0)


def compute_ref_lab_stats(ref_minus1_1: mx.array) -> tuple[mx.array, mx.array]:
    """Precompute `(ref_mean, ref_std)` in CIE Lab for a `(1, 1, H, W, 3)` portrait."""
    ref_01 = (ref_minus1_1.astype(mx.float32) + 1.0) * 0.5
    ref_lab = _rgb01_to_lab(ref_01)
    ref_mean = mx.mean(ref_lab, axis=(2, 3), keepdims=True)
    ref_std = mx.sqrt(mx.var(ref_lab, axis=(2, 3), keepdims=True))
    mx.eval(ref_mean, ref_std)
    return ref_mean, ref_std


def match_and_blend_colors_mlx(
    source_minus1_1: mx.array,
    ref_mean: mx.array,
    ref_std: mx.array,
    strength: float = 1.0,
) -> mx.array:
    """Match per-frame CIE Lab mean/std of `(B, T, H, W, 3)` video in `[-1, 1]`."""
    if strength <= 0.0:
        return source_minus1_1
    orig_dtype = source_minus1_1.dtype
    src_01 = mx.clip((source_minus1_1.astype(mx.float32) + 1.0) * 0.5, 0.0, 1.0)
    src_lab = _rgb01_to_lab(src_01)
    src_mean = mx.mean(src_lab, axis=(2, 3), keepdims=True)
    src_std = mx.sqrt(mx.var(src_lab, axis=(2, 3), keepdims=True))
    src_std_safe = mx.where(src_std < 1e-6, mx.ones_like(src_std), src_std)
    corrected_lab = (src_lab - src_mean) * (ref_std / src_std_safe) + ref_mean
    corrected_01 = _lab_to_rgb01(corrected_lab)
    if strength < 1.0:
        blended_01 = (1.0 - strength) * src_01 + strength * corrected_01
    else:
        blended_01 = corrected_01
    return (blended_01 * 2.0 - 1.0).astype(orig_dtype)


# ---------------------------------------------------------------------------
# 1. Native MLX Wav2Vec2-Base Speech Feature Encoder
# ---------------------------------------------------------------------------


class _Wav2Vec2EncoderLayer(_BaseModule):
    def __init__(self, hidden_size: int = 768, num_heads: int = 12, intermediate_size: int = 3072, eps: float = 1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.eps = eps

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        self.layer_norm_w = mx.ones((hidden_size,))
        self.layer_norm_b = mx.zeros((hidden_size,))

        self.intermediate_dense = nn.Linear(hidden_size, intermediate_size)
        self.output_dense = nn.Linear(intermediate_size, hidden_size)

        self.final_layer_norm_w = mx.ones((hidden_size,))
        self.final_layer_norm_b = mx.zeros((hidden_size,))

    def __call__(self, x: mx.array) -> mx.array:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = self.out_proj(attn.transpose(0, 2, 1, 3).reshape(b, s, d))
        x = mx.fast.layer_norm(x + attn, self.layer_norm_w, self.layer_norm_b, self.eps)
        ff = self.output_dense(nn.gelu(self.intermediate_dense(x)))
        x = mx.fast.layer_norm(x + ff, self.final_layer_norm_w, self.final_layer_norm_b, self.eps)
        return x


class MLXWav2Vec2(_BaseModule):
    """Native MLX port of `flash_head.audio_analysis.wav2vec2.Wav2Vec2Model`."""

    def __init__(self) -> None:
        _require_metal()
        super().__init__()
        conv_kernels = (10, 3, 3, 3, 3, 2, 2)
        conv_strides = (5, 2, 2, 2, 2, 2, 2)
        self.conv_layers = [
            nn.Conv1d(1 if i == 0 else 512, 512, kernel_size=k, stride=s, bias=False)
            for i, (k, s) in enumerate(zip(conv_kernels, conv_strides))
        ]
        self.gn0_w = mx.ones((512,))
        self.gn0_b = mx.zeros((512,))

        self.proj_ln_w = mx.ones((512,))
        self.proj_ln_b = mx.zeros((512,))
        self.feature_proj = nn.Linear(512, 768)

        self.pos_conv = nn.Conv1d(768, 768, kernel_size=128, stride=1, padding=64, groups=16, bias=True)
        self.enc_ln_w = mx.ones((768,))
        self.enc_ln_b = mx.zeros((768,))

        self.layers = [_Wav2Vec2EncoderLayer() for _ in range(12)]

    def load_safetensors(self, path: str | Path) -> None:
        raw = mx.load(str(path))
        weights: dict[str, mx.array] = {}
        for k, v in raw.items():
            clean = k[len("wav2vec2.") :] if k.startswith("wav2vec2.") else k
            weights[clean] = v.astype(mx.float32)

        for i in range(7):
            w = weights[f"feature_extractor.conv_layers.{i}.conv.weight"]
            self.conv_layers[i].weight = w.transpose(0, 2, 1)
        self.gn0_w = weights["feature_extractor.conv_layers.0.layer_norm.weight"]
        self.gn0_b = weights["feature_extractor.conv_layers.0.layer_norm.bias"]

        self.proj_ln_w = weights["feature_projection.layer_norm.weight"]
        self.proj_ln_b = weights["feature_projection.layer_norm.bias"]
        self.feature_proj.weight = weights["feature_projection.projection.weight"]
        self.feature_proj.bias = weights["feature_projection.projection.bias"]

        if "encoder.pos_conv_embed.conv.weight_v" in weights:
            wv = weights["encoder.pos_conv_embed.conv.weight_v"]
            wg = weights["encoder.pos_conv_embed.conv.weight_g"]
            norm = mx.sqrt(mx.sum(wv * wv, axis=(0, 1), keepdims=True) + 1e-12)
            fused_pos_w = (wv * (wg / norm)).transpose(0, 2, 1)
        else:
            fused_pos_w = weights["encoder.pos_conv_embed.conv.weight"].transpose(0, 2, 1)
        self.pos_conv.weight = fused_pos_w
        self.pos_conv.bias = weights["encoder.pos_conv_embed.conv.bias"]

        self.enc_ln_w = weights["encoder.layer_norm.weight"]
        self.enc_ln_b = weights["encoder.layer_norm.bias"]

        for i, layer in enumerate(self.layers):
            p = f"encoder.layers.{i}"
            layer.q_proj.weight = weights[f"{p}.attention.q_proj.weight"]
            layer.q_proj.bias = weights[f"{p}.attention.q_proj.bias"]
            layer.k_proj.weight = weights[f"{p}.attention.k_proj.weight"]
            layer.k_proj.bias = weights[f"{p}.attention.k_proj.bias"]
            layer.v_proj.weight = weights[f"{p}.attention.v_proj.weight"]
            layer.v_proj.bias = weights[f"{p}.attention.v_proj.bias"]
            layer.out_proj.weight = weights[f"{p}.attention.out_proj.weight"]
            layer.out_proj.bias = weights[f"{p}.attention.out_proj.bias"]
            layer.layer_norm_w = weights[f"{p}.layer_norm.weight"]
            layer.layer_norm_b = weights[f"{p}.layer_norm.bias"]
            layer.intermediate_dense.weight = weights[f"{p}.feed_forward.intermediate_dense.weight"]
            layer.intermediate_dense.bias = weights[f"{p}.feed_forward.intermediate_dense.bias"]
            layer.output_dense.weight = weights[f"{p}.feed_forward.output_dense.weight"]
            layer.output_dense.bias = weights[f"{p}.feed_forward.output_dense.bias"]
            layer.final_layer_norm_w = weights[f"{p}.final_layer_norm.weight"]
            layer.final_layer_norm_b = weights[f"{p}.final_layer_norm.bias"]

        mx.eval(self.parameters())

    def __call__(self, input_values: mx.array, seq_len: int) -> mx.array:
        """Encode `(1, N_samples, 1)` normalized 16 kHz audio into `(seq_len, 12, 768)`."""
        h = self.conv_layers[0](input_values)
        mean = mx.mean(h, axis=1, keepdims=True)
        var = mx.var(h, axis=1, keepdims=True)
        h = nn.gelu((h - mean) * mx.rsqrt(var + 1e-5) * self.gn0_w + self.gn0_b)

        for conv in self.conv_layers[1:]:
            h = nn.gelu(conv(h))

        t_in = h.shape[1]
        if t_in != seq_len:
            if seq_len <= 1:
                h = h[:, :1, :]
            else:
                idx = mx.linspace(0.0, float(t_in - 1), seq_len)
                i0 = mx.floor(idx).astype(mx.int32)
                i1 = mx.minimum(i0 + 1, t_in - 1)
                w = (idx - i0.astype(mx.float32))[None, :, None]
                h = h[:, i0, :] * (1.0 - w) + h[:, i1, :] * w

        h = mx.fast.layer_norm(h, self.proj_ln_w, self.proj_ln_b, 1e-5)
        h = self.feature_proj(h)

        pos = nn.gelu(self.pos_conv(h)[:, :-1, :])
        h = mx.fast.layer_norm(h + pos, self.enc_ln_w, self.enc_ln_b, 1e-5)

        hidden_states: list[mx.array] = []
        for layer in self.layers:
            h = layer(h)
            hidden_states.append(h[0])
        return mx.stack(hidden_states, axis=1)


# ---------------------------------------------------------------------------
# 2. Native MLX LTX-Video 3D Spatiotemporal CausalVideoAutoencoder (`VAE_LTX`)
# ---------------------------------------------------------------------------


def _pixel_norm(x: mx.array, eps: float = 1e-8) -> mx.array:
    # Exact fused Metal SIMD kernel equivalent of `x / sqrt(mean(x^2, axis=-1) + eps)`
    return mx.fast.rms_norm(x, None, eps)


def _vae_patchify(x: mx.array, patch_size_hw: int = 4) -> mx.array:
    """Match PyTorch `rearrange(x, 'b c (f 1) (h q) (w r) -> b (c 1 r q) f h w')` in `NDHWC`."""
    b, f, h, w, c = x.shape
    p = patch_size_hw
    x = x.reshape(b, f, h // p, p, w // p, p, c)
    return x.transpose(0, 1, 2, 4, 6, 5, 3).reshape(b, f, h // p, w // p, c * p * p)


def _vae_unpatchify(x: mx.array, patch_size_hw: int = 4) -> mx.array:
    """Match PyTorch `rearrange(x, 'b (c 1 r q) f h w -> b c (f 1) (h q) (w r)')` in `NDHWC`."""
    b, f, h, w, cp = x.shape
    p = patch_size_hw
    c = cp // (p * p)
    x = x.reshape(b, f, h, w, c, p, p).transpose(0, 1, 2, 6, 3, 5, 4)
    return x.reshape(b, f, h * p, w * p, c)


class _CausalConv3d(_BaseModule):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int | tuple[int, int, int] = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_kernel_size = kernel_size
        pad_hw = kernel_size // 2
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size, kernel_size),
            stride=stride,
            padding=(0, pad_hw, pad_hw),
            bias=True,
        )

    def __call__(self, x: mx.array, causal: bool = True) -> mx.array:
        if causal:
            first = x[:, :1, :, :, :]
            x = mx.concatenate([first, first, x], axis=1)
        else:
            first = x[:, :1, :, :, :]
            last = x[:, -1:, :, :, :]
            x = mx.concatenate([first, x, last], axis=1)
        return self.conv(x)


class _LtxResnetBlock3D(_BaseModule):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = _CausalConv3d(in_channels, out_channels, kernel_size=3, stride=1)
        self.conv2 = _CausalConv3d(out_channels, out_channels, kernel_size=3, stride=1)
        self.has_shortcut = in_channels != out_channels
        if self.has_shortcut:
            self.norm3_w = mx.ones((in_channels,), dtype=mx.bfloat16)
            self.norm3_b = mx.zeros((in_channels,), dtype=mx.bfloat16)
            self.conv_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def __call__(self, x: mx.array, causal: bool = True) -> mx.array:
        h = nn.silu(_pixel_norm(x))
        h = self.conv1(h, causal=causal)
        h = nn.silu(_pixel_norm(h))
        h = self.conv2(h, causal=causal)
        if self.has_shortcut:
            sc = mx.fast.layer_norm(x, self.norm3_w, self.norm3_b, 1e-6)
            sc = self.conv_shortcut(sc)
            return sc + h
        return x + h


class _LtxMidBlock3D(_BaseModule):
    def __init__(self, channels: int, num_layers: int) -> None:
        super().__init__()
        self.res_blocks = [_LtxResnetBlock3D(channels, channels) for _ in range(num_layers)]

    def __call__(self, x: mx.array, causal: bool = True) -> mx.array:
        for block in self.res_blocks:
            x = block(x, causal=causal)
        return x


class _DepthToSpaceUpsample3D(_BaseModule):
    def __init__(self, in_channels: int, stride: tuple[int, int, int] = (2, 2, 2)) -> None:
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = in_channels * stride[0] * stride[1] * stride[2]
        self.conv = _CausalConv3d(in_channels, self.out_channels, kernel_size=3, stride=1)

    def __call__(self, x: mx.array, causal: bool = True) -> mx.array:
        p1, p2, p3 = self.stride
        x = self.conv(x, causal=causal)
        b, d, h, w, cp = x.shape
        c = cp // (p1 * p2 * p3)
        x = x.reshape(b, d, h, w, c, p1, p2, p3).transpose(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(b, d * p1, h * p2, w * p3, c)
        if p1 == 2:
            x = x[:, 1:, :, :, :]
        return x


class MLXLtxVAE(_BaseModule):
    """Native MLX LTX-Video 3D VAE (`512x512x33` <-> `16x16x5x128`)."""

    def __init__(self, dtype: Any = None) -> None:
        _require_metal()
        super().__init__()
        self.dtype = dtype if dtype is not None else mx.bfloat16
        self.patch_size = 4
        self.latent_channels = 128

        self.enc_conv_in = _CausalConv3d(3 * 16, 128, kernel_size=3, stride=1)
        self.enc_blocks: list[Any] = []
        ch = 128
        for bname, bparam in OURS_VAE_BLOCKS:
            if bname == "res_x":
                self.enc_blocks.append(_LtxMidBlock3D(ch, bparam))
            elif bname == "compress_all":
                self.enc_blocks.append(_CausalConv3d(ch, ch, kernel_size=3, stride=(2, 2, 2)))
            elif bname == "res_x_y":
                self.enc_blocks.append(_LtxResnetBlock3D(ch, ch * 2))
                ch *= 2
        self.enc_conv_out = _CausalConv3d(ch, 129, kernel_size=3, stride=1)

        self.dec_causal = False
        ch = 512
        self.dec_conv_in = _CausalConv3d(128, ch, kernel_size=3, stride=1)
        self.dec_blocks: list[Any] = []
        for bname, bparam in reversed(OURS_VAE_BLOCKS):
            if bname == "res_x":
                self.dec_blocks.append(_LtxMidBlock3D(ch, bparam))
            elif bname == "compress_all":
                self.dec_blocks.append(_DepthToSpaceUpsample3D(ch, stride=(2, 2, 2)))
            elif bname == "res_x_y":
                self.dec_blocks.append(_LtxResnetBlock3D(ch, ch // 2))
                ch //= 2
        self.dec_conv_out = _CausalConv3d(ch, 3 * 16, kernel_size=3, stride=1)

        self.mean_of_means = mx.zeros((1, 1, 1, 1, 128), dtype=self.dtype)
        self.std_of_means = mx.ones((1, 1, 1, 1, 128), dtype=self.dtype)

    @staticmethod
    def _normalize_vae_keys(raw: dict[str, mx.array]) -> dict[str, mx.array]:
        needs_diffusers_map = any(
            k.startswith("latents_") or ".resnets." in k or "mid_block" in k for k in raw
        )
        out: dict[str, mx.array] = {}
        for k, v in raw.items():
            nk = k
            if nk.startswith("vae/"):
                nk = nk[4:]
            elif nk.startswith("vae."):
                nk = nk[4:]
            if needs_diffusers_map:
                for src, dst in VAE_KEYS_RENAME_DICT:
                    nk = nk.replace(src, dst)
                nk = nk.replace(".resnets.", ".res_blocks.")
                nk = nk.replace("downsamplers.0", "downsample")
                nk = nk.replace("upsamplers.0", "upsample")
            out[nk] = v
        return out

    @staticmethod
    def _load_conv3d(conv: Any, w: mx.array, b: mx.array, dtype: Any) -> None:
        c_out, kd, kh, kw, c_in = conv.weight.shape
        w5 = w.reshape(c_out, c_in, kd, kh, kw).transpose(0, 2, 3, 4, 1)
        conv.weight = w5.astype(dtype)
        conv.bias = b.astype(dtype)

    def _load_resblock(self, blk: _LtxResnetBlock3D, weights: dict[str, mx.array], prefix: str) -> None:
        self._load_conv3d(
            blk.conv1.conv,
            weights[f"{prefix}.conv1.conv.weight"],
            weights[f"{prefix}.conv1.conv.bias"],
            self.dtype,
        )
        self._load_conv3d(
            blk.conv2.conv,
            weights[f"{prefix}.conv2.conv.weight"],
            weights[f"{prefix}.conv2.conv.bias"],
            self.dtype,
        )
        if blk.has_shortcut:
            blk.norm3_w = weights[f"{prefix}.norm3.norm.weight"].astype(self.dtype)
            blk.norm3_b = weights[f"{prefix}.norm3.norm.bias"].astype(self.dtype)
            self._load_conv3d(
                blk.conv_shortcut,
                weights[f"{prefix}.conv_shortcut.weight"],
                weights[f"{prefix}.conv_shortcut.bias"],
                self.dtype,
            )

    def load_safetensors(self, path: str | Path) -> None:
        raw = mx.load(str(path))
        weights = self._normalize_vae_keys(raw)

        self.mean_of_means = weights["per_channel_statistics.mean-of-means"].astype(self.dtype).reshape(1, 1, 1, 1, 128)
        self.std_of_means = weights["per_channel_statistics.std-of-means"].astype(self.dtype).reshape(1, 1, 1, 1, 128)

        self._load_conv3d(
            self.enc_conv_in.conv,
            weights["encoder.conv_in.conv.weight"],
            weights["encoder.conv_in.conv.bias"],
            self.dtype,
        )
        for idx, block in enumerate(self.enc_blocks):
            p = f"encoder.down_blocks.{idx}"
            if isinstance(block, _LtxMidBlock3D):
                for r_idx, rblk in enumerate(block.res_blocks):
                    self._load_resblock(rblk, weights, f"{p}.res_blocks.{r_idx}")
            elif isinstance(block, _CausalConv3d):
                self._load_conv3d(block.conv, weights[f"{p}.conv.weight"], weights[f"{p}.conv.bias"], self.dtype)
            elif isinstance(block, _LtxResnetBlock3D):
                self._load_resblock(block, weights, p)
        self._load_conv3d(
            self.enc_conv_out.conv,
            weights["encoder.conv_out.conv.weight"],
            weights["encoder.conv_out.conv.bias"],
            self.dtype,
        )

        self._load_conv3d(
            self.dec_conv_in.conv,
            weights["decoder.conv_in.conv.weight"],
            weights["decoder.conv_in.conv.bias"],
            self.dtype,
        )
        for idx, block in enumerate(self.dec_blocks):
            p = f"decoder.up_blocks.{idx}"
            if isinstance(block, _LtxMidBlock3D):
                for r_idx, rblk in enumerate(block.res_blocks):
                    self._load_resblock(rblk, weights, f"{p}.res_blocks.{r_idx}")
            elif isinstance(block, _DepthToSpaceUpsample3D):
                self._load_conv3d(
                    block.conv.conv,
                    weights[f"{p}.conv.conv.weight"],
                    weights[f"{p}.conv.conv.bias"],
                    self.dtype,
                )
            elif isinstance(block, _LtxResnetBlock3D):
                self._load_resblock(block, weights, p)
        self._load_conv3d(
            self.dec_conv_out.conv,
            weights["decoder.conv_out.conv.weight"],
            weights["decoder.conv_out.conv.bias"],
            self.dtype,
        )

        mx.eval(self.parameters(), self.mean_of_means, self.std_of_means)

    def encode(self, video_ndhwc: mx.array, sample_posterior: bool = True) -> mx.array:
        """Encode `(1, F, 512, 512, 3)` video in `[-1, 1]` into `(F_lat, 16, 16, 128)`."""
        h = _vae_patchify(video_ndhwc.astype(self.dtype), self.patch_size)
        h = self.enc_conv_in(h, causal=True)
        for block in self.enc_blocks:
            h = block(h, causal=True)
        h = nn.silu(_pixel_norm(h))
        h = self.enc_conv_out(h, causal=True)

        mean = h[..., :128]
        if sample_posterior:
            logvar = mx.clip(h[..., 128:129], -30.0, 20.0)
            std = mx.exp(0.5 * logvar.astype(mx.float32)).astype(self.dtype)
            z = mean + std * mx.random.normal(mean.shape, dtype=self.dtype)
        else:
            z = mean
        normed = (z - self.mean_of_means) / self.std_of_means
        return normed[0]

    def decode(self, z_dhwc: mx.array) -> mx.array:
        """Decode `(5, 16, 16, 128)` normalized latents into `(1, 33, 512, 512, 3)` in `[-1, 1]`."""
        h = z_dhwc[None, ...].astype(self.dtype) * self.std_of_means + self.mean_of_means
        h = self.dec_conv_in(h, causal=self.dec_causal)
        for block in self.dec_blocks:
            h = block(h, causal=self.dec_causal)
        h = nn.silu(_pixel_norm(h))
        h = self.dec_conv_out(h, causal=self.dec_causal)
        return _vae_unpatchify(h, self.patch_size)


# ---------------------------------------------------------------------------
# 3. Native MLX 1.3B `WanModelAudioProject` 3D-RoPE Diffusion Transformer
# ---------------------------------------------------------------------------


def _build_3d_rope_cos_sin(
    grid_f: int = 5,
    grid_h: int = 16,
    grid_w: int = 16,
    head_dim: int = 128,
    theta: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Precompute exact float32 `(cos, sin)` tables of shape `(1, 1, F*H*W, head_dim//2)`."""

    def _1d_cis(sub_dim: int, length: int) -> np.ndarray:
        exponents = np.arange(0, sub_dim, 2, dtype=np.float64)[: sub_dim // 2] / float(sub_dim)
        freqs = 1.0 / (theta**exponents)
        angles = np.outer(np.arange(length, dtype=np.float64), freqs)
        return np.cos(angles) + 1j * np.sin(angles)

    d_hw = head_dim // 3  # 42
    d_f = head_dim - 2 * d_hw  # 44
    f_cis = _1d_cis(d_f, grid_f)[:, None, None, :]
    h_cis = _1d_cis(d_hw, grid_h)[None, :, None, :]
    w_cis = _1d_cis(d_hw, grid_w)[None, None, :, :]

    f_exp = np.broadcast_to(f_cis, (grid_f, grid_h, grid_w, d_f // 2))
    h_exp = np.broadcast_to(h_cis, (grid_f, grid_h, grid_w, d_hw // 2))
    w_exp = np.broadcast_to(w_cis, (grid_f, grid_h, grid_w, d_hw // 2))
    full = np.concatenate([f_exp, h_exp, w_exp], axis=-1).reshape(1, 1, grid_f * grid_h * grid_w, head_dim // 2)

    cos = mx.array(np.real(full).astype(np.float32))
    sin = mx.array(np.imag(full).astype(np.float32))
    mx.eval(cos, sin)
    return cos, sin


def _apply_rope_bnsd(x_bnsd: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply interleaved complex 3D RoPE on `(B, num_heads, L, head_dim)` in float32."""
    orig_dtype = x_bnsd.dtype
    b, n, s, d = x_bnsd.shape
    xf = x_bnsd.astype(mx.float32).reshape(b, n, s, d // 2, 2)
    x_even = xf[..., 0]
    x_odd = xf[..., 1]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return mx.stack([out_even, out_odd], axis=-1).reshape(b, n, s, d).astype(orig_dtype)


def _sinusoidal_embedding_1d(dim: int, timestep_val: float, dtype: Any) -> mx.array:
    half = dim // 2
    exponents = -np.arange(half, dtype=np.float64) / float(half)
    angles = float(timestep_val) * (10000.0**exponents)
    emb = np.concatenate([np.cos(angles), np.sin(angles)], axis=0)[None, :].astype(np.float32)
    return mx.array(emb).astype(dtype)


class _MLXAudioProjModel(_BaseModule):
    def __init__(
        self,
        seq_len: int = 5,
        seq_len_vf: int = 12,
        blocks: int = 12,
        channels: int = 768,
        intermediate_dim: int = 512,
        output_dim: int = 1536,
        context_tokens: int = 32,
    ) -> None:
        super().__init__()
        self.context_tokens = context_tokens
        self.output_dim = output_dim
        self.proj1 = nn.Linear(seq_len * blocks * channels, intermediate_dim)
        self.proj1_vf = nn.Linear(seq_len_vf * blocks * channels, intermediate_dim)
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm_w = mx.ones((output_dim,), dtype=mx.float32)
        self.norm_b = mx.zeros((output_dim,), dtype=mx.float32)

    def __call__(self, first_frame_audio: mx.array, latter_frames_audio: mx.array, out_dtype: Any) -> mx.array:
        b = first_frame_audio.shape[0]
        f1 = first_frame_audio.shape[1]
        f2 = latter_frames_audio.shape[1]
        a1 = nn.relu(self.proj1(first_frame_audio.reshape(b * f1, -1))).reshape(b, f1, -1)
        a2 = nn.relu(self.proj1_vf(latter_frames_audio.reshape(b * f2, -1))).reshape(b, f2, -1)
        ac = mx.concatenate([a1, a2], axis=1).reshape(b * (f1 + f2), -1)
        ac = nn.relu(self.proj2(ac))
        tokens = self.proj3(ac).reshape(b * (f1 + f2), self.context_tokens, self.output_dim)
        tokens_f32 = mx.fast.layer_norm(tokens.astype(mx.float32), self.norm_w, self.norm_b, 1e-5)
        return tokens_f32.reshape(b, f1 + f2, self.context_tokens, self.output_dim).astype(out_dtype)


class _MLXDiTAudioBlock(_BaseModule):
    def __init__(self, dim: int = 1536, num_heads: int = 12, ffn_dim: int = 8960, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.eps = eps

        self.sa_q = nn.Linear(dim, dim)
        self.sa_k = nn.Linear(dim, dim)
        self.sa_v = nn.Linear(dim, dim)
        self.sa_o = nn.Linear(dim, dim)
        self.sa_norm_q_w = mx.ones((dim,), dtype=mx.bfloat16)
        self.sa_norm_k_w = mx.ones((dim,), dtype=mx.bfloat16)

        self.ca_q = nn.Linear(dim, dim)
        self.ca_k = nn.Linear(dim, dim)
        self.ca_v = nn.Linear(dim, dim)
        self.ca_o = nn.Linear(dim, dim)
        self.ca_norm_q_w = mx.ones((dim,), dtype=mx.bfloat16)
        self.ca_norm_k_w = mx.ones((dim,), dtype=mx.bfloat16)

        self.norm3_w = mx.ones((dim,), dtype=mx.bfloat16)
        self.norm3_b = mx.zeros((dim,), dtype=mx.bfloat16)

        self.ffn_0 = nn.Linear(dim, ffn_dim)
        self.ffn_2 = nn.Linear(ffn_dim, dim)

        self.modulation = mx.zeros((1, 6, dim), dtype=mx.bfloat16)

    def precompute_cross_kv(self, ctx_fmc: mx.array) -> tuple[mx.array, mx.array]:
        f, m, _ = ctx_fmc.shape
        k = mx.fast.rms_norm(self.ca_k(ctx_fmc), self.ca_norm_k_w, self.eps)
        v = self.ca_v(ctx_fmc)
        k = k.reshape(f, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(f, m, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(
        self,
        x: mx.array,
        cross_kv: tuple[mx.array, mx.array],
        t_mod: mx.array,
        rope_cos: mx.array,
        rope_sin: mx.array,
    ) -> mx.array:
        b, s, d = x.shape
        e = self.modulation + t_mod
        e0 = e[:, 0:1, :]
        e1 = e[:, 1:2, :]
        e2 = e[:, 2:3, :]
        e3 = e[:, 3:4, :]
        e4 = e[:, 4:5, :]
        e5 = e[:, 5:6, :]

        h = mx.fast.layer_norm(x, None, None, self.eps) * (1.0 + e1) + e0
        q = mx.fast.rms_norm(self.sa_q(h), self.sa_norm_q_w, self.eps)
        k = mx.fast.rms_norm(self.sa_k(h), self.sa_norm_k_w, self.eps)
        v = self.sa_v(h)

        q = q.reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = _apply_rope_bnsd(q, rope_cos, rope_sin)
        k = _apply_rope_bnsd(k, rope_cos, rope_sin)

        sa_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        sa_out = self.sa_o(sa_out.transpose(0, 2, 1, 3).reshape(b, s, d))
        x = x + sa_out * e2

        k_ctx, v_ctx = cross_kv
        f_lat = k_ctx.shape[0]
        spatial_l = s // f_lat
        x_norm3 = mx.fast.layer_norm(x, self.norm3_w, self.norm3_b, self.eps).reshape(b * f_lat, spatial_l, d)
        cq = mx.fast.rms_norm(self.ca_q(x_norm3), self.ca_norm_q_w, self.eps)
        cq = cq.reshape(b * f_lat, spatial_l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(cq, k_ctx, v_ctx, scale=self.scale)
        ca_out = self.ca_o(ca_out.transpose(0, 2, 1, 3).reshape(b * f_lat, spatial_l, d)).reshape(b, s, d)
        x = x + ca_out

        h_ff = mx.fast.layer_norm(x, None, None, self.eps) * (1.0 + e4) + e3
        ff_out = self.ffn_2(nn.gelu_approx(self.ffn_0(h_ff)))
        return x + ff_out * e5


class MLXWanAudioDiT(_BaseModule):
    """Native MLX 1.3B `WanModelAudioProject` (`Model_Lite`)."""

    def __init__(
        self,
        dim: int = 1536,
        in_dim: int = 256,
        ffn_dim: int = 8960,
        out_dim: int = 128,
        freq_dim: int = 256,
        num_heads: int = 12,
        num_layers: int = 30,
        eps: float = 1e-6,
        vae_stride: tuple[int, int, int] = (8, 32, 32),
        dtype: Any = None,
    ) -> None:
        _require_metal()
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.eps = eps
        self.vae_scale = vae_stride[0]
        self.audio_window = 5
        self.dtype = dtype if dtype is not None else mx.bfloat16

        self.patch_embedding = nn.Linear(in_dim, dim)
        self.time_emb_0 = nn.Linear(freq_dim, dim)
        self.time_emb_2 = nn.Linear(dim, dim)
        self.time_proj_1 = nn.Linear(dim, dim * 6)

        self.audio_proj = _MLXAudioProjModel(
            seq_len=self.audio_window,
            seq_len_vf=self.audio_window + self.vae_scale - 1,
            intermediate_dim=512,
            output_dim=dim,
            context_tokens=32,
        )
        self.blocks = [_MLXDiTAudioBlock(dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]

        self.head_linear = nn.Linear(dim, out_dim)
        self.head_modulation = mx.zeros((1, 2, dim), dtype=self.dtype)

        self.rope_cos, self.rope_sin = _build_3d_rope_cos_sin(5, 16, 16, dim // num_heads)

    def load_safetensors(self, path: str | Path) -> None:
        raw = mx.load(str(path))
        weights: dict[str, mx.array] = {}
        for k, v in raw.items():
            clean = k[4:] if k.startswith("dit/") else (k[4:] if k.startswith("dit.") else k)
            weights[clean] = v

        dt = self.dtype
        self.patch_embedding.weight = weights["patch_embedding.weight"].reshape(self.dim, self.in_dim).astype(dt)
        self.patch_embedding.bias = weights["patch_embedding.bias"].astype(dt)

        self.time_emb_0.weight = weights["time_embedding.0.weight"].astype(dt)
        self.time_emb_0.bias = weights["time_embedding.0.bias"].astype(dt)
        self.time_emb_2.weight = weights["time_embedding.2.weight"].astype(dt)
        self.time_emb_2.bias = weights["time_embedding.2.bias"].astype(dt)
        self.time_proj_1.weight = weights["time_projection.1.weight"].astype(dt)
        self.time_proj_1.bias = weights["time_projection.1.bias"].astype(dt)

        self.audio_proj.proj1.weight = weights["audio_proj.proj1.weight"].astype(dt)
        self.audio_proj.proj1.bias = weights["audio_proj.proj1.bias"].astype(dt)
        self.audio_proj.proj1_vf.weight = weights["audio_proj.proj1_vf.weight"].astype(dt)
        self.audio_proj.proj1_vf.bias = weights["audio_proj.proj1_vf.bias"].astype(dt)
        self.audio_proj.proj2.weight = weights["audio_proj.proj2.weight"].astype(dt)
        self.audio_proj.proj2.bias = weights["audio_proj.proj2.bias"].astype(dt)
        self.audio_proj.proj3.weight = weights["audio_proj.proj3.weight"].astype(dt)
        self.audio_proj.proj3.bias = weights["audio_proj.proj3.bias"].astype(dt)
        self.audio_proj.norm_w = weights["audio_proj.norm.weight"].astype(mx.float32)
        self.audio_proj.norm_b = weights["audio_proj.norm.bias"].astype(mx.float32)

        for i, blk in enumerate(self.blocks):
            p = f"blocks.{i}"
            blk.sa_q.weight = weights[f"{p}.self_attn.q.weight"].astype(dt)
            blk.sa_q.bias = weights[f"{p}.self_attn.q.bias"].astype(dt)
            blk.sa_k.weight = weights[f"{p}.self_attn.k.weight"].astype(dt)
            blk.sa_k.bias = weights[f"{p}.self_attn.k.bias"].astype(dt)
            blk.sa_v.weight = weights[f"{p}.self_attn.v.weight"].astype(dt)
            blk.sa_v.bias = weights[f"{p}.self_attn.v.bias"].astype(dt)
            blk.sa_o.weight = weights[f"{p}.self_attn.o.weight"].astype(dt)
            blk.sa_o.bias = weights[f"{p}.self_attn.o.bias"].astype(dt)
            blk.sa_norm_q_w = weights[f"{p}.self_attn.norm_q.weight"].astype(dt)
            blk.sa_norm_k_w = weights[f"{p}.self_attn.norm_k.weight"].astype(dt)

            blk.ca_q.weight = weights[f"{p}.cross_attn.q.weight"].astype(dt)
            blk.ca_q.bias = weights[f"{p}.cross_attn.q.bias"].astype(dt)
            blk.ca_k.weight = weights[f"{p}.cross_attn.k.weight"].astype(dt)
            blk.ca_k.bias = weights[f"{p}.cross_attn.k.bias"].astype(dt)
            blk.ca_v.weight = weights[f"{p}.cross_attn.v.weight"].astype(dt)
            blk.ca_v.bias = weights[f"{p}.cross_attn.v.bias"].astype(dt)
            blk.ca_o.weight = weights[f"{p}.cross_attn.o.weight"].astype(dt)
            blk.ca_o.bias = weights[f"{p}.cross_attn.o.bias"].astype(dt)
            blk.ca_norm_q_w = weights[f"{p}.cross_attn.norm_q.weight"].astype(dt)
            blk.ca_norm_k_w = weights[f"{p}.cross_attn.norm_k.weight"].astype(dt)

            blk.norm3_w = weights[f"{p}.norm3.weight"].astype(dt)
            blk.norm3_b = weights[f"{p}.norm3.bias"].astype(dt)

            blk.ffn_0.weight = weights[f"{p}.ffn.0.weight"].astype(dt)
            blk.ffn_0.bias = weights[f"{p}.ffn.0.bias"].astype(dt)
            blk.ffn_2.weight = weights[f"{p}.ffn.2.weight"].astype(dt)
            blk.ffn_2.bias = weights[f"{p}.ffn.2.bias"].astype(dt)
            blk.modulation = weights[f"{p}.modulation"].astype(dt)

        self.head_linear.weight = weights["head.head.weight"].astype(dt)
        self.head_linear.bias = weights["head.head.bias"].astype(dt)
        self.head_modulation = weights["head.modulation"].astype(dt)

        mx.eval(self.parameters(), self.head_modulation)

    def prepare_audio_cross_kv(self, audio_cond: mx.array) -> list[tuple[mx.array, mx.array]]:
        """Project `(1, 33, 5, 12, 768)` Wav2Vec2 window into per-block `(k_ctx, v_ctx)` once per chunk."""
        ac = audio_cond.astype(self.dtype)
        first_frame = ac[:, :1, ...]
        n_latent = (ac.shape[1] - 1) // self.vae_scale
        latter = ac[:, 1:, ...].reshape(1, n_latent, self.vae_scale, self.audio_window, 12, 768)
        mid = self.audio_window // 2

        first_grp = latter[:, :, :1, : mid + 1, ...].reshape(1, n_latent, 3, 12, 768)
        mid_grp = latter[:, :, 1:-1, mid : mid + 1, ...].reshape(1, n_latent, self.vae_scale - 2, 12, 768)
        last_grp = latter[:, :, -1:, mid:, ...].reshape(1, n_latent, 3, 12, 768)
        latter_proc = mx.concatenate([first_grp, mid_grp, last_grp], axis=2)

        ctx = self.audio_proj(first_frame, latter_proc, self.dtype)[0]
        return [blk.precompute_cross_kv(ctx) for blk in self.blocks]

    def precompute_time_embeddings(self, shifted_timesteps: list[float]) -> list[tuple[mx.array, mx.array]]:
        out: list[tuple[mx.array, mx.array]] = []
        for t_val in shifted_timesteps:
            sin_emb = _sinusoidal_embedding_1d(self.freq_dim, t_val, self.dtype)
            t = self.time_emb_2(nn.silu(self.time_emb_0(sin_emb)))
            t_mod = self.time_proj_1(nn.silu(t)).reshape(1, 6, self.dim)
            mx.eval(t, t_mod)
            out.append((t, t_mod))
        return out

    def forward_step(
        self,
        noise_dhwc: mx.array,
        ref_latent_dhwc: mx.array,
        cross_kv_list: list[tuple[mx.array, mx.array]],
        t: mx.array,
        t_mod: mx.array,
    ) -> mx.array:
        """Single DiT denoising step: `(5, 16, 16, 128)` -> `flow_pred` `(5, 16, 16, 128)`."""
        f, h, w, _ = noise_dhwc.shape
        xy = mx.concatenate([noise_dhwc, ref_latent_dhwc], axis=-1).reshape(1, f * h * w, self.in_dim)
        x = self.patch_embedding(xy)

        for blk, ckv in zip(self.blocks, cross_kv_list):
            x = blk(x, ckv, t_mod, self.rope_cos, self.rope_sin)

        hm = self.head_modulation + t[:, None, :]
        shift = hm[:, 0:1, :]
        scale = hm[:, 1:2, :]
        x = self.head_linear(mx.fast.layer_norm(x, None, None, self.eps) * (1.0 + scale) + shift)
        return x.reshape(f, h, w, self.out_dim)


# ---------------------------------------------------------------------------
# Streaming State & Public `FlashHeadGenerator` Engine
# ---------------------------------------------------------------------------


@dataclass
class PortraitConditioning:
    """Cached anchor portrait latents and CIE Lab color reference for an avatar."""

    entity_key: str
    digest: str
    portrait_rgb_512: np.ndarray
    ref_img_latent: mx.array  # (5, 16, 16, 128) bfloat16
    ref_lab_mean: mx.array  # (1, 1, 1, 1, 3) float32
    ref_lab_std: mx.array  # (1, 1, 1, 1, 3) float32


class _EntityStreamContext:
    """Rolling audio context and VAE motion latent state for seamless streaming."""

    def __init__(self, cond: PortraitConditioning) -> None:
        self.digest = cond.digest
        self.audio_dq: deque[float] = deque([0.0] * CACHED_AUDIO_SAMPLES, maxlen=CACHED_AUDIO_SAMPLES)
        # Clamp all 2 motion latent frames (internal frames 0..8) to anchor home pose on chunk 0
        # so frame 9 (first output frame) emerges seamlessly from home pose with crisp detail
        self.latent_motion_frames: mx.array = cond.ref_img_latent[:MOTION_LATENT_NUM]
        self.chunk_idx: int = 0


def _normalize_portrait_512(portrait_rgb: np.ndarray) -> np.ndarray:
    """Validate and center-crop/resize any RGB array to `(512, 512, 3)` `uint8`."""
    arr = np.asarray(portrait_rgb)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3) RGB portrait array, got shape {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
        arr = np.clip(np.nan_to_num(arr * scale), 0.0, 255.0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8, copy=False)

    h, w, _ = arr.shape
    if (h, w) != (VIDEO_H, VIDEO_W):
        im = Image.fromarray(arr, mode="RGB")
        scale = max(VIDEO_H / float(h), VIDEO_W / float(w))
        nh, nw = math.ceil(scale * h), math.ceil(scale * w)
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        left = max(0, (nw - VIDEO_W) // 2)
        top = max(0, (nh - VIDEO_H) // 2)
        im = im.crop((left, top, left + VIDEO_W, top + VIDEO_H))
        arr = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _pcm_to_16k_float32(pcm: np.ndarray, sample_rate: int, target_samples_16k: int) -> np.ndarray:
    """Convert mono/stereo int16 or float PCM at `sample_rate` to 16 kHz mono float32 `[-1, 1]`."""
    arr = np.asarray(pcm)
    if arr.size == 0:
        return np.zeros(target_samples_16k, dtype=np.float32)
    is_integer_pcm = np.issubdtype(arr.dtype, np.integer)
    if arr.ndim == 2:
        # Handle both (N, C) and (C, N) stereo/multichannel layouts
        axis = -1 if arr.shape[-1] <= 8 else 0
        arr = arr.astype(np.float32).mean(axis=axis)
    if is_integer_pcm:
        f32 = arr.astype(np.float32) / 32768.0
    else:
        f32 = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    f32 = np.clip(f32, -1.0, 1.0)

    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"Invalid sample_rate: {sample_rate}")
    if sr != AUDIO_SR:
        g = math.gcd(AUDIO_SR, sr)
        up = AUDIO_SR // g
        down = sr // g
        f32 = resample_poly(f32, up, down).astype(np.float32, copy=False)

    if f32.shape[0] < target_samples_16k:
        pad = np.zeros(target_samples_16k - f32.shape[0], dtype=np.float32)
        f32 = np.concatenate([f32, pad], axis=0)
    elif f32.shape[0] > target_samples_16k:
        f32 = f32[:target_samples_16k]
    return np.ascontiguousarray(f32, dtype=np.float32)


def _timestep_transform(t: float, shift: float = 5.0, num_timesteps: float = 1000.0) -> float:
    if t <= 0.0:
        return 0.0
    tn = t / num_timesteps
    return float((shift * tn / (1.0 + (shift - 1.0) * tn)) * num_timesteps)


class FlashHeadGenerator:
    """Real-time Apple Silicon Metal (MLX) SoulX-FlashHead-Lite talking-head engine."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        repo_id: str = DEFAULT_REPO_ID,
        seed: int = 42,
        sampling_steps: int = 4,
        shift: float = 5.0,
        color_correction_strength: float = 1.0,
        compile_models: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.repo_id = repo_id
        self.seed = int(seed)
        self.sampling_steps = max(1, int(sampling_steps))
        self.shift = float(shift)
        self.color_correction_strength = float(color_correction_strength)
        self.compile_models = bool(compile_models)

        self.backend = "mlx-metal"
        self.model_id = repo_id
        self.fps = VIDEO_FPS
        self.frame_size = (VIDEO_H, VIDEO_W)
        self.native_chunk_frames = NATIVE_SLICE_FRAMES
        self.loaded = False

        if MLX_METAL_AVAILABLE:
            try:
                dev_info = mx.device_info()
                self.device_name = str(dev_info.get("device_name", "Apple Silicon Metal"))
            except Exception:
                self.device_name = "Apple Silicon Metal"
        else:
            self.device_name = "unavailable"

        self._lock = threading.RLock()
        self.wav2vec: MLXWav2Vec2 | None = None
        self.vae: MLXLtxVAE | None = None
        self.dit: MLXWanAudioDiT | None = None

        self._w2v_fn: Callable[[mx.array], mx.array] | None = None
        self._dit_step_fn: Callable[..., mx.array] | None = None
        self._vae_decode_fn: Callable[[mx.array], mx.array] | None = None
        self._vae_encode_det_fn: Callable[[mx.array], mx.array] | None = None
        self._color_match_fn: Callable[[mx.array, mx.array, mx.array], mx.array] | None = None

        centers = np.arange(AUDIO_START_IDX, AUDIO_END_IDX, dtype=np.int32)[:, None]
        offsets = np.arange(-2, 3, dtype=np.int32)[None, :]
        self._audio_win_idx_np = np.clip(centers + offsets, 0, AUDIO_END_IDX - 1)
        self._audio_win_idx: mx.array | None = None

        self._shifted_timesteps: list[float] = []
        self._time_embs: list[tuple[mx.array, mx.array]] = []

        self._portrait_cache: dict[str, PortraitConditioning] = {}
        self._digest_cache: dict[str, PortraitConditioning] = {}
        self._streams: dict[str, _EntityStreamContext] = {}

    def _ensure_weights_on_disk(self) -> Path:
        """Verify all 3 safetensors checkpoints exist locally, downloading if missing."""
        required = (
            "wav2vec2/model.safetensors",
            "VAE_LTX/diffusion_pytorch_model.safetensors",
            "Model_Lite/diffusion_pytorch_model.safetensors",
        )
        self.model_dir.mkdir(parents=True, exist_ok=True)
        missing = [rel for rel in required if not (self.model_dir / rel).is_file()]
        if not missing:
            return self.model_dir

        from huggingface_hub import get_token

        token = get_token()
        for rel in missing:
            dst = self.model_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".safetensors.part")
            url = f"https://huggingface.co/{self.repo_id}/resolve/main/{rel}"
            logger.info("Downloading %s from %s ...", rel, self.repo_id)
            cmd = ["curl", "-4", "-fL", "--retry", "5", "-C", "-", "-o", str(tmp)]
            if token:
                cmd.extend(["-H", f"Authorization: Bearer {token}"])
            cmd.append(url)
            subprocess.run(cmd, check=True)
            os.replace(tmp, dst)
        return self.model_dir

    def _build_timesteps(self) -> list[float]:
        raw = list(np.linspace(1000.0, 0.0, self.sampling_steps + 1, dtype=np.float64))
        return [_timestep_transform(t, shift=self.shift, num_timesteps=1000.0) for t in raw]

    def preload(self) -> bool:
        """Load Wav2Vec2, LTX-VAE, and 1.3B FlashHead-Lite DiT onto Metal GPU + run warm-up."""
        _require_metal()
        with self._lock:
            if self.loaded and self.wav2vec is not None and self.vae is not None and self.dit is not None:
                return True

            t0 = time.perf_counter()
            ckpt_dir = self._ensure_weights_on_disk()

            mx.random.seed(self.seed)
            self._audio_win_idx = mx.array(self._audio_win_idx_np)
            _get_color_mats()

            w2v = MLXWav2Vec2()
            w2v.load_safetensors(ckpt_dir / "wav2vec2" / "model.safetensors")

            vae = MLXLtxVAE(dtype=mx.bfloat16)
            vae.load_safetensors(ckpt_dir / "VAE_LTX" / "diffusion_pytorch_model.safetensors")

            dit = MLXWanAudioDiT(dtype=mx.bfloat16)
            dit.load_safetensors(ckpt_dir / "Model_Lite" / "diffusion_pytorch_model.safetensors")

            self.wav2vec = w2v
            self.vae = vae
            self.dit = dit

            if self.compile_models:
                self._w2v_fn = mx.compile(lambda inp: w2v(inp, seq_len=CACHED_AUDIO_FRAMES))
                self._dit_step_fn = mx.compile(dit.forward_step)
                self._vae_decode_fn = mx.compile(vae.decode)
                self._vae_encode_det_fn = mx.compile(lambda v: vae.encode(v, sample_posterior=False))
                strength = self.color_correction_strength
                self._color_match_fn = mx.compile(
                    lambda s, rm, rs: match_and_blend_colors_mlx(s, rm, rs, strength)
                )
            else:
                self._w2v_fn = lambda inp: w2v(inp, seq_len=CACHED_AUDIO_FRAMES)
                self._dit_step_fn = dit.forward_step
                self._vae_decode_fn = vae.decode
                self._vae_encode_det_fn = lambda v: vae.encode(v, sample_posterior=False)
                strength = self.color_correction_strength
                self._color_match_fn = lambda s, rm, rs: match_and_blend_colors_mlx(s, rm, rs, strength)

            self._shifted_timesteps = self._build_timesteps()
            self._time_embs = dit.precompute_time_embeddings(self._shifted_timesteps[:-1])
            self.loaded = True

            # Warm up all compiled Metal kernels (2 motion latents on every chunk)
            warm_portrait = np.full((VIDEO_H, VIDEO_W, 3), 128, dtype=np.uint8)
            warm_pcm = np.zeros(44100 // VIDEO_FPS * NATIVE_SLICE_FRAMES, dtype=np.int16)
            _ = self.generate_chunk(
                warm_portrait,
                warm_pcm,
                sample_rate=44100,
                n_frames=NATIVE_SLICE_FRAMES,
                entity_key="__warmup__",
            )
            warm_cond = self._portrait_cache.pop("__warmup__", None)
            if warm_cond is not None:
                self._digest_cache.pop(warm_cond.digest, None)
            self._streams.pop("__warmup__", None)

            dt = time.perf_counter() - t0
            logger.info(
                "FlashHeadGenerator preloaded on %s in %.2fs (%s, steps=%d, compiled=%s)",
                self.device_name,
                dt,
                self.model_id,
                self.sampling_steps,
                self.compile_models,
            )
            return True

    def encode_portrait(self, portrait_rgb_512: np.ndarray, entity_key: str = "") -> PortraitConditioning:
        """Encode and cache an avatar's 512x512 anchor portrait latents and CIE Lab reference."""
        _require_metal()
        with self._lock:
            if not self.loaded:
                self.preload()
            assert self._vae_encode_det_fn is not None

            rgb512 = _normalize_portrait_512(portrait_rgb_512)
            digest = hashlib.blake2b(rgb512.tobytes(), digest_size=16).hexdigest()
            cache_key = entity_key.strip() or digest

            existing = self._portrait_cache.get(cache_key)
            if existing is not None and existing.digest == digest:
                return existing

            by_digest = self._digest_cache.get(digest)
            if by_digest is not None:
                cond = PortraitConditioning(
                    entity_key=cache_key,
                    digest=digest,
                    portrait_rgb_512=rgb512,
                    ref_img_latent=by_digest.ref_img_latent,
                    ref_lab_mean=by_digest.ref_lab_mean,
                    ref_lab_std=by_digest.ref_lab_std,
                )
                self._portrait_cache[cache_key] = cond
                if cache_key in self._streams and self._streams[cache_key].digest != digest:
                    self._streams[cache_key] = _EntityStreamContext(cond)
                return cond

            frame_f32 = (mx.array(rgb512, dtype=mx.float32) / 127.5) - 1.0
            ref_1 = frame_f32[None, None, ...]
            ref_lab_mean, ref_lab_std = compute_ref_lab_stats(ref_1)

            ref_video = mx.broadcast_to(ref_1.astype(mx.bfloat16), (1, FRAME_NUM, VIDEO_H, VIDEO_W, 3))
            ref_img_latent = self._vae_encode_det_fn(ref_video)
            mx.eval(ref_img_latent)

            cond = PortraitConditioning(
                entity_key=cache_key,
                digest=digest,
                portrait_rgb_512=rgb512,
                ref_img_latent=ref_img_latent,
                ref_lab_mean=ref_lab_mean,
                ref_lab_std=ref_lab_std,
            )
            self._portrait_cache[cache_key] = cond
            self._digest_cache[digest] = cond
            if cache_key in self._streams and self._streams[cache_key].digest != digest:
                self._streams[cache_key] = _EntityStreamContext(cond)
            return cond

    def reset_stream(self, entity_key: str = "") -> None:
        """Reset rolling audio & motion latent context on utterance boundary or barge-in."""
        with self._lock:
            key = entity_key.strip()
            if not key:
                self._streams.clear()
                return
            cond = self._portrait_cache.get(key)
            if cond is not None:
                self._streams[key] = _EntityStreamContext(cond)
            else:
                self._streams.pop(key, None)

    def _extract_audio_window(self, audio_8s_16k: np.ndarray) -> mx.array:
        """Run Wav2Vec2 over the 8-second 16 kHz buffer and slice `(1, 33, 5, 12, 768)`."""
        assert self._w2v_fn is not None and self._audio_win_idx is not None
        mean = float(np.mean(audio_8s_16k, dtype=np.float64))
        var = float(np.var(audio_8s_16k, dtype=np.float64))
        normed = ((audio_8s_16k - mean) / math.sqrt(var + 1e-7)).astype(np.float32, copy=False)
        inp = mx.array(normed)[None, :, None]
        emb = self._w2v_fn(inp)
        return emb[self._audio_win_idx][None, ...]

    def _generate_subchunk(
        self,
        cond: PortraitConditioning,
        ctx: _EntityStreamContext,
        pcm_16k_step: np.ndarray,
        step_frames: int,
    ) -> np.ndarray:
        """Generate `1 <= step_frames <= 24` frames with exact temporal motion continuity."""
        assert (
            self.dit is not None
            and self._dit_step_fn is not None
            and self._vae_decode_fn is not None
            and self._vae_encode_det_fn is not None
            and self._color_match_fn is not None
        )

        real_samples = step_frames * SAMPLES_PER_VIDEO_FRAME_16K
        real_pcm = pcm_16k_step[:real_samples]
        if step_frames == NATIVE_SLICE_FRAMES:
            ctx.audio_dq.extend(real_pcm.tolist())
            audio_8s = np.asarray(ctx.audio_dq, dtype=np.float32)
        else:
            temp_dq = deque(ctx.audio_dq, maxlen=CACHED_AUDIO_SAMPLES)
            temp_dq.extend(real_pcm.tolist())
            pad_len = (NATIVE_SLICE_FRAMES - step_frames) * SAMPLES_PER_VIDEO_FRAME_16K
            temp_dq.extend([0.0] * pad_len)
            audio_8s = np.asarray(temp_dq, dtype=np.float32)
            ctx.audio_dq.extend(real_pcm.tolist())

        audio_win = self._extract_audio_window(audio_8s)
        cross_kv_list = self.dit.prepare_audio_cross_kv(audio_win)

        noise = mx.random.normal((5, 16, 16, 128), dtype=mx.bfloat16)
        motion_lat = ctx.latent_motion_frames
        m_len = motion_lat.shape[0]

        num_steps = len(self._time_embs)
        for i in range(num_steps):
            noise = mx.concatenate([motion_lat, noise[m_len:]], axis=0)
            t_emb, t_mod = self._time_embs[i]
            flow_pred = self._dit_step_fn(noise, cond.ref_img_latent, cross_kv_list, t_emb, t_mod)

            t_i = self._shifted_timesteps[i] / 1000.0
            t_next = self._shifted_timesteps[i + 1] / 1000.0
            x_0 = noise - flow_pred * mx.array(t_i, dtype=mx.bfloat16)
            if i < num_steps - 1 and t_next > 0.0:
                eps_next = mx.random.normal(x_0.shape, dtype=mx.bfloat16)
                noise = mx.array(1.0 - t_next, dtype=mx.bfloat16) * x_0 + mx.array(t_next, dtype=mx.bfloat16) * eps_next
            else:
                noise = x_0

        noise = mx.concatenate([motion_lat, noise[m_len:]], axis=0)
        decoded = self._vae_decode_fn(noise)

        need_start = min(MOTION_FRAMES_NUM, step_frames)
        need_end = MOTION_FRAMES_NUM + step_frames
        needed = decoded[:, need_start:need_end, :, :, :]

        if self.color_correction_strength > 0.0:
            needed = self._color_match_fn(needed, cond.ref_lab_mean, cond.ref_lab_std)

        cond_frames = needed[:, -MOTION_FRAMES_NUM:, :, :, :]
        ctx.latent_motion_frames = self._vae_encode_det_fn(cond_frames)
        ctx.chunk_idx += 1

        out_slice = needed[0, MOTION_FRAMES_NUM - need_start :, :, :, :]
        out_u8 = mx.clip((out_slice.astype(mx.float32) + 1.0) * 127.5, 0.0, 255.0).astype(mx.uint8)
        mx.eval(out_u8, ctx.latent_motion_frames)
        return np.asarray(out_u8, dtype=np.uint8)

    def generate_chunk(
        self,
        portrait_rgb_512: np.ndarray,
        pcm_int16: np.ndarray,
        sample_rate: int = 44100,
        n_frames: int = 24,
        mood: str = "warm",
        entity_key: str = "",
    ) -> np.ndarray:
        """Render `(n_frames, 512, 512, 3)` `uint8` 25 fps neural talking-head video synced to `pcm_int16`."""
        _require_metal()
        _ = mood
        n_frames = int(n_frames)
        if n_frames <= 0:
            return np.empty((0, VIDEO_H, VIDEO_W, 3), dtype=np.uint8)

        with self._lock:
            if not self.loaded:
                self.preload()

            cond = self.encode_portrait(portrait_rgb_512, entity_key=entity_key)
            stream_key = cond.entity_key
            ctx = self._streams.get(stream_key)
            if ctx is None or ctx.digest != cond.digest:
                ctx = _EntityStreamContext(cond)
                self._streams[stream_key] = ctx

            total_samples_16k = n_frames * SAMPLES_PER_VIDEO_FRAME_16K
            pcm_16k = _pcm_to_16k_float32(pcm_int16, sample_rate, total_samples_16k)

            if n_frames <= NATIVE_SLICE_FRAMES:
                return self._generate_subchunk(cond, ctx, pcm_16k, n_frames)

            chunks: list[np.ndarray] = []
            offset_frames = 0
            while offset_frames < n_frames:
                step = min(NATIVE_SLICE_FRAMES, n_frames - offset_frames)
                s0 = offset_frames * SAMPLES_PER_VIDEO_FRAME_16K
                s1 = (offset_frames + step) * SAMPLES_PER_VIDEO_FRAME_16K
                chunks.append(self._generate_subchunk(cond, ctx, pcm_16k[s0:s1], step))
                offset_frames += step
            return np.concatenate(chunks, axis=0)
