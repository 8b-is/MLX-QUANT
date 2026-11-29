"""PyTorch layers and reference CPU fallbacks for Base-243 1.60 bpw ternary + fused WHT-128 Metal."""

from __future__ import annotations

import functools
import torch
from torch import nn


@functools.cache
def _has_metal() -> bool:
    if not torch.backends.mps.is_available():
        return False
    try:
        from ._metal import _library

        _library()
        return True
    except (RuntimeError, AttributeError, SyntaxError):
        return False


def pack_base243(trits: torch.Tensor) -> torch.Tensor:
    """Pack integer trits in {-1, 0, +1} of shape (rows, cols) into uint8 (rows, ceil(cols/5))."""
    if trits.ndim != 2:
        raise ValueError(f"Expected 2D trits tensor, got shape {tuple(trits.shape)}")
    rows, cols = trits.shape
    pad = (-cols) % 5
    t = trits.to(torch.int16)
    if pad:
        t = torch.cat([t, torch.zeros((rows, pad), dtype=torch.int16, device=t.device)], dim=1)
    t = t.reshape(rows, -1, 5) + 1  # {-1,0,+1} -> {0,1,2}
    weights = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=t.device)
    packed = (t * weights).sum(dim=-1).to(torch.uint8)
    return packed.contiguous()


def _unpack_base243_cpu(w_base243: torch.Tensor, cols: int) -> torch.Tensor:
    w = w_base243.to(torch.int32).cpu()
    rows, row_bytes = w.shape
    valid = w < 243
    c = torch.where(valid, w, torch.full_like(w, 121))
    out = torch.empty((rows, row_bytes, 5), dtype=torch.int32)
    for k in range(5):
        out[:, :, k] = (c % 3) - 1
        c = c // 3
    return out.reshape(rows, row_bytes * 5)[:, :cols]


def _wht128_inplace_cpu(x_i32: torch.Tensor) -> torch.Tensor:
    out = x_i32.clone()
    n_blocks = out.numel() // 128
    if n_blocks == 0:
        return out
    blocks = out[: n_blocks * 128].reshape(n_blocks, 128)
    step = 1
    while step < 128:
        blocks = blocks.reshape(n_blocks, -1, 2, step)
        a = blocks[:, :, 0, :]
        b = blocks[:, :, 1, :]
        blocks = torch.stack([a + b, a - b], dim=2).reshape(n_blocks, 128)
        step <<= 1
    out[: n_blocks * 128] = blocks.reshape(-1)
    return out


def tqir_base243_gemv(
    w_base243: torch.Tensor,
    scales_q16: torch.Tensor,
    x: torch.Tensor,
    cols: int,
) -> torch.Tensor:
    """Zero-float 1.60 bpw Base-243 ternary GEMV returning int64 Q15.16 vector."""
    if w_base243.device.type == "mps" and _has_metal():
        from ._metal import tqir_base243_gemv_mps

        return tqir_base243_gemv_mps(w_base243, scales_q16, x, cols)
    trits = _unpack_base243_cpu(w_base243, cols).to(torch.int64)
    xv = x[:cols].to(torch.int64).cpu()
    dots = trits @ xv
    return (dots * scales_q16.to(torch.int64).cpu()).to(w_base243.device)


def wht128_tqir_base243_gemv(
    w_base243: torch.Tensor,
    scales_q16: torch.Tensor,
    x: torch.Tensor,
    cols: int,
) -> torch.Tensor:
    """Fused blockwise integer WHT-128 on x + 1.60 bpw Base-243 ternary GEMV returning int64 Q15.16."""
    if w_base243.device.type == "mps" and _has_metal():
        from ._metal import wht128_tqir_base243_gemv_mps

        return wht128_tqir_base243_gemv_mps(w_base243, scales_q16, x, cols)
    trits = _unpack_base243_cpu(w_base243, cols).to(torch.int64)
    x_rot = _wht128_inplace_cpu(x[:cols].to(torch.int32).cpu()).to(torch.int64)
    dots = trits @ x_rot
    return (dots * scales_q16.to(torch.int64).cpu()).to(w_base243.device)


class Base243TernaryLinear(nn.Module):
    """Drop-in 1.60 bpw Base-243 ternary linear layer (optional fused WHT-128) for Apple Silicon MPS."""

    def __init__(self, out_features: int, in_features: int, fused_wht128: bool = False):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.fused_wht128 = fused_wht128
        row_bytes = (in_features + 4) // 5
        self.register_buffer("w_base243", torch.full((out_features, row_bytes), 121, dtype=torch.uint8))
        self.register_buffer("scales_q16", torch.zeros((out_features,), dtype=torch.int32))

    @classmethod
    def from_trits(
        cls,
        trits: torch.Tensor,
        scales_q16: torch.Tensor,
        fused_wht128: bool = False,
    ) -> "Base243TernaryLinear":
        out_f, in_f = trits.shape
        mod = cls(out_f, in_f, fused_wht128=fused_wht128)
        mod.w_base243.copy_(pack_base243(trits))
        mod.scales_q16.copy_(scales_q16.to(torch.int32))
        return mod

    def forward(self, x_i8: torch.Tensor) -> torch.Tensor:
        if x_i8.ndim != 1:
            raise ValueError("Base243TernaryLinear expects a 1D int8 activation vector (GEMV decode path)")
        if self.fused_wht128:
            return wht128_tqir_base243_gemv(self.w_base243, self.scales_q16, x_i8, self.in_features)
        return tqir_base243_gemv(self.w_base243, self.scales_q16, x_i8, self.in_features)
