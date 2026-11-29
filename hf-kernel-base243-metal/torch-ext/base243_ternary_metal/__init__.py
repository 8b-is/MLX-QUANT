"""Zero-float 1.60 bpw Base-243 ternary + fused WHT-128 Metal kernels for Apple Silicon (PyTorch MPS).

Part of the 8b-is / MLX-QUANT & omnispherepop ecosystem:
- 5 balanced trits {-1, 0, +1} per byte (Base-243, 1.60 bpw payload, zero bias tensor)
- 20%-23% lossless memory reduction over 2-bit MLX affine containers (verified MSE = 0.0 on
  prism-ml/Ternary-Bonsai-2-4B and deepgrove/maple-preview-2bit-mlx)
- Zero-float pure-integer Q15.16 Metal kernels compiled at runtime via `torch.mps.compile_shader`
- Includes llama.cpp #23439 zero-scale row skip & warp-shuffle fused WHT-128 activation rotation
"""

from __future__ import annotations

from . import layers
from .layers import (
    Base243TernaryLinear,
    pack_base243,
    tqir_base243_gemv,
    wht128_tqir_base243_gemv,
)

__all__ = [
    "layers",
    "Base243TernaryLinear",
    "pack_base243",
    "tqir_base243_gemv",
    "wht128_tqir_base243_gemv",
]
