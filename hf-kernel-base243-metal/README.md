---
license: apache-2.0
tags:
  - kernels
  - metal
  - ternary
  - base243
  - hadamard
  - quantization
  - apple-silicon
---

# `base243-ternary-metal` — Zero-Float 1.60 bpw Base-243 + Fused `WHT-128` Metal Kernels for Apple Silicon

A `torch-metal` noarch Hugging Face Kernel Hub package providing zero-float pure-integer **1.60 bpw Base-243** (5 balanced trits `{-1, 0, +1}` per byte, zero bias tensor) and **fused shared-memory `WHT-128` + Base-243** GEMV kernels for Apple Silicon GPUs, compiled at runtime via `torch.mps.compile_shader` (zero Xcode required).

## Why Base-243 (`1.60 bpw`) on Apple Silicon?

2026 ternary LLMs (`prism-ml/Ternary-Bonsai-2-4B-mlx-2bit`, `deepgrove/maple-preview-2bit-mlx`) pack symmetric `{-1, 0, +1}` weights into 2-bit containers (`2.01–2.25 bpw`), wasting `19.6%–23.3%` of weight memory and HBM bandwidth:

| Real Model Audited | Native 2-bit Container | Lossless Base-243 (`1.60 bpw`) | Exact Lossless Savings (`MSE = 0.0`) |
| :--- | ---: | ---: | ---: |
| `prism-ml/Ternary-Bonsai-2-4B-mlx-2bit` (`4.20B` weights) | `1,126.76 MiB` (`2.25 bpw`) | **`863.97 MiB`** (`1.725 bpw`) | **`-262.79 MiB` (`-23.32%`)** |
| `deepgrove/maple-preview-2bit-mlx` (`19.58B` weights) | `4.594 GiB` (`2.016 bpw`) | **`3.692 GiB`** (`1.620 bpw`) | **`-923.95 MiB` (`-19.64%`)** |

## Kernel Architecture & Apple M1 Max Metal Benchmarks

- **512-byte constant-cache LUT (`B243_LUT10[256]`)**: branchless decode of 5 trits/byte (sentinels `243..255` map to all-zero `0x155`).
- **8 rows/threadgroup (1 SIMD group per row), 4-byte/thread (`20` trits/lane)**, zero reduction barriers, O(1) zero-scale row skip (`llama.cpp #23439`).
- **Fused `WHT-128` (`640`-element SRAM tile = `5 × WHT-128` = `128` Base-243 bytes)**: `simd_shuffle_xor` register butterflies for stages `0..4` + fused 4-point butterfly for stages `5..6` (only 2 barriers/tile, amortized across 8 rows).
- **Direct Metal GPU 7-run median (Apple M1 Max, `2560 × 2560`):** `1.60 bpw` Base-243 (`36.0 µs`, `1.31 MB`) **beats** `2.0 bpw` 2-bit (`40.2 µs`, `1.64 MB`) by `1.12×` while using `20%` less HBM.

## Quickstart

```python
import torch
from base243_ternary_metal import Base243TernaryLinear

trits = torch.randint(-1, 2, (2560, 2560), dtype=torch.int8)
scales_q16 = torch.full((2560,), 65536, dtype=torch.int32)
layer = Base243TernaryLinear.from_trits(trits, scales_q16, fused_wht128=True).to("mps")
x = torch.randint(-64, 64, (2560,), dtype=torch.int8, device="mps")
y_q16 = layer(x)  # pure int64 Q15.16, bit-exact with CPU oracle
```

Source: https://github.com/8b-is/MLX-QUANT · Companion Rust/Triton crate: https://github.com/8b-is/omnispherepop
