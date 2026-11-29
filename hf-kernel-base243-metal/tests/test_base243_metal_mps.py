#!/usr/bin/env python3
"""Live Apple Silicon PyTorch MPS verification & benchmark for base243-ternary-metal."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))
from base243_ternary_metal import (
    Base243TernaryLinear,
    pack_base243,
    tqir_base243_gemv,
    wht128_tqir_base243_gemv,
)


def main():
    assert torch.backends.mps.is_available(), "Apple Silicon MPS required"
    gen = torch.Generator().manual_seed(20261128)

    print("=== 1. Bit-Exact Parity (PyTorch MPS Metal vs CPU Oracle) ===")
    for rows, cols in [(19, 73), (37, 300), (256, 2560), (64, 9216), (2560, 2560)]:
        trits = torch.randint(-1, 2, (rows, cols), generator=gen, dtype=torch.int8)
        w_cpu = pack_base243(trits)
        # Inject invalid sentinel byte >= 243 to verify safe zero decode
        if rows > 1 and w_cpu.shape[1] > 0:
            w_cpu[1, 0] = 250
        scales_cpu = torch.randint(500, 90000, (rows,), generator=gen, dtype=torch.int32)
        # Inject 25% zero-scale rows (#23439 skip)
        scales_cpu[::4] = 0
        x_cpu = torch.randint(-128, 128, (cols,), generator=gen, dtype=torch.int8)

        w_mps = w_cpu.to("mps")
        s_mps = scales_cpu.to("mps")
        x_mps = x_cpu.to("mps")

        y_ref = tqir_base243_gemv(w_cpu, scales_cpu, x_cpu, cols)
        y_mps = tqir_base243_gemv(w_mps, s_mps, x_mps, cols).cpu()
        assert torch.equal(y_ref, y_mps), f"base243 mismatch on {rows}x{cols}"

        y_wht_ref = wht128_tqir_base243_gemv(w_cpu, scales_cpu, x_cpu, cols)
        y_wht_mps = wht128_tqir_base243_gemv(w_mps, s_mps, x_mps, cols).cpu()
        assert torch.equal(y_wht_ref, y_wht_mps), f"fused wht128 mismatch on {rows}x{cols}"
        print(f"  [PASS] {rows:4d}x{cols:<4d} | base243 & fused WHT-128+base243 BIT-EXACT (0 max diff)")

    # Verify nn.Module wrapper
    mod = Base243TernaryLinear.from_trits(trits[:64, :256], scales_cpu[:64], fused_wht128=True).to("mps")
    out_mod = mod(x_cpu[:256].to("mps")).cpu()
    assert out_mod.shape == (64,)

    print("\n=== 2. Warm PyTorch MPS Median Latency (Bonsai-2-4B / Qwen3.5-4B Shapes) ===")
    for rows, cols in [(2560, 2560), (2560, 9216)]:
        trits = torch.randint(-1, 2, (rows, cols), generator=gen, dtype=torch.int8)
        w_mps = pack_base243(trits).to("mps")
        s_mps = torch.full((rows,), 65536, dtype=torch.int32, device="mps")
        x_mps = torch.randint(-64, 64, (cols,), generator=gen, dtype=torch.int8).to("mps")

        for _ in range(3):
            _ = tqir_base243_gemv(w_mps, s_mps, x_mps, cols)
            _ = wht128_tqir_base243_gemv(w_mps, s_mps, x_mps, cols)
        torch.mps.synchronize()

        tb, tw = [], []
        for _ in range(15):
            t0 = time.perf_counter_ns()
            _ = tqir_base243_gemv(w_mps, s_mps, x_mps, cols)
            torch.mps.synchronize()
            tb.append(time.perf_counter_ns() - t0)

            t0 = time.perf_counter_ns()
            _ = wht128_tqir_base243_gemv(w_mps, s_mps, x_mps, cols)
            torch.mps.synchronize()
            tw.append(time.perf_counter_ns() - t0)
        tb.sort()
        tw.sort()
        print(
            f"  {rows}x{cols} ({w_mps.nbytes:,} B @ 1.60 bpw) | "
            f"base243 median={tb[7]/1e3:.1f} us | fused WHT-128+base243 median={tw[7]/1e3:.1f} us"
        )
    print("\nALL PYTORCH MPS METAL KERNEL TESTS PASSED!")


if __name__ == "__main__":
    main()
