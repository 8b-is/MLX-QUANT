# MLX-QUANT Architecture Reference (`v3.0.0-alpha.3`)

> Comprehensive systems manual for **MLX-QUANT** — a bare-metal `#![no_std]` zero-float ternary quantization substrate, multi-architecture inline-assembly engine (AArch64 NEON / DotProd, x86_64 AVX2 / AVX-512BW+VNNI), live macOS Metal / AMD PM4 / WGSL / CUDA GPU dispatch bridge, and BeeHive-ERNIE routing stack.

---

## Reading Paths

| Audience | Recommended Path |
|---|---|
| **Systems / Embedded Rust Engineer** | [Executive Summary](#1-executive-summary) → [System Architecture](#2-system-architecture) → [`mlx-quant-core`](#41-mlx-quant-core-no_std) → [`mlx-quant-asm`](#42-mlx-quant-asm-no_std) |
| **GPU / Metal / Kernel Engineer** | [Design Decisions](#3-design-decisions) → [`mlx-quant-gpu`](#43-mlx-quant-gpu) → [Performance Characteristics](#7-performance-characteristics) |
| **ML / Quantization Researcher** | [Data Models & Any-Rate 2-Plane Layout](#5-data-models--any-rate-2-plane-layout) → [`dyad/` Formal Verification](#6-integration-points) → [Benchmarks](#7-performance-characteristics) |

---

## 1. Executive Summary

`MLX-QUANT` extends an independent fork of Apple MLX with a **zero-float, zero-allocation `#![no_std]` Rust 2024 compute substrate** (`mlx-quant-linux/` workspace) designed to execute 1.58-bit balanced ternary and **Any-Rate 2-Plane Progressive Residual Ternary (`1.6 → 3.2 bpw`, `arXiv:2611.34402`)** inference directly on Apple Silicon NEON/Metal and bare-metal `aarch64-unknown-none` targets:

- **Zero floats in core compute, quantization, and control paths:** All scales and activations run in exact coprime `Ratio { p, q }` and `Q15.16` fixed-point arithmetic (`mlx-quant-core/src/ratio.rs`).
- **Bit-exact cross-backend parity:** Scalar Rust (`mlx-quant-core`) == Bare-metal AArch64 NEON inline `asm!` (`mlx-quant-asm`) == Live macOS Metal compute shaders (`mlx-quant-gpu`), enforced by `--verify-all` and workspace tests.
- **Honest capability labeling:** Every benchmark and hardware backend is classified strictly as **Measured**, **Cross-Checked**, or **Designed**.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Frontends["User & Agent Surfaces"]
        PY["Python MLX Fork (python/mlx/quant: Zeno-Engram + BeeHive-ERNIE)"]
        CLI["mlx-quant-linux CLI (--verify-all, --bench, --json)"]
        DYAD["docs/dyad/ MlxQuantAnyRate2Plane.dyad (ModelingToolkit)"]
        G8T["g8t.is Capsule (mlx_anyrate2_fuse_q16, 33B / 11 insns)"]
    end

    subgraph Runtime["Bare-Metal Runtime Shell (mlx-quant-linux)"]
        ARENA["BumpAllocator / EpochBumpArena (64B-aligned, lock-free CAS)"]
        DISP["ComputeSingularity + PolarQueue + FusionPolarity"]
        GUARD["Marley & Fifike Integrity + Pulsar CNTVCT_EL0 Timer"]
    end

    subgraph Core["Zero-Float #![no_std] Core (mlx-quant-core)"]
        RATIO["ratio.rs (Coprime Ratio{p,q}, Stein GCD, Q15.16)"]
        TERN["ternary.rs (Balanced Ternary, BITCOS, SPQT-243, Any-Rate 2-Plane)"]
        BEE["beehive.rs (Tequila STE, EngramTable, mHC Sinkhorn, Ramanujan WTA)"]
        TENS["tensor.rs (Zero-Vec Shape, TensorView, TensorMut)"]
    end

    subgraph Backends["Hardware Execution Backends"]
        NEON["mlx-quant-asm (AArch64 NEON + FEAT_DotProd sdot, Any-Rate 2-Plane GEMV)"]
        X86["mlx-quant-asm (x86_64 AVX2 / AVX-512BW+VNNI, cross-checked)"]
        METAL["mlx-quant-gpu (Live Objective-C ARC Metal bridge -> .metallib)"]
        PM4["mlx-quant-gpu (AMD CDNA3 Type-3 Pm4Ring + WGSL/CUDA shaders)"]
    end

    PY --> Core
    CLI --> Runtime
    DYAD -. "Verifies Bitplane SNR" .-> TERN
    G8T -. "C64 1/1 cyc/op Oracle" .-> TERN
    Runtime --> Core
    DISP --> NEON
    DISP --> X86
    DISP --> METAL
    DISP --> PM4
    NEON -. "Bit-Exact Parity" .-> TERN
    METAL -. "Bit-Exact Parity" .-> TERN
```

---

## 3. Design Decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| **Rust 2024 `#![no_std]` split (`core` / `asm` / `gpu`)** (`mlx-quant-linux/Cargo.toml`) | Lets `mlx-quant-core` and `mlx-quant-asm` compile cleanly to `aarch64-unknown-none` without `std` or allocator assumptions, while `mlx-quant-gpu` isolates OS/FFI bridges. | Requires explicit slice/arena lifetime passing instead of `Vec` convenience. |
| **Lock-free `EpochBumpArena` replacing RC1 `Cell` bump allocator** (`mlx-quant-core/src/arena.rs`) | Permanently eliminates the RC1 `unsafe impl Sync` aliasing hazard; concurrent threads claim disjoint 64B-aligned slices via `AtomicUsize` CAS and reset strictly under `&mut self`. | Arena memory is reclaimed per-epoch rather than per-object. |
| **Fused Single-Pass Any-Rate 2-Plane NEON GEMV** (`mlx-quant-asm/src/aarch64.rs`) | Loads activation vector `x` once into NEON registers and accumulates plane 0 (`1.6 bpw`) + residual plane 1 (`+1.6 bpw`) simultaneously in Q15.16, halving activation HBM bandwidth vs two passes. | Plane-1 storage doubles weight footprint on layers promoted to 2-plane (`active_planes = 2`). |
| **Zero floats in core (`Ratio { p, q }` + `Q15.16`)** (`mlx-quant-core/src/ratio.rs`) | Guarantees bit-reproducible quantization, Sinkhorn projections, and Tequila STE steps across Apple Silicon, x86_64, and bare-metal targets. | Callers convert FP16/BF16 activations to `i8`/`Q15.16` at the model boundary. |
| **Strict `Measured` vs `Cross-Checked` vs `Designed` matrix** (`README.md`) | Prevents aspirational descriptors (Apple AMX `.inst`, MI300X BAR2 MMIO, RDMA) from being conflated with live hardware measurements. | Documentation must be updated alongside every newly verified backend. |

---

## 4. Core Components

### 4.1 `mlx-quant-core` (`#![no_std]`)
- `mlx-quant-linux/crates/mlx-quant-core/src/ratio.rs`: Coprime `Ratio { p, q }`, Stein binary GCD (`gcd_binary_u64_asm`), Q15.16 multiply/divide, and `splitmix64`.
- `mlx-quant-linux/crates/mlx-quant-core/src/arena.rs`: `EpochBumpArena<N>` & `EpochBumpArenaSlice<'a>` with 64-byte alignment and 64-slot atomic tracking bitmap.
- `mlx-quant-linux/crates/mlx-quant-core/src/ternary.rs`: Balanced ternary (`{-1, 0, +1}`), 2-bit packed ternary, **Any-Rate 2-Plane progressive residual ternary** (`arXiv:2611.34402`), BITCOS sparse presence+sign, SPQT Base-243, symmetric INT4 GEMM, and `H-BitLinear` Walsh-Hadamard.
- `mlx-quant-linux/crates/mlx-quant-core/src/beehive.rs`: Pure Q15.16 `TequilaConfig` / `tequila_ste_step_q16`, `EngramTable<SLOTS, DIM>`, 4×4 Birkhoff `mhc_sinkhorn_4x4_q16`, Ramanujan bipartite expanders, and Mushroom-Body WTA routing.
- `mlx-quant-linux/crates/mlx-quant-core/src/tensor.rs`: Zero-`Vec` `Shape`, `TensorView`, and `TensorMut`.

### 4.2 `mlx-quant-asm` (`#![no_std]`)
- `mlx-quant-linux/crates/mlx-quant-asm/src/aarch64.rs`: Bare-metal AArch64 NEON + `FEAT_DotProd` (`sdot`) inline `asm!` kernels:
  - `ternary_dot_64_neon_baseline`, `ternary_dot_64_neon_dotprod`
  - `ternary_2bit_dot_64_neon`, `ternary_2bit_gemv_neon`
  - **`anyrate_2plane_dot_64_neon` & `anyrate_2plane_gemv_neon`** (`v3.0.0-alpha.2+`)
  - Tiled `int4_gemm_neon`, `hadamard_wht_16_neon`, `prfm pldl1keep`, `cntvct_el0` / `cntfrq_el0`.
- `mlx-quant-linux/crates/mlx-quant-asm/src/x86_64.rs`: Cross-checked AVX2 & AVX-512BW+VNNI (`_mm512_dpbusd_epi32`) dispatch paths.
- `mlx-quant-linux/crates/mlx-quant-asm/src/amx.rs`: Opt-in (`feature = "apple-amx"`) Apple Silicon AMX tile plans and `.inst` opcode definitions.

### 4.3 `mlx-quant-gpu`
- `mlx-quant-linux/crates/mlx-quant-gpu/ffi/metal_bridge.m` + `shaders/mlx_quant_beehive.metal`: Live macOS Objective-C + ARC Metal compute pipeline compiling `.metal → .metallib` (`ternary_2bit_gemv_i8`, `bitcos_gemv_i8`, `tequila_deadzone_ste_q16`, `mhc_sinkhorn_4x4_q16`, `engram_ngram_gather_q16`).
- `Pm4Ring<WORDS>` / `Pm4Packet64`: 64-byte aligned AMD CDNA3 Type-3 command ring + FNV-1a verification digests, plus embedded WGSL (`ternary_beehive.wgsl`) and CUDA (`ternary_beehive.cu`) sources.

### 4.4 `mlx-quant-linux` Runtime & Python MLX Layer
- `mlx-quant-linux/src/lib.rs`: Unifies the 29 runtime modules (`ComputeSingularity`, `AgxDoorbell`, `PolarQueue`, `CosmicMicrowaveBackground`, `Pulsar`, `Marley & Fifike`) and CLI (`--verify-all`, `--bench`, `--json`).
- `python/mlx/quant/`: Python bindings and test suites for Zeno-Engram (`v2.1`) and BeeHive-ERNIE (`v2.2`).

---

## 5. Data Models & Any-Rate 2-Plane Layout

```text
Row r (length K, packed 4 trits/byte = K/4 bytes per plane):
  w_plane0[r] : [u8; K/4]   // Primary 1.58-bit balanced ternary plane ({0,1,2} -> {-1,0,+1})
  w_plane1[r] : [u8; K/4]   // Residual ternary plane (optional at runtime: active_planes = 1 or 2)
  scales0_q16[r] : i32      // Plane-0 Q15.16 scale
  scales1_q16[r] : i32      // Plane-1 Q15.16 residual scale

Fused output (Q15.16 i64):
  y_q16[r] = dot(w_plane0[r], x) * scales0_q16[r]
           + (active_planes == 2 ? dot(w_plane1[r], x) * scales1_q16[r] : 0)
```

---

## 6. Integration Points

- **Omnispherepop (`8b-is/omnispherepop`):** Shares the Any-Rate progressive 2-plane residual quantization specification (`arXiv:2611.34402`) and RCO bit-rate routing (`2.97 bpw` = 24 two-plane + 4 one-plane layers).
- **G8T.is Equivalence Capsule:** `mlx_anyrate2_fuse_q16` (`774df903…a63f`, `33 B`, `11` insns, `1/1` cyc/op, `500 FKN` crown).
- **DyadLang Causal Verification:** [`docs/dyad/`](dyad/) (`MlxQuantAnyRate2Plane` continuous `ModelingToolkit` model + zero-purple causal graph SVG).
- **Hugging Face Checkpoints:** [`eightb/nostd-rust-coder-ternary-engram-v1`](https://huggingface.co/eightb/nostd-rust-coder-ternary-engram-v1).

---

## 7. Performance Characteristics (Apple M1 Max, `cntfrq = 24 MHz`)

| Workload / Gate | Classification | Verified Result |
|---|---|---|
| `cargo test --manifest-path mlx-quant-linux/Cargo.toml --workspace` | **Measured** | All workspace tests pass (`0` clippy warnings under `-D warnings`) |
| `mlx-quant-asm` Any-Rate 2-Plane NEON GEMV tests | **Measured** | Exact scalar-oracle parity for both `active_planes = 1` and `2` |
| `1024×1024` Ternary 2-bit GEMV (Scalar / NEON DotProd / Metal GPU) | **Measured** | `170.23 µs` (`12.32 GOP/s`) / `51.23 µs` (`40.93 GOP/s`) / `49.07 µs` kernel (`42.74 GOP/s`) |
| `4096×1024` Ternary 2-bit GEMV (Scalar / NEON DotProd / Metal GPU) | **Measured** | `699.12 µs` (`12.00 GOP/s`) / `210.59 µs` (`39.83 GOP/s`) / `101.66 µs` kernel (`82.52 GOP/s`) |
| `#![no_std]` `aarch64-unknown-none` (`core` + `asm`) | **Cross-Checked** | Clean `cargo check --target aarch64-unknown-none` |
| Apple AMX `.inst`, WGSL/CUDA runtime, MI300X BAR2 MMIO | **Designed** | Opt-in feature gates / descriptors only |

---

## 8. Security & Memory-Safety Model

1. **Zero `Cell`/`Sync` aliasing:** All multi-threaded arena allocations route through `EpochBumpArena` atomic CAS.
2. **Checked inline-assembly boundaries:** Every `unsafe` NEON/DotProd/AVX kernel in `mlx-quant-asm` validates slice lengths and alignment in safe Rust wrappers and is fuzz-tested against pure-Rust scalar oracles in `mlx-quant-core`.
3. **Strict lint gate:** `--workspace --all-targets -- -D warnings` enforced before every tag.

---

## 9. Troubleshooting & Glossary

- **Cross-compile fails on macOS for `x86_64-apple-darwin`:** Clear inherited ARM64 flags with `RUSTFLAGS="" cargo check --manifest-path mlx-quant-linux/Cargo.toml -p mlx-quant-asm --target x86_64-apple-darwin`.
- **Missing `aarch64-unknown-none` target:** Run `rustup target add aarch64-unknown-none`.
- **Glossary:** *BITCOS* (sparse presence+sign ternary encoding), *SPQT Base-243* (5 trits/byte), *Tequila STE* (trapping-free straight-through estimator in Q15.16), *mHC* (Manifold-Constrained Hyper-Connections via 4×4 Sinkhorn-Knopp), *Any-Rate 2-Plane* (runtime-selectable 1-plane/2-plane progressive ternary GEMV).
