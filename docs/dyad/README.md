# DyadLang Verification & Causal Graph (`8b-is/MLX-QUANT`)

Formal `.dyad` model (`MlxQuantAnyRate2Plane`), bipartite causal topology graph, and `DyadZeroToHero v0.2.1` verification receipt for `MLX-QUANT` (`v3.0.0-alpha.2`).

## Verified Invariants

- **`mlx_quant_mtk_trajectory`**: `13`-point `ModelingToolkit` `Tsit5()` trajectory across progressive ternary residual distortion (`mse_2plane`) and fused Metal bandwidth (`bw_eff`) (`PASS`).
- **`anyrate_2plane_mse_decay`**: Strictly monotone residual MSE decay from `0.3496` across progressive ternary refinement (`PASS`).
- **`metal_bw_saturation`**: Fused Apple Silicon Metal 2-bit MatVec effective bandwidth converges above `115.0 GB/s` toward the observed `115.61 GB/s` peak (`PASS`).
- **`mlx_exact_rational_compression`**: Exact `Rational{BigInt}` footprint ratio `8/1` vs FP16 (`2048 KB -> 256 KB`) and `4/1` vs INT8 at `2.0` bpw (`PASS`).
- **`forwarddiff_bw_peak_sensitivity`**: Exact `ForwardDiff` parameter derivative `d(bw_eff)/d(bw_peak) > 0.99` (`PASS`).

## Artifacts

- [mlx_quant_anyrate_2plane.dyad](./mlx_quant_anyrate_2plane.dyad): Differential + algebraic `.dyad` specification
- [mlx_quant_anyrate_graph.svg](./mlx_quant_anyrate_graph.svg) / [mlx_quant_anyrate_graph.json](./mlx_quant_anyrate_graph.json): Bipartite causal graph & SCC audit
- [verification_receipt.json](./verification_receipt.json): Machine-readable verification receipt
