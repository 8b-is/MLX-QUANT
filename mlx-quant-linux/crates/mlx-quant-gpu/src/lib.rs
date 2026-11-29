#![cfg_attr(not(feature = "std"), no_std)]
//! GPU compute backends and bare-metal command-ring builders for `mlx-quant`.
//!
//! - [`pm4`]: `#![no_std]` 64-byte aligned AMD CDNA3 Type-3 PM4 packet ring builder.
//! - [`metal`]: Safe Apple Silicon Metal GPU runtime bridge (`MetalRuntime`).
//! - Embedded compute shader sources for Metal, WebGPU (WGSL), and CUDA.

pub mod cuda;
pub mod metal;
pub mod pm4;

pub use cuda::CudaRuntime;
pub use metal::{GpuError, MetalRuntime};
pub use pm4::*;

/// Embedded Metal Shading Language source for MLX-QUANT BeeHive kernels.
pub const METAL_SOURCE_TERNARY_BEEHIVE: &str = include_str!("../shaders/mlx_quant_beehive.metal");
/// Embedded WebGPU WGSL compute shader source for ternary & BITCOS GEMV.
pub const WGSL_TERNARY_BEEHIVE: &str = include_str!("../shaders/ternary_beehive.wgsl");
/// Embedded CUDA C++ compute kernel source for ternary & BITCOS GEMV.
pub const CUDA_TERNARY_BEEHIVE: &str = include_str!("../shaders/ternary_beehive.cu");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pm4_ring_alignment_wraparound_doorbell_and_validation() {
        let mut ring: Pm4Ring<16> = Pm4Ring::new();
        assert_eq!(core::mem::align_of::<Pm4Ring<16>>(), 64);
        assert_eq!(core::mem::align_of::<Pm4Packet64>(), 64);
        assert_eq!(core::mem::size_of::<Pm4Packet64>(), 64);
        assert_eq!((&ring as *const Pm4Ring<16> as usize) % 64, 0);
        assert_eq!(ring.capacity_words(), 16);
        assert_eq!(ring.free_words(), 16);
        assert_eq!(ring.doorbell_tail(), 0);

        // Invalid counts and headers must be rejected cleanly without mutating doorbell_tail.
        assert_eq!(
            ring.submit_type3(Pm4Opcode::Nop, &[]),
            Err(Pm4Error::InvalidCount)
        );
        let oversized = [0u32; 16];
        assert_eq!(
            ring.submit_type3(Pm4Opcode::Nop, &oversized),
            Err(Pm4Error::InvalidCount)
        );
        assert_eq!(
            ring.submit_raw_type3(&[0x0000_1000, 0x1234]),
            Err(Pm4Error::InvalidHeader)
        );
        let bad_hdr = pm4_type3_header(Pm4Opcode::Nop, 3).expect("valid header");
        assert_eq!(
            ring.submit_raw_type3(&[bad_hdr, 1, 2]),
            Err(Pm4Error::InvalidCount)
        );
        assert_eq!(ring.doorbell_tail(), 0);

        // Push 12 words (DispatchDirect = 5 words + AcquireMem = 8 words? 5 + 7 = 12)
        let t1 = ring
            .push_dispatch_direct(256, 1, 1, 0x0000_0001)
            .expect("dispatch_direct fits");
        assert_eq!(t1, 5);
        assert_eq!(ring.used_words(), 5);
        assert_eq!(ring.doorbell_tail(), 5);

        let t2 = ring
            .push_nop(6)
            .expect("7-word nop fits");
        assert_eq!(t2, 12);
        assert_eq!(ring.used_words(), 12);
        assert_eq!(ring.free_words(), 4);

        // Next 8-word packet won't fit until consumer drains some space.
        assert_eq!(
            ring.push_acquire_mem(0x0000_0003, 4096, 0x1000_0000),
            Err(Pm4Error::RingFull)
        );
        assert_eq!(ring.consume(13), Err(Pm4Error::ConsumeUnderflow));

        // Consume first 12 words so write wraps around slot 12..16 -> 0..4!
        ring.consume(12).expect("consume 12 words");
        assert_eq!(ring.used_words(), 0);
        assert_eq!(ring.free_words(), 16);

        let t3 = ring
            .push_acquire_mem(0x0000_000F, 0x1_0000_2000, 0xDEAD_BEEF_CAFE_0000)
            .expect("8-word acquire_mem wraps cleanly across ring end");
        assert_eq!(t3, 20);
        assert_eq!(ring.wptr(), 20);
        assert_eq!(ring.rptr(), 12);
        assert_eq!(ring.used_words(), 8);
        assert_eq!(ring.doorbell_tail(), 20);
        assert_eq!(ring.packets_submitted(), 3);

        // Verify wrapped slots at indices 12..15 and 0..3 match Pm4Packet64::acquire_mem
        let expected_pkt = Pm4Packet64::acquire_mem(0x0000_000F, 0x1_0000_2000, 0xDEAD_BEEF_CAFE_0000);
        let expected_slice = expected_pkt.active_slice().expect("active slice");
        for (idx, &word) in expected_slice.iter().enumerate() {
            assert_eq!(ring.peek_slot(12 + idx), word);
        }

        // Verify FNV-1a digest changes when ring mutates and is deterministic.
        let d_before = ring.fnv1a_ring_digest();
        let d_active_before = ring.fnv1a_active_digest();
        assert_ne!(d_before, 0);
        assert_ne!(d_active_before, 0);

        let mut ring2: Pm4Ring<16> = Pm4Ring::new();
        ring2
            .push_acquire_mem(0x0000_000F, 0x1_0000_2000, 0xDEAD_BEEF_CAFE_0000)
            .expect("submit identical packet at offset 0");
        assert_eq!(ring2.fnv1a_active_digest(), d_active_before);

        ring.push_write_data(0x8000_1000, &[0xAA55_0001, 0xBB66_0002])
            .expect("write_data fits");
        assert_ne!(ring.fnv1a_ring_digest(), d_before);
        assert_ne!(ring.fnv1a_active_digest(), d_active_before);
    }

    #[test]
    fn embedded_shader_sources_are_present_and_non_empty() {
        assert!(METAL_SOURCE_TERNARY_BEEHIVE.contains("ternary_2bit_gemv_i8"));
        assert!(METAL_SOURCE_TERNARY_BEEHIVE.contains("bitcos_gemv_i8"));
        assert!(METAL_SOURCE_TERNARY_BEEHIVE.contains("tequila_deadzone_ste_q16"));
        assert!(METAL_SOURCE_TERNARY_BEEHIVE.contains("mhc_sinkhorn_4x4_q16"));
        assert!(METAL_SOURCE_TERNARY_BEEHIVE.contains("engram_ngram_gather_q16"));
        assert!(WGSL_TERNARY_BEEHIVE.contains("ternary_2bit_gemv_i8"));
        assert!(WGSL_TERNARY_BEEHIVE.contains("bitcos_gemv_i8"));
        assert!(CUDA_TERNARY_BEEHIVE.contains("ternary_2bit_gemv_i8"));
        assert!(CUDA_TERNARY_BEEHIVE.contains("bitcos_gemv_i8"));
        assert!(CUDA_TERNARY_BEEHIVE.contains("tequila_deadzone_ste_q16"));
        assert!(CUDA_TERNARY_BEEHIVE.contains("mhc_sinkhorn_4x4_q16"));
        assert!(CUDA_TERNARY_BEEHIVE.contains("engram_ngram_gather_q16"));
    }

    #[test]
    fn cuda_runtime_reports_unsupported_without_nvcc_or_runs_live_parity() {
        #[cfg(not(has_cuda_bridge))]
        {
            assert_eq!(CudaRuntime::new().unwrap_err(), GpuError::UnsupportedPlatform);
        }
        #[cfg(has_cuda_bridge)]
        {
            if let Ok(rt) = CudaRuntime::new() {
                let mut w = [0u8; 4];
                w.copy_from_slice(&[0xAA, 0x00, 0x55, 0xAA]);
                let x = [1i8; 16];
                let mut y_gpu = [0i32; 1];
                let mut y_ref = [0i32; 1];
                let ns = rt
                    .ternary_2bit_gemv(&w, &x, &mut y_gpu, 1, 16)
                    .expect("cuda ternary_2bit_gemv");
                mlx_quant_core::ternary::ternary_2bit_gemv_scalar(&w, &x, &mut y_ref, 1, 16);
                assert_eq!(y_gpu, y_ref);
                assert!(ns < 5_000_000_000);
            }
        }
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_device_smoke_and_edge_cases() {
        let rt = MetalRuntime::new().expect("MetalRuntime::new must succeed on macOS");
        let name = rt.device_name();
        assert!(!name.is_empty(), "Metal device name should not be empty");
        std::println!("Live Metal device: {name}");

        // Zero-row / zero-len edge cases must succeed cleanly without Metal buffer errors.
        let mut empty_y: [i32; 0] = [];
        assert_eq!(rt.ternary_2bit_gemv(&[], &[], &mut empty_y, 0, 0), Ok(0));
        assert_eq!(
            rt.bitcos_gemv(&[], &[], &[], &[], &mut empty_y, 0, 0),
            Ok(0)
        );
        let mut empty_w: [i32; 0] = [];
        assert_eq!(rt.tequila_ste_q16(&mut empty_w, &[], 100, 10, 10), Ok(0));

        // Zero-column, non-zero row case exercises 4-byte minimum Metal buffer allocation.
        let mut zero_col_y = [999i32; 4];
        let ns = rt
            .ternary_2bit_gemv(&[], &[], &mut zero_col_y, 4, 0)
            .expect("zero-col ternary GEMV succeeds");
        let _ = ns;
        assert_eq!(zero_col_y, [0, 0, 0, 0]);

        // Mismatched buffer bounds return InvalidBufferLength before FFI call.
        assert_eq!(
            rt.ternary_2bit_gemv(&[0u8; 1], &[0i8; 8], &mut zero_col_y, 2, 8),
            Err(GpuError::InvalidBufferLength)
        );
        let mut w_short = [0i32; 3];
        assert_eq!(
            rt.tequila_ste_q16(&mut w_short, &[0i32; 4], 16384, 655, 66),
            Err(GpuError::InvalidBufferLength)
        );
    }

    #[cfg(has_metal_bridge)]
    fn run_ternary_2bit_parity_case(rt: &MetalRuntime, rows: usize, cols: usize, seed_init: u64) {
        use mlx_quant_core::ratio::splitmix64;
        use mlx_quant_core::ternary::{Trit, pack_mlx_ternary_row, ternary_2bit_gemv_scalar};

        let stride = cols.div_ceil(4);
        let mut w_packed = vec![0u8; rows * stride];
        let mut row_trits = vec![Trit::Zero; cols];
        let mut seed = seed_init;

        for r in 0..rows {
            for t in &mut row_trits {
                seed = splitmix64(seed);
                *t = match seed % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            pack_mlx_ternary_row(&row_trits, &mut w_packed[r * stride..(r + 1) * stride]);
        }
        // Inject raw 0b11 code into row 0 byte 0 bits [1:0] (must map to 0 on both CPU and GPU).
        if rows > 0 && stride > 0 {
            w_packed[0] |= 0b11;
        }

        let mut x = vec![0i8; cols];
        for (c, slot) in x.iter_mut().enumerate() {
            seed = splitmix64(seed ^ (c as u64));
            *slot = (seed & 0xFF) as i8;
        }
        if cols >= 4 {
            x[0] = i8::MIN;
            x[1] = i8::MAX;
            x[cols - 2] = i8::MIN;
            x[cols - 1] = i8::MAX;
        }

        let mut cpu_y = vec![0i32; rows];
        let mut gpu_y = vec![0i32; rows];
        ternary_2bit_gemv_scalar(&w_packed, &x, &mut cpu_y, rows, cols);
        let gpu_ns = rt
            .ternary_2bit_gemv(&w_packed, &x, &mut gpu_y, rows, cols)
            .expect("Metal ternary_2bit_gemv succeeds");
        std::println!(
            "Metal {} ternary_2bit_gemv {rows}x{cols}: gpu_ns={gpu_ns}",
            rt.device_name()
        );
        assert_eq!(gpu_y, cpu_y, "ternary_2bit_gemv parity mismatch on {rows}x{cols}");
    }

    #[cfg(has_metal_bridge)]
    fn run_bitcos_parity_case(rt: &MetalRuntime, rows: usize, cols: usize, seed_init: u64) {
        use mlx_quant_core::ratio::splitmix64;
        use mlx_quant_core::ternary::{Trit, bitcos_gemv_scalar, bitcos_pack_into};

        let p_stride = cols.div_ceil(8);
        let mut presence = vec![0u8; rows * p_stride];
        let mut signs = Vec::new();
        let mut row_sign_byte_offsets = vec![0u32; rows];
        let mut row_trits = vec![Trit::Zero; cols];
        let mut seed = seed_init;

        for r in 0..rows {
            row_sign_byte_offsets[r] = signs.len() as u32;
            if r == rows / 2 {
                // Deliberately keep one full all-zero row (nnz == 0).
                row_trits.fill(Trit::Zero);
            } else {
                for t in &mut row_trits {
                    seed = splitmix64(seed);
                    *t = match seed & 7 {
                        0 | 1 => Trit::Pos,
                        2 | 3 => Trit::Neg,
                        _ => Trit::Zero,
                    };
                }
            }
            let max_s_bytes = cols.div_ceil(8);
            let mut row_signs = vec![0u8; max_s_bytes];
            let (_nnz, used_s_bytes) = bitcos_pack_into(
                &row_trits,
                &mut presence[r * p_stride..(r + 1) * p_stride],
                &mut row_signs,
            );
            signs.extend_from_slice(&row_signs[..used_s_bytes]);
        }

        let mut x = vec![0i8; cols];
        for (c, slot) in x.iter_mut().enumerate() {
            seed = splitmix64(seed ^ ((c as u64) << 7));
            *slot = (seed & 0xFF) as i8;
        }
        if cols >= 4 {
            x[0] = i8::MIN;
            x[1] = i8::MAX;
            x[cols - 2] = i8::MIN;
            x[cols - 1] = i8::MAX;
        }

        let mut cpu_y = vec![0i32; rows];
        let mut gpu_y = vec![0i32; rows];
        bitcos_gemv_scalar(
            &presence,
            &signs,
            &row_sign_byte_offsets,
            &x,
            &mut cpu_y,
            rows,
            cols,
        );
        let gpu_ns = rt
            .bitcos_gemv(
                &presence,
                &signs,
                &row_sign_byte_offsets,
                &x,
                &mut gpu_y,
                rows,
                cols,
            )
            .expect("Metal bitcos_gemv succeeds");
        std::println!(
            "Metal {} bitcos_gemv {rows}x{cols} (sign_bytes={}): gpu_ns={gpu_ns}",
            rt.device_name(),
            signs.len()
        );
        assert_eq!(gpu_y, cpu_y, "bitcos_gemv parity mismatch on {rows}x{cols}");
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_ternary_2bit_gemv_matches_core_oracle_256x512_and_19x73() {
        let rt = MetalRuntime::new().expect("MetalRuntime::new");
        run_ternary_2bit_parity_case(&rt, 256, 512, 0x1111_2222_3333_4444);
        run_ternary_2bit_parity_case(&rt, 19, 73, 0xAAAA_BBBB_CCCC_DDDD);
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_bitcos_gemv_matches_core_oracle_256x512_and_19x73() {
        let rt = MetalRuntime::new().expect("MetalRuntime::new");
        run_bitcos_parity_case(&rt, 256, 512, 0x5555_6666_7777_8888);
        run_bitcos_parity_case(&rt, 19, 73, 0x9999_0000_1234_5678);
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_tequila_ste_q16_matches_core_oracle_256x512_and_19x73() {
        use mlx_quant_core::beehive::{TequilaConfig, tequila_ste_step_q16};
        use mlx_quant_core::ratio::{Q16_ONE, splitmix64};

        let rt = MetalRuntime::new().expect("MetalRuntime::new");
        let cfg = TequilaConfig {
            delta_q16: Q16_ONE >> 2,
            lr_q16: 655,
            lambda_q16: 66,
        };

        for (rows, cols) in [(256usize, 512usize), (19usize, 73usize)] {
            let len = rows * cols;
            let mut weights = vec![0i32; len];
            let mut grads = vec![0i32; len];
            let mut seed = 0xCAFE_BABE_DEAD_BEEFu64 ^ (len as u64);

            for i in 0..len {
                seed = splitmix64(seed);
                // Half inside deadzone [-delta, +delta], half outside, plus signed gradients.
                let span = if i & 1 == 0 {
                    cfg.delta_q16 * 2
                } else {
                    Q16_ONE * 8
                };
                weights[i] = ((seed as i64 % (span as i64 * 2 + 1)) - span as i64) as i32;
                seed = splitmix64(seed);
                grads[i] = ((seed as i64 % (Q16_ONE as i64 * 8 + 1)) - (Q16_ONE as i64 * 4)) as i32;
            }

            // Inject explicit boundary & extreme saturating cases.
            if len >= 10 {
                weights[0] = 0;
                grads[0] = 123_456;
                weights[1] = cfg.delta_q16 - 1;
                grads[1] = -98_765;
                weights[2] = cfg.delta_q16;
                grads[2] = 98_765;
                weights[3] = -cfg.delta_q16 + 1;
                grads[3] = -65_536;
                weights[4] = -cfg.delta_q16;
                grads[4] = 65_536;
                weights[5] = i32::MIN;
                grads[5] = i32::MAX;
                weights[6] = i32::MAX;
                grads[6] = i32::MIN;
                weights[7] = -1;
                grads[7] = 1;
                weights[8] = 1;
                grads[8] = -1;
                weights[9] = i32::MIN;
                grads[9] = i32::MIN;
            }

            let mut cpu_weights = weights.clone();
            let mut gpu_weights = weights;

            tequila_ste_step_q16(&mut cpu_weights, &grads, cfg);
            let gpu_ns = rt
                .tequila_ste_with_config(&mut gpu_weights, &grads, cfg)
                .expect("Metal tequila_ste_q16 succeeds");
            std::println!(
                "Metal {} tequila_ste_q16 {rows}x{cols} ({len} elems): gpu_ns={gpu_ns}",
                rt.device_name()
            );
            assert_eq!(
                gpu_weights, cpu_weights,
                "tequila_ste_q16 bit-for-bit parity mismatch on {rows}x{cols}"
            );
        }

        // Also test negative delta_q16 and negative lambda_q16 with extreme saturation.
        let neg_cfg = TequilaConfig {
            delta_q16: -1024,
            lr_q16: 65_536,
            lambda_q16: -4096,
        };
        let mut cpu_neg = vec![0i32, -500, 500, i32::MIN, i32::MAX, -100_000, 100_000];
        let grads_neg = vec![10_000, i32::MAX, i32::MIN, i32::MAX, i32::MIN, 54_321, -54_321];
        let mut gpu_neg = cpu_neg.clone();
        tequila_ste_step_q16(&mut cpu_neg, &grads_neg, neg_cfg);
        rt.tequila_ste_with_config(&mut gpu_neg, &grads_neg, neg_cfg)
            .expect("Metal negative-cfg tequila_ste_q16 succeeds");
        assert_eq!(gpu_neg, cpu_neg);
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_anyrate_2plane_gemv_matches_core_oracle_1_and_2_planes() {
        use mlx_quant_core::ratio::splitmix64;
        use mlx_quant_core::ternary::{
            Trit, pack_mlx_ternary_row, ternary_2bit_gemv_scalar,
        };

        let rt = MetalRuntime::new().expect("MetalRuntime::new succeeds on Apple Silicon");
        for &(rows, cols, seed_init) in &[(256usize, 512usize, 0xA117_0001u64), (19, 73, 0xA117_0002)]
        {
            let row_bytes = cols.div_ceil(4);
            let mut w0 = vec![0u8; rows * row_bytes];
            let mut w1 = vec![0u8; rows * row_bytes];
            let mut s0 = vec![0i32; rows];
            let mut s1 = vec![0i32; rows];
            let mut x = vec![0i8; cols];
            let mut seed = seed_init;
            for slot in &mut x {
                seed = splitmix64(seed);
                *slot = (seed & 0xFF) as i8;
            }
            for r in 0..rows {
                let mut r0 = vec![Trit::Zero; cols];
                let mut r1 = vec![Trit::Zero; cols];
                for c in 0..cols {
                    seed = splitmix64(seed);
                    r0[c] = match seed % 3 {
                        0 => Trit::Neg,
                        1 => Trit::Zero,
                        _ => Trit::Pos,
                    };
                    seed = splitmix64(seed);
                    r1[c] = match seed % 3 {
                        0 => Trit::Pos,
                        1 => Trit::Neg,
                        _ => Trit::Zero,
                    };
                }
                pack_mlx_ternary_row(&r0, &mut w0[r * row_bytes..(r + 1) * row_bytes]);
                pack_mlx_ternary_row(&r1, &mut w1[r * row_bytes..(r + 1) * row_bytes]);
                seed = splitmix64(seed);
                s0[r] = ((seed % 120_000) as i32) + 1_000;
                seed = splitmix64(seed);
                s1[r] = ((seed % 40_000) as i32) + 500;
            }

            for active_planes in [1u8, 2u8] {
                let mut d0 = vec![0i32; rows];
                let mut d1 = vec![0i32; rows];
                ternary_2bit_gemv_scalar(&w0, &x, &mut d0, rows, cols);
                if active_planes >= 2 {
                    ternary_2bit_gemv_scalar(&w1, &x, &mut d1, rows, cols);
                }
                let y_cpu: Vec<i64> = (0..rows)
                    .map(|r| {
                        let t0 = (d0[r] as i64).saturating_mul(s0[r] as i64);
                        if active_planes >= 2 {
                            t0.saturating_add((d1[r] as i64).saturating_mul(s1[r] as i64))
                        } else {
                            t0
                        }
                    })
                    .collect();
                let mut y_gpu = vec![0i64; rows];
                let ns = rt
                    .anyrate_2plane_gemv(
                        &w0,
                        &w1,
                        &s0,
                        &s1,
                        &x,
                        &mut y_gpu,
                        rows,
                        cols,
                        active_planes,
                    )
                    .expect("Metal anyrate_2plane_gemv succeeds");
                assert!(ns > 0);
                assert_eq!(
                    y_gpu, y_cpu,
                    "Metal anyrate_2plane_gemv mismatch ({rows}x{cols}, planes={active_planes})"
                );
            }
        }
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_tqir_base243_gemv_parity_zero_skip_and_bonsai_shape() {
        use mlx_quant_core::ratio::splitmix64;
        use mlx_quant_core::ternary::{TQIR_BASE243_I8_LUT, Trit, pack_spqt_5};

        let rt = MetalRuntime::new().expect("MetalRuntime::new succeeds on Apple Silicon");
        // Includes exact Ternary-Bonsai-2-4B / Qwen3.5-4B projection shape (2560x2560) + odd tail (19x73).
        for &(rows, cols, seed_init) in &[(19usize, 73usize, 0xB045_A101u64), (2560, 2560, 0xB045_A102)]
        {
            let row_bytes = cols.div_ceil(5);
            let mut w_b243 = vec![0u8; rows * row_bytes];
            let mut scales_q16 = vec![0i32; rows];
            let mut x = vec![0i8; cols];
            let mut seed = seed_init;

            for slot in &mut x {
                seed = splitmix64(seed);
                *slot = (seed & 0xFF) as i8;
            }

            let mut row_trits = vec![Trit::Zero; cols];
            for r in 0..rows {
                for t in &mut row_trits {
                    seed = splitmix64(seed);
                    *t = match seed % 3 {
                        0 => Trit::Neg,
                        1 => Trit::Zero,
                        _ => Trit::Pos,
                    };
                }
                for b in 0..row_bytes {
                    let base = b * 5;
                    let mut group = [Trit::Zero; 5];
                    for (k, slot) in group.iter_mut().enumerate() {
                        if base + k < cols {
                            *slot = row_trits[base + k];
                        }
                    }
                    w_b243[r * row_bytes + b] = pack_spqt_5(group);
                }
                seed = splitmix64(seed);
                // Inject 25% zero-scale rows to exercise llama.cpp #23439 zero-scale row skip!
                scales_q16[r] = if r % 4 == 0 {
                    0
                } else {
                    ((seed % 90_000) as i32) + 1_000
                };
            }
            // Inject invalid byte (>=243) into row 1 byte 0 to confirm safe zero decode parity.
            if rows > 1 && row_bytes > 0 {
                w_b243[row_bytes] = 250;
            }

            let mut y_cpu = vec![0i64; rows];
            for r in 0..rows {
                if scales_q16[r] == 0 {
                    y_cpu[r] = 0;
                    continue;
                }
                let w_row = &w_b243[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0i64;
                for (b, &byte) in w_row.iter().enumerate() {
                    if byte >= 243 {
                        continue;
                    }
                    let dec = TQIR_BASE243_I8_LUT[byte as usize];
                    let base = b * 5;
                    for k in 0..5 {
                        if base + k < cols {
                            acc += (dec[k] as i64) * (x[base + k] as i64);
                        }
                    }
                }
                y_cpu[r] = acc.saturating_mul(scales_q16[r] as i64);
            }

            let mut y_gpu = vec![0i64; rows];
            let gpu_ns = rt
                .tqir_base243_gemv(&w_b243, &scales_q16, &x, &mut y_gpu, rows, cols)
                .expect("Metal tqir_base243_gemv succeeds");
            std::println!(
                "Metal {} tqir_base243_gemv {rows}x{cols} (1.60 bpw + 25% #23439 zero-skip, {} B): gpu_ns={gpu_ns}",
                rt.device_name(),
                w_b243.len()
            );
            assert_eq!(
                y_gpu, y_cpu,
                "Metal tqir_base243_gemv parity mismatch on {rows}x{cols}"
            );
            if rows == 2560 && cols == 2560 {
                // Warm 10-iteration median comparison across exact Ternary-Bonsai-2-4B shapes:
                // 2560x2560 (attention proj) and 2560x9216 (FFN down_proj).
                for &(b_rows, b_cols) in &[(2560usize, 2560usize), (2560usize, 9216usize)] {
                    let b_rb = b_cols.div_ceil(5);
                    let mut b_w = vec![0x79u8; b_rows * b_rb];
                    let mut b_seed = 0xB045_A1FFu64 ^ (b_cols as u64);
                    for byte in &mut b_w {
                        b_seed = splitmix64(b_seed);
                        *byte = (b_seed % 243) as u8;
                    }
                    let mut b_x = vec![0i8; b_cols];
                    for slot in &mut b_x {
                        b_seed = splitmix64(b_seed);
                        *slot = (b_seed & 0x7F) as i8 - 64;
                    }
                    let b_scales = vec![65_536i32; b_rows];
                    let b_w2 = vec![0x55u8; b_rows * b_cols.div_ceil(4)];
                    let mut b_y2 = vec![0i32; b_rows];
                    let mut b_yg = vec![0i64; b_rows];

                    // Warmup + 7 timed runs -> median GPU ns
                    let _ = rt.ternary_2bit_gemv(&b_w2, &b_x, &mut b_y2, b_rows, b_cols);
                    let _ = rt.tqir_base243_gemv(&b_w, &b_scales, &b_x, &mut b_yg, b_rows, b_cols);
                    let _ = rt.wht128_tqir_base243_gemv(
                        &b_w, &b_scales, &b_x, &mut b_yg, b_rows, b_cols,
                    );

                    let mut t2 = Vec::with_capacity(7);
                    let mut tb = Vec::with_capacity(7);
                    let mut tw = Vec::with_capacity(7);
                    for _ in 0..7 {
                        t2.push(
                            rt.ternary_2bit_gemv(&b_w2, &b_x, &mut b_y2, b_rows, b_cols)
                                .unwrap(),
                        );
                        tb.push(
                            rt.tqir_base243_gemv(&b_w, &b_scales, &b_x, &mut b_yg, b_rows, b_cols)
                                .unwrap(),
                        );
                        tw.push(
                            rt.wht128_tqir_base243_gemv(
                                &b_w, &b_scales, &b_x, &mut b_yg, b_rows, b_cols,
                            )
                            .unwrap(),
                        );
                    }
                    t2.sort_unstable();
                    tb.sort_unstable();
                    tw.sort_unstable();
                    std::println!(
                        "Metal {} {b_rows}x{b_cols} median(7): 2bit ({} B)={} ns | base243_8row4B ({} B)={} ns | FUSED_WHT128+base243={} ns",
                        rt.device_name(),
                        b_w2.len(),
                        t2[3],
                        b_w.len(),
                        tb[3],
                        tw[3],
                    );
                }
            }
        }
    }

    #[cfg(has_metal_bridge)]
    #[test]
    fn live_metal_fused_wht128_tqir_base243_bit_exact_parity() {
        use mlx_quant_core::ratio::splitmix64;
        use mlx_quant_core::ternary::{
            TQIR_BASE243_I8_LUT, Trit, hadamard_wht_inplace_i32, pack_spqt_5,
        };

        let rt = MetalRuntime::new().expect("MetalRuntime::new succeeds on Apple Silicon");
        // Verify exact bit-for-bit parity on: odd tail (19x73), single tile+tail (37x300),
        // exact 640-multiple Bonsai-2-4B (256x2560), and FFN multi-tile+tail (64x9216).
        for &(rows, cols, seed_init) in &[
            (19usize, 73usize, 0xF05E_0001u64),
            (37, 300, 0xF05E_0002),
            (256, 2560, 0xF05E_0003),
            (64, 9216, 0xF05E_0004),
        ] {
            let row_bytes = cols.div_ceil(5);
            let mut w_b243 = vec![0u8; rows * row_bytes];
            let mut scales_q16 = vec![0i32; rows];
            let mut x = vec![0i8; cols];
            let mut seed = seed_init;
            for slot in &mut x {
                seed = splitmix64(seed);
                *slot = (seed & 0xFF) as i8;
            }
            let mut row_trits = vec![Trit::Zero; cols];
            for r in 0..rows {
                for t in &mut row_trits {
                    seed = splitmix64(seed);
                    *t = match seed % 3 {
                        0 => Trit::Neg,
                        1 => Trit::Zero,
                        _ => Trit::Pos,
                    };
                }
                for b in 0..row_bytes {
                    let base = b * 5;
                    let mut group = [Trit::Zero; 5];
                    for (k, slot) in group.iter_mut().enumerate() {
                        if base + k < cols {
                            *slot = row_trits[base + k];
                        }
                    }
                    w_b243[r * row_bytes + b] = pack_spqt_5(group);
                }
                seed = splitmix64(seed);
                scales_q16[r] = if r % 5 == 0 {
                    0
                } else {
                    ((seed % 50_000) as i32) + 500
                };
            }

            // CPU oracle: blockwise in-place integer WHT-128 on complete 128-blocks of x,
            // leaving any trailing <128 elements unrotated, then Base-243 dot * scale.
            let mut x_rot: Vec<i32> = x.iter().map(|&v| v as i32).collect();
            let full_wht_blocks = cols / 128;
            for blk in 0..full_wht_blocks {
                let slice = &mut x_rot[blk * 128..(blk + 1) * 128];
                assert!(hadamard_wht_inplace_i32(slice));
            }
            let mut y_cpu = vec![0i64; rows];
            for r in 0..rows {
                if scales_q16[r] == 0 {
                    y_cpu[r] = 0;
                    continue;
                }
                let w_row = &w_b243[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0i64;
                for (b, &byte) in w_row.iter().enumerate() {
                    if byte >= 243 {
                        continue;
                    }
                    let dec = TQIR_BASE243_I8_LUT[byte as usize];
                    let base = b * 5;
                    for k in 0..5 {
                        if base + k < cols {
                            acc += (dec[k] as i64) * (x_rot[base + k] as i64);
                        }
                    }
                }
                y_cpu[r] = acc.saturating_mul(scales_q16[r] as i64);
            }

            let mut y_gpu = vec![0i64; rows];
            let gpu_ns = rt
                .wht128_tqir_base243_gemv(&w_b243, &scales_q16, &x, &mut y_gpu, rows, cols)
                .expect("Metal wht128_tqir_base243_gemv succeeds");
            std::println!(
                "Metal {} FUSED WHT-128+Base243 parity {rows}x{cols}: gpu_ns={gpu_ns}",
                rt.device_name()
            );
            assert_eq!(
                y_gpu, y_cpu,
                "Metal fused wht128_tqir_base243_gemv parity mismatch on {rows}x{cols}"
            );
        }
    }
}
