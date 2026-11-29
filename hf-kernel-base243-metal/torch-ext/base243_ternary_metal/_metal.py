"""Runtime-compiled Apple Silicon Metal kernels (zero Xcode required) via torch.mps.compile_shader."""

from __future__ import annotations

import functools
import torch

_METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant int64_t I64_MAX_L = 9223372036854775807L;
constant int64_t I64_MIN_L = (-9223372036854775807L - 1L);

inline int64_t saturating_mul_i64(int64_t a, int64_t b) {
    if (a == 0L || b == 0L) {
        return 0L;
    }
    bool neg = (a < 0L) ^ (b < 0L);
    uint64_t ua = (a < 0L) ? (uint64_t(-(a + 1L)) + 1UL) : uint64_t(a);
    uint64_t ub = (b < 0L) ? (uint64_t(-(b + 1L)) + 1UL) : uint64_t(b);
    uint64_t hi = mulhi(ua, ub);
    uint64_t lo = ua * ub;
    if (hi != 0UL) {
        return neg ? I64_MIN_L : I64_MAX_L;
    }
    if (!neg) {
        return (lo >= uint64_t(I64_MAX_L)) ? I64_MAX_L : int64_t(lo);
    }
    uint64_t abs_min = uint64_t(I64_MAX_L) + 1UL;
    if (lo >= abs_min) {
        return I64_MIN_L;
    }
    return -int64_t(lo);
}

// 512-byte constant-cache Base-243 LUT: 5 x 2-bit codes {0=-1, 1=0, 2=+1} in bits [9:0].
// Invalid bytes 243..=255 map to 0x155 (all-zero trits), eliminating decode branches.
constant ushort B243_LUT10[256] = {
    0x000u, 0x001u, 0x002u, 0x004u, 0x005u, 0x006u, 0x008u, 0x009u, 0x00au, 0x010u, 0x011u, 0x012u, 0x014u, 0x015u, 0x016u, 0x018u,
    0x019u, 0x01au, 0x020u, 0x021u, 0x022u, 0x024u, 0x025u, 0x026u, 0x028u, 0x029u, 0x02au, 0x040u, 0x041u, 0x042u, 0x044u, 0x045u,
    0x046u, 0x048u, 0x049u, 0x04au, 0x050u, 0x051u, 0x052u, 0x054u, 0x055u, 0x056u, 0x058u, 0x059u, 0x05au, 0x060u, 0x061u, 0x062u,
    0x064u, 0x065u, 0x066u, 0x068u, 0x069u, 0x06au, 0x080u, 0x081u, 0x082u, 0x084u, 0x085u, 0x086u, 0x088u, 0x089u, 0x08au, 0x090u,
    0x091u, 0x092u, 0x094u, 0x095u, 0x096u, 0x098u, 0x099u, 0x09au, 0x0a0u, 0x0a1u, 0x0a2u, 0x0a4u, 0x0a5u, 0x0a6u, 0x0a8u, 0x0a9u,
    0x0aau, 0x100u, 0x101u, 0x102u, 0x104u, 0x105u, 0x106u, 0x108u, 0x109u, 0x10au, 0x110u, 0x111u, 0x112u, 0x114u, 0x115u, 0x116u,
    0x118u, 0x119u, 0x11au, 0x120u, 0x121u, 0x122u, 0x124u, 0x125u, 0x126u, 0x128u, 0x129u, 0x12au, 0x140u, 0x141u, 0x142u, 0x144u,
    0x145u, 0x146u, 0x148u, 0x149u, 0x14au, 0x150u, 0x151u, 0x152u, 0x154u, 0x155u, 0x156u, 0x158u, 0x159u, 0x15au, 0x160u, 0x161u,
    0x162u, 0x164u, 0x165u, 0x166u, 0x168u, 0x169u, 0x16au, 0x180u, 0x181u, 0x182u, 0x184u, 0x185u, 0x186u, 0x188u, 0x189u, 0x18au,
    0x190u, 0x191u, 0x192u, 0x194u, 0x195u, 0x196u, 0x198u, 0x199u, 0x19au, 0x1a0u, 0x1a1u, 0x1a2u, 0x1a4u, 0x1a5u, 0x1a6u, 0x1a8u,
    0x1a9u, 0x1aau, 0x200u, 0x201u, 0x202u, 0x204u, 0x205u, 0x206u, 0x208u, 0x209u, 0x20au, 0x210u, 0x211u, 0x212u, 0x214u, 0x215u,
    0x216u, 0x218u, 0x219u, 0x21au, 0x220u, 0x221u, 0x222u, 0x224u, 0x225u, 0x226u, 0x228u, 0x229u, 0x22au, 0x240u, 0x241u, 0x242u,
    0x244u, 0x245u, 0x246u, 0x248u, 0x249u, 0x24au, 0x250u, 0x251u, 0x252u, 0x254u, 0x255u, 0x256u, 0x258u, 0x259u, 0x25au, 0x260u,
    0x261u, 0x262u, 0x264u, 0x265u, 0x266u, 0x268u, 0x269u, 0x26au, 0x280u, 0x281u, 0x282u, 0x284u, 0x285u, 0x286u, 0x288u, 0x289u,
    0x28au, 0x290u, 0x291u, 0x292u, 0x294u, 0x295u, 0x296u, 0x298u, 0x299u, 0x29au, 0x2a0u, 0x2a1u, 0x2a2u, 0x2a4u, 0x2a5u, 0x2a6u,
    0x2a8u, 0x2a9u, 0x2aau, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u,
};

inline int32_t b243_dot5_i32(uint32_t c, int32_t x0, int32_t x1, int32_t x2, int32_t x3, int32_t x4) {
    uint32_t p = uint32_t(B243_LUT10[c]);
    int32_t t0 = int32_t(p & 3u) - 1;
    int32_t t1 = int32_t((p >> 2) & 3u) - 1;
    int32_t t2 = int32_t((p >> 4) & 3u) - 1;
    int32_t t3 = int32_t((p >> 6) & 3u) - 1;
    int32_t t4 = int32_t((p >> 8) & 3u) - 1;
    return t0 * x0 + t1 * x1 + t2 * x2 + t3 * x3 + t4 * x4;
}

kernel void tqir_base243_gemv_i8(
    device const uint8_t* w_base243,
    device const int32_t* scales_q16,
    device const int8_t* x,
    device int64_t* y_out_q16,
    constant uint32_t& rows,
    constant uint32_t& cols,
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t row = tgid * 8u + sg_idx;
    if (row >= rows) {
        return;
    }
    int32_t scale = scales_q16[row];
    if (scale == 0) {
        if (sg_lane == 0u) {
            y_out_q16[row] = 0L;
        }
        return;
    }
    uint32_t row_bytes = (cols + 4u) / 5u;
    device const uint8_t* w_row = w_base243 + (size_t(row) * size_t(row_bytes));
    int32_t acc = 0;

    uint32_t full_quads = cols / 20u;
    for (uint32_t q = sg_lane; q < full_quads; q += 32u) {
        uint32_t b = q * 4u;
        uint32_t col = q * 20u;
        acc += b243_dot5_i32(uint32_t(w_row[b]), int32_t(x[col]), int32_t(x[col + 1u]), int32_t(x[col + 2u]), int32_t(x[col + 3u]), int32_t(x[col + 4u]));
        acc += b243_dot5_i32(uint32_t(w_row[b + 1u]), int32_t(x[col + 5u]), int32_t(x[col + 6u]), int32_t(x[col + 7u]), int32_t(x[col + 8u]), int32_t(x[col + 9u]));
        acc += b243_dot5_i32(uint32_t(w_row[b + 2u]), int32_t(x[col + 10u]), int32_t(x[col + 11u]), int32_t(x[col + 12u]), int32_t(x[col + 13u]), int32_t(x[col + 14u]));
        acc += b243_dot5_i32(uint32_t(w_row[b + 3u]), int32_t(x[col + 15u]), int32_t(x[col + 16u]), int32_t(x[col + 17u]), int32_t(x[col + 18u]), int32_t(x[col + 19u]));
    }
    uint32_t tb = full_quads * 4u + sg_lane;
    if (tb < row_bytes) {
        uint32_t col = tb * 5u;
        int32_t x0 = (col < cols) ? int32_t(x[col]) : 0;
        int32_t x1 = (col + 1u < cols) ? int32_t(x[col + 1u]) : 0;
        int32_t x2 = (col + 2u < cols) ? int32_t(x[col + 2u]) : 0;
        int32_t x3 = (col + 3u < cols) ? int32_t(x[col + 3u]) : 0;
        int32_t x4 = (col + 4u < cols) ? int32_t(x[col + 4u]) : 0;
        acc += b243_dot5_i32(uint32_t(w_row[tb]), x0, x1, x2, x3, x4);
    }
    int64_t total = int64_t(simd_sum(acc));
    if (sg_lane == 0u) {
        y_out_q16[row] = saturating_mul_i64(total, int64_t(scale));
    }
}

kernel void wht128_tqir_base243_gemv_i8(
    device const uint8_t* w_base243,
    device const int32_t* scales_q16,
    device const int8_t* x,
    device int64_t* y_out_q16,
    constant uint32_t& rows,
    constant uint32_t& cols,
    uint32_t tgid [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]],
    uint32_t sg_lane [[thread_index_in_simdgroup]],
    uint32_t sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t row = tgid * 8u + sg_idx;
    bool row_active = (row < rows);
    int32_t scale = row_active ? scales_q16[row] : 0;
    bool compute_row = row_active && (scale != 0);

    uint32_t row_bytes = (cols + 4u) / 5u;
    device const uint8_t* w_row = compute_row
        ? (w_base243 + (size_t(row) * size_t(row_bytes)))
        : w_base243;

    threadgroup int32_t x_tile[640];
    int64_t total_acc = 0L;

    for (uint32_t tile_base = 0u; tile_base < cols; tile_base += 640u) {
        for (uint32_t chunk = sg_idx; chunk < 20u; chunk += 8u) {
            uint32_t blk = chunk >> 2;
            uint32_t local_base = chunk * 32u;
            uint32_t gcol = tile_base + local_base + sg_lane;
            int32_t v = (gcol < cols) ? int32_t(x[gcol]) : 0;
            if (tile_base + (blk + 1u) * 128u <= cols) {
                for (uint32_t s = 1u; s <= 16u; s <<= 1) {
                    int32_t peer = simd_shuffle_xor(v, ushort(s));
                    v = ((sg_lane & s) == 0u) ? (v + peer) : (peer - v);
                }
            }
            x_tile[local_base + sg_lane] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 160u) {
            uint32_t blk = tid >> 5;
            if (tile_base + (blk + 1u) * 128u <= cols) {
                uint32_t lane = tid & 31u;
                uint32_t b0 = blk * 128u + lane;
                int32_t v0 = x_tile[b0];
                int32_t v1 = x_tile[b0 + 32u];
                int32_t v2 = x_tile[b0 + 64u];
                int32_t v3 = x_tile[b0 + 96u];
                int32_t a0 = v0 + v1;
                int32_t a1 = v0 - v1;
                int32_t a2 = v2 + v3;
                int32_t a3 = v2 - v3;
                x_tile[b0] = a0 + a2;
                x_tile[b0 + 32u] = a1 + a3;
                x_tile[b0 + 64u] = a0 - a2;
                x_tile[b0 + 96u] = a1 - a3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (compute_row) {
            uint32_t tile_byte_base = (tile_base / 5u) + sg_lane * 4u;
            uint32_t lx = sg_lane * 20u;
            int32_t tile_acc = 0;

            if (tile_byte_base + 3u < row_bytes) {
                tile_acc += b243_dot5_i32(uint32_t(w_row[tile_byte_base]), x_tile[lx], x_tile[lx + 1u], x_tile[lx + 2u], x_tile[lx + 3u], x_tile[lx + 4u]);
                tile_acc += b243_dot5_i32(uint32_t(w_row[tile_byte_base + 1u]), x_tile[lx + 5u], x_tile[lx + 6u], x_tile[lx + 7u], x_tile[lx + 8u], x_tile[lx + 9u]);
                tile_acc += b243_dot5_i32(uint32_t(w_row[tile_byte_base + 2u]), x_tile[lx + 10u], x_tile[lx + 11u], x_tile[lx + 12u], x_tile[lx + 13u], x_tile[lx + 14u]);
                tile_acc += b243_dot5_i32(uint32_t(w_row[tile_byte_base + 3u]), x_tile[lx + 15u], x_tile[lx + 16u], x_tile[lx + 17u], x_tile[lx + 18u], x_tile[lx + 19u]);
            } else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t b = tile_byte_base + k;
                    if (b < row_bytes) {
                        uint32_t o = lx + k * 5u;
                        tile_acc += b243_dot5_i32(
                            uint32_t(w_row[b]),
                            x_tile[o], x_tile[o + 1u], x_tile[o + 2u], x_tile[o + 3u], x_tile[o + 4u]
                        );
                    }
                }
            }
            total_acc += int64_t(simd_sum(tile_acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_active && sg_lane == 0u) {
        y_out_q16[row] = compute_row ? saturating_mul_i64(total_acc, int64_t(scale)) : 0L;
    }
}
"""


@functools.cache
def _library():
    return torch.mps.compile_shader(_METAL_SOURCE)


def _dispatch(kernel_name: str, w_base243: torch.Tensor, scales_q16: torch.Tensor, x: torch.Tensor, cols: int) -> torch.Tensor:
    if w_base243.device.type != "mps" or scales_q16.device.type != "mps" or x.device.type != "mps":
        raise ValueError("All tensors must reside on device='mps'")
    w_base243 = w_base243.to(torch.uint8).contiguous()
    scales_q16 = scales_q16.to(torch.int32).contiguous()
    x = x.to(torch.int8).contiguous()
    rows = int(w_base243.shape[0])
    y_out = torch.empty((rows,), dtype=torch.int64, device=w_base243.device)
    if rows == 0:
        return y_out
    num_tgs = (rows + 7) // 8
    fn = getattr(_library(), kernel_name)
    fn(w_base243, scales_q16, x, y_out, rows, cols, threads=[num_tgs * 256], group_size=[256])
    return y_out


def tqir_base243_gemv_mps(w_base243: torch.Tensor, scales_q16: torch.Tensor, x: torch.Tensor, cols: int) -> torch.Tensor:
    return _dispatch("tqir_base243_gemv_i8", w_base243, scales_q16, x, cols)


def wht128_tqir_base243_gemv_mps(w_base243: torch.Tensor, scales_q16: torch.Tensor, x: torch.Tensor, cols: int) -> torch.Tensor:
    return _dispatch("wht128_tqir_base243_gemv_i8", w_base243, scales_q16, x, cols)
