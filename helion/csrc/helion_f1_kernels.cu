#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kWarpSize = 32;
constexpr int kNumSMs3090 = 82;

// Variant IDs
constexpr int kVariantS2 = 0;    // Cayley-LLG Zero-RMSNorm (S^2)
constexpr int kVariantH3 = 1;    // Poincare Ball Zero-RMSNorm (H^3)
constexpr int kVariantReal = 2;  // Real-Vector Looped Residual + RMSNorm (control)
constexpr int kVariantDyT = 3;   // Radial Dynamic Tanh (Zero-RMSNorm, phase-preserving)

constexpr int kMitoticCoreBytes = 32768;
constexpr int kMitoticChanBytes = 16384;
constexpr int kMitoticTotalSmem = kMitoticCoreBytes + kMitoticChanBytes;  // 49,152 B (48 KiB)

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_and_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void load_bytes_to_smem_async(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ gmem,
    int total_bytes
) {
    const int n_vec = total_bytes >> 4;  // 16-byte chunks
    const uint4* g4 = reinterpret_cast<const uint4*>(gmem);
    uint4* s4 = reinterpret_cast<uint4*>(smem);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        cp_async_16b(s4 + i, g4 + i);
    }
}

__device__ __forceinline__ void s2_cayley_update(
    float& sx, float& sy, float& sz,
    float hx, float hy, float hz,
    float ox, float oy, float oz,
    float gamma, float alpha, float dt,
    float& v_lane
) {
    hx += ox;
    hy += oy;
    hz += oz;

    // s x h
    float sxh_x = sy * hz - sz * hy;
    float sxh_y = sz * hx - sx * hz;
    float sxh_z = sx * hy - sy * hx;

    float hdt = 0.5f * dt;
    float dx = hdt * (gamma * hx + alpha * sxh_x);
    float dy = hdt * (gamma * hy + alpha * sxh_y);
    float dz = hdt * (gamma * hz + alpha * sxh_z);

    float d2 = dx * dx + dy * dy + dz * dz;
    float ds = dx * sx + dy * sy + dz * sz;

    // d x s
    float dxs_x = dy * sz - dz * sy;
    float dxs_y = dz * sx - dx * sz;
    float dxs_z = dx * sy - dy * sx;

    float inv = 1.0f / (1.0f + d2);
    float one_minus = 1.0f - d2;
    float two_ds = 2.0f * ds;

    float nx = (one_minus * sx + two_ds * dx + 2.0f * dxs_x) * inv;
    float ny = (one_minus * sy + two_ds * dy + 2.0f * dxs_y) * inv;
    float nz = (one_minus * sz + two_ds * dz + 2.0f * dxs_z) * inv;

    float ex = nx - sx;
    float ey = ny - sy;
    float ez = nz - sz;
    v_lane += ex * ex + ey * ey + ez * ez;
    sx = nx;
    sy = ny;
    sz = nz;
}

__device__ __forceinline__ void h3_poincare_update(
    float& xx, float& xy, float& xz,
    float hx, float hy, float hz,
    float ox, float oy, float oz,
    float step_scale, float curv_c, float dt,
    float& v_lane
) {
    float c = fmaxf(curv_c, 1e-4f);
    float s_dt = 0.5f * dt * step_scale;
    float tx = s_dt * hx;
    float ty = s_dt * hy;
    float tz = s_dt * hz;

    // Bounded tangent map: c * ||delta||^2 <= 0.25 < 1 always (zero sqrt)
    float t2 = tx * tx + ty * ty + tz * tz;
    float t_inv = 1.0f / (1.0f + c * t2);
    float dx = tx * t_inv;
    float dy = ty * t_inv;
    float dz = tz * t_inv;

    // Mobius gyrovector addition y = x (+)c delta
    float x2 = xx * xx + xy * xy + xz * xz;
    float d2 = dx * dx + dy * dy + dz * dz;
    float xd = xx * dx + xy * dy + xz * dz;
    float c2_xd = 2.0f * c * xd;
    float den = 1.0f / (1.0f + c2_xd + c * c * x2 * d2);
    float cx = 1.0f + c2_xd + c * d2;
    float cd = 1.0f - c * x2;
    float yx = (cx * xx + cd * dx) * den;
    float yy = (cx * xy + cd * dy) * den;
    float yz = (cx * xz + cd * dz) * den;

    // Exact fp32 boundary guard (zero sqrt): prevent rounding past c * ||y||^2 = 1.0
    float c_y2 = c * (yx * yx + yy * yy + yz * yz);
    if (c_y2 > 0.995f) {
        float g = 0.995f / c_y2;
        yx *= g;
        yy *= g;
        yz *= g;
    }

    // Exact SO(3) Cayley rotation R(0.5 * omega) y (preserves ||y||)
    float ax = 0.5f * ox;
    float ay = 0.5f * oy;
    float az = 0.5f * oz;
    float a2 = ax * ax + ay * ay + az * az;
    float dot_ay = ax * yx + ay * yy + az * yz;
    float axy_x = ay * yz - az * yy;
    float axy_y = az * yx - ax * yz;
    float axy_z = ax * yy - ay * yx;
    float a_inv = 1.0f / (1.0f + a2);
    float a_one_minus = 1.0f - a2;
    float two_dot = 2.0f * dot_ay;

    float nx = (a_one_minus * yx + two_dot * ax + 2.0f * axy_x) * a_inv;
    float ny = (a_one_minus * yy + two_dot * ay + 2.0f * axy_y) * a_inv;
    float nz = (a_one_minus * yz + two_dot * az + 2.0f * axy_z) * a_inv;

    float ex = nx - xx;
    float ey = ny - xy;
    float ez = nz - xz;
    v_lane += ex * ex + ey * ey + ez * ez;
    xx = nx;
    xy = ny;
    xz = nz;
}

__device__ __forceinline__ float silu_f32(float v) {
    return v / (1.0f + __expf(-v));
}

template <int N_S, int D_IN, int D_OUT, bool HAS_BIAS, int SMEM_BYTES, int VARIANT, int BLOCK_WARPS>
__global__ __launch_bounds__(BLOCK_WARPS * kWarpSize) void helion_f1_persistent_kernel(
    const uint8_t* __restrict__ packed_weights,
    const float* __restrict__ x_in,   // [B, D_IN]
    float* __restrict__ y_out,        // [B, D_OUT]
    int32_t* __restrict__ steps_out,  // [B]
    float* __restrict__ v_final_out,  // [B]
    int B,
    int K_max,
    float dt,
    float eps_halt
) {
    extern __shared__ uint8_t smem[];
    load_bytes_to_smem_async(smem, packed_weights, SMEM_BYTES);
    cp_async_commit_and_wait();
    __syncthreads();

    constexpr int D_STATE = 3 * N_S;
    const __half* smem_h = reinterpret_cast<const __half*>(smem);
    const __half* w_core = smem_h;
    const __half* w_in   = w_core + (D_STATE * 3 * N_S);
    const __half* w_out  = w_in + (D_IN * 3 * N_S);
    const __half* b_core = w_out + (D_OUT * 3 * N_S);
    const __half* p1_ptr = b_core + (3 * N_S);
    const __half* p2_ptr = p1_ptr + (3 * N_S);
    const __half* p3_ptr = p2_ptr + N_S;
    const __half* out_bias_ptr = HAS_BIAS ? (p3_ptr + N_S) : nullptr;

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * BLOCK_WARPS + warp_in_block;
    const int warp_stride = gridDim.x * BLOCK_WARPS;

    const float b0x = __half2float(b_core[0 * N_S + lane]);
    const float b0y = __half2float(b_core[1 * N_S + lane]);
    const float b0z = __half2float(b_core[2 * N_S + lane]);
    const float p10x = __half2float(p1_ptr[0 * N_S + lane]);
    const float p10y = __half2float(p1_ptr[1 * N_S + lane]);
    const float p10z = __half2float(p1_ptr[2 * N_S + lane]);
    const float p20 = __half2float(p2_ptr[lane]);
    const float p30 = __half2float(p3_ptr[lane]);

    const bool has_hi = (N_S > 32) && (lane < (N_S - 32));
    const int hi = has_hi ? (32 + lane) : 0;
    float b1x = 0.0f, b1y = 0.0f, b1z = 0.0f;
    float p11x = 0.0f, p11y = 0.0f, p11z = 0.0f;
    float p21 = 0.0f, p31 = 0.0f;
    if constexpr (N_S > 32) {
        if (has_hi) {
            b1x = __half2float(b_core[0 * N_S + hi]);
            b1y = __half2float(b_core[1 * N_S + hi]);
            b1z = __half2float(b_core[2 * N_S + hi]);
            p11x = __half2float(p1_ptr[0 * N_S + hi]);
            p11y = __half2float(p1_ptr[1 * N_S + hi]);
            p11z = __half2float(p1_ptr[2 * N_S + hi]);
            p21 = __half2float(p2_ptr[hi]);
            p31 = __half2float(p3_ptr[hi]);
        }
    }

    for (int b = global_warp; b < B; b += warp_stride) {
        const float* x_row = x_in + static_cast<int64_t>(b) * D_IN;
        const float xin0 = (lane < D_IN) ? x_row[lane] : 0.0f;
        const float xin1 = (lane + 32 < D_IN) ? x_row[lane + 32] : 0.0f;

        float u0x = 0.0f, u0y = 0.0f, u0z = 0.0f;
        float u1x = 0.0f, u1y = 0.0f, u1z = 0.0f;

        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin0, j);
            const __half* wr = w_in + j * (3 * N_S);
            u0x = fmaf(xv, __half2float(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, __half2float(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, __half2float(wr[2 * N_S + lane]), u0z);
            if constexpr (N_S > 32) {
                if (has_hi) {
                    u1x = fmaf(xv, __half2float(wr[0 * N_S + hi]), u1x);
                    u1y = fmaf(xv, __half2float(wr[1 * N_S + hi]), u1y);
                    u1z = fmaf(xv, __half2float(wr[2 * N_S + hi]), u1z);
                }
            }
        }
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin1, j);
            const __half* wr = w_in + (j + 32) * (3 * N_S);
            u0x = fmaf(xv, __half2float(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, __half2float(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, __half2float(wr[2 * N_S + lane]), u0z);
            if constexpr (N_S > 32) {
                if (has_hi) {
                    u1x = fmaf(xv, __half2float(wr[0 * N_S + hi]), u1x);
                    u1y = fmaf(xv, __half2float(wr[1 * N_S + hi]), u1y);
                    u1z = fmaf(xv, __half2float(wr[2 * N_S + hi]), u1z);
                }
            }
        }

        float s0x = 0.0f, s0y = 0.0f, s0z = (VARIANT == kVariantS2) ? 1.0f : 0.0f;
        float s1x = 0.0f, s1y = 0.0f, s1z = (VARIANT == kVariantS2) ? 1.0f : 0.0f;
        int steps_used = K_max;
        float v_final = 0.0f;

        for (int k = 0; k < K_max; ++k) {
            float src0x = s0x, src0y = s0y, src0z = s0z;
            float src1x = s1x, src1y = s1y, src1z = s1z;
            if constexpr (VARIANT == kVariantReal) {
                float sq = s0x * s0x + s0y * s0y + s0z * s0z;
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        sq += s1x * s1x + s1y * s1y + s1z * s1z;
                    }
                }
                float sq_sum = warp_reduce_sum(sq);
                float inv_rms = rsqrtf(sq_sum * (1.0f / static_cast<float>(D_STATE)) + 1e-5f);
                src0x = s0x * inv_rms * p10x;
                src0y = s0y * inv_rms * p10y;
                src0z = s0z * inv_rms * p10z;
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        src1x = s1x * inv_rms * p11x;
                        src1y = s1y * inv_rms * p11y;
                        src1z = s1z * inv_rms * p11z;
                    }
                }
            } else if constexpr (VARIANT == kVariantDyT) {
                // Phase-preserving Radial DyT (zero warp reductions / zero RMSNorm):
                // src = gamma_dyt * (tanh(alpha_dyt * ||s||) / ||s||) * s
                float n0 = sqrtf(s0x * s0x + s0y * s0y + s0z * s0z + 1e-12f);
                float sc0 = tanhf(p20 * n0) / n0;
                src0x = s0x * sc0 * p10x;
                src0y = s0y * sc0 * p10y;
                src0z = s0z * sc0 * p10z;
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        float n1 = sqrtf(s1x * s1x + s1y * s1y + s1z * s1z + 1e-12f);
                        float sc1 = tanhf(p21 * n1) / n1;
                        src1x = s1x * sc1 * p11x;
                        src1y = s1y * sc1 * p11y;
                        src1z = s1z * sc1 * p11z;
                    }
                }
            }

            float h0x = b0x + ((VARIANT == kVariantReal) ? (u0x * p30) : u0x);
            float h0y = b0y + ((VARIANT == kVariantReal) ? (u0y * p30) : u0y);
            float h0z = b0z + ((VARIANT == kVariantReal) ? (u0z * p30) : u0z);
            float h1x = 0.0f, h1y = 0.0f, h1z = 0.0f;
            if constexpr (N_S > 32) {
                if (has_hi) {
                    h1x = b1x + ((VARIANT == kVariantReal) ? (u1x * p31) : u1x);
                    h1y = b1y + ((VARIANT == kVariantReal) ? (u1y * p31) : u1y);
                    h1z = b1z + ((VARIANT == kVariantReal) ? (u1z * p31) : u1z);
                }
            }

            #pragma unroll 4
            for (int src = 0; src < 32; ++src) {
                float vx = __shfl_sync(0xffffffff, src0x, src);
                float vy = __shfl_sync(0xffffffff, src0y, src);
                float vz = __shfl_sync(0xffffffff, src0z, src);
                const __half* wr0 = w_core + (src * 3 + 0) * (3 * N_S);
                const __half* wr1 = wr0 + (3 * N_S);
                const __half* wr2 = wr1 + (3 * N_S);
                h0x = fmaf(vx, __half2float(wr0[0 * N_S + lane]), h0x);
                h0y = fmaf(vx, __half2float(wr0[1 * N_S + lane]), h0y);
                h0z = fmaf(vx, __half2float(wr0[2 * N_S + lane]), h0z);
                h0x = fmaf(vy, __half2float(wr1[0 * N_S + lane]), h0x);
                h0y = fmaf(vy, __half2float(wr1[1 * N_S + lane]), h0y);
                h0z = fmaf(vy, __half2float(wr1[2 * N_S + lane]), h0z);
                h0x = fmaf(vz, __half2float(wr2[0 * N_S + lane]), h0x);
                h0y = fmaf(vz, __half2float(wr2[1 * N_S + lane]), h0y);
                h0z = fmaf(vz, __half2float(wr2[2 * N_S + lane]), h0z);
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        h1x = fmaf(vx, __half2float(wr0[0 * N_S + hi]), h1x);
                        h1y = fmaf(vx, __half2float(wr0[1 * N_S + hi]), h1y);
                        h1z = fmaf(vx, __half2float(wr0[2 * N_S + hi]), h1z);
                        h1x = fmaf(vy, __half2float(wr1[0 * N_S + hi]), h1x);
                        h1y = fmaf(vy, __half2float(wr1[1 * N_S + hi]), h1y);
                        h1z = fmaf(vy, __half2float(wr1[2 * N_S + hi]), h1z);
                        h1x = fmaf(vz, __half2float(wr2[0 * N_S + hi]), h1x);
                        h1y = fmaf(vz, __half2float(wr2[1 * N_S + hi]), h1y);
                        h1z = fmaf(vz, __half2float(wr2[2 * N_S + hi]), h1z);
                    }
                }
            }

            if constexpr (N_S > 32) {
                #pragma unroll 4
                for (int s_lo = 0; s_lo < (N_S - 32); ++s_lo) {
                    float vx = __shfl_sync(0xffffffff, src1x, s_lo);
                    float vy = __shfl_sync(0xffffffff, src1y, s_lo);
                    float vz = __shfl_sync(0xffffffff, src1z, s_lo);
                    const int src = 32 + s_lo;
                    const __half* wr0 = w_core + (src * 3 + 0) * (3 * N_S);
                    const __half* wr1 = wr0 + (3 * N_S);
                    const __half* wr2 = wr1 + (3 * N_S);
                    h0x = fmaf(vx, __half2float(wr0[0 * N_S + lane]), h0x);
                    h0y = fmaf(vx, __half2float(wr0[1 * N_S + lane]), h0y);
                    h0z = fmaf(vx, __half2float(wr0[2 * N_S + lane]), h0z);
                    h0x = fmaf(vy, __half2float(wr1[0 * N_S + lane]), h0x);
                    h0y = fmaf(vy, __half2float(wr1[1 * N_S + lane]), h0y);
                    h0z = fmaf(vy, __half2float(wr1[2 * N_S + lane]), h0z);
                    h0x = fmaf(vz, __half2float(wr2[0 * N_S + lane]), h0x);
                    h0y = fmaf(vz, __half2float(wr2[1 * N_S + lane]), h0y);
                    h0z = fmaf(vz, __half2float(wr2[2 * N_S + lane]), h0z);
                    if (has_hi) {
                        h1x = fmaf(vx, __half2float(wr0[0 * N_S + hi]), h1x);
                        h1y = fmaf(vx, __half2float(wr0[1 * N_S + hi]), h1y);
                        h1z = fmaf(vx, __half2float(wr0[2 * N_S + hi]), h1z);
                        h1x = fmaf(vy, __half2float(wr1[0 * N_S + hi]), h1x);
                        h1y = fmaf(vy, __half2float(wr1[1 * N_S + hi]), h1y);
                        h1z = fmaf(vy, __half2float(wr1[2 * N_S + hi]), h1z);
                        h1x = fmaf(vz, __half2float(wr2[0 * N_S + hi]), h1x);
                        h1y = fmaf(vz, __half2float(wr2[1 * N_S + hi]), h1y);
                        h1z = fmaf(vz, __half2float(wr2[2 * N_S + hi]), h1z);
                    }
                }
            }

            float v_lane = 0.0f;
            if constexpr (VARIANT == kVariantS2) {
                s2_cayley_update(s0x, s0y, s0z, h0x, h0y, h0z, p10x, p10y, p10z, p20, p30, dt, v_lane);
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        s2_cayley_update(s1x, s1y, s1z, h1x, h1y, h1z, p11x, p11y, p11z, p21, p31, dt, v_lane);
                    }
                }
            } else if constexpr (VARIANT == kVariantH3) {
                h3_poincare_update(s0x, s0y, s0z, h0x, h0y, h0z, p10x, p10y, p10z, p20, p30, dt, v_lane);
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        h3_poincare_update(s1x, s1y, s1z, h1x, h1y, h1z, p11x, p11y, p11z, p21, p31, dt, v_lane);
                    }
                }
            } else if constexpr (VARIANT == kVariantDyT) {
                float dx0 = p30 * tanhf(h0x);
                float dy0 = p30 * tanhf(h0y);
                float dz0 = p30 * tanhf(h0z);
                s0x += dx0;
                s0y += dy0;
                s0z += dz0;
                v_lane += dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        float dx1 = p31 * tanhf(h1x);
                        float dy1 = p31 * tanhf(h1y);
                        float dz1 = p31 * tanhf(h1z);
                        s1x += dx1;
                        s1y += dy1;
                        s1z += dz1;
                        v_lane += dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
                    }
                }
            } else {
                float dx0 = p20 * silu_f32(h0x);
                float dy0 = p20 * silu_f32(h0y);
                float dz0 = p20 * silu_f32(h0z);
                s0x += dx0;
                s0y += dy0;
                s0z += dz0;
                v_lane += dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                if constexpr (N_S > 32) {
                    if (has_hi) {
                        float dx1 = p21 * silu_f32(h1x);
                        float dy1 = p21 * silu_f32(h1y);
                        float dz1 = p21 * silu_f32(h1z);
                        s1x += dx1;
                        s1y += dy1;
                        s1z += dz1;
                        v_lane += dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
                    }
                }
            }

            float v_k = warp_reduce_sum(v_lane);
            v_final = v_k;
            if (eps_halt > 0.0f && k >= 1 && v_k < eps_halt) {
                steps_used = k + 1;
                break;
            }
        }

        float* y_row = y_out + static_cast<int64_t>(b) * D_OUT;
        #pragma unroll
        for (int o = 0; o < D_OUT; ++o) {
            const __half* wo = w_out + o * (3 * N_S);
            float acc = s0x * __half2float(wo[0 * N_S + lane])
                      + s0y * __half2float(wo[1 * N_S + lane])
                      + s0z * __half2float(wo[2 * N_S + lane]);
            if constexpr (N_S > 32) {
                if (has_hi) {
                    acc += s1x * __half2float(wo[0 * N_S + hi])
                         + s1y * __half2float(wo[1 * N_S + hi])
                         + s1z * __half2float(wo[2 * N_S + hi]);
                }
            }
            float out_val = warp_reduce_sum(acc);
            if (lane == 0) {
                if constexpr (HAS_BIAS) {
                    out_val += __half2float(out_bias_ptr[o]);
                }
                y_row[o] = out_val;
            }
        }
        if (lane == 0) {
            steps_out[b] = steps_used;
            v_final_out[b] = v_final;
        }
    }
}

// F2 Fused Mitotic Kernel: 32 KiB Core + 16 KiB Active Mitotic Channel = 48 KiB SMEM
template <int VARIANT>
__global__ __launch_bounds__(128) void helion_f2_mitotic_kernel(
    const uint8_t* __restrict__ packed_core,  // [32768]
    const uint8_t* __restrict__ bank_ptr,     // [C * 16384] (L2-resident)
    int channel_id,
    const float* __restrict__ x_in,           // [B, 64]
    const float* __restrict__ k_key,          // [B, 64]
    float mitosis_gain,
    float* __restrict__ y_out,                // [B, 8]
    int32_t* __restrict__ steps_out,          // [B]
    float* __restrict__ v_final_out,          // [B]
    int B,
    int K_max,
    float dt,
    float eps_halt
) {
    constexpr int N_S = 32;
    constexpr int D_IN = 64;
    constexpr int D_OUT = 8;
    constexpr int D_STATE = 96;
    constexpr int BLOCK_WARPS = 4;

    extern __shared__ uint8_t smem[];
    // Async load BOTH core (32 KiB) and active mitotic channel (16 KiB) ONCE at CTA entry
    load_bytes_to_smem_async(smem, packed_core, kMitoticCoreBytes);
    const uint8_t* ch_ptr = bank_ptr + static_cast<int64_t>(channel_id) * kMitoticChanBytes;
    load_bytes_to_smem_async(smem + kMitoticCoreBytes, ch_ptr, kMitoticChanBytes);
    cp_async_commit_and_wait();
    __syncthreads();

    const __half* smem_h = reinterpret_cast<const __half*>(smem);
    const __half* w_core = smem_h;
    const __half* w_in   = w_core + (D_STATE * 3 * N_S);
    const __half* w_out  = w_in + (D_IN * 3 * N_S);
    const __half* b_core = w_out + (D_OUT * 3 * N_S);
    const __half* p1_ptr = b_core + (3 * N_S);
    const __half* p2_ptr = p1_ptr + (3 * N_S);
    const __half* p3_ptr = p2_ptr + N_S;

    // Active 16 KiB mitotic channel pointers in SMEM
    const __half* m_field = reinterpret_cast<const __half*>(smem + kMitoticCoreBytes);  // [64, 3, 32]
    const __half* m_assoc = m_field + (64 * 3 * 32);                                    // [64, 8]

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * BLOCK_WARPS + warp_in_block;
    const int warp_stride = gridDim.x * BLOCK_WARPS;

    const float b0x = __half2float(b_core[0 * N_S + lane]);
    const float b0y = __half2float(b_core[1 * N_S + lane]);
    const float b0z = __half2float(b_core[2 * N_S + lane]);
    const float p10x = __half2float(p1_ptr[0 * N_S + lane]);
    const float p10y = __half2float(p1_ptr[1 * N_S + lane]);
    const float p10z = __half2float(p1_ptr[2 * N_S + lane]);
    const float p20 = __half2float(p2_ptr[lane]);
    const float p30 = __half2float(p3_ptr[lane]);

    for (int b = global_warp; b < B; b += warp_stride) {
        const float* x_row = x_in + static_cast<int64_t>(b) * D_IN;
        const float* k_row = k_key + static_cast<int64_t>(b) * D_IN;
        const float xin0 = x_row[lane];
        const float xin1 = x_row[lane + 32];
        const float kk0 = k_row[lane];
        const float kk1 = k_row[lane + 32];

        // Compute u_drive = W_in @ x_in[b] AND b_mitosis = gain * (M_field @ k_key[b]) once from SMEM
        float u0x = 0.0f, u0y = 0.0f, u0z = 0.0f;
        float bm_x = 0.0f, bm_y = 0.0f, bm_z = 0.0f;

        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin0, j);
            float kv = __shfl_sync(0xffffffff, kk0, j);
            const __half* wr = w_in + j * (3 * N_S);
            const __half* mr = m_field + j * (3 * N_S);
            u0x = fmaf(xv, __half2float(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, __half2float(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, __half2float(wr[2 * N_S + lane]), u0z);
            bm_x = fmaf(kv, __half2float(mr[0 * N_S + lane]), bm_x);
            bm_y = fmaf(kv, __half2float(mr[1 * N_S + lane]), bm_y);
            bm_z = fmaf(kv, __half2float(mr[2 * N_S + lane]), bm_z);
        }
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin1, j);
            float kv = __shfl_sync(0xffffffff, kk1, j);
            const __half* wr = w_in + (j + 32) * (3 * N_S);
            const __half* mr = m_field + (j + 32) * (3 * N_S);
            u0x = fmaf(xv, __half2float(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, __half2float(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, __half2float(wr[2 * N_S + lane]), u0z);
            bm_x = fmaf(kv, __half2float(mr[0 * N_S + lane]), bm_x);
            bm_y = fmaf(kv, __half2float(mr[1 * N_S + lane]), bm_y);
            bm_z = fmaf(kv, __half2float(mr[2 * N_S + lane]), bm_z);
        }

        // Fold b_core + drive + mitotic field bias into registers before inner loop
        const float bias_x = b0x + ((VARIANT == kVariantReal) ? (u0x * p30) : u0x) + mitosis_gain * bm_x;
        const float bias_y = b0y + ((VARIANT == kVariantReal) ? (u0y * p30) : u0y) + mitosis_gain * bm_y;
        const float bias_z = b0z + ((VARIANT == kVariantReal) ? (u0z * p30) : u0z) + mitosis_gain * bm_z;

        float s0x = 0.0f, s0y = 0.0f, s0z = (VARIANT == kVariantS2) ? 1.0f : 0.0f;
        int steps_used = K_max;
        float v_final = 0.0f;

        // K-step persistent inner loop (zero L2/DRAM reads!)
        for (int k = 0; k < K_max; ++k) {
            float src0x = s0x, src0y = s0y, src0z = s0z;
            if constexpr (VARIANT == kVariantReal) {
                float sq_sum = warp_reduce_sum(s0x * s0x + s0y * s0y + s0z * s0z);
                float inv_rms = rsqrtf(sq_sum * (1.0f / static_cast<float>(D_STATE)) + 1e-5f);
                src0x = s0x * inv_rms * p10x;
                src0y = s0y * inv_rms * p10y;
                src0z = s0z * inv_rms * p10z;
            }

            float h0x = bias_x, h0y = bias_y, h0z = bias_z;
            #pragma unroll 4
            for (int src = 0; src < 32; ++src) {
                float vx = __shfl_sync(0xffffffff, src0x, src);
                float vy = __shfl_sync(0xffffffff, src0y, src);
                float vz = __shfl_sync(0xffffffff, src0z, src);
                const __half* wr0 = w_core + (src * 3 + 0) * (3 * N_S);
                const __half* wr1 = wr0 + (3 * N_S);
                const __half* wr2 = wr1 + (3 * N_S);
                h0x = fmaf(vx, __half2float(wr0[0 * N_S + lane]), h0x);
                h0y = fmaf(vx, __half2float(wr0[1 * N_S + lane]), h0y);
                h0z = fmaf(vx, __half2float(wr0[2 * N_S + lane]), h0z);
                h0x = fmaf(vy, __half2float(wr1[0 * N_S + lane]), h0x);
                h0y = fmaf(vy, __half2float(wr1[1 * N_S + lane]), h0y);
                h0z = fmaf(vy, __half2float(wr1[2 * N_S + lane]), h0z);
                h0x = fmaf(vz, __half2float(wr2[0 * N_S + lane]), h0x);
                h0y = fmaf(vz, __half2float(wr2[1 * N_S + lane]), h0y);
                h0z = fmaf(vz, __half2float(wr2[2 * N_S + lane]), h0z);
            }

            float v_lane = 0.0f;
            if constexpr (VARIANT == kVariantS2) {
                s2_cayley_update(s0x, s0y, s0z, h0x, h0y, h0z, p10x, p10y, p10z, p20, p30, dt, v_lane);
            } else if constexpr (VARIANT == kVariantH3) {
                h3_poincare_update(s0x, s0y, s0z, h0x, h0y, h0z, p10x, p10y, p10z, p20, p30, dt, v_lane);
            } else {
                float dx0 = p20 * silu_f32(h0x);
                float dy0 = p20 * silu_f32(h0y);
                float dz0 = p20 * silu_f32(h0z);
                s0x += dx0;
                s0y += dy0;
                s0z += dz0;
                v_lane += dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
            }

            float v_k = warp_reduce_sum(v_lane);
            v_final = v_k;
            if (eps_halt > 0.0f && k >= 1 && v_k < eps_halt) {
                steps_used = k + 1;
                break;
            }
        }

        // Readout = core readout + mitosis_gain * (k_key @ M_assoc)
        float* y_row = y_out + static_cast<int64_t>(b) * D_OUT;
        #pragma unroll
        for (int o = 0; o < D_OUT; ++o) {
            const __half* wo = w_out + o * (3 * N_S);
            float acc = s0x * __half2float(wo[0 * N_S + lane])
                      + s0y * __half2float(wo[1 * N_S + lane])
                      + s0z * __half2float(wo[2 * N_S + lane]);
            float r_mit = kk0 * __half2float(m_assoc[lane * D_OUT + o])
                        + kk1 * __half2float(m_assoc[(lane + 32) * D_OUT + o]);
            float out_val = warp_reduce_sum(acc + mitosis_gain * r_mit);
            if (lane == 0) {
                y_row[o] = out_val;
            }
        }
        if (lane == 0) {
            steps_out[b] = steps_used;
            v_final_out[b] = v_final;
        }
    }
}

template <int N_S, int D_IN, int D_OUT, bool HAS_BIAS, int SMEM_BYTES, int VARIANT, int BLOCK_WARPS>
int launch_one(
    const uint8_t* packed_ptr,
    const float* x_ptr,
    float* y_ptr,
    int32_t* steps_ptr,
    float* v_ptr,
    int B,
    int K_max,
    float dt,
    float eps_halt,
    cudaStream_t stream
) {
    static bool attr_set = false;
    auto kernel = helion_f1_persistent_kernel<N_S, D_IN, D_OUT, HAS_BIAS, SMEM_BYTES, VARIANT, BLOCK_WARPS>;
    if constexpr (SMEM_BYTES > 49152) {
        if (!attr_set) {
            cudaError_t err = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES
            );
            if (err != cudaSuccess) {
                return static_cast<int>(err);
            }
            attr_set = true;
        }
    }
    const int needed_blocks = (B + BLOCK_WARPS - 1) / BLOCK_WARPS;
    const int max_persistent = (SMEM_BYTES > 49152) ? kNumSMs3090 : (kNumSMs3090 * 2);
    const int grid = std::max(1, std::min(needed_blocks, max_persistent));
    kernel<<<grid, BLOCK_WARPS * kWarpSize, SMEM_BYTES, stream>>>(
        packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt
    );
    return static_cast<int>(cudaGetLastError());
}

template <int VARIANT>
int launch_mitotic_one(
    const uint8_t* core_ptr,
    const uint8_t* bank_ptr,
    int channel_id,
    const float* x_ptr,
    const float* k_ptr,
    float mitosis_gain,
    float* y_ptr,
    int32_t* steps_ptr,
    float* v_ptr,
    int B,
    int K_max,
    float dt,
    float eps_halt,
    cudaStream_t stream
) {
    constexpr int BLOCK_WARPS = 4;
    const int needed_blocks = (B + BLOCK_WARPS - 1) / BLOCK_WARPS;
    // 48 KiB SMEM on SM_86 (100 KiB opt-in max): default 1 CTA/SM (2 CTAs/SM opt-in).
    static bool attr_set = false;
    auto kernel = helion_f2_mitotic_kernel<VARIANT>;
    if (!attr_set) {
        cudaError_t err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMitoticTotalSmem
        );
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        attr_set = true;
    }
    // 2 CTAs/SM x 4 warps = 8 warps/SM (96 KiB SMEM total <= 100 KiB SM_86 limit!)
    const int max_persistent = kNumSMs3090 * 2;
    const int grid = std::max(1, std::min(needed_blocks, max_persistent));
    kernel<<<grid, BLOCK_WARPS * kWarpSize, kMitoticTotalSmem, stream>>>(
        core_ptr, bank_ptr, channel_id, x_ptr, k_ptr, mitosis_gain,
        y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt
    );
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int helion_f1_launch(
    const uint8_t* packed_ptr,
    const float* x_ptr,
    float* y_ptr,
    int32_t* steps_ptr,
    float* v_ptr,
    int variant,
    int tier_bytes,
    int B,
    int K_max,
    float dt,
    float eps_halt,
    void* stream_ptr
) {
    if (B <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (tier_bytes == 32768) {
        switch (variant) {
            case kVariantS2:
                return launch_one<32, 64, 8, false, 32768, kVariantS2, 4>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantH3:
                return launch_one<32, 64, 8, false, 32768, kVariantH3, 4>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantReal:
                return launch_one<32, 64, 8, false, 32768, kVariantReal, 4>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantDyT:
                return launch_one<32, 64, 8, false, 32768, kVariantDyT, 4>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            default:
                return -1;
        }
    } else if (tier_bytes == 65536) {
        // Upgraded F1-v2: 8 warps/CTA (256 threads) at 1 CTA/SM -> matches 32k's 8 warps/SM!
        switch (variant) {
            case kVariantS2:
                return launch_one<48, 64, 16, true, 65536, kVariantS2, 8>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantH3:
                return launch_one<48, 64, 16, true, 65536, kVariantH3, 8>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantReal:
                return launch_one<48, 64, 16, true, 65536, kVariantReal, 8>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantDyT:
                return launch_one<48, 64, 16, true, 65536, kVariantDyT, 8>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            default:
                return -2;
        }
    }
    return -3;
}

extern "C" int helion_f2_mitotic_launch(
    const uint8_t* core_ptr,
    const uint8_t* bank_ptr,
    int channel_id,
    const float* x_ptr,
    const float* k_ptr,
    float mitosis_gain,
    float* y_ptr,
    int32_t* steps_ptr,
    float* v_ptr,
    int variant,
    int B,
    int K_max,
    float dt,
    float eps_halt,
    void* stream_ptr
) {
    if (B <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    switch (variant) {
        case kVariantS2:
            return launch_mitotic_one<kVariantS2>(core_ptr, bank_ptr, channel_id, x_ptr, k_ptr, mitosis_gain, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
        case kVariantH3:
            return launch_mitotic_one<kVariantH3>(core_ptr, bank_ptr, channel_id, x_ptr, k_ptr, mitosis_gain, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
        case kVariantReal:
            return launch_mitotic_one<kVariantReal>(core_ptr, bank_ptr, channel_id, x_ptr, k_ptr, mitosis_gain, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
        default:
            return -1;
    }
}

extern "C" const char* helion_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

// Host-only SM_86 occupancy and resource attribute query (zero device kernel changes).
// family: 0=f1, 1=f2_mitotic; variant: 0=s2, 1=h3, 2=real; tier_bytes: 32768|65536|49152
template <typename KernelFn>
static int query_one_kernel(
    KernelFn kernel,
    int block_threads,
    int dyn_smem_bytes,
    int* out_regs,
    int* out_static_smem,
    int* out_local_bytes,
    int* out_max_blocks_per_sm,
    int* out_block_threads
) {
    if (dyn_smem_bytes > 49152) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes
        );
        if (attr_err != cudaSuccess) {
            return static_cast<int>(attr_err);
        }
    } else if (dyn_smem_bytes == kMitoticTotalSmem) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMitoticTotalSmem
        );
        if (attr_err != cudaSuccess) {
            return static_cast<int>(attr_err);
        }
    }
    cudaFuncAttributes attrs{};
    cudaError_t err = cudaFuncGetAttributes(&attrs, kernel);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    int max_blocks = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel, block_threads, dyn_smem_bytes);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    *out_regs = static_cast<int>(attrs.numRegs);
    *out_static_smem = static_cast<int>(attrs.sharedSizeBytes);
    *out_local_bytes = static_cast<int>(attrs.localSizeBytes);
    *out_max_blocks_per_sm = max_blocks;
    *out_block_threads = block_threads;
    return 0;
}

extern "C" int helion_query_kernel_attrs(
    int family,
    int variant,
    int tier_bytes,
    int* out_regs,
    int* out_static_smem,
    int* out_local_bytes,
    int* out_max_blocks_per_sm,
    int* out_block_threads
) {
    if (family == 0 && tier_bytes == 32768) {
        switch (variant) {
            case kVariantS2:
                return query_one_kernel(helion_f1_persistent_kernel<32, 64, 8, false, 32768, kVariantS2, 4>, 128, 32768, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantH3:
                return query_one_kernel(helion_f1_persistent_kernel<32, 64, 8, false, 32768, kVariantH3, 4>, 128, 32768, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantReal:
                return query_one_kernel(helion_f1_persistent_kernel<32, 64, 8, false, 32768, kVariantReal, 4>, 128, 32768, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantDyT:
                return query_one_kernel(helion_f1_persistent_kernel<32, 64, 8, false, 32768, kVariantDyT, 4>, 128, 32768, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            default:
                return -1;
        }
    } else if (family == 0 && tier_bytes == 65536) {
        switch (variant) {
            case kVariantS2:
                return query_one_kernel(helion_f1_persistent_kernel<48, 64, 16, true, 65536, kVariantS2, 8>, 256, 65536, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantH3:
                return query_one_kernel(helion_f1_persistent_kernel<48, 64, 16, true, 65536, kVariantH3, 8>, 256, 65536, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantReal:
                return query_one_kernel(helion_f1_persistent_kernel<48, 64, 16, true, 65536, kVariantReal, 8>, 256, 65536, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantDyT:
                return query_one_kernel(helion_f1_persistent_kernel<48, 64, 16, true, 65536, kVariantDyT, 8>, 256, 65536, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            default:
                return -2;
        }
    } else if (family == 1) {
        switch (variant) {
            case kVariantS2:
                return query_one_kernel(helion_f2_mitotic_kernel<kVariantS2>, 128, kMitoticTotalSmem, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantH3:
                return query_one_kernel(helion_f2_mitotic_kernel<kVariantH3>, 128, kMitoticTotalSmem, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            case kVariantReal:
                return query_one_kernel(helion_f2_mitotic_kernel<kVariantReal>, 128, kMitoticTotalSmem, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads);
            default:
                return -3;
        }
    }
    return -4;
}

// P2.4: W8A16 Register-Dequant SMEM-Doubling S^2 Kernel (N_S=64, 52,224 INT8 matrix weights in 64 KiB)
template <int N_S, int D_IN, int D_OUT, int SMEM_BYTES, int BLOCK_WARPS>
__global__ __launch_bounds__(BLOCK_WARPS * kWarpSize, 1) void helion_f1_w8a16_s2_kernel(
    const uint8_t* __restrict__ packed_weights,
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    int32_t* __restrict__ steps_out,
    float* __restrict__ v_final_out,
    int B,
    int K_max,
    float dt,
    float eps_halt
) {
    extern __shared__ uint8_t smem[];
    load_bytes_to_smem_async(smem, packed_weights, SMEM_BYTES);
    cp_async_commit_and_wait();
    __syncthreads();

    constexpr int D_STATE = 3 * N_S;
    const int8_t* w_core = reinterpret_cast<const int8_t*>(smem);
    const int8_t* w_in   = w_core + (D_STATE * 3 * N_S);
    const int8_t* w_out  = w_in + (D_IN * 3 * N_S);
    const __half* b_core = reinterpret_cast<const __half*>(w_out + (D_OUT * 3 * N_S));
    const __half* p1_ptr = b_core + (3 * N_S);
    const __half* p2_ptr = p1_ptr + (3 * N_S);
    const __half* p3_ptr = p2_ptr + N_S;
    const __half* ob_ptr = p3_ptr + N_S;
    const float* sc_ptr  = reinterpret_cast<const float*>(ob_ptr + D_OUT);

    const float s_core = sc_ptr[0];
    const float s_in   = sc_ptr[1];
    const float s_out  = sc_ptr[2];

    const int lane = threadIdx.x & 31;
    const int hi = lane + 32;
    const int warp_in_block = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * BLOCK_WARPS + warp_in_block;
    const int warp_stride = gridDim.x * BLOCK_WARPS;

    const float b0x = __half2float(b_core[0 * N_S + lane]);
    const float b0y = __half2float(b_core[1 * N_S + lane]);
    const float b0z = __half2float(b_core[2 * N_S + lane]);
    const float b1x = __half2float(b_core[0 * N_S + hi]);
    const float b1y = __half2float(b_core[1 * N_S + hi]);
    const float b1z = __half2float(b_core[2 * N_S + hi]);
    const float p10x = __half2float(p1_ptr[0 * N_S + lane]);
    const float p10y = __half2float(p1_ptr[1 * N_S + lane]);
    const float p10z = __half2float(p1_ptr[2 * N_S + lane]);
    const float p11x = __half2float(p1_ptr[0 * N_S + hi]);
    const float p11y = __half2float(p1_ptr[1 * N_S + hi]);
    const float p11z = __half2float(p1_ptr[2 * N_S + hi]);
    const float p20 = __half2float(p2_ptr[lane]);
    const float p21 = __half2float(p2_ptr[hi]);
    const float p30 = __half2float(p3_ptr[lane]);
    const float p31 = __half2float(p3_ptr[hi]);

    for (int b = global_warp; b < B; b += warp_stride) {
        const float* x_row = x_in + static_cast<int64_t>(b) * D_IN;
        const float xin0 = x_row[lane];
        const float xin1 = x_row[hi];

        float u0x = 0.0f, u0y = 0.0f, u0z = 0.0f;
        float u1x = 0.0f, u1y = 0.0f, u1z = 0.0f;
        #pragma unroll 2
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin0, j);
            const int8_t* wr = w_in + j * (3 * N_S);
            u0x = fmaf(xv, static_cast<float>(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, static_cast<float>(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, static_cast<float>(wr[2 * N_S + lane]), u0z);
            u1x = fmaf(xv, static_cast<float>(wr[0 * N_S + hi]), u1x);
            u1y = fmaf(xv, static_cast<float>(wr[1 * N_S + hi]), u1y);
            u1z = fmaf(xv, static_cast<float>(wr[2 * N_S + hi]), u1z);
        }
        #pragma unroll 2
        for (int j = 0; j < 32; ++j) {
            float xv = __shfl_sync(0xffffffff, xin1, j);
            const int8_t* wr = w_in + (j + 32) * (3 * N_S);
            u0x = fmaf(xv, static_cast<float>(wr[0 * N_S + lane]), u0x);
            u0y = fmaf(xv, static_cast<float>(wr[1 * N_S + lane]), u0y);
            u0z = fmaf(xv, static_cast<float>(wr[2 * N_S + lane]), u0z);
            u1x = fmaf(xv, static_cast<float>(wr[0 * N_S + hi]), u1x);
            u1y = fmaf(xv, static_cast<float>(wr[1 * N_S + hi]), u1y);
            u1z = fmaf(xv, static_cast<float>(wr[2 * N_S + hi]), u1z);
        }
        u0x *= s_in; u0y *= s_in; u0z *= s_in;
        u1x *= s_in; u1y *= s_in; u1z *= s_in;

        float s0x = 0.0f, s0y = 0.0f, s0z = 1.0f;
        float s1x = 0.0f, s1y = 0.0f, s1z = 1.0f;
        int steps_used = K_max;
        float v_final = 0.0f;

        for (int k = 0; k < K_max; ++k) {
            float h0x = 0.0f, h0y = 0.0f, h0z = 0.0f;
            float h1x = 0.0f, h1y = 0.0f, h1z = 0.0f;
            #pragma unroll 2
            for (int src = 0; src < 32; ++src) {
                float vx = __shfl_sync(0xffffffff, s0x, src);
                float vy = __shfl_sync(0xffffffff, s0y, src);
                float vz = __shfl_sync(0xffffffff, s0z, src);
                const int8_t* wr0 = w_core + (src * 3 + 0) * (3 * N_S);
                const int8_t* wr1 = wr0 + (3 * N_S);
                const int8_t* wr2 = wr1 + (3 * N_S);
                h0x = fmaf(vx, static_cast<float>(wr0[0 * N_S + lane]), h0x);
                h0y = fmaf(vx, static_cast<float>(wr0[1 * N_S + lane]), h0y);
                h0z = fmaf(vx, static_cast<float>(wr0[2 * N_S + lane]), h0z);
                h0x = fmaf(vy, static_cast<float>(wr1[0 * N_S + lane]), h0x);
                h0y = fmaf(vy, static_cast<float>(wr1[1 * N_S + lane]), h0y);
                h0z = fmaf(vy, static_cast<float>(wr1[2 * N_S + lane]), h0z);
                h0x = fmaf(vz, static_cast<float>(wr2[0 * N_S + lane]), h0x);
                h0y = fmaf(vz, static_cast<float>(wr2[1 * N_S + lane]), h0y);
                h0z = fmaf(vz, static_cast<float>(wr2[2 * N_S + lane]), h0z);
                h1x = fmaf(vx, static_cast<float>(wr0[0 * N_S + hi]), h1x);
                h1y = fmaf(vx, static_cast<float>(wr0[1 * N_S + hi]), h1y);
                h1z = fmaf(vx, static_cast<float>(wr0[2 * N_S + hi]), h1z);
                h1x = fmaf(vy, static_cast<float>(wr1[0 * N_S + hi]), h1x);
                h1y = fmaf(vy, static_cast<float>(wr1[1 * N_S + hi]), h1y);
                h1z = fmaf(vy, static_cast<float>(wr1[2 * N_S + hi]), h1z);
                h1x = fmaf(vz, static_cast<float>(wr2[0 * N_S + hi]), h1x);
                h1y = fmaf(vz, static_cast<float>(wr2[1 * N_S + hi]), h1y);
                h1z = fmaf(vz, static_cast<float>(wr2[2 * N_S + hi]), h1z);
            }
            #pragma unroll 2
            for (int s_lo = 0; s_lo < 32; ++s_lo) {
                float vx = __shfl_sync(0xffffffff, s1x, s_lo);
                float vy = __shfl_sync(0xffffffff, s1y, s_lo);
                float vz = __shfl_sync(0xffffffff, s1z, s_lo);
                const int src = 32 + s_lo;
                const int8_t* wr0 = w_core + (src * 3 + 0) * (3 * N_S);
                const int8_t* wr1 = wr0 + (3 * N_S);
                const int8_t* wr2 = wr1 + (3 * N_S);
                h0x = fmaf(vx, static_cast<float>(wr0[0 * N_S + lane]), h0x);
                h0y = fmaf(vx, static_cast<float>(wr0[1 * N_S + lane]), h0y);
                h0z = fmaf(vx, static_cast<float>(wr0[2 * N_S + lane]), h0z);
                h0x = fmaf(vy, static_cast<float>(wr1[0 * N_S + lane]), h0x);
                h0y = fmaf(vy, static_cast<float>(wr1[1 * N_S + lane]), h0y);
                h0z = fmaf(vy, static_cast<float>(wr1[2 * N_S + lane]), h0z);
                h0x = fmaf(vz, static_cast<float>(wr2[0 * N_S + lane]), h0x);
                h0y = fmaf(vz, static_cast<float>(wr2[1 * N_S + lane]), h0y);
                h0z = fmaf(vz, static_cast<float>(wr2[2 * N_S + lane]), h0z);
                h1x = fmaf(vx, static_cast<float>(wr0[0 * N_S + hi]), h1x);
                h1y = fmaf(vx, static_cast<float>(wr0[1 * N_S + hi]), h1y);
                h1z = fmaf(vx, static_cast<float>(wr0[2 * N_S + hi]), h1z);
                h1x = fmaf(vy, static_cast<float>(wr1[0 * N_S + hi]), h1x);
                h1y = fmaf(vy, static_cast<float>(wr1[1 * N_S + hi]), h1y);
                h1z = fmaf(vy, static_cast<float>(wr1[2 * N_S + hi]), h1z);
                h1x = fmaf(vz, static_cast<float>(wr2[0 * N_S + hi]), h1x);
                h1y = fmaf(vz, static_cast<float>(wr2[1 * N_S + hi]), h1y);
                h1z = fmaf(vz, static_cast<float>(wr2[2 * N_S + hi]), h1z);
            }
            h0x = fmaf(h0x, s_core, b0x + u0x);
            h0y = fmaf(h0y, s_core, b0y + u0y);
            h0z = fmaf(h0z, s_core, b0z + u0z);
            h1x = fmaf(h1x, s_core, b1x + u1x);
            h1y = fmaf(h1y, s_core, b1y + u1y);
            h1z = fmaf(h1z, s_core, b1z + u1z);

            float v_lane = 0.0f;
            s2_cayley_update(s0x, s0y, s0z, h0x, h0y, h0z, p10x, p10y, p10z, p20, p30, dt, v_lane);
            s2_cayley_update(s1x, s1y, s1z, h1x, h1y, h1z, p11x, p11y, p11z, p21, p31, dt, v_lane);
            float v_k = warp_reduce_sum(v_lane);
            v_final = v_k;
            if (eps_halt > 0.0f && k >= 1 && v_k < eps_halt) {
                steps_used = k + 1;
                break;
            }
        }

        float* y_row = y_out + static_cast<int64_t>(b) * D_OUT;
        #pragma unroll 2
        for (int o = 0; o < D_OUT; ++o) {
            const int8_t* wo = w_out + o * (3 * N_S);
            float acc = s0x * static_cast<float>(wo[0 * N_S + lane])
                      + s0y * static_cast<float>(wo[1 * N_S + lane])
                      + s0z * static_cast<float>(wo[2 * N_S + lane])
                      + s1x * static_cast<float>(wo[0 * N_S + hi])
                      + s1y * static_cast<float>(wo[1 * N_S + hi])
                      + s1z * static_cast<float>(wo[2 * N_S + hi]);
            float out_val = warp_reduce_sum(acc) * s_out;
            if (lane == 0) {
                y_row[o] = out_val + __half2float(ob_ptr[o]);
            }
        }
        if (lane == 0) {
            steps_out[b] = steps_used;
            v_final_out[b] = v_final;
        }
    }
}

extern "C" int helion_f1_w8a16_launch(
    const uint8_t* packed_ptr,
    const float* x_ptr,
    float* y_ptr,
    int32_t* steps_ptr,
    float* v_ptr,
    int B,
    int K_max,
    float dt,
    float eps_halt,
    void* stream_ptr
) {
    if (B <= 0) return 0;
    auto kernel = helion_f1_w8a16_s2_kernel<64, 64, 16, 65536, 8>;
    cudaError_t attr_err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (attr_err != cudaSuccess) return static_cast<int>(attr_err);
    const int needed_blocks = (B + 7) / 8;
    const int grid = std::max(1, std::min(needed_blocks, kNumSMs3090));
    kernel<<<grid, 256, 65536, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int helion_query_w8a16_attrs(
    int* out_regs,
    int* out_static_smem,
    int* out_local_bytes,
    int* out_max_blocks_per_sm,
    int* out_block_threads
) {
    return query_one_kernel(
        helion_f1_w8a16_s2_kernel<64, 64, 16, 65536, 8>,
        256, 65536, out_regs, out_static_smem, out_local_bytes, out_max_blocks_per_sm, out_block_threads
    );
}
