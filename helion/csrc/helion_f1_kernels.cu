#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kWarpSize = 32;
constexpr int kBlockWarps = 4;
constexpr int kBlockThreads = kWarpSize * kBlockWarps;  // 128
constexpr int kNumSMs3090 = 82;

// Variant IDs
constexpr int kVariantS2 = 0;    // Cayley-LLG Zero-RMSNorm (S^2)
constexpr int kVariantH3 = 1;    // Poincare Ball Zero-RMSNorm (H^3)
constexpr int kVariantReal = 2;  // Real-Vector Looped Residual + RMSNorm (control)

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

__device__ __forceinline__ void load_weights_to_smem_async(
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
    cp_async_commit_and_wait();
    __syncthreads();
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

template <int N_S, int D_IN, int D_OUT, bool HAS_BIAS, int SMEM_BYTES, int VARIANT>
__global__ __launch_bounds__(kBlockThreads) void helion_f1_persistent_kernel(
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
    load_weights_to_smem_async(smem, packed_weights, SMEM_BYTES);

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
    const int global_warp = blockIdx.x * kBlockWarps + warp_in_block;
    const int warp_stride = gridDim.x * kBlockWarps;

    // Preload per-spinor parameters into registers once per persistent warp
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
        // Load D_IN=64 input floats once into warp registers (2 per lane)
        const float xin0 = (lane < D_IN) ? x_row[lane] : 0.0f;
        const float xin1 = (lane + 32 < D_IN) ? x_row[lane + 32] : 0.0f;

        // Compute u_drive = W_in @ x_in[b] purely from SMEM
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

        // Canonical initial state in registers (zero sqrt / zero rsqrt)
        float s0x = 0.0f, s0y = 0.0f, s0z = (VARIANT == kVariantS2) ? 1.0f : 0.0f;
        float s1x = 0.0f, s1y = 0.0f, s1z = (VARIANT == kVariantS2) ? 1.0f : 0.0f;

        int steps_used = K_max;
        float v_final = 0.0f;

        // K-step persistent inner loop (zero SMEM writes, zero __syncthreads, zero L2/DRAM reads)
        for (int k = 0; k < K_max; ++k) {
            // For real-vector control: compute RMSNorm across warp BEFORE matvec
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

            // Matrix-vector product W_core @ src (low 32 spinors)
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

            // High spinors (32..N_S-1)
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

        // Readout from registers + SMEM W_out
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

template <int N_S, int D_IN, int D_OUT, bool HAS_BIAS, int SMEM_BYTES, int VARIANT>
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
    auto kernel = helion_f1_persistent_kernel<N_S, D_IN, D_OUT, HAS_BIAS, SMEM_BYTES, VARIANT>;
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
    const int needed_blocks = (B + kBlockWarps - 1) / kBlockWarps;
    // On SM_86 (128 KiB L1/SMEM per SM): 32 KiB allows >=2 CTAs/SM, 64 KiB targets 1 CTA/SM
    const int max_persistent = (SMEM_BYTES > 49152) ? kNumSMs3090 : (kNumSMs3090 * 2);
    const int grid = std::max(1, std::min(needed_blocks, max_persistent));
    kernel<<<grid, kBlockThreads, SMEM_BYTES, stream>>>(
        packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt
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
                return launch_one<32, 64, 8, false, 32768, kVariantS2>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantH3:
                return launch_one<32, 64, 8, false, 32768, kVariantH3>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantReal:
                return launch_one<32, 64, 8, false, 32768, kVariantReal>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            default:
                return -1;
        }
    } else if (tier_bytes == 65536) {
        switch (variant) {
            case kVariantS2:
                return launch_one<48, 64, 16, true, 65536, kVariantS2>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantH3:
                return launch_one<48, 64, 16, true, 65536, kVariantH3>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            case kVariantReal:
                return launch_one<48, 64, 16, true, 65536, kVariantReal>(packed_ptr, x_ptr, y_ptr, steps_ptr, v_ptr, B, K_max, dt, eps_halt, stream);
            default:
                return -2;
        }
    }
    return -3;
}

extern "C" const char* helion_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
