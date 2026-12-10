"""Unified GPU/CPU Early-Exit Bit-Packed Multi-Draw GF(2) OSD-CS ("Fast GPU-JOBS").

Designed as the linear-algebraic post-processor inside ONE unified classical decoder
(`TritonSoftPriorRelayBP` -> `FastGpuJobsOSD`). Consumes the exact soft posterior LLRs
produced by Soft-Prior Relay-BP on unconverged shots directly in GPU memory with zero
PCIe transfer or second BP pass.

Algorithm:
1. Early-Exit Bit-Exact OSD-0: Columns are processed in ascending score order (most
   negative / lowest LLR first). Maintain a strictly upper-echelon GF(2) basis keyed
   by lowest set bit p = ctz(v), alongside exact pivot-combination bitvector `comb`
   and reduced syndrome `s`. The instant `s == 0` after k <= M pivots, `s_comb` holds
   the exact unique OSD-0 solution over the information set.
2. Greedy Warp-Parallel Combination Sweep (OSD-CS, when `cs_order > 0`): Using the
   already-resident GF(2) basis, reduces the top-ranked non-pivot columns (both
   dependent columns encountered before `s == 0` and the next `cs_order` columns
   after early exit). Whenever a non-pivot column `col` lies in span(basis) and
   strictly lowers exact physical DEM weight sum(base_llr * e), accepts the syndrome-
   preserving cycle move `s_comb ^= c`, `e[col] = 1`. Guaranteed 100% parity-valid
   and monotonically physical-weight-decreasing.
3. Multi-Draw Search: Runs D draws (Draw 0 exact scores; Draws 1..D-1 Gaussian-
   perturbed scores) and selects argmin_d sum(base_llr * e^(d)).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from training_data.planar_488.bp_cleanup import FaultMatrices
from training_data.planar_488.soft_handoff import probabilities_to_llr


_CUDA_SRC = r"""
#include <stdint.h>
#include <cuda_runtime.h>

template <int WPL>
__device__ __forceinline__ int warp_ctz(const uint64_t v[WPL], int lane) {
    #pragma unroll
    for (int r = 0; r < WPL; ++r) {
        unsigned mask = __ballot_sync(0xFFFFFFFFu, v[r] != 0ULL);
        if (mask != 0u) {
            int first_lane = __ffs(mask) - 1;
            uint64_t word = __shfl_sync(0xFFFFFFFFu, v[r], first_lane);
            int bit = __ffsll((long long)word) - 1;
            return ((r * 32 + first_lane) << 6) + bit;
        }
    }
    return -1;
}

template <int WPL>
__device__ __forceinline__ void eval_cs_candidate(
    int32_t col,
    const int32_t* __restrict__ csc_indptr,
    const int32_t* __restrict__ csc_row,
    const uint64_t* __restrict__ log_cols,
    const float* __restrict__ base_llr,
    const uint64_t* __restrict__ basis,
    const uint64_t* __restrict__ comb,
    const int16_t* __restrict__ r2p,
    const int32_t* __restrict__ pcol,
    int32_t W_pad,
    int lane,
    uint64_t sc[WPL],
    float& cur_w,
    uint64_t& cur_log,
    uint8_t* err_row
) {
    int32_t start = csc_indptr[col];
    int32_t end = csc_indptr[col + 1];
    uint64_t v[WPL];
    uint64_t c[WPL];
    #pragma unroll
    for (int r = 0; r < WPL; ++r) {
        v[r] = 0ULL;
        c[r] = 0ULL;
    }
    for (int32_t idx = start; idx < end; ++idx) {
        int32_t row = csc_row[idx];
        int w_idx = row >> 6;
        int b_idx = row & 63;
        #pragma unroll
        for (int r = 0; r < WPL; ++r) {
            if (r * 32 + lane == w_idx) {
                v[r] ^= (1ULL << b_idx);
            }
        }
    }
    while (true) {
        int p = warp_ctz<WPL>(v, lane);
        if (p < 0) {
            // Exact cycle found: H[:, col] == XOR_{q: c[q]=1} H[:, pcol[q]]
            float my_dw = 0.0f;
            uint64_t my_dl = 0ULL;
            #pragma unroll
            for (int r = 0; r < WPL; ++r) {
                uint64_t bits = c[r];
                uint64_t sc_r = sc[r];
                int base_q = (r * 32 + lane) << 6;
                while (bits != 0ULL) {
                    int b = __ffsll((long long)bits) - 1;
                    uint64_t bitmask = 1ULL << b;
                    bits &= (bits - 1ULL);
                    int32_t orig_col = pcol[base_q + b];
                    float w_q = base_llr[orig_col];
                    my_dw += ((sc_r & bitmask) != 0ULL) ? -w_q : w_q;
                    my_dl ^= log_cols[orig_col];
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                my_dw += __shfl_down_sync(0xFFFFFFFFu, my_dw, off);
                my_dl ^= __shfl_down_sync(0xFFFFFFFFu, my_dl, off);
            }
            float total_dw = __shfl_sync(0xFFFFFFFFu, my_dw, 0) + base_llr[col];
            if (total_dw < -1e-4f) {
                uint64_t total_dl = __shfl_sync(0xFFFFFFFFu, my_dl, 0) ^ log_cols[col];
                #pragma unroll
                for (int r = 0; r < WPL; ++r) {
                    sc[r] ^= c[r];
                }
                if (lane == 0) {
                    cur_w += total_dw;
                    cur_log ^= total_dl;
                    if (err_row != nullptr) {
                        err_row[col] ^= (uint8_t)1;
                    }
                }
            }
            return;
        }
        int q = (int)r2p[p];
        if (q < 0) {
            return; // Column is independent of current basis; skip.
        }
        const uint64_t* bq = basis + (size_t)q * (size_t)W_pad;
        const uint64_t* cq = comb  + (size_t)q * (size_t)W_pad;
        #pragma unroll
        for (int r = 0; r < WPL; ++r) {
            int w_idx = r * 32 + lane;
            if (w_idx < W_pad) {
                v[r] ^= bq[w_idx];
                c[r] ^= cq[w_idx];
            }
        }
    }
}

template <int WPL>
__global__ void fast_osd0_warp_kernel(
    const int32_t* __restrict__ csc_indptr,
    const int32_t* __restrict__ csc_row,
    const uint64_t* __restrict__ log_cols,
    const float* __restrict__ base_llr,
    const uint64_t* __restrict__ syn_u64,     // (B, W)
    const int32_t* __restrict__ order,        // (T, K)
    int32_t M,
    int32_t W,
    int32_t D,
    int32_t K,
    int32_t T,                                // B * D
    int32_t M_cap,
    int32_t W_pad,
    int32_t cs_order,
    int32_t dep_cap,
    uint64_t* __restrict__ ws_basis,          // (num_warps, M_cap, W_pad)
    uint64_t* __restrict__ ws_comb,           // (num_warps, M_cap, W_pad)
    int16_t* __restrict__ ws_row_to_piv,      // (num_warps, M_cap)
    int32_t* __restrict__ ws_piv_col,         // (num_warps, M_cap)
    int32_t* __restrict__ ws_dep_col,         // (num_warps, dep_cap)
    uint8_t* __restrict__ out_solved,         // (T,)
    float* __restrict__ out_weight,           // (T,)
    uint64_t* __restrict__ out_logical,       // (T,)
    uint8_t* __restrict__ out_err,            // optional (T, N) or nullptr
    int32_t N
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int warp_id = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    uint64_t* basis = ws_basis + (size_t)warp_id * (size_t)M_cap * (size_t)W_pad;
    uint64_t* comb  = ws_comb  + (size_t)warp_id * (size_t)M_cap * (size_t)W_pad;
    int16_t* r2p    = ws_row_to_piv + (size_t)warp_id * (size_t)M_cap;
    int32_t* pcol   = ws_piv_col    + (size_t)warp_id * (size_t)M_cap;
    int32_t* dcol   = ws_dep_col    + (size_t)warp_id * (size_t)dep_cap;

    for (int task = warp_id; task < T; task += total_warps) {
        const int shot = task / D;
        const int32_t* ord = order + (size_t)task * (size_t)K;

        for (int r = lane; r < M; r += 32) {
            r2p[r] = (int16_t)-1;
        }
        __syncwarp();

        uint64_t s[WPL];
        uint64_t sc[WPL];
        #pragma unroll
        for (int r = 0; r < WPL; ++r) {
            int w_idx = r * 32 + lane;
            s[r] = (w_idx < W) ? syn_u64[(size_t)shot * (size_t)W + w_idx] : 0ULL;
            sc[r] = 0ULL;
        }

        int p_s = warp_ctz<WPL>(s, lane);
        int k = 0;
        int n_dep = 0;
        bool solved = (p_s < 0);
        int ci = 0;

        for (; ci < K && !solved; ++ci) {
            int32_t col = ord[ci];
            int32_t start = csc_indptr[col];
            int32_t end = csc_indptr[col + 1];

            uint64_t v[WPL];
            uint64_t c[WPL];
            #pragma unroll
            for (int r = 0; r < WPL; ++r) {
                v[r] = 0ULL;
                c[r] = 0ULL;
            }
            for (int32_t idx = start; idx < end; ++idx) {
                int32_t row = csc_row[idx];
                int w_idx = row >> 6;
                int b_idx = row & 63;
                #pragma unroll
                for (int r = 0; r < WPL; ++r) {
                    if (r * 32 + lane == w_idx) {
                        v[r] ^= (1ULL << b_idx);
                    }
                }
            }

            while (true) {
                int p = warp_ctz<WPL>(v, lane);
                if (p < 0) {
                    if (cs_order > 0 && n_dep < dep_cap) {
                        if (lane == 0) {
                            dcol[n_dep] = col;
                        }
                        n_dep += 1;
                    }
                    break;
                }
                int q = (int)r2p[p];
                if (q >= 0) {
                    const uint64_t* bq = basis + (size_t)q * (size_t)W_pad;
                    const uint64_t* cq = comb  + (size_t)q * (size_t)W_pad;
                    #pragma unroll
                    for (int r = 0; r < WPL; ++r) {
                        int w_idx = r * 32 + lane;
                        if (w_idx < W_pad) {
                            v[r] ^= bq[w_idx];
                            c[r] ^= cq[w_idx];
                        }
                    }
                } else {
                    int q_new = k;
                    int kw = q_new >> 6;
                    int kb = q_new & 63;
                    uint64_t* bnew = basis + (size_t)q_new * (size_t)W_pad;
                    uint64_t* cnew = comb  + (size_t)q_new * (size_t)W_pad;
                    #pragma unroll
                    for (int r = 0; r < WPL; ++r) {
                        int w_idx = r * 32 + lane;
                        if (w_idx == kw) {
                            c[r] ^= (1ULL << kb);
                        }
                        if (w_idx < W_pad) {
                            bnew[w_idx] = v[r];
                            cnew[w_idx] = c[r];
                        }
                    }
                    if (lane == 0) {
                        r2p[p] = (int16_t)q_new;
                        pcol[q_new] = col;
                    }
                    __syncwarp();
                    k = q_new + 1;

                    if (p == p_s) {
                        #pragma unroll
                        for (int r = 0; r < WPL; ++r) {
                            s[r] ^= v[r];
                            sc[r] ^= c[r];
                        }
                        while (true) {
                            p_s = warp_ctz<WPL>(s, lane);
                            if (p_s < 0) {
                                solved = true;
                                break;
                            }
                            int qs = (int)r2p[p_s];
                            if (qs < 0) {
                                break;
                            }
                            const uint64_t* bs = basis + (size_t)qs * (size_t)W_pad;
                            const uint64_t* cs = comb  + (size_t)qs * (size_t)W_pad;
                            #pragma unroll
                            for (int r = 0; r < WPL; ++r) {
                                int w_idx = r * 32 + lane;
                                if (w_idx < W_pad) {
                                    s[r] ^= bs[w_idx];
                                    sc[r] ^= cs[w_idx];
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }

        float cur_w = 0.0f;
        uint64_t cur_log = 0ULL;
        uint8_t* err_row = (out_err != nullptr) ? (out_err + (size_t)task * (size_t)N) : nullptr;
        if (solved) {
            // Compute initial OSD-0 weight and logical parity.
            float my_w = 0.0f;
            uint64_t my_log = 0ULL;
            #pragma unroll
            for (int r = 0; r < WPL; ++r) {
                uint64_t bits = sc[r];
                int base_q = (r * 32 + lane) << 6;
                while (bits != 0ULL) {
                    int b = __ffsll((long long)bits) - 1;
                    bits &= (bits - 1ULL);
                    int32_t orig_col = pcol[base_q + b];
                    my_w += base_llr[orig_col];
                    my_log ^= log_cols[orig_col];
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                my_w += __shfl_down_sync(0xFFFFFFFFu, my_w, off);
                my_log ^= __shfl_down_sync(0xFFFFFFFFu, my_log, off);
            }
            if (lane == 0) {
                cur_w = my_w;
                cur_log = my_log;
            }

            // Greedy Combination Sweep (OSD-CS1): sweep lowest-LLR dependent columns first,
            // then top post-exit columns, monotonically lowering physical DEM weight.
            if (cs_order > 0) {
                __syncwarp();
                int checked = 0;
                for (int di = 0; di < n_dep && checked < cs_order; ++di, ++checked) {
                    eval_cs_candidate<WPL>(
                        dcol[di], csc_indptr, csc_row, log_cols, base_llr,
                        basis, comb, r2p, pcol, W_pad, lane, sc, cur_w, cur_log, err_row
                    );
                }
                for (int cj = ci; cj < K && checked < cs_order; ++cj, ++checked) {
                    eval_cs_candidate<WPL>(
                        ord[cj], csc_indptr, csc_row, log_cols, base_llr,
                        basis, comb, r2p, pcol, W_pad, lane, sc, cur_w, cur_log, err_row
                    );
                }
            }

            if (err_row != nullptr) {
                #pragma unroll
                for (int r = 0; r < WPL; ++r) {
                    uint64_t bits = sc[r];
                    int base_q = (r * 32 + lane) << 6;
                    while (bits != 0ULL) {
                        int b = __ffsll((long long)bits) - 1;
                        bits &= (bits - 1ULL);
                        int32_t orig_col = pcol[base_q + b];
                        err_row[orig_col] ^= (uint8_t)1;
                    }
                }
            }
        }
        if (lane == 0) {
            out_solved[task] = solved ? (uint8_t)1 : (uint8_t)0;
            out_weight[task] = solved ? cur_w : 1e30f;
            out_logical[task] = solved ? cur_log : 0ULL;
        }
        __syncwarp();
    }
}

extern "C" int launch_fast_osd0_cuda(
    const int32_t* csc_indptr,
    const int32_t* csc_row,
    const uint64_t* log_cols,
    const float* base_llr,
    const uint64_t* syn_u64,
    const int32_t* order,
    int32_t M,
    int32_t W,
    int32_t D,
    int32_t K,
    int32_t T,
    int32_t M_cap,
    int32_t W_pad,
    int32_t cs_order,
    int32_t dep_cap,
    int32_t num_warps,
    uint64_t* ws_basis,
    uint64_t* ws_comb,
    int16_t* ws_row_to_piv,
    int32_t* ws_piv_col,
    int32_t* ws_dep_col,
    uint8_t* out_solved,
    float* out_weight,
    uint64_t* out_logical,
    uint8_t* out_err,
    int32_t N,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int warps_per_block = 4;
    const int blocks = (num_warps + warps_per_block - 1) / warps_per_block;
    const int threads = warps_per_block * 32;
    if (W <= 32) {
        fast_osd0_warp_kernel<1><<<blocks, threads, 0, stream>>>(
            csc_indptr, csc_row, log_cols, base_llr, syn_u64, order,
            M, W, D, K, T, M_cap, W_pad, cs_order, dep_cap,
            ws_basis, ws_comb, ws_row_to_piv, ws_piv_col, ws_dep_col,
            out_solved, out_weight, out_logical, out_err, N
        );
    } else if (W <= 64) {
        fast_osd0_warp_kernel<2><<<blocks, threads, 0, stream>>>(
            csc_indptr, csc_row, log_cols, base_llr, syn_u64, order,
            M, W, D, K, T, M_cap, W_pad, cs_order, dep_cap,
            ws_basis, ws_comb, ws_row_to_piv, ws_piv_col, ws_dep_col,
            out_solved, out_weight, out_logical, out_err, N
        );
    } else if (W <= 128) {
        fast_osd0_warp_kernel<4><<<blocks, threads, 0, stream>>>(
            csc_indptr, csc_row, log_cols, base_llr, syn_u64, order,
            M, W, D, K, T, M_cap, W_pad, cs_order, dep_cap,
            ws_basis, ws_comb, ws_row_to_piv, ws_piv_col, ws_dep_col,
            out_solved, out_weight, out_logical, out_err, N
        );
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}
"""


_CPP_SRC = r"""
#include <stdint.h>
#include <vector>
#include <cstring>

static inline int vec_ctz(const uint64_t* v, int W) {
    for (int w = 0; w < W; ++w) {
        if (v[w] != 0ULL) {
            return (w << 6) + __builtin_ctzll(v[w]);
        }
    }
    return -1;
}

static inline void eval_cs_cpu(
    int32_t col,
    const int32_t* csc_indptr,
    const int32_t* csc_row,
    const uint64_t* log_cols,
    const float* base_llr,
    const uint64_t* basis,
    const uint64_t* comb,
    const int16_t* r2p,
    const int32_t* pcol,
    int W,
    uint64_t* v,
    uint64_t* c,
    uint64_t* sc,
    float& cur_w,
    uint64_t& cur_log,
    uint8_t* err_row
) {
    std::memset(v, 0, (size_t)W * sizeof(uint64_t));
    std::memset(c, 0, (size_t)W * sizeof(uint64_t));
    for (int32_t idx = csc_indptr[col]; idx < csc_indptr[col + 1]; ++idx) {
        int32_t row = csc_row[idx];
        v[row >> 6] ^= (1ULL << (row & 63));
    }
    while (true) {
        int p = vec_ctz(v, W);
        if (p < 0) {
            float dw = base_llr[col];
            uint64_t dl = log_cols[col];
            for (int w = 0; w < W; ++w) {
                uint64_t bits = c[w];
                uint64_t sc_w = sc[w];
                int base_q = w << 6;
                while (bits != 0ULL) {
                    int b = __builtin_ctzll(bits);
                    uint64_t bm = 1ULL << b;
                    bits &= (bits - 1ULL);
                    int32_t orig_col = pcol[base_q + b];
                    float w_q = base_llr[orig_col];
                    dw += ((sc_w & bm) != 0ULL) ? -w_q : w_q;
                    dl ^= log_cols[orig_col];
                }
            }
            if (dw < -1e-4f) {
                for (int w = 0; w < W; ++w) sc[w] ^= c[w];
                cur_w += dw;
                cur_log ^= dl;
                if (err_row != nullptr) err_row[col] ^= (uint8_t)1;
            }
            return;
        }
        int q = (int)r2p[p];
        if (q < 0) return;
        const uint64_t* bq = basis + (size_t)q * (size_t)W;
        const uint64_t* cq = comb  + (size_t)q * (size_t)W;
        for (int w = 0; w < W; ++w) {
            v[w] ^= bq[w];
            c[w] ^= cq[w];
        }
    }
}

extern "C" int run_fast_osd0_cpu(
    const int32_t* csc_indptr,
    const int32_t* csc_row,
    const uint64_t* log_cols,
    const float* base_llr,
    const uint64_t* syn_u64,
    const int32_t* order,
    int32_t M,
    int32_t W,
    int32_t D,
    int32_t K,
    int32_t T,
    int32_t cs_order,
    uint8_t* out_solved,
    float* out_weight,
    uint64_t* out_logical,
    uint8_t* out_err,
    int32_t N
) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < T; ++task) {
        const int shot = task / D;
        const int32_t* ord = order + (size_t)task * (size_t)K;

        std::vector<uint64_t> basis((size_t)M * (size_t)W, 0ULL);
        std::vector<uint64_t> comb((size_t)M * (size_t)W, 0ULL);
        std::vector<int16_t> r2p((size_t)M, (int16_t)-1);
        std::vector<int32_t> pcol((size_t)M, 0);
        std::vector<int32_t> dcol;
        if (cs_order > 0) dcol.reserve((size_t)cs_order);
        std::vector<uint64_t> s((size_t)W, 0ULL);
        std::vector<uint64_t> sc((size_t)W, 0ULL);
        std::vector<uint64_t> v((size_t)W, 0ULL);
        std::vector<uint64_t> c((size_t)W, 0ULL);

        std::memcpy(s.data(), syn_u64 + (size_t)shot * (size_t)W, (size_t)W * sizeof(uint64_t));
        int p_s = vec_ctz(s.data(), W);
        int k = 0;
        bool solved = (p_s < 0);
        int ci = 0;

        for (; ci < K && !solved; ++ci) {
            int32_t col = ord[ci];
            std::memset(v.data(), 0, (size_t)W * sizeof(uint64_t));
            std::memset(c.data(), 0, (size_t)W * sizeof(uint64_t));
            for (int32_t idx = csc_indptr[col]; idx < csc_indptr[col + 1]; ++idx) {
                int32_t row = csc_row[idx];
                v[row >> 6] ^= (1ULL << (row & 63));
            }
            while (true) {
                int p = vec_ctz(v.data(), W);
                if (p < 0) {
                    if (cs_order > 0 && (int)dcol.size() < cs_order) {
                        dcol.push_back(col);
                    }
                    break;
                }
                int q = (int)r2p[p];
                if (q >= 0) {
                    const uint64_t* bq = basis.data() + (size_t)q * (size_t)W;
                    const uint64_t* cq = comb.data()  + (size_t)q * (size_t)W;
                    for (int w = 0; w < W; ++w) {
                        v[w] ^= bq[w];
                        c[w] ^= cq[w];
                    }
                } else {
                    int q_new = k++;
                    c[q_new >> 6] ^= (1ULL << (q_new & 63));
                    std::memcpy(basis.data() + (size_t)q_new * (size_t)W, v.data(), (size_t)W * sizeof(uint64_t));
                    std::memcpy(comb.data()  + (size_t)q_new * (size_t)W, c.data(), (size_t)W * sizeof(uint64_t));
                    r2p[p] = (int16_t)q_new;
                    pcol[q_new] = col;
                    if (p == p_s) {
                        for (int w = 0; w < W; ++w) {
                            s[w] ^= v[w];
                            sc[w] ^= c[w];
                        }
                        while (true) {
                            p_s = vec_ctz(s.data(), W);
                            if (p_s < 0) {
                                solved = true;
                                break;
                            }
                            int qs = (int)r2p[p_s];
                            if (qs < 0) break;
                            const uint64_t* bs = basis.data() + (size_t)qs * (size_t)W;
                            const uint64_t* cs = comb.data()  + (size_t)qs * (size_t)W;
                            for (int w = 0; w < W; ++w) {
                                s[w] ^= bs[w];
                                sc[w] ^= cs[w];
                            }
                        }
                    }
                    break;
                }
            }
        }

        float total_w = 0.0f;
        uint64_t total_log = 0ULL;
        uint8_t* err_row = (out_err != nullptr) ? (out_err + (size_t)task * (size_t)N) : nullptr;
        if (solved) {
            for (int w = 0; w < W; ++w) {
                uint64_t bits = sc[w];
                int base_q = w << 6;
                while (bits != 0ULL) {
                    int b = __builtin_ctzll(bits);
                    bits &= (bits - 1ULL);
                    int32_t orig_col = pcol[base_q + b];
                    total_w += base_llr[orig_col];
                    total_log ^= log_cols[orig_col];
                }
            }
            if (cs_order > 0) {
                int checked = 0;
                for (int di = 0; di < (int)dcol.size() && checked < cs_order; ++di, ++checked) {
                    eval_cs_cpu(
                        dcol[di], csc_indptr, csc_row, log_cols, base_llr,
                        basis.data(), comb.data(), r2p.data(), pcol.data(), W,
                        v.data(), c.data(), sc.data(), total_w, total_log, err_row
                    );
                }
                for (int cj = ci; cj < K && checked < cs_order; ++cj, ++checked) {
                    eval_cs_cpu(
                        ord[cj], csc_indptr, csc_row, log_cols, base_llr,
                        basis.data(), comb.data(), r2p.data(), pcol.data(), W,
                        v.data(), c.data(), sc.data(), total_w, total_log, err_row
                    );
                }
            }
            if (err_row != nullptr) {
                for (int w = 0; w < W; ++w) {
                    uint64_t bits = sc[w];
                    int base_q = w << 6;
                    while (bits != 0ULL) {
                        int b = __builtin_ctzll(bits);
                        bits &= (bits - 1ULL);
                        int32_t orig_col = pcol[base_q + b];
                        err_row[orig_col] ^= (uint8_t)1;
                    }
                }
            }
        }
        out_solved[task] = solved ? (uint8_t)1 : (uint8_t)0;
        out_weight[task] = solved ? total_w : 1e30f;
        out_logical[task] = solved ? total_log : 0ULL;
    }
    return 0;
}
"""


_CUDA_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_CPP_LIB_CACHE: ctypes.CDLL | None = None
_DEP_CAP = 512


def _cache_dir() -> Path:
    root = Path(os.environ.get("PLANAR488_OSD_CACHE", Path.home() / ".cache" / "planar488_osd"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _find_nvcc() -> str:
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and Path(env_nvcc).exists():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), reverse=True):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError("nvcc not found; install CUDA toolkit or set NVCC=/path/to/nvcc")


def _load_cuda_lib(arch: str) -> ctypes.CDLL:
    if arch in _CUDA_LIB_CACHE:
        return _CUDA_LIB_CACHE[arch]
    key = hashlib.sha256((_CUDA_SRC + f"|{arch}").encode()).hexdigest()[:16]
    so_path = _cache_dir() / f"libfast_osd_cuda_{arch}_{key}.so"
    if not so_path.exists():
        nvcc = _find_nvcc()
        with tempfile.TemporaryDirectory(dir=_cache_dir()) as tmp:
            cu_file = Path(tmp) / "fast_osd_cuda.cu"
            tmp_so = Path(tmp) / so_path.name
            cu_file.write_text(_CUDA_SRC)
            cmd = [
                nvcc, "-shared", "-Xcompiler", "-fPIC", "-O3",
                f"-arch={arch}", str(cu_file), "-o", str(tmp_so),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.launch_fast_osd0_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_fast_osd0_cuda.restype = ctypes.c_int
    _CUDA_LIB_CACHE[arch] = lib
    return lib


def _load_cpp_lib() -> ctypes.CDLL:
    global _CPP_LIB_CACHE
    if _CPP_LIB_CACHE is not None:
        return _CPP_LIB_CACHE
    key = hashlib.sha256(_CPP_SRC.encode()).hexdigest()[:16]
    so_path = _cache_dir() / f"libfast_osd_cpu_{key}.so"
    if not so_path.exists():
        cxx = shutil.which("g++") or "g++"
        with tempfile.TemporaryDirectory(dir=_cache_dir()) as tmp:
            cpp_file = Path(tmp) / "fast_osd_cpu.cpp"
            tmp_so = Path(tmp) / so_path.name
            cpp_file.write_text(_CPP_SRC)
            cmd = [cxx, "-shared", "-fPIC", "-O3", "-fopenmp", str(cpp_file), "-o", str(tmp_so)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.run_fast_osd0_cpu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.run_fast_osd0_cpu.restype = ctypes.c_int
    _CPP_LIB_CACHE = lib
    return lib


def _bitpack_syndromes_gpu(syndromes: torch.Tensor, W: int) -> torch.Tensor:
    """Pack (B, M) bool/uint8 tensor on GPU into (B, W) int64/uint64 bitmasks."""
    b, m = syndromes.shape
    pad = W * 64 - m
    s = syndromes.to(torch.uint8)
    if pad > 0:
        s = torch.nn.functional.pad(s, (0, pad))
    s = s.view(b, W, 64).to(torch.int64)
    shifts = torch.arange(64, dtype=torch.int64, device=syndromes.device)
    packed = (s << shifts).sum(dim=-1)
    return packed.contiguous()


def _bitpack_syndromes_np(syndromes: np.ndarray, W: int) -> np.ndarray:
    """Pack (B, M) bool/uint8 array into (B, W) uint64 bitmasks (LSB = bit 0)."""
    b, m = syndromes.shape
    packed_u8 = np.packbits(syndromes.astype(np.uint8), axis=1, bitorder="little")
    pad_bytes = W * 8 - packed_u8.shape[1]
    if pad_bytes > 0:
        packed_u8 = np.pad(packed_u8, ((0, 0), (0, pad_bytes)))
    return np.ascontiguousarray(packed_u8.view(np.uint64).reshape(b, W))


class FastGpuJobsOSD:
    """Warp-parallel GPU (or OpenMP CPU) Early-Exit Bit-Packed Multi-Draw GF(2) OSD-CS."""

    def __init__(
        self,
        matrices: FaultMatrices,
        device: torch.device | str = "cuda:0",
        *,
        num_warps: int | None = None,
    ):
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"

        h_csc = matrices.detectors.tocsc()
        self.num_checks, self.num_vars = h_csc.shape
        self.W = (self.num_checks + 63) // 64
        if self.W <= 32:
            self.W_pad = self.W
            default_warps = 256
        elif self.W <= 64:
            self.W_pad = self.W
            default_warps = 128
        elif self.W <= 128:
            self.W_pad = self.W
            default_warps = 64
        else:
            raise ValueError(f"num_checks={self.num_checks} exceeds max supported 8192")

        self.M_cap = self.num_checks
        raw_warps = int(num_warps or default_warps)
        self.num_warps = ((raw_warps + 3) // 4) * 4

        log_csc = matrices.logical.tocsc()
        self.num_obs = int(log_csc.shape[0])
        if self.num_obs > 64:
            raise ValueError(f"num_obs={self.num_obs} exceeds 64-bit logical mask")
        log_cols_np = np.zeros(self.num_vars, dtype=np.uint64)
        for col in range(self.num_vars):
            rows = log_csc.indices[log_csc.indptr[col] : log_csc.indptr[col + 1]]
            mask = np.uint64(0)
            for r in rows:
                mask ^= (np.uint64(1) << np.uint64(r))
            log_cols_np[col] = mask

        base_llr_np = probabilities_to_llr(matrices.probabilities, eps=1e-7).astype(np.float32)
        csc_indptr_np = np.ascontiguousarray(h_csc.indptr.astype(np.int32))
        csc_row_np = np.ascontiguousarray(h_csc.indices.astype(np.int32))

        if self.is_cuda:
            major, minor = torch.cuda.get_device_capability(self.device)
            self._lib = _load_cuda_lib(f"sm_{major}{minor}")
            self.csc_indptr = torch.as_tensor(csc_indptr_np, dtype=torch.int32, device=self.device)
            self.csc_row = torch.as_tensor(csc_row_np, dtype=torch.int32, device=self.device)
            self.log_cols = torch.as_tensor(log_cols_np.view(np.int64), dtype=torch.int64, device=self.device)
            self.base_llr = torch.as_tensor(base_llr_np, dtype=torch.float32, device=self.device)
            self._ws_basis = torch.empty(
                (self.num_warps, self.M_cap, self.W_pad), dtype=torch.int64, device=self.device,
            )
            self._ws_comb = torch.empty(
                (self.num_warps, self.M_cap, self.W_pad), dtype=torch.int64, device=self.device,
            )
            self._ws_r2p = torch.empty(
                (self.num_warps, self.M_cap), dtype=torch.int16, device=self.device,
            )
            self._ws_pcol = torch.empty(
                (self.num_warps, self.M_cap), dtype=torch.int32, device=self.device,
            )
            self._ws_dcol = torch.empty(
                (self.num_warps, _DEP_CAP), dtype=torch.int32, device=self.device,
            )
        else:
            self._lib = _load_cpp_lib()
            self.csc_indptr_np = csc_indptr_np
            self.csc_row_np = csc_row_np
            self.log_cols_np = np.ascontiguousarray(log_cols_np)
            self.base_llr_np = np.ascontiguousarray(base_llr_np)

    def _run_tasks(
        self,
        syn_u64: torch.Tensor,
        order: torch.Tensor,
        draws: int,
        cs_order: int = 0,
        return_errors: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        t_count, k_cols = order.shape
        cs = max(0, int(cs_order))
        if self.is_cuda:
            out_solved = torch.empty((t_count,), dtype=torch.uint8, device=self.device)
            out_weight = torch.empty((t_count,), dtype=torch.float32, device=self.device)
            out_logical = torch.empty((t_count,), dtype=torch.int64, device=self.device)
            out_err = (
                torch.zeros((t_count, self.num_vars), dtype=torch.uint8, device=self.device)
                if return_errors else None
            )
            stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
            err = self._lib.launch_fast_osd0_cuda(
                self.csc_indptr.data_ptr(),
                self.csc_row.data_ptr(),
                self.log_cols.data_ptr(),
                self.base_llr.data_ptr(),
                syn_u64.data_ptr(),
                order.data_ptr(),
                self.num_checks,
                self.W,
                draws,
                k_cols,
                t_count,
                self.M_cap,
                self.W_pad,
                cs,
                _DEP_CAP,
                min(self.num_warps, t_count),
                self._ws_basis.data_ptr(),
                self._ws_comb.data_ptr(),
                self._ws_r2p.data_ptr(),
                self._ws_pcol.data_ptr(),
                self._ws_dcol.data_ptr(),
                out_solved.data_ptr(),
                out_weight.data_ptr(),
                out_logical.data_ptr(),
                out_err.data_ptr() if out_err is not None else 0,
                self.num_vars,
                stream_ptr,
            )
            if err != 0:
                raise RuntimeError(f"launch_fast_osd0_cuda failed with CUDA error {err}")
            return out_solved, out_weight, out_logical, out_err

        syn_np = np.ascontiguousarray(syn_u64.cpu().numpy().view(np.uint64))
        ord_np = np.ascontiguousarray(order.cpu().numpy().astype(np.int32))
        out_solved_np = np.empty((t_count,), dtype=np.uint8)
        out_weight_np = np.empty((t_count,), dtype=np.float32)
        out_logical_np = np.empty((t_count,), dtype=np.uint64)
        out_err_np = np.zeros((t_count, self.num_vars), dtype=np.uint8) if return_errors else None
        err = self._lib.run_fast_osd0_cpu(
            self.csc_indptr_np.ctypes.data,
            self.csc_row_np.ctypes.data,
            self.log_cols_np.ctypes.data,
            self.base_llr_np.ctypes.data,
            syn_np.ctypes.data,
            ord_np.ctypes.data,
            self.num_checks,
            self.W,
            draws,
            k_cols,
            t_count,
            cs,
            out_solved_np.ctypes.data,
            out_weight_np.ctypes.data,
            out_logical_np.ctypes.data,
            out_err_np.ctypes.data if out_err_np is not None else 0,
            self.num_vars,
        )
        if err != 0:
            raise RuntimeError(f"run_fast_osd0_cpu failed with code {err}")
        return (
            torch.from_numpy(out_solved_np),
            torch.from_numpy(out_weight_np),
            torch.from_numpy(out_logical_np.view(np.int64)),
            torch.from_numpy(out_err_np) if out_err_np is not None else None,
        )

    @torch.no_grad()
    def decode_from_llrs(
        self,
        syndromes: torch.Tensor,
        scores_nb: torch.Tensor,
        *,
        draws: int = 4,
        noise_sigma: float = 2.0,
        cs_order: int = 128,
        topk_factor: float = 3.5,
        seed: int = 20261210,
        chunk_shots: int = 256,
        return_errors: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Solve (B, M) syndromes from (N, B) soft LLR scores (lowest score = most likely fault)."""
        b_total = int(syndromes.shape[0])
        if b_total == 0:
            res = {
                "pred_logical": torch.zeros((0, self.num_obs), dtype=torch.bool, device=self.device),
                "solved": torch.zeros((0,), dtype=torch.bool, device=self.device),
                "best_weight": torch.zeros((0,), dtype=torch.float32, device=self.device),
            }
            if return_errors:
                res["errors"] = torch.zeros((0, self.num_vars), dtype=torch.uint8, device=self.device)
            return res

        if b_total > chunk_shots:
            parts = []
            for start in range(0, b_total, chunk_shots):
                end = min(b_total, start + chunk_shots)
                parts.append(self.decode_from_llrs(
                    syndromes[start:end],
                    scores_nb[:, start:end],
                    draws=draws,
                    noise_sigma=noise_sigma,
                    cs_order=cs_order,
                    topk_factor=topk_factor,
                    seed=seed + start * 997,
                    chunk_shots=chunk_shots,
                    return_errors=return_errors,
                ))
            out = {
                "pred_logical": torch.cat([p["pred_logical"] for p in parts], dim=0),
                "solved": torch.cat([p["solved"] for p in parts], dim=0),
                "best_weight": torch.cat([p["best_weight"] for p in parts], dim=0),
            }
            if return_errors:
                out["errors"] = torch.cat([p["errors"] for p in parts], dim=0)
            return out

        b_shots = b_total
        if self.is_cuda:
            syn_u64 = _bitpack_syndromes_gpu(syndromes.to(self.device), self.W)
            scores_bn = scores_nb.T.to(device=self.device, dtype=torch.float32).contiguous()
        else:
            syn_u64 = torch.from_numpy(_bitpack_syndromes_np(syndromes.cpu().numpy(), self.W).view(np.int64))
            scores_bn = scores_nb.T.to(device="cpu", dtype=torch.float32).contiguous()

        d_cnt = max(1, int(draws))
        if d_cnt == 1 or noise_sigma <= 0.0:
            sc_bdn = scores_bn.unsqueeze(1).expand(b_shots, d_cnt, self.num_vars)
        else:
            gen = torch.Generator(device=scores_bn.device)
            gen.manual_seed(int(seed))
            # Multi-scale Gaussian draws: Draw 0 exact, Draws 1..D-1 span [0.5*sigma, 1.5*sigma]
            scales = torch.linspace(0.5, 1.5, d_cnt - 1, device=scores_bn.device, dtype=torch.float32) * float(noise_sigma)
            noise = torch.randn(
                (b_shots, d_cnt - 1, self.num_vars),
                generator=gen, device=scores_bn.device, dtype=torch.float32,
            ) * scales.view(1, d_cnt - 1, 1)
            sc_bdn = torch.empty((b_shots, d_cnt, self.num_vars), dtype=torch.float32, device=scores_bn.device)
            sc_bdn[:, 0, :] = scores_bn
            sc_bdn[:, 1:, :] = scores_bn.unsqueeze(1) + noise

        sc_tn = sc_bdn.reshape(b_shots * d_cnt, self.num_vars)
        k_fast = min(self.num_vars, max(512 + cs_order, int(round(self.num_checks * topk_factor)) + cs_order))
        if k_fast < self.num_vars:
            _, order = torch.topk(sc_tn, k=k_fast, dim=-1, largest=False, sorted=True)
            order = order.to(torch.int32).contiguous()
        else:
            order = torch.argsort(sc_tn, dim=-1, stable=True).to(torch.int32).contiguous()

        solved_t, weight_t, logical_t, err_t = self._run_tasks(
            syn_u64, order, d_cnt, cs_order=cs_order, return_errors=return_errors,
        )

        if k_fast < self.num_vars and not bool((solved_t != 0).all()):
            miss = torch.nonzero(solved_t == 0, as_tuple=False).squeeze(1)
            miss_shots = (miss // d_cnt).to(torch.long)
            full_ord = torch.argsort(sc_tn[miss], dim=-1, stable=True).to(torch.int32).contiguous()
            s_m, w_m, l_m, e_m = self._run_tasks(
                syn_u64[miss_shots].contiguous(), full_ord, 1, cs_order=cs_order, return_errors=return_errors,
            )
            solved_t[miss] = s_m
            weight_t[miss] = w_m
            logical_t[miss] = l_m
            if return_errors and err_t is not None and e_m is not None:
                err_t[miss] = e_m

        solved_bd = (solved_t != 0).view(b_shots, d_cnt)
        weight_bd = torch.where(
            solved_bd, weight_t.view(b_shots, d_cnt),
            torch.full_like(weight_t.view(b_shots, d_cnt), 1e30),
        )
        best_w, best_d = weight_bd.min(dim=1)
        shot_arange = torch.arange(b_shots, device=scores_bn.device)
        best_task = shot_arange * d_cnt + best_d
        best_log_mask = logical_t[best_task]
        any_solved = solved_bd.any(dim=1)

        shifts = torch.arange(self.num_obs, dtype=torch.int64, device=scores_bn.device)
        pred_logical = ((best_log_mask.unsqueeze(1) >> shifts) & 1).bool()

        out = {
            "pred_logical": pred_logical,
            "solved": any_solved,
            "best_weight": best_w,
        }
        if return_errors and err_t is not None:
            out["errors"] = err_t[best_task]
        return out
