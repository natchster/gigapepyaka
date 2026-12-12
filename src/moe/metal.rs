// Metal sources for the grouped MoE bindings in the parent module.

pub(super) const ROUTE_WEIGHTS: &str = r#"
uint lane = thread_index_in_simdgroup;
float selected = lane < 8 ? scores[ids[lane]] : 0.0f;
float subtotal = 0.0f;
if (lane < 2) {
    for (int i = 0; i < 4; ++i) subtotal = scores[ids[lane * 4 + i]] + subtotal;
}
float denominator = simd_broadcast(simd_sum(subtotal), 0);
if (lane < 8) {
    if (OFFICIAL) {
        weights[lane] = (selected / (denominator + 1e-20f)) * 2.5f;
    } else {
        weights[lane] = (selected * 2.5f) / denominator;
    }
}
"#;

pub(super) const OFFSET_DOWN_BM16: &str = r#"
// Scheduling and affine tile structure adapted from MLX PR #4572 (MIT).
// Copyright © 2026 Apple Inc.
constexpr int BN = 32;
constexpr int BK = 32;
constexpr int LDS = 40;
constexpr int TM = BM / 8;
threadgroup bfloat Xs[BM * LDS];
threadgroup bfloat Ws[BN * LDS];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + lane;
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + BM - 1) / BM;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + owner;
        y_row = simd_shuffle(start, owner) +
            (int(tile) - simd_shuffle(tiles_through - n, owner)) * BM;
        rows = short(min(BM, simd_shuffle(end, owner) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint tid = thread_index_in_threadgroup;
const int n0 = threadgroup_position_in_grid.x * BN;
const int x_row = tid / 4;
const int x_col = (tid % 4) * 8;
const int w_row = tid / 2;
const int w_pack = (tid % 2) * 4;
device const bfloat* x_tile = x + size_t(y_row + x_row) * K + x_col;
device const uint8_t* w_tile = (device const uint8_t*)w +
    (size_t(group) * N + n0 + w_row) * (K * BITS / 8) + w_pack * BITS / 2;
device const bfloat* scale_tile = scales + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* bias_tile = biases + (size_t(group) * N + n0 + w_row) * (K / 64);
threadgroup bfloat* x_dst = Xs + x_row * LDS + x_col;
threadgroup bfloat* w_dst = Ws + w_row * LDS + w_pack * 4;
const uint sg = simdgroup_index_in_threadgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tn = 8 * short(sg);
simdgroup_float8x8 acc[TM][2];
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int x_base = 0; x_base < BM; x_base += 16) {
        if (x_row >= BM) continue;
        if (x_row + x_base < rows) {
            *(threadgroup metal::vec<bfloat, 8>*)(x_dst + x_base * LDS) =
                *(device const metal::vec<bfloat, 8>*)(x_tile + x_base * K + k0);
        } else {
            *(threadgroup metal::vec<bfloat, 8>*)(x_dst + x_base * LDS) =
                metal::vec<bfloat, 8>(0);
        }
    }
    float scale = float(scale_tile[(k0 / 64)]);
    float bias = float(bias_tile[(k0 / 64)]);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
        const int k = k0 + i;
        if (BITS == 4) {
            const uint8_t packed = w_tile[k / 2];
            w_dst[i] = (k % 2) == 0
                ? bfloat(scale * (packed & 0x0f) + bias)
                : bfloat((scale / 16.0f) * (packed & 0xf0) + bias);
        } else if (BITS == 6) {
            const device uint8_t* q = w_tile + (k / 4) * 3;
            int value;
            switch (k % 4) {
                case 0: value = q[0] & 0x3f; break;
                case 1: value = ((q[0] >> 6) & 0x03) + ((q[1] & 0x0f) << 2); break;
                case 2: value = ((q[1] >> 4) & 0x0f) + ((q[2] & 0x03) << 4); break;
                default: value = (q[2] >> 2) & 0x3f;
            }
            w_dst[i] = bfloat(value * scale + bias);
        } else {
            w_dst[i] = bfloat(scale * w_tile[k] + bias);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup bfloat* a_base = Xs + fm * LDS + fn;
    const threadgroup bfloat* b_base = Ws + fm + (tn + fn) * LDS;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 a[TM], b[2];
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
            const threadgroup bfloat* ap = a_base + i * 8 * LDS + kk;
            reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                float2(float(ap[0]), float(ap[1]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const threadgroup bfloat* bp = b_base + j * 16 * LDS + kk;
            reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                float2(float(bp[0]), float(bp[LDS]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int jj = 0; jj < 2; ++jj) {
                const int j = (i % 2) ? 1 - jj : jj;
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        auto elements = acc[i][j].thread_elements();
        int row = i * 8 + fm;
        int column = n0 + tn + j * 16 + fn;
        if (row >= rows) continue;
#pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
            out[size_t(y_row + row) * N + column + c] = bfloat(elements[c]);
        }
    }
}
"#;

pub(super) const OFFSET_DOWN_ORDERED_BM16: &str = r#"
// Scheduling and affine tile structure adapted from MLX PR #4572 (MIT).
// Copyright © 2026 Apple Inc.
constexpr int BM = 16;
constexpr int BN = 32;
constexpr int BK = 32;
constexpr int LDS = 40;
threadgroup bfloat Xs[BM * LDS];
threadgroup bfloat Ws[BN * LDS];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + lane;
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + BM - 1) / BM;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + owner;
        y_row = simd_shuffle(start, owner) +
            (int(tile) - simd_shuffle(tiles_through - n, owner)) * BM;
        rows = short(min(BM, simd_shuffle(end, owner) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint tid = thread_index_in_threadgroup;
const int n0 = threadgroup_position_in_grid.x * BN;
const int x_row = tid / 4;
const int x_col = (tid % 4) * 8;
const int w_row = tid / 2;
const int w_pack = (tid % 2) * 4;
const int sorted_row = min(y_row + x_row, M - 1);
const int source_row = order[sorted_row] / 8;
device const bfloat* x_tile = x + size_t(source_row) * K + x_col;
device const uint8_t* w_tile = (device const uint8_t*)w +
    (size_t(group) * N + n0 + w_row) * K + w_pack * 4;
device const bfloat* scale_tile = scales + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* bias_tile = biases + (size_t(group) * N + n0 + w_row) * (K / 64);
threadgroup bfloat* x_dst = Xs + x_row * LDS + x_col;
threadgroup bfloat* w_dst = Ws + w_row * LDS + w_pack * 4;
const uint sg = simdgroup_index_in_threadgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tn = 8 * short(sg);
simdgroup_float8x8 acc[2][2];
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (x_row < rows) {
        *(threadgroup metal::vec<bfloat, 8>*)x_dst =
            *(device const metal::vec<bfloat, 8>*)(x_tile + k0);
    } else {
        *(threadgroup metal::vec<bfloat, 8>*)x_dst = metal::vec<bfloat, 8>(0);
    }
    float scale = float(scale_tile[(k0 / 64)]);
    float bias = float(bias_tile[(k0 / 64)]);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
        w_dst[i] = bfloat(scale * w_tile[k0 + i] + bias);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup bfloat* a_base = Xs + fm * LDS + fn;
    const threadgroup bfloat* b_base = Ws + fm + (tn + fn) * LDS;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 a[2], b[2];
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const threadgroup bfloat* ap = a_base + i * 8 * LDS + kk;
            reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                float2(float(ap[0]), float(ap[1]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const threadgroup bfloat* bp = b_base + j * 16 * LDS + kk;
            reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                float2(float(bp[0]), float(bp[LDS]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
            for (int jj = 0; jj < 2; ++jj) {
                const int j = (i % 2) ? 1 - jj : jj;
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        auto elements = acc[i][j].thread_elements();
        int row = i * 8 + fm;
        int column = n0 + tn + j * 16 + fn;
        if (row >= rows) continue;
#pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
            out[size_t(y_row + row) * N + column + c] = bfloat(elements[c]);
        }
    }
}
"#;

pub(super) const SORTED_Q8_BN64: &str = r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
using bfloat8v = metal::vec<bfloat, 8>;
constexpr int BN = 64;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int LDV = BK == 64 ? 8 : 4;
constexpr int SB = (BN * BK / LDV + NT - 1) / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat Bs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
const int projection = PAIR ? threadgroup_position_in_grid.z : 0;
device const uint* w = projection == 0 ? w0 : w1;
device bfloat* out = projection == 0 ? out0 : out1;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const int n0 = threadgroup_position_in_grid.x * BN;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int b_r[SB], b_c[SB];
device const uint* bq_src[SB];
size_t weight_rows[SB];
bool b_valid[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = min(int(tid) + s * NT, BN * BK / LDV - 1);
    b_r[s] = i / (BK / LDV);
    b_c[s] = (i % (BK / LDV)) * LDV;
    b_valid[s] = n0 + b_r[s] < N;
    int row = min(n0 + b_r[s], N - 1);
    size_t weight_row = size_t(expert) * N + row;
    weight_rows[s] = weight_row;
    bq_src[s] = w + weight_row * (K / 4) + b_c[s] / 4;
}
auto compute_rows = [&](auto tile) {
    constexpr int ROWS = decltype(tile)::value;
    constexpr int TM = ROWS / (8 * WM);
    constexpr int SA = (ROWS * BK / LDV + NT - 1) / NT;
    int a_r[SA], a_c[SA];
#pragma clang loop unroll(full)
    for (int s = 0; s < SA; ++s) {
        int i = min(int(tid) + s * NT, ROWS * BK / LDV - 1);
        a_r[s] = i / (BK / LDV);
        a_c[s] = (i % (BK / LDV)) * LDV;
    }
    for (int begin_row = begin; begin_row < end; begin_row += ROWS) {
        const int live_rows = min(ROWS, end - begin_row);
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            int source = GATHER ? int(lhs_indices[row]) : row;
            a_src[s] = x + size_t(source) * K + a_c[s];
        }
        simdgroup_float8x8 acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                threadgroup bfloat* dst = As + a_r[s] * LDS + a_c[s];
                if (BK == 64) {
                    bfloat8v value = bfloat8v(0);
                    if (a_valid[s])
                        value = *(device const bfloat8v*)(a_src[s] + k0);
                    *(threadgroup bfloat8v*)dst = value;
                } else {
                    bfloat4 value = bfloat4(0);
                    if (a_valid[s])
                        value = *(device const bfloat4*)(a_src[s] + k0);
                    *(threadgroup bfloat4*)dst = value;
                }
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                threadgroup bfloat* dst = Bs + b_r[s] * LDS + b_c[s];
                size_t scale_index = weight_rows[s] * (K / 64) + group;
                float scale = float(projection == 0 ? scales0[scale_index] : scales1[scale_index]);
                float bias = float(projection == 0 ? biases0[scale_index] : biases1[scale_index]);
                if (BK == 64) {
                    bfloat8v value = bfloat8v(0);
                    if (b_valid[s]) {
                        uint2 q = *(device const uint2*)(bq_src[s] + k0 / 4);
                        float4 low = float4(
                            float(q.x & 0xff),
                            float((q.x >> 8) & 0xff),
                            float((q.x >> 16) & 0xff),
                            float(q.x >> 24)) * scale + bias;
                        float4 high = float4(
                            float(q.y & 0xff),
                            float((q.y >> 8) & 0xff),
                            float((q.y >> 16) & 0xff),
                            float(q.y >> 24)) * scale + bias;
                        value = bfloat8v(bfloat4(low), bfloat4(high));
                    }
                    *(threadgroup bfloat8v*)dst = value;
                } else {
                    bfloat4 value = bfloat4(0);
                    if (b_valid[s]) {
                        uint q = bq_src[s][k0 / 4];
                        float4 dequantized = float4(
                            float(q & 0xff),
                            float((q >> 8) & 0xff),
                            float((q >> 16) & 0xff),
                            float(q >> 24)) * scale + bias;
                        value = bfloat4(dequantized);
                    }
                    *(threadgroup bfloat4*)dst = value;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
            const threadgroup bfloat* b_base = Bs + (tn + fn) * LDS + fm;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    if (LIVE && tm + i * 8 * WM >= live_rows) continue;
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* bp = b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                        float2(float(bp[0]), float(bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    if (LIVE && tm + i * 8 * WM >= live_rows) continue;
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto elements = acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < N) out[size_t(row) * N + n] = bfloat(elements[c]);
                }
            }
        }
    }
};
if (ADAPTIVE && end - begin <= 32) compute_rows(metal::integral_constant<int, 32>{});
else if (ADAPTIVE && end - begin <= 48) compute_rows(metal::integral_constant<int, 48>{});
else compute_rows(metal::integral_constant<int, BM>{});
"#;

pub(super) const SORTED_Q8_GATE_UP_SWIGLU_BN64: &str = r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
// MLX sigmoid expression from oxiglade/mlx-rs and oMLX (Apache-2.0).
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TM = BM / (8 * WM);
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int SA = BM * BK / 4 / NT;
constexpr int SB = BN * BK / 4 / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat GateBs[BN * LDS];
threadgroup bfloat UpBs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const int n0 = threadgroup_position_in_grid.x * BN;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int a_r[SA], a_c[SA], b_r[SB], b_c[SB];
device const uint* gate_bq_src[SB];
device const uint* up_bq_src[SB];
size_t weight_rows[SB];
bool b_valid[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SA; ++s) {
    int i = tid + s * NT;
    a_r[s] = i / (BK / 4);
    a_c[s] = (i % (BK / 4)) * 4;
}
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = tid + s * NT;
    b_r[s] = i / (BK / 4);
    b_c[s] = (i % (BK / 4)) * 4;
    b_valid[s] = n0 + b_r[s] < N;
    int row = min(n0 + b_r[s], N - 1);
    size_t weight_row = size_t(expert) * N + row;
    weight_rows[s] = weight_row;
    gate_bq_src[s] = gate_w + weight_row * (K / 4) + b_c[s] / 4;
    up_bq_src[s] = up_w + weight_row * (K / 4) + b_c[s] / 4;
}
const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
const threadgroup bfloat* gate_b_base = GateBs + (tn + fn) * LDS + fm;
const threadgroup bfloat* up_b_base = UpBs + (tn + fn) * LDS + fm;
for (int begin_row = begin; begin_row < end; begin_row += BM) {
    device const bfloat* a_src[SA];
    bool a_valid[SA];
#pragma clang loop unroll(full)
    for (int s = 0; s < SA; ++s) {
        int row = begin_row + a_r[s];
        a_valid[s] = row < end;
        row = min(row, end - 1);
        int source = GATHER ? int(lhs_indices[row]) : row;
        a_src[s] = x + size_t(source) * K + a_c[s];
    }
    simdgroup_float8x8 gate_acc[TM][TN];
    simdgroup_float8x8 up_acc[TM][TN];
#pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            gate_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            up_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (int k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            bfloat4 value = bfloat4(0);
            if (a_valid[s])
                value = *(device const bfloat4*)(a_src[s] + k0);
            *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
        }
        const int group = k0 / 64;
#pragma clang loop unroll(full)
        for (int s = 0; s < SB; ++s) {
            bfloat4 gate_value = bfloat4(0);
            bfloat4 up_value = bfloat4(0);
            if (b_valid[s]) {
                uint gate_q = gate_bq_src[s][k0 / 4];
                uint up_q = up_bq_src[s][k0 / 4];
                size_t scale_index = weight_rows[s] * (K / 64) + group;
                float gate_scale = float(gate_scales[scale_index]);
                float gate_bias = float(gate_biases[scale_index]);
                float up_scale = float(up_scales[scale_index]);
                float up_bias = float(up_biases[scale_index]);
                float4 gate_dequantized = float4(
                    float(gate_q & 0xff),
                    float((gate_q >> 8) & 0xff),
                    float((gate_q >> 16) & 0xff),
                    float(gate_q >> 24)) * gate_scale + gate_bias;
                float4 up_dequantized = float4(
                    float(up_q & 0xff),
                    float((up_q >> 8) & 0xff),
                    float((up_q >> 16) & 0xff),
                    float(up_q >> 24)) * up_scale + up_bias;
                gate_value = bfloat4(gate_dequantized);
                up_value = bfloat4(up_dequantized);
            }
            *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = gate_value;
            *(threadgroup bfloat4*)(UpBs + b_r[s] * LDS + b_c[s]) = up_value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], gate_b[TN], up_b[TN];
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
                const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                    float2(float(ap[0]), float(ap[1]));
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                const threadgroup bfloat* gate_bp = gate_b_base + (j * 8 * WN) * LDS + kk;
                const threadgroup bfloat* up_bp = up_b_base + (j * 8 * WN) * LDS + kk;
                reinterpret_cast<thread float2&>(gate_b[j].thread_elements()) =
                    float2(float(gate_bp[0]), float(gate_bp[LDS]));
                reinterpret_cast<thread float2&>(up_b[j].thread_elements()) =
                    float2(float(up_bp[0]), float(up_bp[LDS]));
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                for (int jj = 0; jj < TN; ++jj) {
                    const int j = (i % 2) ? (TN - 1 - jj) : jj;
                    simdgroup_multiply_accumulate(
                        gate_acc[i][j], a[i], gate_b[j], gate_acc[i][j]);
                    simdgroup_multiply_accumulate(
                        up_acc[i][j], a[i], up_b[j], up_acc[i][j]);
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            auto gate_elements = gate_acc[i][j].thread_elements();
            auto up_elements = up_acc[i][j].thread_elements();
            const int row = begin_row + tm + i * 8 * WM + fm;
            const int column = n0 + tn + j * 8 * WN + fn;
            if (row >= end) continue;
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; ++c) {
                int n = column + c;
                if (n < N) {
                    bfloat gate = min(bfloat(gate_elements[c]), bfloat(10.0f));
                    bfloat up = min(
                        max(bfloat(up_elements[c]), bfloat(-10.0f)), bfloat(10.0f));
                    bfloat y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                    bfloat sigmoid = gate < 0 ? y : 1 - y;
                    bfloat silu = gate * sigmoid;
                    out[size_t(row) * N + n] = silu * up;
                }
            }
        }
    }
}
"#;

pub(super) const SORTED_Q8_WHOLE_EXPERT_BN64: &str = r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
// MLX sigmoid expression from oxiglade/mlx-rs and oMLX (Apache-2.0).
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TM = BM / (8 * WM);
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int SA = BM * BK / 4 / NT;
constexpr int SB = BN * BK / 4 / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat GateBs[BN * LDS];
threadgroup bfloat UpBs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int a_r[SA], a_c[SA], b_r[SB], b_c[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SA; ++s) {
    int i = tid + s * NT;
    a_r[s] = i / (BK / 4);
    a_c[s] = (i % (BK / 4)) * 4;
}
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = tid + s * NT;
    b_r[s] = i / (BK / 4);
    b_c[s] = (i % (BK / 4)) * 4;
}
const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
const threadgroup bfloat* gate_b_base = GateBs + (tn + fn) * LDS + fm;
const threadgroup bfloat* up_b_base = UpBs + (tn + fn) * LDS + fm;
for (int n0 = 0; n0 < NI; n0 += BN) {
    device const uint* gate_bq_src[SB];
    device const uint* up_bq_src[SB];
    size_t weight_rows[SB];
    bool b_valid[SB];
#pragma clang loop unroll(full)
    for (int s = 0; s < SB; ++s) {
        b_valid[s] = n0 + b_r[s] < NI;
        int row = min(n0 + b_r[s], NI - 1);
        size_t weight_row = size_t(expert) * NI + row;
        weight_rows[s] = weight_row;
        gate_bq_src[s] = gate_w + weight_row * (K / 4) + b_c[s] / 4;
        up_bq_src[s] = up_w + weight_row * (K / 4) + b_c[s] / 4;
    }
    for (int begin_row = begin; begin_row < end; begin_row += BM) {
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            int source = GATHER ? int(lhs_indices[row]) : row;
            a_src[s] = x + size_t(source) * K + a_c[s];
        }
        simdgroup_float8x8 gate_acc[TM][TN];
        simdgroup_float8x8 up_acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                gate_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                up_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        for (int k0 = 0; k0 < K; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                bfloat4 value = bfloat4(0);
                if (a_valid[s])
                    value = *(device const bfloat4*)(a_src[s] + k0);
                *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                bfloat4 gate_value = bfloat4(0);
                bfloat4 up_value = bfloat4(0);
                if (b_valid[s]) {
                    uint gate_q = gate_bq_src[s][k0 / 4];
                    uint up_q = up_bq_src[s][k0 / 4];
                    size_t scale_index = weight_rows[s] * (K / 64) + group;
                    float4 gate_dequantized = float4(
                        float(gate_q & 0xff),
                        float((gate_q >> 8) & 0xff),
                        float((gate_q >> 16) & 0xff),
                        float(gate_q >> 24)) * float(gate_scales[scale_index])
                        + float(gate_biases[scale_index]);
                    float4 up_dequantized = float4(
                        float(up_q & 0xff),
                        float((up_q >> 8) & 0xff),
                        float((up_q >> 16) & 0xff),
                        float(up_q >> 24)) * float(up_scales[scale_index])
                        + float(up_biases[scale_index]);
                    gate_value = bfloat4(gate_dequantized);
                    up_value = bfloat4(up_dequantized);
                }
                *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = gate_value;
                *(threadgroup bfloat4*)(UpBs + b_r[s] * LDS + b_c[s]) = up_value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], gate_b[TN], up_b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* gate_bp =
                        gate_b_base + (j * 8 * WN) * LDS + kk;
                    const threadgroup bfloat* up_bp = up_b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(gate_b[j].thread_elements()) =
                        float2(float(gate_bp[0]), float(gate_bp[LDS]));
                    reinterpret_cast<thread float2&>(up_b[j].thread_elements()) =
                        float2(float(up_bp[0]), float(up_bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(
                            gate_acc[i][j], a[i], gate_b[j], gate_acc[i][j]);
                        simdgroup_multiply_accumulate(
                            up_acc[i][j], a[i], up_b[j], up_acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto gate_elements = gate_acc[i][j].thread_elements();
                auto up_elements = up_acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < NI) {
                        bfloat gate = min(bfloat(gate_elements[c]), bfloat(10.0f));
                        bfloat up = min(
                            max(bfloat(up_elements[c]), bfloat(-10.0f)), bfloat(10.0f));
                        bfloat y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                        bfloat sigmoid = gate < 0 ? y : 1 - y;
                        bfloat silu = gate * sigmoid;
                        hidden[size_t(row) * NI + n] = silu * up;
                    }
                }
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_device);
for (int n0 = 0; n0 < H; n0 += BN) {
    device const uint* down_bq_src[SB];
    size_t weight_rows[SB];
    bool b_valid[SB];
#pragma clang loop unroll(full)
    for (int s = 0; s < SB; ++s) {
        b_valid[s] = n0 + b_r[s] < H;
        int row = min(n0 + b_r[s], H - 1);
        size_t weight_row = size_t(expert) * H + row;
        weight_rows[s] = weight_row;
        down_bq_src[s] = down_w + weight_row * (NI / 4) + b_c[s] / 4;
    }
    for (int begin_row = begin; begin_row < end; begin_row += BM) {
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            a_src[s] = hidden + size_t(row) * NI + a_c[s];
        }
        simdgroup_float8x8 acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < NI; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                bfloat4 value = bfloat4(0);
                if (a_valid[s])
                    value = *(device const bfloat4*)(a_src[s] + k0);
                *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                bfloat4 value = bfloat4(0);
                if (b_valid[s]) {
                    uint q = down_bq_src[s][k0 / 4];
                    size_t scale_index = weight_rows[s] * (NI / 64) + group;
                    float4 dequantized = float4(
                        float(q & 0xff),
                        float((q >> 8) & 0xff),
                        float((q >> 16) & 0xff),
                        float(q >> 24)) * float(down_scales[scale_index])
                        + float(down_biases[scale_index]);
                    value = bfloat4(dequantized);
                }
                *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* bp = gate_b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                        float2(float(bp[0]), float(bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto elements = acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < H) out[size_t(row) * H + n] = bfloat(elements[c]);
                }
            }
        }
    }
}
"#;

pub(super) const M1_GATE_UP_AFFINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Q8 qmv_fast arithmetic adapted from oMLX v0.8.5 (Apache-2.0).
// Q4/Q6 packed arithmetic follows MLX quantized.h (MIT).
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
constexpr int RPS = 2;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = threadgroup_position_in_grid.y;
const int slot = block / (N / (2 * RPS));
const int out_row = (block % (N / (2 * RPS))) * (2 * RPS) + simd * RPS;
const size_t expert = ids[slot];
const device uint8_t* gate_w = (const device uint8_t*)w_gate +
    (expert * N + out_row) * (K * BITS / 8) + lane * BITS;
const device uint8_t* up_w = (const device uint8_t*)w_up +
    (expert * N + out_row) * (K * BITS / 8) + lane * BITS;
const device bfloat* gate_s = s_gate + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* gate_b = b_gate + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_s = s_up + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_b = b_up + (expert * N + out_row) * (K / GS) + lane / 8;
x += lane * 8;
float result[2 * RPS];
for (int row = 0; row < 2 * RPS; ++row) result[row] = 0.0f;
for (int k = 0; k < K; k += 256) {
    float xv[8];
    float sum = 0.0f;
    if (BITS == 8) {
        for (int i = 0; i < 8; ++i) {
            sum += x[i];
            xv[i] = x[i];
        }
    } else {
        for (int i = 0; i < 8; i += 4) {
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            xv[i] = x[i];
            if (BITS == 4) {
                xv[i + 1] = x[i + 1] / 16.0f;
                xv[i + 2] = x[i + 2] / 256.0f;
                xv[i + 3] = x[i + 3] / 4096.0f;
            } else {
                xv[i + 1] = x[i + 1] / 64.0f;
                xv[i + 2] = x[i + 2] / 16.0f;
                xv[i + 3] = x[i + 3] / 4.0f;
            }
        }
    }
    for (int row = 0; row < 2 * RPS; ++row) {
        const bool is_gate = row < RPS;
        const int r = is_gate ? row : row - RPS;
        const device uint8_t* weights = (is_gate ? gate_w : up_w) + r * (K * BITS / 8);
        const float scale = float((is_gate ? gate_s : up_s)[r * (K / GS)]);
        const float bias = float((is_gate ? gate_b : up_b)[r * (K / GS)]);
        float accum = 0.0f;
        if (BITS == 8) {
            for (int i = 0; i < 8; ++i) accum += xv[i] * weights[i];
        } else if (BITS == 4) {
            const device uint16_t* packed = (const device uint16_t*)weights;
            for (int i = 0; i < 2; ++i) {
                accum += (xv[4 * i] * (packed[i] & 0x000f) +
                    xv[4 * i + 1] * (packed[i] & 0x00f0) +
                    xv[4 * i + 2] * (packed[i] & 0x0f00) +
                    xv[4 * i + 3] * (packed[i] & 0xf000));
            }
        } else {
            for (int i = 0; i < 2; ++i) {
                const device uint8_t* q = weights + 3 * i;
                accum += (q[0] & 0x3f) * xv[4 * i];
                accum += (q[0] & 0xc0) * xv[4 * i + 1];
                accum += (q[1] & 0x0f) * (xv[4 * i + 1] * 256.0f);
                accum += (q[1] & 0xf0) * xv[4 * i + 2];
                accum += (q[2] & 0x03) * (xv[4 * i + 2] * 256.0f);
                accum += (q[2] & 0xfc) * xv[4 * i + 3];
            }
        }
        result[row] += scale * accum + sum * bias;
    }
    gate_w += 256 * BITS / 8;
    up_w += 256 * BITS / 8;
    gate_s += 4;
    gate_b += 4;
    up_s += 4;
    up_b += 4;
    x += 256;
}
for (int row = 0; row < 2 * RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        bfloat gate = bfloat(result[row]);
        bfloat up = bfloat(result[row + RPS]);
        gate = metal::min(gate, bfloat(10.0f));
        up = metal::max(metal::min(up, bfloat(10.0f)), bfloat(-10.0f));
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        hidden[slot * N + out_row + row] = silu * up;
    }
}
"#;

pub(super) const M1_DOWN_Q8_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Q8 qmv_fast arithmetic adapted from oMLX v0.8.5 (Apache-2.0).
// Q6 packed arithmetic follows MLX quantized.h (MIT).
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
constexpr int RPS = 2;
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
const int out_row = threadgroup_position_in_grid.y * RPS;
const size_t expert = ids[slot];
const device uint8_t* weight = (const device uint8_t*)w +
    (expert * N + out_row) * (K * BITS / 8) + lane * BITS;
const device bfloat* scale_ptr = scales + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* bias_ptr = biases + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* input = hidden + slot * K + lane * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int k = 0; k < K; k += 256) {
    float xv[8];
    float sum = 0.0f;
    if (BITS == 8) {
        for (int i = 0; i < 8; ++i) {
            sum += input[i];
            xv[i] = input[i];
        }
    } else {
        for (int i = 0; i < 8; i += 4) {
            sum += input[i] + input[i + 1] + input[i + 2] + input[i + 3];
            xv[i] = input[i];
            xv[i + 1] = input[i + 1] / 64.0f;
            xv[i + 2] = input[i + 2] / 16.0f;
            xv[i + 3] = input[i + 3] / 4.0f;
        }
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* weights = weight + row * (K * BITS / 8);
        const float scale = float(scale_ptr[row * (K / GS)]);
        const float bias = float(bias_ptr[row * (K / GS)]);
        float accum = 0.0f;
        if (BITS == 8) {
            for (int i = 0; i < 8; ++i) accum += xv[i] * weights[i];
        } else {
            for (int i = 0; i < 2; ++i) {
                const device uint8_t* q = weights + 3 * i;
                accum += (q[0] & 0x3f) * xv[4 * i];
                accum += (q[0] & 0xc0) * xv[4 * i + 1];
                accum += (q[1] & 0x0f) * (xv[4 * i + 1] * 256.0f);
                accum += (q[1] & 0xf0) * xv[4 * i + 2];
                accum += (q[2] & 0x03) * (xv[4 * i + 2] * 256.0f);
                accum += (q[2] & 0xfc) * xv[4 * i + 3];
            }
        }
        result[row] += scale * accum + sum * bias;
    }
    weight += 256 * BITS / 8;
    scale_ptr += 4;
    bias_ptr += 4;
    input += 256;
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
threadgroup bfloat part[8 * RPS];
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        const bfloat value = bfloat(result[row]);
        part[slot * RPS + row] = value;
        rows[slot * N + out_row + row] = value;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && lane < RPS) {
    const int h = out_row + lane;
    volatile float product = float(part[lane]) * route_weights[0];
    float routed = product;
    for (int j = 1; j < 8; ++j) {
        product = float(part[j * RPS + lane]) * route_weights[j];
        routed = product + routed;
    }
    out[h] = bfloat(routed);
}
"#;

pub(super) const M1_DOWN_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
const uint column = threadgroup_position_in_grid.x;
const uint expert = ids[slot];
const size_t weight_row = size_t(expert) * H + column;
const device uint* row = w + weight_row * (K / 4);
float total = 0.0f;
for (uint k = lane * 4; k < K; k += 128) {
    uint q = row[k / 4];
    float scale = float(scales[weight_row * (K / 64) + k / 64]);
    float bias = float(biases[weight_row * (K / 64) + k / 64]);
    bfloat4 value = bfloat4(float4(
        float(q & 0xff),
        float((q >> 8) & 0xff),
        float((q >> 16) & 0xff),
        float(q >> 24)) * scale + bias);
    bfloat4 input = *(device const bfloat4*)(hidden + slot * K + k);
    volatile float product = float(input.x) * float(value.x);
    total = product + total;
    product = float(input.y) * float(value.y);
    total = product + total;
    product = float(input.z) * float(value.z);
    total = product + total;
    product = float(input.w) * float(value.w);
    total = product + total;
}
bfloat expert_value = bfloat(simd_sum(total));
if (WRITE_ROWS && lane == 0) rows[slot * H + column] = expert_value;
threadgroup bfloat selected[8];
if (lane == 0) selected[slot] = expert_value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup == 0) {
    volatile float product = float(selected[0]) * route_weights[0];
    float routed = product;
    for (int i = 1; i < 8; ++i) {
        product = float(selected[i]) * route_weights[i];
        routed = product + routed;
    }
    out[column] = bfloat(routed);
}
"#;

pub(super) const EXPERT_OFFSETS: &str = r#"
uint group = thread_position_in_grid.x;
if (group >= E) return;
int low = 0;
int high = M;
while (low < high) {
    int middle = (low + high) / 2;
    if (ids[middle] < group) low = middle + 1;
    else high = middle;
}
offsets[group] = low;
"#;

pub(super) const INVERSE_PERMUTATION: &str = r#"
uint slot = thread_position_in_grid.x;
if (slot < SLOTS) restore[order[slot]] = slot;
"#;

pub(super) const SORTED_REDUCE: &str = r#"
#pragma METAL fp math_mode(safe)
threadgroup uint sources[4 * 8];
threadgroup float route_weights[4 * 8];
int row = thread_position_in_threadgroup.y;
int lane = thread_position_in_threadgroup.x;
int token = thread_position_in_grid.y;
if (lane < 8) {
    int slot = token * 8 + lane;
    sources[row * 8 + lane] = restore[slot];
    route_weights[row * 8 + lane] = weights[slot];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int column = thread_position_in_grid.x;
int slot = row * 8;
int source = sources[slot];
volatile float product = float(experts[source * H + column]) * route_weights[slot];
float total = product;
for (int i = 1; i < 8; ++i) {
    ++slot;
    source = sources[slot];
    volatile float next = float(experts[source * H + column]) * route_weights[slot];
    total = next + total;
}
out[token * H + column] = bfloat(total);
"#;

pub(super) const Q4_BATCH_COMMON: &str = r#"
#pragma METAL fp math_mode(safe)
// Quantized expert tiles adapted from MLX-LM PR #2044 (MIT).
// Copyright © 2026 Apple Inc.
template <typename T>
inline float q4_batch_load_x32(const device T* xp, thread float* xs) {
    float sum = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        float scale = 1.0f;
        for (uint i = 0; i < 8; ++i) {
            float value = float(xp[j * 8 + i]);
            sum += value;
            xs[j * 8 + i] = value * scale;
            scale *= 0.0625f;
        }
    }
    return sum;
}
inline float q4_batch_dot32(thread const float* xs, uint4 w) {
    float acc = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        uint word = w[j];
        for (uint i = 0; i < 8; ++i) {
            acc += xs[j * 8 + i] * float(word & (0xFu << (4 * i)));
        }
    }
    return acc;
}
inline void q4_batch_dot2_32(
    thread const float* xa,
    thread const float* xb,
    uint4 w,
    thread float& da,
    thread float& db
) {
    float a = 0.0f;
    float b = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        uint word = w[j];
        for (uint i = 0; i < 8; ++i) {
            float q = float(word & (0xFu << (4 * i)));
            a += xa[j * 8 + i] * q;
            b += xb[j * 8 + i] * q;
        }
    }
    da += a;
    db += b;
}
inline bfloat2 q4_batch_ar_qo2(uint packed, uint step) {
    return as_type<bfloat2>(
        ((packed >> (4 * step)) & 0x000F000Fu) | 0x43004300u);
}
inline float2 q4_batch_colsum(
    bfloat4 a0,
    bfloat4 a1,
    bfloat4 b0,
    bfloat4 b1
) {
    float2 value = float2(0.0f);
    for (uint i = 0; i < 4; ++i) {
        value.x += float(a0[i]) + float(a1[i]);
        value.y += float(b0[i]) + float(b1[i]);
    }
    value += simd_shuffle_xor(value, 2);
    value += simd_shuffle_xor(value, 4);
    value += simd_shuffle_xor(value, 16);
    return value;
}
inline bfloat q4_batch_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
"#;

pub(super) const Q4_BATCH_GATE_UP: &str = r#"
constexpr uint SGK = 8;
constexpr uint RS = 1;
constexpr uint GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint ks = simdgroup_index_in_threadgroup;
const uint row0 = threadgroup_position_in_grid.x * 8;
const uint tile = threadgroup_position_in_grid.y;
int expert = 0;
int y_row = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int group = e + lane;
    int start = M;
    int end = M;
    if (group < E) {
        start = offsets[group];
        end = group + 1 < E ? offsets[group + 1] : M;
    }
    int count = (end - start + 7) / 8;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(count);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        expert = e + owner;
        y_row = simd_shuffle(start, owner) +
            (int(tile) - simd_shuffle(tiles_through - count, owner)) * 8;
        rows = short(min(8, simd_shuffle(end, owner) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0 || row0 >= N) return;
threadgroup float red[SGK * 128];
const uint n = uint(rows);
const uint rw0 = row0 + ks * RS;
if (n == 2) {
    constexpr uint NWs = K / 8;
    constexpr uint NGs = K / GS;
    const uint sa = y_row;
    const uint sb = y_row + 1;
    const device bfloat* xra = x + sa * K;
    const device bfloat* xrb = x + sb * K;
    float ga[RS] = {0.0f};
    float gb_[RS] = {0.0f};
    float ua[RS] = {0.0f};
    float ub_[RS] = {0.0f};
    float xs[32];
    float xt[32];
    for (uint c = lane; c < NWs / 4; c += 32) {
        float xsa = q4_batch_load_x32(xra + c * 32, xs);
        float xsb = q4_batch_load_x32(xrb + c * 32, xt);
        uint group = (c * 32) / GS;
        for (uint r = 0; r < RS; ++r) {
            size_t q = size_t(expert) * N + rw0 + r;
            float dga = 0.0f;
            float dgb = 0.0f;
            float dua = 0.0f;
            float dub = 0.0f;
            q4_batch_dot2_32(xs, xt, ((const device uint4*)(gate_w + q * NWs))[c], dga, dgb);
            q4_batch_dot2_32(xs, xt, ((const device uint4*)(up_w + q * NWs))[c], dua, dub);
            float sg = float(gate_scales[q * NGs + group]);
            float bg = float(gate_biases[q * NGs + group]);
            float su = float(up_scales[q * NGs + group]);
            float bu = float(up_biases[q * NGs + group]);
            ga[r] += sg * dga + bg * xsa;
            gb_[r] += sg * dgb + bg * xsb;
            ua[r] += su * dua + bu * xsa;
            ub_[r] += su * dub + bu * xsb;
        }
    }
    for (uint r = 0; r < RS; ++r) {
        float g = simd_sum(ga[r]);
        float u = simd_sum(ua[r]);
        float g2 = simd_sum(gb_[r]);
        float u2 = simd_sum(ub_[r]);
        if (lane == 0) {
            hidden[sa * N + rw0 + r] = q4_batch_swiglu(g, u);
            hidden[sb * N + rw0 + r] = q4_batch_swiglu(g2, u2);
        }
    }
    return;
}
if (n == 1) {
    constexpr uint NWs = K / 8;
    constexpr uint NGs = K / GS;
    const uint slot = y_row;
    const device bfloat* xr = x + slot * K;
    float ag[RS] = {0.0f};
    float au[RS] = {0.0f};
    float xs[32];
    for (uint c = lane; c < NWs / 4; c += 32) {
        float xsum = q4_batch_load_x32(xr + c * 32, xs);
        uint group = (c * 32) / GS;
        for (uint r = 0; r < RS; ++r) {
            size_t q = size_t(expert) * N + rw0 + r;
            float dg = q4_batch_dot32(xs, ((const device uint4*)(gate_w + q * NWs))[c]);
            float du = q4_batch_dot32(xs, ((const device uint4*)(up_w + q * NWs))[c]);
            ag[r] += float(gate_scales[q * NGs + group]) * dg +
                float(gate_biases[q * NGs + group]) * xsum;
            au[r] += float(up_scales[q * NGs + group]) * du +
                float(up_biases[q * NGs + group]) * xsum;
        }
    }
    for (uint r = 0; r < RS; ++r) {
        float g = simd_sum(ag[r]);
        float u = simd_sum(au[r]);
        if (lane == 0) hidden[slot * N + rw0 + r] = q4_batch_swiglu(g, u);
    }
    return;
}

const uint qid = lane / 4;
const uint fm = (qid & 4) + ((lane / 2) % 4);
const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
const uint s0 = y_row + min(fn, n - 1);
const uint s1 = y_row + min(fn + 1, n - 1);
const size_t rr = size_t(expert) * N + row0 + fm;
constexpr uint NW = K / 8;
constexpr uint NB = K / 64;
const device bfloat* xa = x + s0 * K + fm * 8;
const device bfloat* xb = x + s1 * K + fm * 8;
const device uint2* g2 = (const device uint2*)(gate_w + rr * NW) + fn / 2;
const device uint2* u2 = (const device uint2*)(up_w + rr * NW) + fn / 2;
simdgroup_matrix<float, 8, 8> cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> pg;
simdgroup_matrix<float, 8, 8> pu;
simdgroup_matrix<bfloat, 8, 8> ag;
simdgroup_matrix<bfloat, 8, 8> au;
simdgroup_matrix<bfloat, 8, 8> b;
for (uint group = ks; group < NB; group += SGK) {
    uint2 wg = g2[group * 4];
    uint2 wu = u2[group * 4];
    uint pg_[2] = {
        (wg.x & 0xFFFFu) | (wg.y << 16),
        (wg.x >> 16) | (wg.y & 0xFFFF0000u),
    };
    uint pu_[2] = {
        (wu.x & 0xFFFFu) | (wu.y << 16),
        (wu.x >> 16) | (wu.y & 0xFFFF0000u),
    };
    bfloat4 a0 = ((const device bfloat4*)(xa + group * 64))[0];
    bfloat4 a1 = ((const device bfloat4*)(xa + group * 64))[1];
    bfloat4 b0 = ((const device bfloat4*)(xb + group * 64))[0];
    bfloat4 b1 = ((const device bfloat4*)(xb + group * 64))[1];
    for (uint step = 0; step < 8; ++step) {
        bfloat2 vg = q4_batch_ar_qo2(pg_[step / 4], step % 4);
        ag.thread_elements()[0] = vg.x;
        ag.thread_elements()[1] = vg.y;
        bfloat2 vu = q4_batch_ar_qo2(pu_[step / 4], step % 4);
        au.thread_elements()[0] = vu.x;
        au.thread_elements()[1] = vu.y;
        b.thread_elements()[0] = step < 4 ? a0[step] : a1[step - 4];
        b.thread_elements()[1] = step < 4 ? b0[step] : b1[step - 4];
        if (step == 0) {
            simdgroup_multiply(pg, ag, b);
            simdgroup_multiply(pu, au, b);
        } else {
            simdgroup_multiply_accumulate(pg, ag, b, pg);
            simdgroup_multiply_accumulate(pu, au, b, pu);
        }
    }
    float2 sx = q4_batch_colsum(a0, a1, b0, b1);
    uint scale_group = rr * NB + group;
    float sg = float(gate_scales[scale_group]);
    float su = float(up_scales[scale_group]);
    float bg = float(gate_biases[scale_group]) - 128.0f * sg;
    float bu = float(up_biases[scale_group]) - 128.0f * su;
    for (uint i = 0; i < 2; ++i) {
        cg.thread_elements()[i] = fma(
            sg, pg.thread_elements()[i], fma(bg, sx[i], cg.thread_elements()[i]));
        cu.thread_elements()[i] = fma(
            su, pu.thread_elements()[i], fma(bu, sx[i], cu.thread_elements()[i]));
    }
}
for (uint i = 0; i < 2; ++i) {
    red[ks * 128 + lane * 2 + i] = cg.thread_elements()[i];
    red[ks * 128 + 64 + lane * 2 + i] = cu.thread_elements()[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ks != 0) return;
for (uint i = 0; i < 2; ++i) {
    float gate = 0.0f;
    float up = 0.0f;
    for (uint j = 0; j < SGK; ++j) {
        gate += red[j * 128 + lane * 2 + i];
        up += red[j * 128 + 64 + lane * 2 + i];
    }
    if (fn + i < n) {
        uint slot = i ? s1 : s0;
        hidden[slot * N + row0 + fm] = q4_batch_swiglu(gate, up);
    }
}
"#;

pub(super) const Q4_BATCH_DOWN: &str = r#"
constexpr uint SGK = 1;
constexpr uint RS = 8;
constexpr uint LPR = 8;
constexpr uint GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint ks = simdgroup_index_in_threadgroup;
const uint row0 = threadgroup_position_in_grid.x * 8;
const uint tile = threadgroup_position_in_grid.y;
int expert = 0;
int y_row = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int group = e + lane;
    int start = M;
    int end = M;
    if (group < E) {
        start = offsets[group];
        end = group + 1 < E ? offsets[group + 1] : M;
    }
    int count = (end - start + 7) / 8;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(count);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        expert = e + owner;
        y_row = simd_shuffle(start, owner) +
            (int(tile) - simd_shuffle(tiles_through - count, owner)) * 8;
        rows = short(min(8, simd_shuffle(end, owner) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0 || row0 >= N) return;
threadgroup float red[SGK * 128];
const uint n = uint(rows);
const uint rw0 = row0 + ks * RS;
if (n == 2) {
    constexpr uint NWs = K / 8;
    constexpr uint NGs = K / GS;
    constexpr uint RR = RS * LPR / 32;
    const uint sa = y_row;
    const uint sb = y_row + 1;
    const uint sub = lane % LPR;
    const uint rg = rw0 + (lane / LPR) * RR;
    float aa[RR] = {0.0f};
    float ab[RR] = {0.0f};
    float hs[32];
    float ht[32];
    for (uint c = sub; c < NWs / 4; c += LPR) {
        float hsa = q4_batch_load_x32(hidden + sa * K + c * 32, hs);
        float hsb = q4_batch_load_x32(hidden + sb * K + c * 32, ht);
        uint group = (c * 32) / GS;
        for (uint r = 0; r < RR; ++r) {
            size_t q = size_t(expert) * N + rg + r;
            float da = 0.0f;
            float db_ = 0.0f;
            q4_batch_dot2_32(hs, ht, ((const device uint4*)(w + q * NWs))[c], da, db_);
            float scale = float(scales[q * NGs + group]);
            float bias = float(biases[q * NGs + group]);
            aa[r] += scale * da + bias * hsa;
            ab[r] += scale * db_ + bias * hsb;
        }
    }
    for (uint r = 0; r < RR; ++r) {
        float a = aa[r];
        float b = ab[r];
        for (uint offset = LPR / 2; offset > 0; offset >>= 1) {
            a += simd_shuffle_xor(a, offset);
            b += simd_shuffle_xor(b, offset);
        }
        if (sub == 0) {
            out[sa * N + rg + r] = bfloat(a);
            out[sb * N + rg + r] = bfloat(b);
        }
    }
    return;
}
if (n == 1) {
    constexpr uint NWs = K / 8;
    constexpr uint NGs = K / GS;
    constexpr uint RR = RS * LPR / 32;
    const uint slot = y_row;
    const uint sub = lane % LPR;
    const uint rg = rw0 + (lane / LPR) * RR;
    float acc[RR] = {0.0f};
    float hs[32];
    for (uint c = sub; c < NWs / 4; c += LPR) {
        float hsum = q4_batch_load_x32(hidden + slot * K + c * 32, hs);
        uint group = (c * 32) / GS;
        for (uint r = 0; r < RR; ++r) {
            size_t q = size_t(expert) * N + rg + r;
            float value = q4_batch_dot32(hs, ((const device uint4*)(w + q * NWs))[c]);
            acc[r] += float(scales[q * NGs + group]) * value +
                float(biases[q * NGs + group]) * hsum;
        }
    }
    for (uint r = 0; r < RR; ++r) {
        float value = acc[r];
        for (uint offset = LPR / 2; offset > 0; offset >>= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (sub == 0) out[slot * N + rg + r] = bfloat(value);
    }
    return;
}

const uint qid = lane / 4;
const uint fm = (qid & 4) + ((lane / 2) % 4);
const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
const uint s0 = y_row + min(fn, n - 1);
const uint s1 = y_row + min(fn + 1, n - 1);
const size_t rr = size_t(expert) * N + row0 + fm;
constexpr uint NW = K / 8;
constexpr uint NB = K / 64;
const device bfloat* ha = hidden + s0 * K + fm * 8;
const device bfloat* hb = hidden + s1 * K + fm * 8;
const device uint2* d2 = (const device uint2*)(w + rr * NW) + fn / 2;
simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
simdgroup_matrix<float, 8, 8> p;
simdgroup_matrix<bfloat, 8, 8> a;
simdgroup_matrix<bfloat, 8, 8> b;
for (uint group = ks; group < NB; group += SGK) {
    uint2 weight = d2[group * 4];
    uint packed[2] = {
        (weight.x & 0xFFFFu) | (weight.y << 16),
        (weight.x >> 16) | (weight.y & 0xFFFF0000u),
    };
    bfloat4 a0 = ((const device bfloat4*)(ha + group * 64))[0];
    bfloat4 a1 = ((const device bfloat4*)(ha + group * 64))[1];
    bfloat4 b0 = ((const device bfloat4*)(hb + group * 64))[0];
    bfloat4 b1 = ((const device bfloat4*)(hb + group * 64))[1];
    for (uint step = 0; step < 8; ++step) {
        bfloat2 value = q4_batch_ar_qo2(packed[step / 4], step % 4);
        a.thread_elements()[0] = value.x;
        a.thread_elements()[1] = value.y;
        b.thread_elements()[0] = step < 4 ? a0[step] : a1[step - 4];
        b.thread_elements()[1] = step < 4 ? b0[step] : b1[step - 4];
        if (step == 0) simdgroup_multiply(p, a, b);
        else simdgroup_multiply_accumulate(p, a, b, p);
    }
    float2 sx = q4_batch_colsum(a0, a1, b0, b1);
    uint scale_group = rr * NB + group;
    float scale = float(scales[scale_group]);
    float bias = float(biases[scale_group]) - 128.0f * scale;
    for (uint i = 0; i < 2; ++i) {
        c.thread_elements()[i] = fma(
            scale, p.thread_elements()[i], fma(bias, sx[i], c.thread_elements()[i]));
    }
}
for (uint i = 0; i < 2; ++i) {
    red[ks * 128 + lane * 2 + i] = c.thread_elements()[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ks != 0) return;
for (uint i = 0; i < 2; ++i) {
    float value = 0.0f;
    for (uint j = 0; j < SGK; ++j) value += red[j * 128 + lane * 2 + i];
    if (fn + i < n) {
        uint slot = i ? s1 : s0;
        out[slot * N + row0 + fm] = bfloat(value);
    }
}
"#;
