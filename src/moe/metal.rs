// Metal sources for the grouped MoE bindings in the parent module.

pub(super) const ROUTER_LOGITS_HEADER: &str = r#"#pragma METAL fp math_mode(safe)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline short2 giga_router_frag_coord(uint lane) {
    const ushort qid = ushort(lane / 4u);
    const short fm = short((qid & 4u) + ((lane / 2u) % 4u));
    const short fn = short((qid & 2u) * 2u + (lane % 2u) * 2u);
    return short2(fn, fm);
}

inline void giga_router_mma_accum(
    thread metal::vec<float, 2>& acc,
    const thread metal::vec<float, 2>& a,
    const thread metal::vec<float, 2>& b
) {
    metal::simdgroup_matrix<float, 8, 8> a_mat;
    metal::simdgroup_matrix<float, 8, 8> b_mat;
    metal::simdgroup_matrix<float, 8, 8> c_mat;
    metal::simdgroup_matrix<float, 8, 8> d_mat;
    reinterpret_cast<thread metal::vec<float, 2>&>(a_mat.thread_elements()) = a;
    reinterpret_cast<thread metal::vec<float, 2>&>(b_mat.thread_elements()) = b;
    reinterpret_cast<thread metal::vec<float, 2>&>(c_mat.thread_elements()) = acc;
    metal::simdgroup_multiply_accumulate(d_mat, a_mat, b_mat, c_mat);
    acc = reinterpret_cast<thread metal::vec<float, 2>&>(d_mat.thread_elements());
}

"#;

pub(super) const ROUTER_LOGITS: &str = r#"const int n_tile = int(threadgroup_position_in_grid.x);
const int m_tile = int(threadgroup_position_in_grid.y);
const int tokens = int(x_shape[0]);
const int inputs = int(x_shape[1]);
const int outputs = int(weight_shape[0]);
const int tid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float As[64 * 20];
threadgroup float Bs[64 * 20];
const int load_row = tid / 2;
const int load_half = tid % 2;
const int m0 = m_tile * 64;
const int n0 = n_tile * 64;
const short2 coord = giga_router_frag_coord(uint(lane));
const int fm = int(coord.y);
const int fn = int(coord.x);
const int tm = 8 * (sg / 2);
const int tn = 8 * (sg % 2);
using frag_t = metal::vec<float, 2>;
thread frag_t acc[16];
for (int i = 0; i < 16; ++i) {
    acc[i] = frag_t(0.0f);
}
const int k_tiles = inputs / 16;
for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    const int k0 = k_tile * 16;
    const int k_load = k0 + load_half * 8;
    const int x_row = m0 + load_row;
    if (x_row < tokens) {
        const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(
            x + size_t(x_row) * size_t(inputs) + size_t(k_load));
        threadgroup float4* a4 = reinterpret_cast<threadgroup float4*>(
            As + load_row * 20 + load_half * 8);
        a4[0] = float4(x4[0]);
        a4[1] = float4(x4[1]);
    } else {
        threadgroup float4* a4 = reinterpret_cast<threadgroup float4*>(
            As + load_row * 20 + load_half * 8);
        a4[0] = float4(0.0f);
        a4[1] = float4(0.0f);
    }
    const int w_row = n0 + load_row;
    if (w_row < outputs) {
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(
            weight + size_t(w_row) * size_t(inputs) + size_t(k_load));
        threadgroup float4* b4 = reinterpret_cast<threadgroup float4*>(
            Bs + load_row * 20 + load_half * 8);
        b4[0] = float4(w4[0]);
        b4[1] = float4(w4[1]);
    } else {
        threadgroup float4* b4 = reinterpret_cast<threadgroup float4*>(
            Bs + load_row * 20 + load_half * 8);
        b4[0] = float4(0.0f);
        b4[1] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kh = 0; kh < 2; ++kh) {
        const int kb = kh * 8;
        frag_t afrag[4];
        frag_t bfrag[4];
        for (int i = 0; i < 4; ++i) {
            const int row = tm + fm + i * 16;
            afrag[i] = frag_t(As[row * 20 + kb + fn], As[row * 20 + kb + fn + 1]);
        }
        for (int j = 0; j < 4; ++j) {
            const int nrow = tn + fn + j * 16;
            bfrag[j] = frag_t(Bs[nrow * 20 + kb + fm], Bs[(nrow + 1) * 20 + kb + fm]);
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                giga_router_mma_accum(acc[i * 4 + j], afrag[i], bfrag[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int i = 0; i < 4; ++i) {
    const int row_local = tm + fm + i * 16;
    const int global_row = m0 + row_local;
    if (global_row >= tokens) continue;
    for (int j = 0; j < 4; ++j) {
        const int col_base = n0 + tn + fn + j * 16;
        for (int e = 0; e < 2; ++e) {
            const int global_col = col_base + e;
            if (global_col < outputs) {
                out[size_t(global_row) * size_t(outputs) + size_t(global_col)] = acc[i * 4 + j][e];
            }
        }
    }
}
"#;

pub(super) const OFFSET_PAIR_Q6: &str = include_str!("offset_pair.metal");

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

pub(super) fn route_select_source(experts: usize, official: bool) -> String {
    route_select_generated(experts, official, false)
}

pub(super) fn route_select_batch_source(experts: usize, official: bool) -> String {
    route_select_generated(experts, official, true)
}

fn route_select_generated(experts: usize, official: bool, batched: bool) -> String {
    use std::fmt::Write as _;

    let per_lane = experts.div_ceil(32);
    let mut source = String::new();
    source.push_str("#pragma METAL fp math_mode(safe)\n");
    source.push_str("uint lane = thread_index_in_simdgroup;\n");
    if batched {
        source.push_str("uint row = threadgroup_position_in_grid.x;\n");
        let _ = writeln!(source, "size_t expert_base = size_t(row) * {experts};");
        source.push_str("size_t id_base = size_t(row) * 8;\n");
    }
    let _ = writeln!(source, "constexpr int PER_LANE = {per_lane};");
    let _ = writeln!(source, "threadgroup float local_scores[{experts}];");
    source.push_str("uint keys[PER_LANE];\nuint local_ids[PER_LANE];\n");
    for j in 0..per_lane {
        let offset = 32 * j;
        if experts >= offset + 32 {
            if batched {
                let _ = writeln!(
                    source,
                    "int expert_{j} = int(lane) + {offset}; size_t index_{j} = expert_base + size_t(expert_{j}); float x_{j} = logits[index_{j}]; float b_{j} = bias[expert_{j}];"
                );
            } else {
                let _ = writeln!(
                    source,
                    "int expert_{j} = int(lane) + {offset}; float x_{j} = logits[expert_{j}]; float b_{j} = bias[expert_{j}];"
                );
            }
        } else if batched {
            let _ = writeln!(
                source,
                "int expert_{j} = int(lane) + {offset}; float x_{j} = 0.0f; float b_{j} = 0.0f; if (expert_{j} < {experts}) {{ size_t index_{j} = expert_base + size_t(expert_{j}); x_{j} = logits[index_{j}]; b_{j} = bias[expert_{j}]; }}"
            );
        } else {
            let _ = writeln!(
                source,
                "int expert_{j} = int(lane) + {offset}; float x_{j} = 0.0f; float b_{j} = 0.0f; if (expert_{j} < {experts}) {{ x_{j} = logits[expert_{j}]; b_{j} = bias[expert_{j}]; }}"
            );
        }
    }
    for j in 0..per_lane {
        let offset = 32 * j;
        let full_lane = experts >= offset + 32;
        source.push_str("{\n");
        if !full_lane {
            let _ = writeln!(source, "if (expert_{j} < {experts}) {{");
        }
        let _ = writeln!(source, "float x = x_{j};");
        source.push_str("float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));\n");
        source.push_str("float score = (x < 0.0f) ? y : 1.0f - y;\n");
        if batched {
            let _ = writeln!(source, "scores[expert_base + size_t(expert_{j})] = score;");
        } else {
            let _ = writeln!(source, "scores[expert_{j}] = score;");
        }
        let _ = writeln!(source, "local_scores[expert_{j}] = score;");
        let _ = writeln!(source, "float c = score + b_{j};");
        source.push_str("uint raw_bits = as_type<uint>(c);\n");
        source.push_str("uint abs_bits = raw_bits & 0x7fffffffu;\n");
        source.push_str("uint key = 0u;\n");
        source.push_str("if (abs_bits <= 0x7f800000u) {\n");
        source.push_str("if (abs_bits == 0u) raw_bits = 0u;\n");
        source.push_str(
            "key = (raw_bits & 0x80000000u) != 0u ? ~raw_bits : (raw_bits | 0x80000000u);\n",
        );
        source.push_str("}\n");
        let _ = writeln!(source, "keys[{j}] = key;");
        let _ = writeln!(source, "local_ids[{j}] = uint(expert_{j});");
        if !full_lane {
            let _ = writeln!(
                source,
                "}} else {{ keys[{j}] = 0u; local_ids[{j}] = 0xffffffffu; }}"
            );
        }
        source.push_str("}\n");
    }
    for phase in 0..per_lane {
        for j in (phase % 2..per_lane - 1).step_by(2) {
            let n = j + 1;
            let _ = writeln!(
                source,
                "{{ uint k0 = keys[{j}], k1 = keys[{n}], i0 = local_ids[{j}], i1 = local_ids[{n}]; bool better = k1 > k0 || (k1 == k0 && i1 < i0); keys[{j}] = better ? k1 : k0; keys[{n}] = better ? k0 : k1; local_ids[{j}] = better ? i1 : i0; local_ids[{n}] = better ? i0 : i1; }}"
            );
        }
    }
    source.push_str("uint my_id = 0;\n");
    for k in 0..8 {
        source.push_str("{\n");
        source.push_str("uint head_key = keys[0];\nuint head_id = local_ids[0];\n");
        source.push_str("uint max_key = simd_max(head_key);\nuint candidate = head_key == max_key ? head_id : 0xffffffffu;\nuint best_id = simd_min(candidate);\n");
        source.push_str("bool won = best_id != 0xffffffffu && head_id == best_id;\n");
        for j in 0..per_lane - 1 {
            let n = j + 1;
            let _ = writeln!(
                source,
                "keys[{j}] = won ? keys[{n}] : keys[{j}]; local_ids[{j}] = won ? local_ids[{n}] : local_ids[{j}];"
            );
        }
        let last = per_lane - 1;
        let _ = writeln!(source, "keys[{last}] = won ? 0u : keys[{last}];");
        let _ = writeln!(
            source,
            "local_ids[{last}] = won ? 0xffffffffu : local_ids[{last}];"
        );
        let _ = writeln!(source, "if (lane == {k}u) my_id = best_id;");
        source.push_str("}\n");
    }
    source.push_str("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    source.push_str("float my_score = lane < 8u ? local_scores[my_id] : 0.0f;\n");
    for k in 0..8 {
        let _ = writeln!(source, "float s{k} = simd_broadcast(my_score, {k});");
    }
    if batched {
        source.push_str("float denominator = 0.0f;\n");
        for k in 0..8 {
            let _ = writeln!(source, "denominator = denominator + s{k};");
        }
    } else {
        source.push_str("float subtotal = 0.0f;\n");
        source.push_str("if (lane == 0u) {\n");
        for k in 0..4 {
            let _ = writeln!(source, "subtotal = s{k} + subtotal;");
        }
        source.push_str("} else if (lane == 1u) {\n");
        for k in 4..8 {
            let _ = writeln!(source, "subtotal = s{k} + subtotal;");
        }
        source.push_str("}\n");
        source.push_str("float denominator = simd_broadcast(simd_sum(subtotal), 0);\n");
    }
    if batched {
        source.push_str("if (lane < 8u) {\nids[id_base + lane] = my_id;\n");
    } else {
        source.push_str("if (lane < 8u) {\nids[lane] = my_id;\n");
    }
    if official {
        if batched {
            source.push_str(
                "weights[id_base + lane] = (my_score / (denominator + 1e-20f)) * 2.5f;\n",
            );
        } else {
            source.push_str("weights[lane] = (my_score / (denominator + 1e-20f)) * 2.5f;\n");
        }
    } else if batched {
        source.push_str("weights[id_base + lane] = (my_score * 2.5f) / denominator;\n");
    } else {
        source.push_str("weights[lane] = (my_score * 2.5f) / denominator;\n");
    }
    source.push_str("}\n");
    source
}

pub(super) const ROUTER_GEMV: &str = r#"
#pragma METAL fp math_mode(safe)
// Replicates MLX gemv_float32_bm4_bn1_sm1_sn32_tm4_tn4 for [192, 2560],
// reading the BF16 weight and input directly since BF16->FP32 is exact.
const uint lane = thread_index_in_simdgroup;
const int out_row = int(threadgroup_position_in_grid.x);
float result = 0.0f;
int bn = int(lane) * 4;
#pragma clang loop unroll(full)
for (int i = 0; i < 20; ++i) {
    const bfloat4 vv = *(const device bfloat4*)(vector + bn);
    const bfloat4 wv = *(const device bfloat4*)(weight + out_row * 2560 + bn);
    const float v0 = float(vv[0]);
    const float v1 = float(vv[1]);
    const float v2 = float(vv[2]);
    const float v3 = float(vv[3]);
    result += float(wv[0]) * v0;
    result += float(wv[1]) * v1;
    result += float(wv[2]) * v2;
    result += float(wv[3]) * v3;
    bn += 128;
}
for (int s = 16; s >= 1; s >>= 1) {
    result += simd_shuffle_down(result, ushort(s));
}
if (lane == 0u) {
    logits[out_row] = result;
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

pub(super) const M1_GATE_UP_Q4_FAST: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fused Q4 M=1 gate/up/SwiGLU replicating MLX affine_gather_qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = int(threadgroup_position_in_grid.y);
const int blocks_per_slot = N / (2 * RPS);
const int slot = block / blocks_per_slot;
const int out_row = (block % blocks_per_slot) * (2 * RPS) + int(simd) * RPS;
const size_t expert = ids[slot];
const device uint8_t* gate_w = (const device uint8_t*)w_gate +
    (expert * N + out_row) * (K / 2) + int(lane) * 8;
const device uint8_t* up_w = (const device uint8_t*)w_up +
    (expert * N + out_row) * (K / 2) + int(lane) * 8;
const device bfloat* gate_s = s_gate +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* gate_b = b_gate +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* up_s = s_up +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* up_b = b_up +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* xthread = x + int(lane) * 16;
float gate_result[RPS];
float up_result[RPS];
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = 0.0f;
    up_result[row] = 0.0f;
}
for (int k = 0; k < K; k += 512) {
    float xv[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; i += 4) {
        sum += xthread[i] + xthread[i + 1] + xthread[i + 2] + xthread[i + 3];
        xv[i] = xthread[i];
        xv[i + 1] = xthread[i + 1] / 16.0f;
        xv[i + 2] = xthread[i + 2] / 256.0f;
        xv[i + 3] = xthread[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* gw =
            (const device uint16_t*)(gate_w + row * (K / 2));
        const device uint16_t* uw =
            (const device uint16_t*)(up_w + row * (K / 2));
        float ga = 0.0f;
        float ua = 0.0f;
        for (int i = 0; i < 4; ++i) {
            ga += (xv[4 * i] * (gw[i] & 0x000f) +
                xv[4 * i + 1] * (gw[i] & 0x00f0) +
                xv[4 * i + 2] * (gw[i] & 0x0f00) +
                xv[4 * i + 3] * (gw[i] & 0xf000));
            ua += (xv[4 * i] * (uw[i] & 0x000f) +
                xv[4 * i + 1] * (uw[i] & 0x00f0) +
                xv[4 * i + 2] * (uw[i] & 0x0f00) +
                xv[4 * i + 3] * (uw[i] & 0xf000));
        }
        const float gs = float(gate_s[row * (K / GS)]);
        const float gb = float(gate_b[row * (K / GS)]);
        const float us = float(up_s[row * (K / GS)]);
        const float ub = float(up_b[row * (K / GS)]);
        gate_result[row] += gs * ga + sum * gb;
        up_result[row] += us * ua + sum * ub;
    }
    gate_w += 256;
    up_w += 256;
    gate_s += 8;
    gate_b += 8;
    up_s += 8;
    up_b += 8;
    xthread += 512;
}
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = simd_sum(gate_result[row]);
    up_result[row] = simd_sum(up_result[row]);
}
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        bfloat gate = bfloat(gate_result[row]);
        bfloat up = bfloat(up_result[row]);
        gate = metal::min(gate, bfloat(10.0f));
        up = metal::max(metal::min(up, bfloat(10.0f)), bfloat(-10.0f));
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        hidden[slot * N + out_row + row] = silu * up;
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
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        hidden[slot * N + out_row + row] = silu * up;
    }
}
"#;

pub(super) const Q4_DOWN_K768: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q4 affine down QMV replicating MLX generic qmv arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int slot = int(threadgroup_position_in_grid.y);
const int out_row = tile * (RPS * NSG) + int(simd) * RPS;
const size_t expert = ids[slot];
const device uint8_t* weight = (const device uint8_t*)w +
    (expert * N + out_row) * (K / 2) + int(lane) * 4;
const device bfloat* scale_ptr = scales +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = biases +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* xrow = x + size_t(slot) * K + int(lane) * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; i += 4) {
        sum += tx[i] + tx[i + 1] + tx[i + 2] + tx[i + 3];
        xv[i] = tx[i];
        xv[i + 1] = tx[i + 1] / 16.0f;
        xv[i + 2] = tx[i + 2] / 256.0f;
        xv[i + 3] = tx[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* packed = (const device uint16_t*)(
            weight + row * (K / 2) + block * 128);
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            accum += (xv[4 * i] * (packed[i] & 0x000f) +
                xv[4 * i + 1] * (packed[i] & 0x00f0) +
                xv[4 * i + 2] * (packed[i] & 0x0f00) +
                xv[4 * i + 3] * (packed[i] & 0xf000));
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        out[slot * N + out_row + row] = bfloat(result[row]);
    }
}
"#;

pub(super) const Q8_DOWN_K768: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q8 affine down QMV replicating MLX qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int slot = int(threadgroup_position_in_grid.y);
const int out_row = tile * (RPS * NSG) + int(simd) * RPS;
const size_t expert = ids[slot];
const device uint8_t* weight = (const device uint8_t*)w +
    (expert * N + out_row) * K + int(lane) * 8;
const device bfloat* scale_ptr = scales +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = biases +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* xrow = x + size_t(slot) * K + int(lane) * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += tx[i];
        xv[i] = tx[i];
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* weights = weight + row * K + block * 256;
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            accum += xv[i] * weights[i];
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        out[slot * N + out_row + row] = bfloat(result[row]);
    }
}
"#;

pub(super) const SHARED_Q4_GATE_UP: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q4 shared-expert gate/up/SwiGLU replicating MLX qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int out_row =
    int(threadgroup_position_in_grid.y) * (2 * RPS) + int(simd) * RPS;
const device uint8_t* gate_w = (const device uint8_t*)w_gate +
    out_row * (K / 2) + int(lane) * 8;
const device uint8_t* up_w = (const device uint8_t*)w_up +
    out_row * (K / 2) + int(lane) * 8;
const device bfloat* gate_s = s_gate + out_row * (K / GS) + int(lane) / 4;
const device bfloat* gate_b = b_gate + out_row * (K / GS) + int(lane) / 4;
const device bfloat* up_s = s_up + out_row * (K / GS) + int(lane) / 4;
const device bfloat* up_b = b_up + out_row * (K / GS) + int(lane) / 4;
const device bfloat* xthread = x + int(lane) * 16;
float gate_result[RPS];
float up_result[RPS];
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = 0.0f;
    up_result[row] = 0.0f;
}
for (int k = 0; k < K; k += 512) {
    float xv[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; i += 4) {
        sum += xthread[i] + xthread[i + 1] + xthread[i + 2] + xthread[i + 3];
        xv[i] = xthread[i];
        xv[i + 1] = xthread[i + 1] / 16.0f;
        xv[i + 2] = xthread[i + 2] / 256.0f;
        xv[i + 3] = xthread[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* gw =
            (const device uint16_t*)(gate_w + row * (K / 2));
        const device uint16_t* uw =
            (const device uint16_t*)(up_w + row * (K / 2));
        float ga = 0.0f;
        float ua = 0.0f;
        for (int i = 0; i < 4; ++i) {
            ga += (xv[4 * i] * (gw[i] & 0x000f) +
                xv[4 * i + 1] * (gw[i] & 0x00f0) +
                xv[4 * i + 2] * (gw[i] & 0x0f00) +
                xv[4 * i + 3] * (gw[i] & 0xf000));
            ua += (xv[4 * i] * (uw[i] & 0x000f) +
                xv[4 * i + 1] * (uw[i] & 0x00f0) +
                xv[4 * i + 2] * (uw[i] & 0x0f00) +
                xv[4 * i + 3] * (uw[i] & 0xf000));
        }
        const float gs = float(gate_s[row * (K / GS)]);
        const float gb = float(gate_b[row * (K / GS)]);
        const float us = float(up_s[row * (K / GS)]);
        const float ub = float(up_b[row * (K / GS)]);
        gate_result[row] += gs * ga + sum * gb;
        up_result[row] += us * ua + sum * ub;
    }
    gate_w += 256;
    up_w += 256;
    gate_s += 8;
    gate_b += 8;
    up_s += 8;
    up_b += 8;
    xthread += 512;
}
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = simd_sum(gate_result[row]);
    up_result[row] = simd_sum(up_result[row]);
}
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        bfloat gate = bfloat(gate_result[row]);
        bfloat up = bfloat(up_result[row]);
        gate = metal::min(gate, bfloat(10.0f));
        up = metal::max(metal::min(up, bfloat(10.0f)), bfloat(-10.0f));
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        hidden[out_row + row] = silu * up;
    }
}
"#;

pub(super) const SHARED_Q4_DOWN_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q4 shared down QMV replicating MLX generic qmv arithmetic,
// followed by the exact sequential routed reduction and BF16 shared addition.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int out_row = tile * (RPS * NSG) + int(simd) * RPS;
const device uint8_t* weight = (const device uint8_t*)w +
    out_row * (K / 2) + int(lane) * 4;
const device bfloat* scale_ptr = scales +
    out_row * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = biases +
    out_row * (K / GS) + int(lane) / 8;
const device bfloat* xrow = hidden + int(lane) * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; i += 4) {
        sum += tx[i] + tx[i + 1] + tx[i + 2] + tx[i + 3];
        xv[i] = tx[i];
        xv[i + 1] = tx[i + 1] / 16.0f;
        xv[i + 2] = tx[i + 2] / 256.0f;
        xv[i + 3] = tx[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* packed = (const device uint16_t*)(
            weight + row * (K / 2) + block * 128);
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            accum += (xv[4 * i] * (packed[i] & 0x000f) +
                xv[4 * i + 1] * (packed[i] & 0x00f0) +
                xv[4 * i + 2] * (packed[i] & 0x0f00) +
                xv[4 * i + 3] * (packed[i] & 0xf000));
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        const int col = out_row + row;
        const bfloat shared = bfloat(result[row]);
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xr = float(experts[r * N + col]);
            const float wr = route_weights[r];
            const float product = xr * wr;
            acc += product;
        }
        const bfloat routed = bfloat(acc);
        out[col] = routed + shared;
    }
}
"#;

pub(super) const SHARED_Q8_GATE_UP: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q8 shared-expert gate/up/SwiGLU replicating MLX qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int out_row =
    int(threadgroup_position_in_grid.y) * (2 * RPS) + int(simd) * RPS;
const device uint8_t* gate_w = (const device uint8_t*)w_gate + out_row * K + lane * 8;
const device uint8_t* up_w = (const device uint8_t*)w_up + out_row * K + lane * 8;
const device bfloat* gate_s = s_gate + out_row * (K / GS) + lane / 8;
const device bfloat* gate_b = b_gate + out_row * (K / GS) + lane / 8;
const device bfloat* up_s = s_up + out_row * (K / GS) + lane / 8;
const device bfloat* up_b = b_up + out_row * (K / GS) + lane / 8;
x += lane * 8;
float result[2 * RPS];
for (int row = 0; row < 2 * RPS; ++row) result[row] = 0.0f;
for (int k = 0; k < K; k += 256) {
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += x[i];
        xv[i] = x[i];
    }
    for (int row = 0; row < 2 * RPS; ++row) {
        const bool is_gate = row < RPS;
        const int r = is_gate ? row : row - RPS;
        const device uint8_t* wl = (is_gate ? gate_w : up_w) + r * K;
        const float scale = float((is_gate ? gate_s : up_s)[r * (K / GS)]);
        const float bias = float((is_gate ? gate_b : up_b)[r * (K / GS)]);
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) accum += xv[i] * wl[i];
        result[row] += scale * accum + sum * bias;
    }
    gate_w += 256;
    up_w += 256;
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
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        hidden[out_row + row] = silu * up;
    }
}
"#;

pub(super) const SHARED_Q8_DOWN_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q8 shared down QMV replicating MLX qmv_fast arithmetic,
// followed by the exact sequential routed reduction and BF16 shared addition.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int out_row = tile * (RPS * NSG) + int(simd) * RPS;
const device uint8_t* weight = (const device uint8_t*)w + out_row * K + int(lane) * 8;
const device bfloat* scale_ptr = scales + out_row * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = biases + out_row * (K / GS) + int(lane) / 8;
const device bfloat* xrow = hidden + int(lane) * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += tx[i];
        xv[i] = tx[i];
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* wl = weight + row * K + block * 256;
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            accum += xv[i] * wl[i];
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        const int col = out_row + row;
        const bfloat shared = bfloat(result[row]);
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xr = float(experts[r * N + col]);
            const float wr = route_weights[r];
            const float product = xr * wr;
            acc += product;
        }
        const bfloat routed = bfloat(acc);
        out[col] = routed + shared;
    }
}
"#;

pub(super) const M2_GATE_UP_Q8: &str = r#"
#pragma METAL fp math_mode(safe)
// Q8 qmv_fast arithmetic adapted from oMLX v0.8.5 (Apache-2.0).
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = threadgroup_position_in_grid.y;
const int slot = block / (N / (2 * RPS));
const int token = slot / 8;
const int source_slot = slot % 8;
const int out_row = (block % (N / (2 * RPS))) * (2 * RPS) + simd * RPS;
const size_t expert = ids[slot];
int other_slot = -1;
if (token == 0) {
    for (int j = 0; j < 8; ++j) {
        if (ids[8 + j] == expert) other_slot = j;
    }
} else {
    for (int j = 0; j < 8; ++j) {
        if (ids[j] == expert) return;
    }
    other_slot = source_slot;
}
const bool active0 = token == 0;
const bool active1 = token == 1 || other_slot >= 0;
const int out_slots[2] = {source_slot, other_slot};
const device uint8_t* gate_w = (const device uint8_t*)w_gate +
    (expert * N + out_row) * K + lane * 8;
const device uint8_t* up_w = (const device uint8_t*)w_up +
    (expert * N + out_row) * K + lane * 8;
const device bfloat* gate_s = s_gate + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* gate_b = b_gate + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_s = s_up + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_b = b_up + (expert * N + out_row) * (K / GS) + lane / 8;
float result[2][2 * RPS];
for (int token = 0; token < 2; ++token)
    for (int row = 0; row < 2 * RPS; ++row) result[token][row] = 0.0f;
for (int k = 0; k < K; k += 256) {
    float xv[2][8];
    float sum[2] = {0.0f, 0.0f};
    for (int token = 0; token < 2; ++token) {
        if ((token == 0 ? active0 : active1)) {
            const device bfloat* tx = x + token * K + k + lane * 8;
            for (int i = 0; i < 8; ++i) {
                sum[token] += tx[i];
                xv[token][i] = tx[i];
            }
        }
    }
    for (int row = 0; row < 2 * RPS; ++row) {
        const bool is_gate = row < RPS;
        const int r = is_gate ? row : row - RPS;
        const device uint8_t* weights = (is_gate ? gate_w : up_w) + r * K;
        const float scale = float((is_gate ? gate_s : up_s)[r * (K / GS)]);
        const float bias = float((is_gate ? gate_b : up_b)[r * (K / GS)]);
        float accum[2] = {0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            if (active0) accum[0] += xv[0][i] * weights[i];
            if (active1) accum[1] += xv[1][i] * weights[i];
        }
        if (active0) result[0][row] += scale * accum[0] + sum[0] * bias;
        if (active1) result[1][row] += scale * accum[1] + sum[1] * bias;
    }
    gate_w += 256;
    up_w += 256;
    gate_s += 4;
    gate_b += 4;
    up_s += 4;
    up_b += 4;
}
for (int token = 0; token < 2; ++token)
    for (int row = 0; row < 2 * RPS; ++row)
        result[token][row] = simd_sum(result[token][row]);
if (lane == 0) {
    for (int token = 0; token < 2; ++token) {
        if (!(token == 0 ? active0 : active1)) continue;
        for (int row = 0; row < RPS; ++row) {
            bfloat gate = bfloat(result[token][row]);
            bfloat up = bfloat(result[token][row + RPS]);
            gate = metal::min(gate, bfloat(10.0f));
            up = metal::max(metal::min(up, bfloat(10.0f)), bfloat(-10.0f));
            const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
            const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
            const bfloat silu = gate * sigmoid;
            hidden[(token * 8 + out_slots[token]) * N + out_row + row] = silu * up;
        }
    }
}
"#;

pub(super) const M2_DOWN_Q8: &str = r#"
#pragma METAL fp math_mode(safe)
// Q8 qmv_fast arithmetic adapted from oMLX v0.8.5 (Apache-2.0).
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = threadgroup_position_in_grid.y;
const int slot = block / (N / (2 * RPS));
const int token = slot / 8;
const int source_slot = slot % 8;
const int out_row = (block % (N / (2 * RPS))) * (2 * RPS) + simd * RPS;
const size_t expert = ids[slot];
int other_slot = -1;
if (token == 0) {
    for (int j = 0; j < 8; ++j) {
        if (ids[8 + j] == expert) other_slot = j;
    }
} else {
    for (int j = 0; j < 8; ++j) {
        if (ids[j] == expert) return;
    }
    other_slot = source_slot;
}
const bool active0 = token == 0;
const bool active1 = token == 1 || other_slot >= 0;
const int out_slots[2] = {source_slot, other_slot};
const device uint8_t* weight = (const device uint8_t*)w +
    (expert * N + out_row) * K + lane * 8;
const device bfloat* scale_ptr = scales + (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* bias_ptr = biases + (expert * N + out_row) * (K / GS) + lane / 8;
float result[2][RPS];
for (int token = 0; token < 2; ++token)
    for (int row = 0; row < RPS; ++row) result[token][row] = 0.0f;
for (int k = 0; k < K; k += 256) {
    float xv[2][8];
    float sum[2] = {0.0f, 0.0f};
    for (int token = 0; token < 2; ++token) {
        if ((token == 0 ? active0 : active1)) {
            const device bfloat* tx = x + (token * 8 + out_slots[token]) * K + k + lane * 8;
            for (int i = 0; i < 8; ++i) {
                sum[token] += tx[i];
                xv[token][i] = tx[i];
            }
        }
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* weights = weight + row * K;
        const float scale = float(scale_ptr[row * (K / GS)]);
        const float bias = float(bias_ptr[row * (K / GS)]);
        float accum[2] = {0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            if (active0) accum[0] += xv[0][i] * weights[i];
            if (active1) accum[1] += xv[1][i] * weights[i];
        }
        if (active0) result[0][row] += scale * accum[0] + sum[0] * bias;
        if (active1) result[1][row] += scale * accum[1] + sum[1] * bias;
    }
    weight += 256;
    scale_ptr += 4;
    bias_ptr += 4;
}
for (int token = 0; token < 2; ++token)
    for (int row = 0; row < RPS; ++row)
        result[token][row] = simd_sum(result[token][row]);
if (lane == 0) {
    for (int token = 0; token < 2; ++token) {
        if (!(token == 0 ? active0 : active1)) continue;
        for (int row = 0; row < RPS; ++row) {
            out[(token * 8 + out_slots[token]) * N + out_row + row] = bfloat(result[token][row]);
        }
    }
}
"#;

pub(super) const M1_GATE_UP_WITH_SHARED_AFFINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Q8 qmv_fast arithmetic adapted from oMLX v0.8.5 (Apache-2.0).
// Q6 packed arithmetic follows MLX quantized.h (MIT).
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = threadgroup_position_in_grid.y;
const int slot = block / (N / (2 * RPS));
const bool shared = slot == 8;
const int out_row = (block % (N / (2 * RPS))) * (2 * RPS) + simd * RPS;
const size_t expert = shared ? 0 : ids[slot];
const device uint8_t* gate_w = (const device uint8_t*)(shared ? shared_w_gate : w_gate) +
    (expert * N + out_row) * (K * BITS / 8) + lane * BITS;
const device uint8_t* up_w = (const device uint8_t*)(shared ? shared_w_up : w_up) +
    (expert * N + out_row) * (K * BITS / 8) + lane * BITS;
const device bfloat* gate_s = (shared ? shared_s_gate : s_gate) +
    (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* gate_b = (shared ? shared_b_gate : b_gate) +
    (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_s = (shared ? shared_s_up : s_up) +
    (expert * N + out_row) * (K / GS) + lane / 8;
const device bfloat* up_b = (shared ? shared_b_up : b_up) +
    (expert * N + out_row) * (K / GS) + lane / 8;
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
            xv[i + 1] = x[i + 1] / 64.0f;
            xv[i + 2] = x[i + 2] / 16.0f;
            xv[i + 3] = x[i + 3] / 4.0f;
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
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        if (shared) shared_hidden[out_row + row] = silu * up;
        else hidden[slot * N + out_row + row] = silu * up;
    }
}
"#;

pub(super) const M1_GATE_UP_Q4_FAST_WITH_SHARED: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fused Q4 M=1 routed+shared gate/up/SwiGLU replicating MLX affine_gather_qmv_fast.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 2560;
constexpr int N = 768;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int block = int(threadgroup_position_in_grid.y);
const int blocks_per_slot = N / (2 * RPS);
const int slot = block / blocks_per_slot;
const bool shared = slot == 8;
const int out_row = (block % blocks_per_slot) * (2 * RPS) + int(simd) * RPS;
const size_t expert = shared ? size_t(0) : size_t(ids[slot]);
const device uint8_t* gate_w = (const device uint8_t*)(shared ? shared_w_gate : w_gate) +
    (expert * N + out_row) * (K / 2) + int(lane) * 8;
const device uint8_t* up_w = (const device uint8_t*)(shared ? shared_w_up : w_up) +
    (expert * N + out_row) * (K / 2) + int(lane) * 8;
const device bfloat* gate_s = (shared ? shared_s_gate : s_gate) +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* gate_b = (shared ? shared_b_gate : b_gate) +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* up_s = (shared ? shared_s_up : s_up) +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* up_b = (shared ? shared_b_up : b_up) +
    (expert * N + out_row) * (K / GS) + int(lane) / 4;
const device bfloat* xthread = x + int(lane) * 16;
float gate_result[RPS];
float up_result[RPS];
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = 0.0f;
    up_result[row] = 0.0f;
}
for (int k = 0; k < K; k += 512) {
    float xv[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; i += 4) {
        sum += xthread[i] + xthread[i + 1] + xthread[i + 2] + xthread[i + 3];
        xv[i] = xthread[i];
        xv[i + 1] = xthread[i + 1] / 16.0f;
        xv[i + 2] = xthread[i + 2] / 256.0f;
        xv[i + 3] = xthread[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* gw =
            (const device uint16_t*)(gate_w + row * (K / 2));
        const device uint16_t* uw =
            (const device uint16_t*)(up_w + row * (K / 2));
        float ga = 0.0f;
        float ua = 0.0f;
        for (int i = 0; i < 4; ++i) {
            ga += (xv[4 * i] * (gw[i] & 0x000f) +
                xv[4 * i + 1] * (gw[i] & 0x00f0) +
                xv[4 * i + 2] * (gw[i] & 0x0f00) +
                xv[4 * i + 3] * (gw[i] & 0xf000));
            ua += (xv[4 * i] * (uw[i] & 0x000f) +
                xv[4 * i + 1] * (uw[i] & 0x00f0) +
                xv[4 * i + 2] * (uw[i] & 0x0f00) +
                xv[4 * i + 3] * (uw[i] & 0xf000));
        }
        const float gs = float(gate_s[row * (K / GS)]);
        const float gb = float(gate_b[row * (K / GS)]);
        const float us = float(up_s[row * (K / GS)]);
        const float ub = float(up_b[row * (K / GS)]);
        gate_result[row] += gs * ga + sum * gb;
        up_result[row] += us * ua + sum * ub;
    }
    gate_w += 256;
    up_w += 256;
    gate_s += 8;
    gate_b += 8;
    up_s += 8;
    up_b += 8;
    xthread += 512;
}
for (int row = 0; row < RPS; ++row) {
    gate_result[row] = simd_sum(gate_result[row]);
    up_result[row] = simd_sum(up_result[row]);
}
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        bfloat gate = bfloat(gate_result[row]);
        bfloat up = bfloat(up_result[row]);
        gate = metal::min(gate, bfloat(10.0f));
        up = metal::max(metal::min(up, bfloat(10.0f)), bfloat(-10.0f));
        const auto sy = 1 / (1 + metal::exp(metal::abs(gate)));
        const bfloat sigmoid = gate < 0 ? sy : 1 - sy;
        const bfloat silu = gate * sigmoid;
        if (shared) shared_hidden[out_row + row] = silu * up;
        else hidden[slot * N + out_row + row] = silu * up;
    }
}
"#;

pub(super) const M1_Q4_DOWN_SHARED_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fused M=1 Q4 routed down, shared down, and exact routed/shared combine.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int out_row = tile * RPS;
const int slot = int(simd);
const bool shared = slot == 8;
const size_t expert = shared ? size_t(0) : size_t(ids[slot]);
const size_t row_index = (shared ? size_t(0) : expert * N) + out_row;
const device uint8_t* weight = (const device uint8_t*)(shared ? shared_w : w) +
    row_index * (K / 2) + int(lane) * 4;
const device bfloat* scale_ptr = (shared ? shared_scales : scales) +
    row_index * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = (shared ? shared_biases : biases) +
    row_index * (K / GS) + int(lane) / 8;
const device bfloat* xbase = shared ? shared_hidden : hidden + size_t(slot) * K;
const device bfloat* xrow = xbase + int(lane) * 8;
threadgroup float slot_results[9 * RPS];
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; i += 4) {
        sum += tx[i] + tx[i + 1] + tx[i + 2] + tx[i + 3];
        xv[i] = tx[i];
        xv[i + 1] = tx[i + 1] / 16.0f;
        xv[i + 2] = tx[i + 2] / 256.0f;
        xv[i + 3] = tx[i + 3] / 4096.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint16_t* packed = (const device uint16_t*)(
            weight + row * (K / 2) + block * 128);
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            accum += (xv[4 * i] * (packed[i] & 0x000f) +
                xv[4 * i + 1] * (packed[i] & 0x00f0) +
                xv[4 * i + 2] * (packed[i] & 0x0f00) +
                xv[4 * i + 3] * (packed[i] & 0xf000));
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        slot_results[slot * RPS + row] = float(bfloat(result[row]));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd == 0 && lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        const int col = out_row + row;
        const bfloat shared_value = bfloat(slot_results[8 * RPS + row]);
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xr = slot_results[r * RPS + row];
            const float wr = route_weights[r];
            const float product = xr * wr;
            acc += product;
        }
        const bfloat routed = bfloat(acc);
        out[col] = routed + shared_value;
    }
}
"#;

pub(super) const M1_Q8_DOWN_SHARED_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fused M=1 affine routed down, shared down, and exact routed/shared combine.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int out_row = tile * RPS;
const int slot = int(simd);
const bool shared = slot == 8;
const size_t expert = shared ? size_t(0) : size_t(ids[slot]);
const size_t row_index = (shared ? size_t(0) : expert * N) + out_row;
const device uint8_t* weight = (const device uint8_t*)(shared ? shared_w : w) +
    row_index * (K * BITS / 8) + int(lane) * BITS;
const device bfloat* scale_ptr = (shared ? shared_scales : scales) +
    row_index * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = (shared ? shared_biases : biases) +
    row_index * (K / GS) + int(lane) / 8;
const device bfloat* xbase = shared ? shared_hidden : hidden + size_t(slot) * K;
const device bfloat* xrow = xbase + int(lane) * 8;
threadgroup float slot_results[9 * RPS];
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    if (BITS == 8) {
        for (int i = 0; i < 8; ++i) {
            sum += tx[i];
            xv[i] = tx[i];
        }
    } else {
        for (int i = 0; i < 8; i += 4) {
            sum += tx[i] + tx[i + 1] + tx[i + 2] + tx[i + 3];
            xv[i] = tx[i];
            xv[i + 1] = tx[i + 1] / 64.0f;
            xv[i + 2] = tx[i + 2] / 16.0f;
            xv[i + 3] = tx[i + 3] / 4.0f;
        }
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* weights = weight + row * (K * BITS / 8) + block * (256 * BITS / 8);
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        if (BITS == 8) {
            for (int i = 0; i < 8; ++i) {
                accum += xv[i] * weights[i];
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
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        slot_results[slot * RPS + row] = float(bfloat(result[row]));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd == 0 && lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        const int col = out_row + row;
        const bfloat shared_value = bfloat(slot_results[8 * RPS + row]);
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float xr = slot_results[r * RPS + row];
            const float wr = route_weights[r];
            const float product = xr * wr;
            acc += product;
        }
        const bfloat routed = bfloat(acc);
        out[col] = routed + shared_value;
    }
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
float product = float(experts[source * H + column]) * route_weights[slot];
float total = product;
for (int i = 1; i < 8; ++i) {
    ++slot;
    source = sources[slot];
    float next = float(experts[source * H + column]) * route_weights[slot];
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
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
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

pub(super) const MPP_Q8_COALESCED_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_moe_mpp_q8_word(threadgroup bfloat* dst, uint word, float4 scale, float4 bias) {
    float4 values = fma(float4(as_type<uchar4>(word)), scale, bias);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) = metal::vec<bfloat, 4>(values);
}
inline bfloat giga_moe_mpp_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
template <ushort RowTile, int K, int N, bool SWIGLU>
__attribute__((always_inline)) inline void giga_moe_mpp_q8_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    device const bfloat* gate,
    threadgroup bfloat* stage,
    int group,
    int col_tile,
    int y_row,
    int rows,
    uint lane) {
    constexpr ushort Cols = 32;
    constexpr ushort KS = 32;
    int base_row = y_row + rows - int(RowTile);
    if (base_row < 0) base_row = 0;
    auto a = tensor(xp + size_t(base_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        stage + Cols * KS, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto b1 = bt1.slice<KS, Cols>(0, 0);
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    constexpr int groups = K / 64;
    const uint lane_half = lane & 1u;
    const uint base_col = uint(col_tile) * 32u;
    const uint col_a = base_col + (lane >> 1);
    const uint col_b = col_a + 16;
    device const uint4* w_vec_a = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + col_a) * (K / 4));
    device const uint4* w_vec_b = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + col_b) * (K / 4));
    device const bfloat* scale_row_a = scales + (size_t(group) * N + col_a) * groups;
    device const bfloat* scale_row_b = scales + (size_t(group) * N + col_b) * groups;
    device const bfloat* bias_row_a = biases + (size_t(group) * N + col_a) * groups;
    device const bfloat* bias_row_b = biases + (size_t(group) * N + col_b) * groups;
    constexpr int steps = K / 32;
    uint4 cur_a = w_vec_a[lane_half];
    uint4 cur_b = w_vec_b[lane_half];
    float scale_a = float(scale_row_a[0]);
    float bias_a = float(bias_row_a[0]);
    float scale_b = float(scale_row_b[0]);
    float bias_b = float(bias_row_b[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* base = stage + (step & 1) * (Cols * KS);
        threadgroup bfloat* dst_a = base + (lane >> 1) * KS + lane_half * 16;
        threadgroup bfloat* dst_b = dst_a + 16 * KS;
        float4 scale4 = float4(scale_a);
        float4 bias4 = float4(bias_a);
        giga_moe_mpp_q8_word(dst_a + 0, cur_a.x, scale4, bias4);
        giga_moe_mpp_q8_word(dst_a + 4, cur_a.y, scale4, bias4);
        giga_moe_mpp_q8_word(dst_a + 8, cur_a.z, scale4, bias4);
        giga_moe_mpp_q8_word(dst_a + 12, cur_a.w, scale4, bias4);
        scale4 = float4(scale_b);
        bias4 = float4(bias_b);
        giga_moe_mpp_q8_word(dst_b + 0, cur_b.x, scale4, bias4);
        giga_moe_mpp_q8_word(dst_b + 4, cur_b.y, scale4, bias4);
        giga_moe_mpp_q8_word(dst_b + 8, cur_b.z, scale4, bias4);
        giga_moe_mpp_q8_word(dst_b + 12, cur_b.w, scale4, bias4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            cur_a = w_vec_a[next * 2 + int(lane_half)];
            cur_b = w_vec_b[next * 2 + int(lane_half)];
            const int next_group = next >> 1;
            scale_a = float(scale_row_a[next_group]);
            bias_a = float(bias_row_a[next_group]);
            scale_b = float(scale_row_b[next_group]);
            bias_b = float(bias_row_b[next_group]);
        }
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        if (step & 1) op.run(as, b1, acc);
        else op.run(as, b0, acc);
    }
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            const size_t out_index = size_t(base_row + r) * N + col_tile * 32 + uint(c);
            if constexpr (SWIGLU) {
                out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
            } else {
                out[out_index] = bfloat(float(acc[i]));
            }
        }
    }
}
"#;

pub(super) const MPP_Q4_COALESCED_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_moe_mpp_q4_word(threadgroup bfloat* dst, uint word, float scale, float bias) {
    float high_scale = scale / 16.0f;
    uchar4 low = as_type<uchar4>(word & 0x0f0f0f0fu);
    uchar4 high = as_type<uchar4>(word & 0xf0f0f0f0u);
    float4 low4 = fma(float4(low), float4(scale), float4(bias));
    float4 high4 = fma(float4(high), float4(high_scale), float4(bias));
    float4 pair0 = float4(low4.x, high4.x, low4.y, high4.y);
    float4 pair1 = float4(low4.z, high4.z, low4.w, high4.w);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + 0) =
        metal::vec<bfloat, 4>(pair0);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + 4) =
        metal::vec<bfloat, 4>(pair1);
}
inline bfloat giga_moe_mpp_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
template <ushort RowTile, int K, int N, bool SWIGLU>
__attribute__((always_inline)) inline void giga_moe_mpp_q4_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    device const bfloat* gate,
    threadgroup bfloat* stage,
    int group,
    int col_tile,
    int y_row,
    int rows,
    uint lane) {
    constexpr ushort Cols = 32;
    constexpr ushort KS = 64;
    constexpr ushort Stage = KS + 4;
    int base_row = y_row + rows - int(RowTile);
    if (base_row < 0) base_row = 0;
    auto a = tensor(xp + size_t(base_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    constexpr int groups = K / 64;
    const uint lane_half = lane & 1u;
    const uint base_col = uint(col_tile) * 32u;
    const uint col_a = base_col + (lane >> 1);
    const uint col_b = col_a + 16;
    device const uint4* w_vec_a = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + col_a) * (K / 8));
    device const uint4* w_vec_b = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + col_b) * (K / 8));
    device const bfloat* scale_row_a = scales + (size_t(group) * N + col_a) * groups;
    device const bfloat* scale_row_b = scales + (size_t(group) * N + col_b) * groups;
    device const bfloat* bias_row_a = biases + (size_t(group) * N + col_a) * groups;
    device const bfloat* bias_row_b = biases + (size_t(group) * N + col_b) * groups;
    constexpr int steps = K / 64;
    uint4 cur_a = w_vec_a[lane_half];
    uint4 cur_b = w_vec_b[lane_half];
    float scale_a = float(scale_row_a[0]);
    float bias_a = float(bias_row_a[0]);
    float scale_b = float(scale_row_b[0]);
    float bias_b = float(bias_row_b[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst_a = stage + (lane >> 1) * Stage + lane_half * 32;
        threadgroup bfloat* dst_b = dst_a + 16 * Stage;
        giga_moe_mpp_q4_word(dst_a + 0, cur_a.x, scale_a, bias_a);
        giga_moe_mpp_q4_word(dst_a + 8, cur_a.y, scale_a, bias_a);
        giga_moe_mpp_q4_word(dst_a + 16, cur_a.z, scale_a, bias_a);
        giga_moe_mpp_q4_word(dst_a + 24, cur_a.w, scale_a, bias_a);
        giga_moe_mpp_q4_word(dst_b + 0, cur_b.x, scale_b, bias_b);
        giga_moe_mpp_q4_word(dst_b + 8, cur_b.y, scale_b, bias_b);
        giga_moe_mpp_q4_word(dst_b + 16, cur_b.z, scale_b, bias_b);
        giga_moe_mpp_q4_word(dst_b + 24, cur_b.w, scale_b, bias_b);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            cur_a = w_vec_a[next * 2 + int(lane_half)];
            cur_b = w_vec_b[next * 2 + int(lane_half)];
            scale_a = float(scale_row_a[next]);
            bias_a = float(bias_row_a[next]);
            scale_b = float(scale_row_b[next]);
            bias_b = float(bias_row_b[next]);
        }
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        op.run(as, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            const size_t out_index = size_t(base_row + r) * N + col_tile * 32 + uint(c);
            if constexpr (SWIGLU) {
                out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
            } else {
                out[out_index] = bfloat(float(acc[i]));
            }
        }
    }
}
"#;

pub(super) const MPP_Q8_COALESCED_OFFSET_SHARED: &str = r#"
// Hybrid row/column schedule: full 32-row tile groups share one double-buffered
// cooperatively staged weight tile across SGS simdgroups, while remainder and
// partial row tiles run the existing per-simdgroup adaptive path. One flat task
// grid keeps the production launch count (total tile bound times column groups).
constexpr ushort Cols = 32;
constexpr ushort KS = 32;
constexpr ushort SharedKS = 64;
constexpr ushort SharedStage = SharedKS + 4;
constexpr ushort RowTile = ushort(ROWS);
constexpr int ColumnTiles = N / 32;
constexpr int ColumnGroups = (ColumnTiles + SGS - 1) / SGS;
constexpr int AdaptiveStageElems = SGS * 2 * Cols * KS;
constexpr int SharedStageElems = 2 * Cols * SharedStage;
threadgroup bfloat stages[
    AdaptiveStageElems > SharedStageElems ? AdaptiveStageElems : SharedStageElems];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int task = int(threadgroup_position_in_grid.x);
int group = -1;
int y_row = 0;
short rows = 0;
int col_tile = -1;
bool row_shared = false;
int tasks_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int count = end - start;
    int nfull = count / int(RowTile);
    int rem = count - nfull * int(RowTile);
    int row_groups = nfull / SGS;
    int rem_tiles = nfull - row_groups * SGS + (rem > 0 ? 1 : 0);
    int total = row_groups * ColumnTiles + rem_tiles * ColumnGroups;
    int through = tasks_before + simd_prefix_inclusive_sum(total);
    ushort owner = ushort(simd_sum(int(through <= task)));
    if (owner < 32) {
        group = e + int(owner);
        int local = task - simd_shuffle(through - total, int(owner));
        int ostart = simd_shuffle(start, int(owner));
        int oend = simd_shuffle(end, int(owner));
        int ocount = oend - ostart;
        int onfull = ocount / int(RowTile);
        int orem = ocount - onfull * int(RowTile);
        int orow_groups = onfull / SGS;
        int orow_tasks = orow_groups * ColumnTiles;
        int orem_tiles = onfull - orow_groups * SGS + (orem > 0 ? 1 : 0);
        if (local < orow_tasks) {
            row_shared = true;
            int rg = local / ColumnTiles;
            col_tile = local - rg * ColumnTiles;
            y_row = ostart + (rg * SGS + int(sg)) * int(RowTile);
            rows = short(RowTile);
        } else if (local < orow_tasks + orem_tiles * ColumnGroups) {
            int t = local - orow_tasks;
            int remtile = t / ColumnGroups;
            int col_group = t - remtile * ColumnGroups;
            col_tile = col_group * SGS + int(sg);
            int tile_idx = orow_groups * SGS + remtile;
            y_row = ostart + tile_idx * int(RowTile);
            rows = short(min(int(RowTile), oend - y_row));
        }
        break;
    }
    tasks_before = simd_shuffle(through, 31);
}
if (rows == 0) return;
if (row_shared) {
    const uint local_col = tid / uint(SGS);
    const uint seg = tid % uint(SGS);
    const uint col = uint(col_tile) * 32u + local_col;
    threadgroup bfloat* stage0 = stages;
    threadgroup bfloat* stage1 = stages + Cols * SharedStage;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage0, dextents<int, 2>{int(SharedKS), Cols}, array<int, 2>{1, int(SharedStage)});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        stage1, dextents<int, 2>{int(SharedKS), Cols}, array<int, 2>{1, int(SharedStage)});
    auto b0 = bt0.slice<SharedKS, Cols>(0, 0);
    auto b1 = bt1.slice<SharedKS, Cols>(0, 0);
    device bfloat* xp = const_cast<device bfloat*>(x);
    auto a = tensor(xp + size_t(y_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, SharedKS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = a.template slice<SharedKS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    const int groups = K / 64;
    device const bfloat* scale_row = scales + (size_t(group) * N + col) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + col) * groups;
    device const uint* w_row = w + (size_t(group) * N + col) * (K / 4);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w_row);
    uint4 cur0 = uint4(0);
    uint4 cur1 = uint4(0);
    if constexpr (SGS == 4) {
        cur0 = w4[seg];
    } else {
        cur0 = w4[seg * 2u];
        cur1 = w4[seg * 2u + 1u];
    }
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
    constexpr uint SegValues = SharedKS / uint(SGS);
    constexpr int steps = K / int(SharedKS);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = ((step & 1) ? stage1 : stage0) +
            local_col * SharedStage + seg * SegValues;
        float4 scale4 = float4(cur_scale);
        float4 bias4 = float4(cur_bias);
        giga_moe_mpp_q8_word(dst + 0, cur0.x, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 4, cur0.y, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 8, cur0.z, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 12, cur0.w, scale4, bias4);
        if constexpr (SGS == 2) {
            giga_moe_mpp_q8_word(dst + 16, cur1.x, scale4, bias4);
            giga_moe_mpp_q8_word(dst + 20, cur1.y, scale4, bias4);
            giga_moe_mpp_q8_word(dst + 24, cur1.z, scale4, bias4);
            giga_moe_mpp_q8_word(dst + 28, cur1.w, scale4, bias4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            if constexpr (SGS == 4) {
                cur0 = w4[next * 4 + int(seg)];
            } else {
                cur0 = w4[next * 4 + int(seg) * 2];
                cur1 = w4[next * 4 + int(seg) * 2 + 1];
            }
            cur_scale = float(scale_row[next]);
            cur_bias = float(bias_row[next]);
        }
        auto as = a.template slice<SharedKS, RowTile>(step * SharedKS, 0);
        if (step & 1) op.run(as, b1, acc);
        else op.run(as, b0, acc);
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        const size_t out_index = size_t(y_row + r) * N + uint(col_tile) * 32u + uint(c);
        if constexpr (SWIGLU) {
            out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
        } else {
            out[out_index] = bfloat(float(acc[i]));
        }
    }
} else {
    if (col_tile < 0 || col_tile >= ColumnTiles) return;
    threadgroup bfloat* stage = stages + sg * (2 * Cols * KS);
    device bfloat* xp = const_cast<device bfloat*>(x);
__ADAPTIVE_CALL__
}
"#;

pub(super) const MPP_Q8_SHARED_CALL_COALESCED: &str = r#"
    if (rows <= 8) {
        giga_moe_mpp_q8_run<8, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else if (rows <= 16) {
        giga_moe_mpp_q8_run<16, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else if (ROWS > 24 && rows <= 24) {
        giga_moe_mpp_q8_run<24, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else {
        giga_moe_mpp_q8_run<ushort(ROWS), K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    }
"#;

pub(super) const MPP_Q8_SHARED_CALL_STRIDED: &str = r#"
    const int column = col_tile * 32 + int(lane);
    if (rows <= 8) {
        giga_moe_mpp_q8_run<8, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (rows <= 16) {
        giga_moe_mpp_q8_run<16, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (ROWS > 24 && rows <= 24) {
        giga_moe_mpp_q8_run<24, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else {
        giga_moe_mpp_q8_run<ushort(ROWS), K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    }
"#;

pub(super) const MPP_Q4_SHARED_CALL_COALESCED: &str = r#"
    if (rows <= 8) {
        giga_moe_mpp_q4_run<8, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else if (rows <= 16) {
        giga_moe_mpp_q4_run<16, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else if (ROWS > 24 && rows <= 24) {
        giga_moe_mpp_q4_run<24, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    } else {
        giga_moe_mpp_q4_run<ushort(ROWS), K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, col_tile, y_row, int(rows), lane);
    }
"#;

pub(super) const MPP_Q4_SHARED_CALL_STRIDED: &str = r#"
    const int column = col_tile * 32 + int(lane);
    if (rows <= 8) {
        giga_moe_mpp_q4_run<8, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (rows <= 16) {
        giga_moe_mpp_q4_run<16, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (ROWS > 24 && rows <= 24) {
        giga_moe_mpp_q4_run<24, K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else {
        giga_moe_mpp_q4_run<ushort(ROWS), K, N, SWIGLU>(
            xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    }
"#;

pub(super) const MPP_Q8_COALESCED_OFFSET: &str = r#"
// Scheduling and affine tile shape follow the offset-down kernel above; weight
// dequantization stages bfloat values and feeds MPP matmul2d bfloat tensor
// operations, which match MLX gather_qmm's large-M accumulation order bitwise.
// Each tile dispatches to the smallest of 8/16/24/32 row matmuls holding its
// live rows. Adjacent lanes load the two 16-byte halves of each column's
// 32-byte group so whole memory sectors are consumed per load.
constexpr ushort Cols = 32;
constexpr ushort KS = 32;
threadgroup bfloat stages[SGS * 2 * Cols * KS];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + ROWS - 1) / ROWS;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + int(owner);
        y_row = simd_shuffle(start, int(owner)) +
            (int(tile) - simd_shuffle(tiles_through - n, int(owner))) * ROWS;
        rows = short(min(ROWS, simd_shuffle(end, int(owner)) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
threadgroup bfloat* stage = stages + sg * (2 * Cols * KS);
device bfloat* xp = const_cast<device bfloat*>(x);
if (rows <= 8) {
    giga_moe_mpp_q8_run<8, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else if (rows <= 16) {
    giga_moe_mpp_q8_run<16, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else if (ROWS > 24 && rows <= 24) {
    giga_moe_mpp_q8_run<24, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else {
    giga_moe_mpp_q8_run<ushort(ROWS), K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
}
"#;

pub(super) const MPP_Q4_COALESCED_OFFSET_SHARED: &str = r#"
// Affine Q4 hybrid row/column schedule matching MPP_Q4_COALESCED_OFFSET.
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
constexpr ushort RowTile = ushort(ROWS);
constexpr int ColumnTiles = N / 32;
constexpr int ColumnGroups = (ColumnTiles + SGS - 1) / SGS;
threadgroup bfloat stages[SGS * Cols * Stage];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int task = int(threadgroup_position_in_grid.x);
int group = -1;
int y_row = 0;
short rows = 0;
int col_tile = -1;
bool row_shared = false;
int tasks_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int count = end - start;
    int nfull = count / int(RowTile);
    int rem = count - nfull * int(RowTile);
    int row_groups = nfull / SGS;
    int rem_tiles = nfull - row_groups * SGS + (rem > 0 ? 1 : 0);
    int total = row_groups * ColumnTiles + rem_tiles * ColumnGroups;
    int through = tasks_before + simd_prefix_inclusive_sum(total);
    ushort owner = ushort(simd_sum(int(through <= task)));
    if (owner < 32) {
        group = e + int(owner);
        int local = task - simd_shuffle(through - total, int(owner));
        int ostart = simd_shuffle(start, int(owner));
        int oend = simd_shuffle(end, int(owner));
        int ocount = oend - ostart;
        int onfull = ocount / int(RowTile);
        int orem = ocount - onfull * int(RowTile);
        int orow_groups = onfull / SGS;
        int orow_tasks = orow_groups * ColumnTiles;
        int orem_tiles = onfull - orow_groups * SGS + (orem > 0 ? 1 : 0);
        if (local < orow_tasks) {
            row_shared = true;
            int rg = local / ColumnTiles;
            col_tile = local - rg * ColumnTiles;
            y_row = ostart + (rg * SGS + int(sg)) * int(RowTile);
            rows = short(RowTile);
        } else if (local < orow_tasks + orem_tiles * ColumnGroups) {
            int t = local - orow_tasks;
            int remtile = t / ColumnGroups;
            int col_group = t - remtile * ColumnGroups;
            col_tile = col_group * SGS + int(sg);
            int tile_idx = orow_groups * SGS + remtile;
            y_row = ostart + tile_idx * int(RowTile);
            rows = short(min(int(RowTile), oend - y_row));
        }
        break;
    }
    tasks_before = simd_shuffle(through, 31);
}
if (rows == 0) return;
if (row_shared) {
    const uint local_col = tid / uint(SGS);
    const uint seg = tid % uint(SGS);
    const uint col = uint(col_tile) * 32u + local_col;
    threadgroup bfloat* stage0 = stages;
    threadgroup bfloat* stage1 = stages + Cols * Stage;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage0, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        stage1, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto b1 = bt1.slice<KS, Cols>(0, 0);
    device bfloat* xp = const_cast<device bfloat*>(x);
    auto a = tensor(xp + size_t(y_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    const int groups = K / 64;
    device const bfloat* scale_row = scales + (size_t(group) * N + col) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + col) * groups;
    device const uint* w_row = w + (size_t(group) * N + col) * (K / 8);
    device const uint2* w2 = reinterpret_cast<device const uint2*>(w_row);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w_row);
    uint2 cur2 = uint2(0);
    uint4 cur4 = uint4(0);
    if constexpr (SGS == 4) cur2 = w2[seg];
    else cur4 = w4[seg];
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
    constexpr uint SegValues = KS / uint(SGS);
    const int steps = K / 64;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = ((step & 1) ? stage1 : stage0) +
            local_col * Stage + seg * SegValues;
        if constexpr (SGS == 4) {
            giga_moe_mpp_q4_word(dst + 0, cur2.x, cur_scale, cur_bias);
            giga_moe_mpp_q4_word(dst + 8, cur2.y, cur_scale, cur_bias);
        } else {
            giga_moe_mpp_q4_word(dst + 0, cur4.x, cur_scale, cur_bias);
            giga_moe_mpp_q4_word(dst + 8, cur4.y, cur_scale, cur_bias);
            giga_moe_mpp_q4_word(dst + 16, cur4.z, cur_scale, cur_bias);
            giga_moe_mpp_q4_word(dst + 24, cur4.w, cur_scale, cur_bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            if constexpr (SGS == 4) cur2 = w2[next * 4 + int(seg)];
            else cur4 = w4[next * 2 + int(seg)];
            cur_scale = float(scale_row[next]);
            cur_bias = float(bias_row[next]);
        }
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        if (step & 1) op.run(as, b1, acc);
        else op.run(as, b0, acc);
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        const size_t out_index = size_t(y_row + r) * N + uint(col_tile) * 32u + uint(c);
        if constexpr (SWIGLU) {
            out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
        } else {
            out[out_index] = bfloat(float(acc[i]));
        }
    }
} else {
    if (col_tile < 0 || col_tile >= ColumnTiles) return;
    threadgroup bfloat* stage = stages + sg * (Cols * Stage);
    device bfloat* xp = const_cast<device bfloat*>(x);
__ADAPTIVE_CALL__
}
"#;

pub(super) const ROUTED_SHARED_COMBINE: &str = r#"
#pragma METAL fp math_mode(safe)
// One thread per output column: exact sequential FP32 sum over the eight
// routed expert rows (matching MLX's col_reduce_small order), BF16 cast, and
// exact BF16 addition with the shared expert output.
const uint col = thread_position_in_grid.x;
if (col >= 2560u) return;
float acc = 0.0f;
#pragma unroll
for (uint r = 0; r < 8u; ++r) {
    const float x = float(experts[r * 2560u + col]);
    const float w = weights[r];
    const float product = x * w;
    acc += product;
}
const bfloat routed = bfloat(acc);
out[col] = routed + shared[col];
"#;

pub(super) const MPP_Q4_COALESCED_OFFSET: &str = r#"
// Affine Q4 counterpart to MPP_Q8_OFFSET: each 32-bit word carries eight
// nibbles staged with MLX's low-nibble scale and high-nibble scale/16 dequant;
// adjacent lanes load the two 16-byte halves of each column's 32-byte step.
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
threadgroup bfloat stages[SGS * Cols * Stage];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + ROWS - 1) / ROWS;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + int(owner);
        y_row = simd_shuffle(start, int(owner)) +
            (int(tile) - simd_shuffle(tiles_through - n, int(owner))) * ROWS;
        rows = short(min(ROWS, simd_shuffle(end, int(owner)) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
threadgroup bfloat* stage = stages + sg * (Cols * Stage);
device bfloat* xp = const_cast<device bfloat*>(x);
if (rows <= 8) {
    giga_moe_mpp_q4_run<8, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else if (rows <= 16) {
    giga_moe_mpp_q4_run<16, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else if (ROWS > 24 && rows <= 24) {
    giga_moe_mpp_q4_run<24, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
} else {
    giga_moe_mpp_q4_run<ushort(ROWS), K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(col_tile), y_row, int(rows), lane);
}
"#;

// Exact pre-0.9.85 strided loader retained for regimes where coalesced loading
// regressed or was neutral: Q8 2048 and all cold Q4 cells.
pub(super) const MPP_Q8_STRIDED_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_moe_mpp_q8_word(threadgroup bfloat* dst, uint word, float4 scale, float4 bias) {
    float4 values = fma(float4(as_type<uchar4>(word)), scale, bias);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) = metal::vec<bfloat, 4>(values);
}
inline bfloat giga_moe_mpp_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
template <ushort RowTile, int K, int N, bool SWIGLU>
__attribute__((always_inline)) inline void giga_moe_mpp_q8_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    device const bfloat* gate,
    threadgroup bfloat* stage,
    int group,
    int column,
    int col_tile,
    int y_row,
    int rows,
    uint lane) {
    constexpr ushort Cols = 32;
    constexpr ushort KS = 32;
    int base_row = y_row + rows - int(RowTile);
    if (base_row < 0) base_row = 0;
    auto a = tensor(xp + size_t(base_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        stage + Cols * KS, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto b1 = bt1.slice<KS, Cols>(0, 0);
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    constexpr int groups = K / 64;
    device const uint4* w_vec = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + column) * (K / 4));
    device const bfloat* scale_row = scales + (size_t(group) * N + column) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + column) * groups;
    constexpr int steps = K / 32;
    uint4 cur_lo = w_vec[0];
    uint4 cur_hi = w_vec[1];
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = stage + (step & 1) * (Cols * KS) + lane * KS;
        float4 scale4 = float4(cur_scale);
        float4 bias4 = float4(cur_bias);
        giga_moe_mpp_q8_word(dst + 0, cur_lo.x, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 4, cur_lo.y, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 8, cur_lo.z, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 12, cur_lo.w, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 16, cur_hi.x, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 20, cur_hi.y, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 24, cur_hi.z, scale4, bias4);
        giga_moe_mpp_q8_word(dst + 28, cur_hi.w, scale4, bias4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            cur_lo = w_vec[next * 2];
            cur_hi = w_vec[next * 2 + 1];
            cur_scale = float(scale_row[next >> 1]);
            cur_bias = float(bias_row[next >> 1]);
        }
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        if (step & 1) op.run(as, b1, acc);
        else op.run(as, b0, acc);
    }
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            const size_t out_index = size_t(base_row + r) * N + col_tile * 32 + uint(c);
            if constexpr (SWIGLU) {
                out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
            } else {
                out[out_index] = bfloat(float(acc[i]));
            }
        }
    }
}
"#;

pub(super) const MPP_Q4_STRIDED_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_moe_mpp_q4_word(threadgroup bfloat* dst, uint word, float scale, float bias) {
    float high_scale = scale / 16.0f;
    uchar4 low = as_type<uchar4>(word & 0x0f0f0f0fu);
    uchar4 high = as_type<uchar4>(word & 0xf0f0f0f0u);
    float4 low4 = fma(float4(low), float4(scale), float4(bias));
    float4 high4 = fma(float4(high), float4(high_scale), float4(bias));
    float4 pair0 = float4(low4.x, high4.x, low4.y, high4.y);
    float4 pair1 = float4(low4.z, high4.z, low4.w, high4.w);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + 0) =
        metal::vec<bfloat, 4>(pair0);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst + 4) =
        metal::vec<bfloat, 4>(pair1);
}
inline bfloat giga_moe_mpp_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
template <ushort RowTile, int K, int N, bool SWIGLU>
__attribute__((always_inline)) inline void giga_moe_mpp_q4_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    device const bfloat* gate,
    threadgroup bfloat* stage,
    int group,
    int column,
    int col_tile,
    int y_row,
    int rows,
    uint lane) {
    constexpr ushort Cols = 32;
    constexpr ushort KS = 64;
    constexpr ushort Stage = KS + 4;
    int base_row = y_row + rows - int(RowTile);
    if (base_row < 0) base_row = 0;
    auto a = tensor(xp + size_t(base_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    constexpr int groups = K / 64;
    device const uint4* w_vec = reinterpret_cast<device const uint4*>(
        w + (size_t(group) * N + column) * (K / 8));
    device const bfloat* scale_row = scales + (size_t(group) * N + column) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + column) * groups;
    constexpr int steps = K / 64;
    uint4 cur0 = w_vec[0];
    uint4 cur1 = w_vec[1];
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = stage + lane * Stage;
        giga_moe_mpp_q4_word(dst + 0, cur0.x, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 8, cur0.y, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 16, cur0.z, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 24, cur0.w, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 32, cur1.x, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 40, cur1.y, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 48, cur1.z, cur_scale, cur_bias);
        giga_moe_mpp_q4_word(dst + 56, cur1.w, cur_scale, cur_bias);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            cur0 = w_vec[next * 2];
            cur1 = w_vec[next * 2 + 1];
            cur_scale = float(scale_row[next]);
            cur_bias = float(bias_row[next]);
        }
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        op.run(as, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            const size_t out_index = size_t(base_row + r) * N + col_tile * 32 + uint(c);
            if constexpr (SWIGLU) {
                out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
            } else {
                out[out_index] = bfloat(float(acc[i]));
            }
        }
    }
}
"#;

pub(super) const MPP_Q8_STRIDED_OFFSET: &str = r#"
// Scheduling and affine tile shape follow the offset-down kernel above; weight
// dequantization stages bfloat values and feeds MPP matmul2d bfloat tensor
// operations, which match MLX gather_qmm's large-M accumulation order bitwise.
// Each tile dispatches to the smallest of 8/16/24/32 row matmuls holding its
// live rows.
constexpr ushort Cols = 32;
constexpr ushort KS = 32;
threadgroup bfloat stages[SGS * 2 * Cols * KS];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + ROWS - 1) / ROWS;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + int(owner);
        y_row = simd_shuffle(start, int(owner)) +
            (int(tile) - simd_shuffle(tiles_through - n, int(owner))) * ROWS;
        rows = short(min(ROWS, simd_shuffle(end, int(owner)) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (2 * Cols * KS);
device bfloat* xp = const_cast<device bfloat*>(x);
if (rows <= 8) {
    giga_moe_mpp_q8_run<8, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (rows <= 16) {
    giga_moe_mpp_q8_run<16, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (ROWS > 24 && rows <= 24) {
    giga_moe_mpp_q8_run<24, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else {
    giga_moe_mpp_q8_run<ushort(ROWS), K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
}
"#;

pub(super) const MPP_Q4_STRIDED_OFFSET: &str = r#"
// Affine Q4 counterpart to MPP_Q8_STRIDED_OFFSET: each 32-bit word carries eight
// nibbles staged with MLX's low-nibble scale and high-nibble scale/16 dequant.
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
threadgroup bfloat stages[SGS * Cols * Stage];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + ROWS - 1) / ROWS;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + int(owner);
        y_row = simd_shuffle(start, int(owner)) +
            (int(tile) - simd_shuffle(tiles_through - n, int(owner))) * ROWS;
        rows = short(min(ROWS, simd_shuffle(end, int(owner)) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (Cols * Stage);
device bfloat* xp = const_cast<device bfloat*>(x);
if (rows <= 8) {
    giga_moe_mpp_q4_run<8, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (rows <= 16) {
    giga_moe_mpp_q4_run<16, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (ROWS > 24 && rows <= 24) {
    giga_moe_mpp_q4_run<24, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else {
    giga_moe_mpp_q4_run<ushort(ROWS), K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
}
"#;

pub(super) const MPP_Q6_STRIDED_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_moe_mpp_q6_quad24(
    threadgroup bfloat* dst,
    uint q,
    float scale,
    float bias
) {
    float4 values = float4(
        fma(float(q & 0x3f), scale, bias),
        fma(float((q >> 6) & 0x3f), scale, bias),
        fma(float((q >> 12) & 0x3f), scale, bias),
        fma(float((q >> 18) & 0x3f), scale, bias)
    );
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) =
        metal::vec<bfloat, 4>(values);
}
inline void giga_moe_mpp_q6_quads4(
    threadgroup bfloat* dst,
    uint w0,
    uint w1,
    uint w2,
    float scale,
    float bias
) {
    giga_moe_mpp_q6_quad24(dst, w0, scale, bias);
    giga_moe_mpp_q6_quad24(dst + 4, (w0 >> 24) | (w1 << 8), scale, bias);
    giga_moe_mpp_q6_quad24(dst + 8, (w1 >> 16) | (w2 << 16), scale, bias);
    giga_moe_mpp_q6_quad24(dst + 12, w2 >> 8, scale, bias);
}
inline bfloat giga_moe_mpp_swiglu(float gate_value, float up_value) {
    bfloat gate = min(bfloat(gate_value), bfloat(10.0f));
    bfloat up = min(max(bfloat(up_value), bfloat(-10.0f)), bfloat(10.0f));
    bfloat y = 1 / (1 + metal::exp(metal::abs(gate)));
    bfloat sigmoid = gate < 0 ? y : 1 - y;
    return gate * sigmoid * up;
}
template <ushort RowTile, int K, int N, bool SWIGLU>
__attribute__((always_inline)) inline void giga_moe_mpp_q6_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    device const bfloat* gate,
    threadgroup bfloat* stage,
    int group,
    int column,
    int col_tile,
    int y_row,
    int rows,
    uint lane) {
    constexpr ushort Cols = 32;
    constexpr ushort KS = 64;
    constexpr ushort Stage = KS + 4;
    int base_row = y_row + rows - int(RowTile);
    if (base_row < 0) base_row = 0;
    auto a = tensor(xp + size_t(base_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    constexpr int groups = K / 64;
    device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(w) +
        (size_t(group) * N + column) * size_t(K * 6 / 8);
    device const bfloat* scale_row = scales + (size_t(group) * N + column) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + column) * groups;
#pragma unroll 1
    for (int step = 0; step < groups; ++step) {
        threadgroup bfloat* dst = stage + lane * Stage;
        device const uint4* packed = reinterpret_cast<device const uint4*>(w_row + step * 48);
        const uint4 p0 = packed[0];
        const uint4 p1 = packed[1];
        const uint4 p2 = packed[2];
        const float scale = float(scale_row[step]);
        const float bias = float(bias_row[step]);
        giga_moe_mpp_q6_quads4(dst, p0.x, p0.y, p0.z, scale, bias);
        giga_moe_mpp_q6_quads4(dst + 16, p0.w, p1.x, p1.y, scale, bias);
        giga_moe_mpp_q6_quads4(dst + 32, p1.z, p1.w, p2.x, scale, bias);
        giga_moe_mpp_q6_quads4(dst + 48, p2.y, p2.z, p2.w, scale, bias);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        op.run(as, b0, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            const size_t out_index = size_t(base_row + r) * N + col_tile * 32 + uint(c);
            if constexpr (SWIGLU) {
                out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
            } else {
                out[out_index] = bfloat(float(acc[i]));
            }
        }
    }
}
"#;

pub(super) const MPP_Q6_STRIDED_OFFSET: &str = r#"
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
threadgroup bfloat stages[SGS * Cols * Stage];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + ROWS - 1) / ROWS;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + int(owner);
        y_row = simd_shuffle(start, int(owner)) +
            (int(tile) - simd_shuffle(tiles_through - n, int(owner))) * ROWS;
        rows = short(min(ROWS, simd_shuffle(end, int(owner)) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (Cols * Stage);
device bfloat* xp = const_cast<device bfloat*>(x);
if (rows <= 8) {
    giga_moe_mpp_q6_run<8, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (rows <= 16) {
    giga_moe_mpp_q6_run<16, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else if (ROWS > 24 && rows <= 24) {
    giga_moe_mpp_q6_run<24, K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
} else {
    giga_moe_mpp_q6_run<ushort(ROWS), K, N, false>(xp, w, scales, biases, out, nullptr, stage, group, int(column), int(col_tile), y_row, int(rows), lane);
}
"#;

pub(super) const MPP_Q6_OFFSET_SHARED: &str = r#"
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
constexpr ushort RowTile = ushort(ROWS);
constexpr int ColumnTiles = N / 32;
constexpr int ColumnGroups = (ColumnTiles + SGS - 1) / SGS;
threadgroup bfloat stages[SGS * Cols * Stage];
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int task = int(threadgroup_position_in_grid.x);
int group = -1;
int y_row = 0;
short rows = 0;
int col_tile = -1;
bool row_shared = false;
int tasks_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + int(lane);
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int count = end - start;
    int nfull = count / int(RowTile);
    int rem = count - nfull * int(RowTile);
    int row_groups = nfull / SGS;
    int rem_tiles = nfull - row_groups * SGS + (rem > 0 ? 1 : 0);
    int total = row_groups * ColumnTiles + rem_tiles * ColumnGroups;
    int through = tasks_before + simd_prefix_inclusive_sum(total);
    ushort owner = ushort(simd_sum(int(through <= task)));
    if (owner < 32) {
        group = e + int(owner);
        int local = task - simd_shuffle(through - total, int(owner));
        int ostart = simd_shuffle(start, int(owner));
        int oend = simd_shuffle(end, int(owner));
        int ocount = oend - ostart;
        int onfull = ocount / int(RowTile);
        int orem = ocount - onfull * int(RowTile);
        int orow_groups = onfull / SGS;
        int orow_tasks = orow_groups * ColumnTiles;
        int orem_tiles = onfull - orow_groups * SGS + (orem > 0 ? 1 : 0);
        if (local < orow_tasks) {
            row_shared = true;
            int rg = local / ColumnTiles;
            col_tile = local - rg * ColumnTiles;
            y_row = ostart + (rg * SGS + int(sg)) * int(RowTile);
            rows = short(RowTile);
        } else if (local < orow_tasks + orem_tiles * ColumnGroups) {
            int t = local - orow_tasks;
            int remtile = t / ColumnGroups;
            int col_group = t - remtile * ColumnGroups;
            col_tile = col_group * SGS + int(sg);
            int tile_idx = orow_groups * SGS + remtile;
            y_row = ostart + tile_idx * int(RowTile);
            rows = short(min(int(RowTile), oend - y_row));
        }
        break;
    }
    tasks_before = simd_shuffle(through, 31);
}
if (rows == 0) return;
if (row_shared) {
    const uint local_col = tid / uint(SGS);
    const uint seg = tid % uint(SGS);
    const uint col = uint(col_tile) * 32u + local_col;
    threadgroup bfloat* stage0 = stages;
    threadgroup bfloat* stage1 = stages + Cols * Stage;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        stage0, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        stage1, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
    auto b0 = bt0.slice<KS, Cols>(0, 0);
    auto b1 = bt1.slice<KS, Cols>(0, 0);
    device bfloat* xp = const_cast<device bfloat*>(x);
    auto a = tensor(xp + size_t(y_row) * K,
        dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = a.template slice<KS, RowTile>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    const int groups = K / 64;
    device const bfloat* scale_row = scales + (size_t(group) * N + col) * groups;
    device const bfloat* bias_row = biases + (size_t(group) * N + col) * groups;
    constexpr uint SegValues = KS / uint(SGS);
    device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(w) +
        (size_t(group) * N + col) * size_t(K * 6 / 8) + seg * (SegValues * 6 / 8);
#pragma unroll 1
    for (int step = 0; step < groups; ++step) {
        threadgroup bfloat* dst = ((step & 1) ? stage1 : stage0) +
            local_col * Stage + seg * SegValues;
        device const uint* packed = reinterpret_cast<device const uint*>(w_row + step * 48);
        const float scale = float(scale_row[step]);
        const float bias = float(bias_row[step]);
#pragma unroll
        for (uint part = 0; part < SegValues / 16; ++part) {
            giga_moe_mpp_q6_quads4(
                dst + part * 16,
                packed[part * 3],
                packed[part * 3 + 1],
                packed[part * 3 + 2],
                scale,
                bias
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto as = a.template slice<KS, RowTile>(step * KS, 0);
        if (step & 1) op.run(as, b1, acc);
        else op.run(as, b0, acc);
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        const size_t out_index = size_t(y_row + r) * N + uint(col_tile) * 32u + uint(c);
        if constexpr (SWIGLU) {
            out[out_index] = giga_moe_mpp_swiglu(float(gate[out_index]), float(acc[i]));
        } else {
            out[out_index] = bfloat(float(acc[i]));
        }
    }
} else {
    if (col_tile < 0 || col_tile >= ColumnTiles) return;
    threadgroup bfloat* stage = stages + sg * (Cols * Stage);
    device bfloat* xp = const_cast<device bfloat*>(x);
    const int column = col_tile * 32 + int(lane);
    if (rows <= 8) {
        giga_moe_mpp_q6_run<8, K, N, SWIGLU>(xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (rows <= 16) {
        giga_moe_mpp_q6_run<16, K, N, SWIGLU>(xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else if (ROWS > 24 && rows <= 24) {
        giga_moe_mpp_q6_run<24, K, N, SWIGLU>(xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    } else {
        giga_moe_mpp_q6_run<ushort(ROWS), K, N, SWIGLU>(xp, w, scales, biases, out, gate, stage, group, column, col_tile, y_row, int(rows), lane);
    }
}
"#;

pub(super) const Q6_DOWN_K768: &str = r#"
#pragma METAL fp math_mode(safe)
// Static fixed-shape Q6 affine down QMV replicating MLX qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int K = 768;
constexpr int N = 2560;
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int tile = int(threadgroup_position_in_grid.x);
const int slot = int(threadgroup_position_in_grid.y);
const int out_row = tile * (RPS * NSG) + int(simd) * RPS;
const size_t expert = ids[slot];
const device uint8_t* weight = (const device uint8_t*)w +
    (expert * N + out_row) * (K * 6 / 8) + int(lane) * 6;
const device bfloat* scale_ptr = scales +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* bias_ptr = biases +
    (expert * N + out_row) * (K / GS) + int(lane) / 8;
const device bfloat* xrow = x + size_t(slot) * K + int(lane) * 8;
float result[RPS];
for (int row = 0; row < RPS; ++row) result[row] = 0.0f;
for (int block = 0; block < 3; ++block) {
    const device bfloat* tx = xrow + block * 256;
    float xv[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; i += 4) {
        sum += tx[i] + tx[i + 1] + tx[i + 2] + tx[i + 3];
        xv[i] = tx[i];
        xv[i + 1] = tx[i + 1] / 64.0f;
        xv[i + 2] = tx[i + 2] / 16.0f;
        xv[i + 3] = tx[i + 3] / 4.0f;
    }
    for (int row = 0; row < RPS; ++row) {
        const device uint8_t* weights = weight + row * (K * 6 / 8) + block * 192;
        const float scale = float(scale_ptr[row * (K / GS) + block * 4]);
        const float bias = float(bias_ptr[row * (K / GS) + block * 4]);
        float accum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            const device uint8_t* q = weights + 3 * i;
            accum += (q[0] & 0x3f) * xv[4 * i];
            accum += (q[0] & 0xc0) * xv[4 * i + 1];
            accum += (q[1] & 0x0f) * (xv[4 * i + 1] * 256.0f);
            accum += (q[1] & 0xf0) * xv[4 * i + 2];
            accum += (q[2] & 0x03) * (xv[4 * i + 2] * 256.0f);
            accum += (q[2] & 0xfc) * xv[4 * i + 3];
        }
        result[row] += scale * accum + sum * bias;
    }
}
for (int row = 0; row < RPS; ++row) result[row] = simd_sum(result[row]);
if (lane == 0) {
    for (int row = 0; row < RPS; ++row) {
        out[slot * N + out_row + row] = bfloat(result[row]);
    }
}
"#;
