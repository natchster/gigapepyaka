pub(super) const MPP_Q8_DENSE_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_qmm_mpp_q8_word(threadgroup bfloat* dst, uint word, float4 scale, float4 bias) {
    float4 values = fma(float4(as_type<uchar4>(word)), scale, bias);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) = metal::vec<bfloat, 4>(values);
}
template <ushort RowTile>
__attribute__((always_inline)) inline void giga_qmm_mpp_q8_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    threadgroup bfloat* stage,
    int K,
    int N,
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
    const int groups = K / 64;
    device const uint4* w_vec = reinterpret_cast<device const uint4*>(
        w + size_t(column) * (K / 4));
    device const bfloat* scale_row = scales + size_t(column) * groups;
    device const bfloat* bias_row = biases + size_t(column) * groups;
    const int steps = groups;
    uint4 cur0 = w_vec[0];
    uint4 cur1 = w_vec[1];
    uint4 cur2 = w_vec[2];
    uint4 cur3 = w_vec[3];
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = stage + lane * Stage;
        float4 scale4 = float4(cur_scale);
        float4 bias4 = float4(cur_bias);
        giga_qmm_mpp_q8_word(dst + 0, cur0.x, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 4, cur0.y, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 8, cur0.z, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 12, cur0.w, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 16, cur1.x, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 20, cur1.y, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 24, cur1.z, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 28, cur1.w, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 32, cur2.x, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 36, cur2.y, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 40, cur2.z, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 44, cur2.w, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 48, cur3.x, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 52, cur3.y, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 56, cur3.z, scale4, bias4);
        giga_qmm_mpp_q8_word(dst + 60, cur3.w, scale4, bias4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (step + 1 < steps) {
            const int next = step + 1;
            cur0 = w_vec[next * 4];
            cur1 = w_vec[next * 4 + 1];
            cur2 = w_vec[next * 4 + 2];
            cur3 = w_vec[next * 4 + 3];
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
            out[size_t(base_row + r) * N + col_tile * 32 + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q8_DENSE: &str = r#"
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(w_shape[0]);
threadgroup bfloat stages[SGS * Cols * Stage];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= uint(N / 32)) return;
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile);
if (y_row >= M) return;
const int rows = min(int(RowTile), M - y_row);
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (Cols * Stage);
device bfloat* xp = const_cast<device bfloat*>(x);
giga_qmm_mpp_q8_run<RowTile>(
    xp, w, scales, biases, out, stage, K, N, int(column), int(col_tile), y_row, rows, lane);
"#;

pub(super) const MPP_Q4_DENSE_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_qmm_mpp_q4_word(threadgroup bfloat* dst, uint word, float scale, float bias) {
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
template <ushort RowTile>
__attribute__((always_inline)) inline void giga_qmm_mpp_q4_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    threadgroup bfloat* stage,
    int K,
    int N,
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
    const int groups = K / 64;
    device const uint4* w_vec = reinterpret_cast<device const uint4*>(
        w + size_t(column) * (K / 8));
    device const bfloat* scale_row = scales + size_t(column) * groups;
    device const bfloat* bias_row = biases + size_t(column) * groups;
    const int steps = groups;
    uint4 cur0 = w_vec[0];
    uint4 cur1 = w_vec[1];
    float cur_scale = float(scale_row[0]);
    float cur_bias = float(bias_row[0]);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        threadgroup bfloat* dst = stage + lane * Stage;
        giga_qmm_mpp_q4_word(dst + 0, cur0.x, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 8, cur0.y, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 16, cur0.z, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 24, cur0.w, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 32, cur1.x, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 40, cur1.y, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 48, cur1.z, cur_scale, cur_bias);
        giga_qmm_mpp_q4_word(dst + 56, cur1.w, cur_scale, cur_bias);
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
            out[size_t(base_row + r) * N + col_tile * 32 + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q4_DENSE: &str = r#"
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(w_shape[0]);
threadgroup bfloat stages[SGS * Cols * Stage];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= uint(N / 32)) return;
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile);
if (y_row >= M) return;
const int rows = min(int(RowTile), M - y_row);
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (Cols * Stage);
device bfloat* xp = const_cast<device bfloat*>(x);
giga_qmm_mpp_q4_run<RowTile>(
    xp, w, scales, biases, out, stage, K, N, int(column), int(col_tile), y_row, rows, lane);
"#;

pub(super) const GATED_NORM_UP_SILU: &str = r#"
#pragma METAL fp math_mode(safe)
// Replicates MLX gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4 for [16, K] and
// fused BF16 SiLU. Each of the 16 threadgroups owns one output row while
// keeping all 256 threads and the exact 8-simdgroup column split per row.
const uint block = threadgroup_position_in_grid.x;
const uint local = thread_position_in_threadgroup.x;
const uint lane = local & 31u;
const uint sg = local >> 5;
const int out_row = int(block);
int bn = int(local) * 4;
float result = 0.0f;
for (int iter = 0; iter < K / 1024; ++iter) {
    float v_coeff[4];
    for (int tn = 0; tn < 4; ++tn) {
        v_coeff[tn] = float(normalized[bn + tn]);
    }
    const device bfloat* row = up_weight + out_row * K + bn;
    for (int tn = 0; tn < 4; ++tn) {
        result += float(row[tn]) * v_coeff[tn];
    }
    bn += 1024;
}
{
    float v_coeff[4];
    for (int tn = 0; tn < 4; ++tn) {
        const int k = bn + tn;
        v_coeff[tn] = k < K ? float(normalized[k]) : 0.0f;
    }
    const int base = out_row * K;
    for (int tn = 0; tn < 4; ++tn) {
        const int k = bn + tn;
        const bfloat w = k < K ? up_weight[base + k] : bfloat(0.0f);
        result += float(w) * v_coeff[tn];
    }
}
for (int s = 16; s >= 1; s >>= 1) {
    result += simd_shuffle_down(result, ushort(s));
}
threadgroup float partials[8];
if (lane == 0u) {
    partials[int(sg)] = result;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
    for (int sgn = 1; sgn < 8; ++sgn) {
        result += partials[sgn];
    }
    const bfloat h = bfloat(result);
    auto sy = 1 / (1 + metal::exp(metal::abs(h)));
    const bfloat sig = h < 0 ? sy : 1 - sy;
    hidden[out_row] = h * sig;
}
"#;

pub(super) const GATED_NORM_DOWN_EPILOGUE: &str = r#"
#pragma METAL fp math_mode(safe)
// Replicates MLX gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4 for [W, 16] and
// fuses the FP32 sigmoid gate, BF16 scaling and optional BF16 residual add.
const uint block = threadgroup_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const int thrM = int(lane / 4u);
const int thrN = int(lane % 4u);
const int out_row = int(block) * 32 + thrM * 4;
const int bn = thrN * 4;
const bfloat4 hidden_v = *(const device bfloat4*)(hidden + bn);
float v_coeff[4];
for (int tn = 0; tn < 4; ++tn) {
    v_coeff[tn] = float(hidden_v[tn]);
}
float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (int tm = 0; tm < 4; ++tm) {
    const device bfloat* row = down_weight + (out_row + tm) * 16 + bn;
    const bfloat4 wv = *(const device bfloat4*)row;
    for (int tn = 0; tn < 4; ++tn) {
        result[tm] += float(wv[tn]) * v_coeff[tn];
    }
}
for (int tm = 0; tm < 4; ++tm) {
    result[tm] += simd_shuffle_down(result[tm], 2);
    result[tm] += simd_shuffle_down(result[tm], 1);
}
if (thrN == 0) {
    const bfloat4 norm_v = *(const device bfloat4*)(normalized + out_row);
    bfloat4 res_v = bfloat4(bfloat(0.0f));
    if (ADD_RESIDUAL) {
        res_v = *(const device bfloat4*)(residual + out_row);
    }
    bfloat4 out_v;
    for (int tm = 0; tm < 4; ++tm) {
        const bfloat gate = bfloat(result[tm]);
        const float gf = float(gate);
        const float y = 1.0f / (1.0f + metal::exp(metal::abs(gf)));
        const float sf = (gf < 0.0f) ? y : 1.0f - y;
        const bfloat gate_bf = bfloat(sf);
        const bfloat scaled = norm_v[tm] * bfloat(2.0f);
        bfloat gated = scaled * gate_bf;
        if (ADD_RESIDUAL) {
            gated = res_v[tm] + gated;
        }
        out_v[tm] = gated;
    }
    *(device bfloat4*)(out + out_row) = out_v;
}
"#;

pub(super) const GATED_NORM_NORM_UP_SILU: &str = r#"
#pragma METAL fp math_mode(safe)
// Fuses the exact stock MLX RMSNorm layout into each of the 16 up/SiLU
// threadgroups, leaving only the down epilogue as a second launch.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid & 31u;
const uint sg = tid >> 5;
const int block = int(threadgroup_position_in_grid.x);
constexpr int NUM_SG = THREADS / 32;
threadgroup float local_sums[32];
threadgroup float local_inv_mean[1];
threadgroup bfloat norm_shared[K];
threadgroup float up_partials[8];

float thread_x[4];
float acc = 0.0f;
const uint base = tid * 4u;
if (base + 4u <= uint(K)) {
    const bfloat4 xv = *(const device bfloat4*)(x + base);
    for (int i = 0; i < 4; ++i) {
        thread_x[i] = float(xv[i]);
        acc += thread_x[i] * thread_x[i];
    }
} else {
    for (int i = 0; i < 4; ++i) {
        const uint k = base + uint(i);
        thread_x[i] = k < uint(K) ? float(x[k]) : 0.0f;
        acc += thread_x[i] * thread_x[i];
    }
}
acc = simd_sum(acc);
if (lane == 0u) {
    local_sums[int(sg)] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    const float partial = lane < uint(NUM_SG) ? local_sums[lane] : 0.0f;
    const float total = simd_sum(partial);
    if (lane == 0u) {
        local_inv_mean[0] = metal::precise::rsqrt(total / float(K) + 1e-6f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv_mean = local_inv_mean[0];
if (base + 4u <= uint(K)) {
    const bfloat4 wv = *(const device bfloat4*)(norm_weight + base);
    for (int i = 0; i < 4; ++i) {
        const int k = int(base) + i;
        const bfloat value = wv[i] * static_cast<bfloat>(thread_x[i] * inv_mean);
        norm_shared[k] = value;
        if (block == 0) normalized[k] = value;
    }
} else {
    for (int i = 0; i < 4; ++i) {
        const int k = int(base) + i;
        if (k < K) {
            const bfloat value =
                norm_weight[k] * static_cast<bfloat>(thread_x[i] * inv_mean);
            norm_shared[k] = value;
            if (block == 0) normalized[k] = value;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 256u) {
    int bn = int(tid) * 4;
    float result = 0.0f;
    for (int iter = 0; iter < K / 1024; ++iter) {
        float v_coeff[4];
        for (int tn = 0; tn < 4; ++tn) {
            v_coeff[tn] = float(norm_shared[bn + tn]);
        }
        const bfloat4 wv = *(const device bfloat4*)(up_weight + block * K + bn);
        for (int tn = 0; tn < 4; ++tn) {
            result += float(wv[tn]) * v_coeff[tn];
        }
        bn += 1024;
    }
    {
        float v_coeff[4];
        for (int tn = 0; tn < 4; ++tn) {
            const int k = bn + tn;
            v_coeff[tn] = k < K ? float(norm_shared[k]) : 0.0f;
        }
        const int row_base = block * K;
        if (bn + 4 <= K) {
            const bfloat4 wv = *(const device bfloat4*)(up_weight + row_base + bn);
            for (int tn = 0; tn < 4; ++tn) {
                result += float(wv[tn]) * v_coeff[tn];
            }
        } else {
            for (int tn = 0; tn < 4; ++tn) {
                const int k = bn + tn;
                const bfloat w =
                    k < K ? up_weight[row_base + k] : bfloat(0.0f);
                result += float(w) * v_coeff[tn];
            }
        }
    }
    for (int s = 16; s >= 1; s >>= 1) {
        result += simd_shuffle_down(result, ushort(s));
    }
    if (lane == 0u) {
        up_partials[int(sg)] = result;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    float result = up_partials[0];
    for (int sgn = 1; sgn < 8; ++sgn) {
        result += up_partials[sgn];
    }
    const bfloat h = bfloat(result);
    auto sy = 1 / (1 + metal::exp(metal::abs(h)));
    const bfloat sig = h < 0 ? sy : 1 - sy;
    hidden[block] = h * sig;
}
"#;

pub(super) const DENSE_QMV: &str = r#"
#pragma METAL fp math_mode(safe)
// Exact affine M=1 dense QMV replicating MLX qmv_fast arithmetic.
// Copyright © 2023-2024 Apple Inc.
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
// Two simdgroups per threadgroup, one output row per simdgroup.
const int out_row = int(threadgroup_position_in_grid.x) * 2 + int(simd);
const int row_bytes = K * BITS / 8;
const int groups_per_row = K / GS;
const device uint8_t* weight = (const device uint8_t*)w + out_row * row_bytes;
const device bfloat* scale_ptr = scales + out_row * groups_per_row;
const device bfloat* bias_ptr = biases + out_row * groups_per_row;
float result = 0.0f;
if (BITS == 8) {
    weight += int(lane) * 8;
    scale_ptr += int(lane) / 8;
    bias_ptr += int(lane) / 8;
    const device bfloat* xp = x + int(lane) * 8;
    for (int block = 0; block < K / 256; ++block) {
        float xv[8];
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += xp[i];
            xv[i] = xp[i];
        }
        const float scale = float(*scale_ptr);
        const float bias = float(*bias_ptr);
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) accum += xv[i] * weight[i];
        result += scale * accum + sum * bias;
        weight += 256;
        scale_ptr += 4;
        bias_ptr += 4;
        xp += 256;
    }
} else {
    weight += int(lane) * 8;
    scale_ptr += int(lane) / 4;
    bias_ptr += int(lane) / 4;
    const device bfloat* xp = x + int(lane) * 16;
    for (int block = 0; block < K / 512; ++block) {
        float xv[16];
        float sum = 0.0f;
        for (int i = 0; i < 16; i += 4) {
            sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
            xv[i] = xp[i];
            xv[i + 1] = xp[i + 1] / 16.0f;
            xv[i + 2] = xp[i + 2] / 256.0f;
            xv[i + 3] = xp[i + 3] / 4096.0f;
        }
        const float scale = float(*scale_ptr);
        const float bias = float(*bias_ptr);
        const device uint16_t* wl = (const device uint16_t*)weight;
        float accum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            accum += (xv[4 * i] * (wl[i] & 0x000f) +
                xv[4 * i + 1] * (wl[i] & 0x00f0) +
                xv[4 * i + 2] * (wl[i] & 0x0f00) +
                xv[4 * i + 3] * (wl[i] & 0xf000));
        }
        result += scale * accum + sum * bias;
        weight += 256;
        scale_ptr += 8;
        bias_ptr += 8;
        xp += 512;
    }
}
result = simd_sum(result);
if (lane == 0) y[out_row] = bfloat(result);
"#;

pub(super) const DENSE_QMV_BA: &str = r#"
#pragma METAL fp math_mode(safe)
// Exact affine Q4 M=1 dense QMV plus one dense BF16 projection replicating
// MLX gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4 arithmetic.
constexpr int GS = 64;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const int grid_row = int(threadgroup_position_in_grid.x) * 2 + int(simd);
if (grid_row < 64) {
    const device bfloat* bw = ba_weight + grid_row * K;
    float total = 0.0f;
#pragma clang loop unroll(disable)
    for (int g = 0; g < 8; ++g) {
        const int tid = g * 32 + int(lane);
        int bn = tid * 4;
        float r = 0.0f;
#pragma clang loop unroll(disable)
        for (int i = 0; i < K / 1024; ++i) {
            for (int tn = 0; tn < 4; ++tn) {
                const int k = bn + tn;
                r += float(bw[k]) * float(x[k]);
            }
            bn += 1024;
        }
        if (bn < K) {
            for (int tn = 0; tn < 4; ++tn) {
                const int k = bn + tn;
                if (k < K) r += float(bw[k]) * float(x[k]);
                else r += 0.0f * 0.0f;
            }
        }
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            r += simd_shuffle_down(r, sn);
        }
        if (g == 0) total = r;
        else total += r;
    }
    if (lane == 0) ba[grid_row] = bfloat(total);
} else {
    const int out_row = grid_row - 64;
    const int row_bytes = K / 2;
    const int groups_per_row = K / GS;
    const device uint8_t* weight = (const device uint8_t*)w + out_row * row_bytes;
    const device bfloat* scale_ptr = scales + out_row * groups_per_row;
    const device bfloat* bias_ptr = biases + out_row * groups_per_row;
    float result = 0.0f;
        weight += int(lane) * 8;
        scale_ptr += int(lane) / 4;
        bias_ptr += int(lane) / 4;
        const device bfloat* xp = x + int(lane) * 16;
        for (int block = 0; block < K / 512; ++block) {
            float xv[16];
            float sum = 0.0f;
            for (int i = 0; i < 16; i += 4) {
                sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
                xv[i] = xp[i];
                xv[i + 1] = xp[i + 1] / 16.0f;
                xv[i + 2] = xp[i + 2] / 256.0f;
                xv[i + 3] = xp[i + 3] / 4096.0f;
            }
            const float scale = float(*scale_ptr);
            const float bias = float(*bias_ptr);
            const device uint16_t* wl = (const device uint16_t*)weight;
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                accum += (xv[4 * i] * (wl[i] & 0x000f) +
                    xv[4 * i + 1] * (wl[i] & 0x00f0) +
                    xv[4 * i + 2] * (wl[i] & 0x0f00) +
                    xv[4 * i + 3] * (wl[i] & 0xf000));
            }
            result += scale * accum + sum * bias;
            weight += 256;
            scale_ptr += 8;
            bias_ptr += 8;
            xp += 512;
        }
    result = simd_sum(result);
    if (lane == 0) y[out_row] = bfloat(result);
}
"#;

pub(super) const GREEDY_ARGMAX_BLOCKS: &str = r#"
#pragma METAL fp math_mode(safe)
// Exact BF16 greedy argmax partial reduction with fused NaN detection and
// first-index tie-breaking matching MLX ArgMax<bf16>.
constexpr int BLOCKS = 32;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int block = int(threadgroup_position_in_grid.x);
const int total = int(logits_shape[0]);
const int chunk = (((total + BLOCKS - 1) / BLOCKS) + 3) & ~3;
const int start = block * chunk;
int end = start + chunk;
if (end > total) end = total;
uint best_key = 0u;
uint best_idx = 0xffffffffu;
uint has_nan = 0u;
for (int idx = start + int(tid); idx < end; idx += 256) {
    const float value = float(logits[idx]);
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        has_nan = 1u;
    } else {
        const uint normalized = (bits & 0x7fffffffu) == 0u ? 0u : bits;
        const uint key = (normalized & 0x80000000u) != 0u
            ? ~normalized
            : (normalized | 0x80000000u);
        if (key > best_key || (key == best_key && uint(idx) < best_idx)) {
            best_key = key;
            best_idx = uint(idx);
        }
    }
}
const uint simd_key = simd_max(best_key);
const uint simd_candidate = best_key == simd_key ? best_idx : 0xffffffffu;
const uint simd_idx = simd_min(simd_candidate);
const uint simd_nan = simd_any(has_nan != 0u) ? 1u : 0u;
threadgroup uint group_keys[8];
threadgroup uint group_indices[8];
threadgroup uint group_nan[8];
if (lane == 0u) {
    group_keys[int(sg)] = simd_key;
    group_indices[int(sg)] = simd_idx;
    group_nan[int(sg)] = simd_nan;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    uint win_key = group_keys[0];
    uint win_idx = group_indices[0];
    uint nan = group_nan[0];
    for (int g = 1; g < 8; ++g) {
        const uint key = group_keys[g];
        const uint idx = group_indices[g];
        if (key > win_key || (key == win_key && idx < win_idx)) {
            win_key = key;
            win_idx = idx;
        }
        nan |= group_nan[g];
    }
    keys[block] = win_key;
    info[block] = (win_idx & 0x7fffffffu) | (nan != 0u ? 0x80000000u : 0u);
}
"#;

pub(super) const GREEDY_ARGMAX_FINAL: &str = r#"
#pragma METAL fp math_mode(safe)
// Exact final reduction over the 32 per-block greedy argmax partials.
const uint lane = thread_index_in_simdgroup;
const uint key = keys[lane];
const uint info = infos[lane];
const uint idx = info & 0x7fffffffu;
const bool nan = simd_any((info & 0x80000000u) != 0u);
const uint max_key = simd_max(key);
const uint candidate = key == max_key ? idx : 0xffffffffu;
const uint best_idx = simd_min(candidate);
if (lane == 0u) {
    token[0] = (nan || best_idx == 0xffffffffu) ? 0xffffffffu : best_idx;
}
"#;
