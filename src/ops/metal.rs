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

pub(super) const MPP_Q6_DENSE_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_qmm_mpp_q6_quad24(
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
inline void giga_qmm_mpp_q6_quads4(
    threadgroup bfloat* dst,
    uint w0,
    uint w1,
    uint w2,
    float scale,
    float bias
) {
    giga_qmm_mpp_q6_quad24(dst, w0, scale, bias);
    giga_qmm_mpp_q6_quad24(dst + 4, (w0 >> 24) | (w1 << 8), scale, bias);
    giga_qmm_mpp_q6_quad24(dst + 8, (w1 >> 16) | (w2 << 16), scale, bias);
    giga_qmm_mpp_q6_quad24(dst + 12, w2 >> 8, scale, bias);
}
template <ushort RowTile>
__attribute__((always_inline)) inline void giga_qmm_mpp_q6_run(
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
    device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(w) +
        size_t(column) * size_t(K * 6 / 8);
    device const bfloat* scale_row = scales + size_t(column) * groups;
    device const bfloat* bias_row = biases + size_t(column) * groups;
#pragma unroll 1
    for (int step = 0; step < groups; ++step) {
        threadgroup bfloat* dst = stage + lane * Stage;
        device const uint4* packed = reinterpret_cast<device const uint4*>(w_row + step * 48);
        const uint4 p0 = packed[0];
        const uint4 p1 = packed[1];
        const uint4 p2 = packed[2];
        const float scale = float(scale_row[step]);
        const float bias = float(bias_row[step]);
        giga_qmm_mpp_q6_quads4(dst, p0.x, p0.y, p0.z, scale, bias);
        giga_qmm_mpp_q6_quads4(dst + 16, p0.w, p1.x, p1.y, scale, bias);
        giga_qmm_mpp_q6_quads4(dst + 32, p1.z, p1.w, p2.x, scale, bias);
        giga_qmm_mpp_q6_quads4(dst + 48, p2.y, p2.z, p2.w, scale, bias);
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
            out[size_t(base_row + r) * N + col_tile * 32 + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q6_DENSE: &str = r#"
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
giga_qmm_mpp_q6_run<RowTile>(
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

pub(super) const GATED_NORM_MULTIROW_HEADER: &str = r#"
#pragma METAL fp math_mode(safe)
// Exact fused multi-row GatedNorm low-rank MLP and epilogue. Replicates
// MLX 0.32.2 steel split-K BF16 matmul accumulation order for the
// [rows, GN_WIDTH] -> [rows, 16] up projection, BF16 SiLU, regular BF16
// K=16 down projection, FP32 gate sigmoid, BF16 scaling, and optional
// BF16 residual addition. The normalized input is produced by stock
// RMSNorm before this kernel.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline short2 giga_gn_frag_coord(uint lane) {
    const ushort qid = ushort(lane / 4u);
    const short fm = short((qid & 4u) + ((lane / 2u) % 4u));
    const short fn = short((qid & 2u) * 2u + (lane % 2u) * 2u);
    return short2(fn, fm);
}

inline void giga_gn_mma(
    thread metal::vec<float, 2>& acc,
    bfloat a0,
    bfloat a1,
    bfloat b0,
    bfloat b1
) {
    metal::simdgroup_matrix<bfloat, 8, 8> a_mat;
    metal::simdgroup_matrix<bfloat, 8, 8> b_mat;
    metal::simdgroup_matrix<float, 8, 8> c_mat;
    metal::simdgroup_matrix<float, 8, 8> d_mat;
    a_mat.thread_elements()[0] = a0;
    a_mat.thread_elements()[1] = a1;
    b_mat.thread_elements()[0] = b0;
    b_mat.thread_elements()[1] = b1;
    c_mat.thread_elements()[0] = acc[0];
    c_mat.thread_elements()[1] = acc[1];
    metal::simdgroup_multiply_accumulate(d_mat, a_mat, b_mat, c_mat);
    acc[0] = d_mat.thread_elements()[0];
    acc[1] = d_mat.thread_elements()[1];
}
"#;

pub(super) const GATED_NORM_MULTIROW: &str = r#"
constexpr int BK_ITERS = (GN_WIDTH / 16) / GN_PARTITIONS;
constexpr int PART_SIZE = BK_ITERS * 16;
constexpr int RMS_GROUPS = GN_WIDTH / 128;
const int tokens = int(x_shape[0]);
const int row_base = int(threadgroup_position_in_grid.x) * 8;
const int tid = int(thread_index_in_threadgroup);
const int warp = tid / 32;
const int lane = tid % 32;
const short2 coord = giga_gn_frag_coord(uint(lane));
const int fm = int(coord.y);
const int fn = int(coord.x);
using frag_t = metal::vec<float, 2>;
threadgroup float local_sums[8 * 32];
threadgroup float inv_rms[8];
threadgroup float partials[GN_PARTITIONS * 128];
threadgroup bfloat hidden_shared[8 * 20];

if (tid < 8 * 32) {
    local_sums[tid] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Exact MLX rms_single_row reduction tree: each logical RMS thread reads
// four contiguous values and sums their squares; warp sums reduce the 32
// threads per 128-element group, then a warp sums the 20 group values
// padded with zeros to 32 lanes.
for (int task = warp; task < 8 * RMS_GROUPS; task += GN_WARPS) {
    const int row_local = task / RMS_GROUPS;
    const int group = task % RMS_GROUPS;
    const int row = row_base + row_local;
    const int base = (group * 32 + lane) * 4;
    float acc = 0.0f;
    if (row < tokens) {
        const bfloat4 xv = *(const device bfloat4*)(x + size_t(row) * size_t(GN_WIDTH) + size_t(base));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xf = float(xv[i]);
            acc += xf * xf;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        local_sums[row_local * 32 + group] = acc;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (warp < 8) {
    const int row_local = warp;
    const float total = simd_sum(local_sums[row_local * 32 + lane]);
    if (lane == 0) {
        inv_rms[row_local] = metal::precise::rsqrt(total / float(GN_WIDTH) + 1e-6f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Up projection: each job computes one split-K partition for both 8-column
// hidden halves of the 8-row tile, loading each input value once.
const int up_row = row_base + fm;
const bool up_row_ok = up_row < tokens;
const float up_inv = inv_rms[fm];
const size_t up_row_base = size_t(up_row) * size_t(GN_WIDTH);
for (int p = warp; p < GN_PARTITIONS; p += GN_WARPS) {
    frag_t acc0 = frag_t(0.0f);
    frag_t acc1 = frag_t(0.0f);
    const int part_k = p * PART_SIZE;
    for (int it = 0; it < BK_ITERS; ++it) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k0 = part_k + it * 16 + sub * 8;
            bfloat a0 = bfloat(0.0f);
            bfloat a1 = bfloat(0.0f);
            if (up_row_ok) {
                const bfloat2 xv = *(const device bfloat2*)(x + up_row_base + size_t(k0 + fn));
                const bfloat2 wv = *(const device bfloat2*)(norm_weight + k0 + fn);
                a0 = wv[0] * static_cast<bfloat>(float(xv[0]) * up_inv);
                a1 = wv[1] * static_cast<bfloat>(float(xv[1]) * up_inv);
            }
            const size_t wbase0 = size_t(fn) * size_t(GN_WIDTH) + size_t(k0 + fm);
            const size_t wbase1 = size_t(8 + fn) * size_t(GN_WIDTH) + size_t(k0 + fm);
            giga_gn_mma(
                acc0, a0, a1,
                up_weight[wbase0], up_weight[wbase0 + size_t(GN_WIDTH)]);
            giga_gn_mma(
                acc1, a0, a1,
                up_weight[wbase1], up_weight[wbase1 + size_t(GN_WIDTH)]);
        }
    }
    const int element0 = fm * 16 + fn;
    partials[p * 128 + element0] = acc0[0];
    partials[p * 128 + element0 + 1] = acc0[1];
    const int element1 = fm * 16 + 8 + fn;
    partials[p * 128 + element1] = acc1[0];
    partials[p * 128 + element1 + 1] = acc1[1];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Reduce split-K partials in MLX's sequential partition order and apply
// the BF16 SiLU expression.
if (tid < 128) {
    float total = 0.0f;
    for (int p = 0; p < GN_PARTITIONS; ++p) {
        total += partials[p * 128 + tid];
    }
    const bfloat h = bfloat(total);
    auto sy = 1 / (1 + metal::exp(metal::abs(h)));
    const bfloat sig = h < 0 ? sy : 1 - sy;
    const int row_local = tid / 16;
    const int col = tid % 16;
    hidden_shared[row_local * 20 + col] = h * sig;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Down projection: distribute the width-column tiles over all warps and
// compute the 8-row by 8-column output tile with two sequential K=8 MMAs.
const int down_row = row_base + fm;
const bool down_row_ok = down_row < tokens;
const float down_inv = inv_rms[fm];
for (int tile = warp; tile < GN_WIDTH / 8; tile += GN_WARPS) {
    const int n0 = tile * 8;
    const size_t nrow = size_t(n0 + fn) * 16;
    const bfloat b00 = down_weight[nrow + size_t(fm)];
    const bfloat b01 = down_weight[nrow + 16 + size_t(fm)];
    const bfloat b10 = down_weight[nrow + 8 + size_t(fm)];
    const bfloat b11 = down_weight[nrow + 16 + 8 + size_t(fm)];
    const int shared_base = fm * 20 + fn;
    const bfloat a00 = hidden_shared[shared_base];
    const bfloat a01 = hidden_shared[shared_base + 1];
    const bfloat a10 = hidden_shared[shared_base + 8];
    const bfloat a11 = hidden_shared[shared_base + 9];
    frag_t acc = frag_t(0.0f);
    giga_gn_mma(acc, a00, a01, b00, b01);
    giga_gn_mma(acc, a10, a11, b10, b11);
    if (down_row_ok) {
        const size_t out_base = size_t(down_row) * size_t(GN_WIDTH) + size_t(n0 + fn);
        const bfloat2 xv = *(const device bfloat2*)(x + out_base);
        const bfloat2 wv = *(const device bfloat2*)(norm_weight + n0 + fn);
        const bfloat norm0 = wv[0] * static_cast<bfloat>(float(xv[0]) * down_inv);
        const bfloat norm1 = wv[1] * static_cast<bfloat>(float(xv[1]) * down_inv);
        const bfloat down0 = bfloat(acc[0]);
        const float gf0 = float(down0);
        const float y0 = 1.0f / (1.0f + metal::exp(metal::abs(gf0)));
        const float sf0 = (gf0 < 0.0f) ? y0 : 1.0f - y0;
        const bfloat gate0 = bfloat(sf0);
        bfloat gated0 = (norm0 * bfloat(2.0f)) * gate0;
        const bfloat down1 = bfloat(acc[1]);
        const float gf1 = float(down1);
        const float y1 = 1.0f / (1.0f + metal::exp(metal::abs(gf1)));
        const float sf1 = (gf1 < 0.0f) ? y1 : 1.0f - y1;
        const bfloat gate1 = bfloat(sf1);
        bfloat gated1 = (norm1 * bfloat(2.0f)) * gate1;
        if (GN_ADD_RESIDUAL) {
            const bfloat2 rv = *(const device bfloat2*)(residual + out_base);
            gated0 = rv[0] + gated0;
            gated1 = rv[1] + gated1;
        }
        *(device bfloat2*)(out + out_base) = bfloat2(gated0, gated1);
    }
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
} else if (BITS == 6) {
    weight += int(lane) * 6;
    scale_ptr += int(lane) / 8;
    bias_ptr += int(lane) / 8;
    const device bfloat* xp = x + int(lane) * 8;
    for (int block = 0; block < K / 256; ++block) {
        float xv[8];
        float sum = 0.0f;
        for (int i = 0; i < 8; i += 4) {
            sum += xp[i] + xp[i + 1] + xp[i + 2] + xp[i + 3];
            xv[i] = xp[i];
            xv[i + 1] = xp[i + 1] / 64.0f;
            xv[i + 2] = xp[i + 2] / 16.0f;
            xv[i + 3] = xp[i + 3] / 4.0f;
        }
        const float scale = float(*scale_ptr);
        const float bias = float(*bias_ptr);
        float accum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            const device uint8_t* q = weight + 3 * i;
            accum += (q[0] & 0x3f) * xv[4 * i];
            accum += (q[0] & 0xc0) * xv[4 * i + 1];
            accum += (q[1] & 0x0f) * (xv[4 * i + 1] * 256.0f);
            accum += (q[1] & 0xf0) * xv[4 * i + 2];
            accum += (q[2] & 0x03) * (xv[4 * i + 2] * 256.0f);
            accum += (q[2] & 0xfc) * xv[4 * i + 3];
        }
        result += scale * accum + sum * bias;
        weight += 192;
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
pub(super) const MPP_Q8_SHARED: &str = r#"
// Shared weight-stage Q8 dense matmul: one threadgroup loads and dequantizes
// each 32-column weight tile once into a double-buffered stage, and four
// simdgroups consume it for four consecutive 32-row activation tiles.
constexpr ushort RowTile = 32;
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
constexpr uint SGS = 4;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(w_shape[0]);
threadgroup bfloat stages[2 * Cols * Stage];
const uint col_tile = threadgroup_position_in_grid.x;
if (col_tile >= uint(N / 32)) return;
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
    stages, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
    stages + Cols * Stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
auto b0 = bt0.slice<KS, Cols>(0, 0);
auto b1 = bt1.slice<KS, Cols>(0, 0);
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile * SGS) +
    int(sg) * int(RowTile);
const bool active = y_row < M;
const int rows = active ? min(int(RowTile), M - y_row) : 0;
int base_row = active ? y_row + rows - int(RowTile) : M - int(RowTile);
if (base_row < 0) base_row = 0;
device bfloat* xp = const_cast<device bfloat*>(x);
auto a = tensor(xp + size_t(base_row) * K,
    dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<1>> op;
auto a0 = a.template slice<KS, RowTile>(0, 0);
auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const uint local_col = tid / SGS;
const uint seg = tid % SGS;
const uint col = col_tile * 32u + local_col;
const int groups = K / 64;
device const bfloat* scale_row = scales + size_t(col) * groups;
device const bfloat* bias_row = biases + size_t(col) * groups;
device const uint4* w4 = reinterpret_cast<device const uint4*>(w + size_t(col) * (K / 4));
uint4 cur = w4[seg];
float cur_scale = float(scale_row[0]);
float cur_bias = float(bias_row[0]);
const int steps = K / 64;
#pragma unroll 1
for (int step = 0; step < steps; ++step) {
    threadgroup bfloat* dst = stages + (step & 1) * (Cols * Stage) +
        local_col * Stage + seg * 16u;
    float4 scale4 = float4(cur_scale);
    float4 bias4 = float4(cur_bias);
    giga_qmm_mpp_q8_word(dst + 0, cur.x, scale4, bias4);
    giga_qmm_mpp_q8_word(dst + 4, cur.y, scale4, bias4);
    giga_qmm_mpp_q8_word(dst + 8, cur.z, scale4, bias4);
    giga_qmm_mpp_q8_word(dst + 12, cur.w, scale4, bias4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) {
        const int next = step + 1;
        cur_scale = float(scale_row[next]);
        cur_bias = float(bias_row[next]);
        cur = w4[next * 4 + int(seg)];
    }
    auto as = a.template slice<KS, RowTile>(step * KS, 0);
    if (step & 1) op.run(as, b1, acc);
    else op.run(as, b0, acc);
}
if (active) {
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            out[size_t(base_row + r) * N + col_tile * 32u + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q4_SHARED: &str = r#"
// Shared weight-stage Q4 counterpart to MPP_Q8_SHARED.
constexpr ushort RowTile = 32;
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
constexpr uint SGS = 4;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(w_shape[0]);
threadgroup bfloat stages[2 * Cols * Stage];
const uint col_tile = threadgroup_position_in_grid.x;
if (col_tile >= uint(N / 32)) return;
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
    stages, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
    stages + Cols * Stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
auto b0 = bt0.slice<KS, Cols>(0, 0);
auto b1 = bt1.slice<KS, Cols>(0, 0);
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile * SGS) +
    int(sg) * int(RowTile);
const bool active = y_row < M;
const int rows = active ? min(int(RowTile), M - y_row) : 0;
int base_row = active ? y_row + rows - int(RowTile) : M - int(RowTile);
if (base_row < 0) base_row = 0;
device bfloat* xp = const_cast<device bfloat*>(x);
auto a = tensor(xp + size_t(base_row) * K,
    dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<1>> op;
auto a0 = a.template slice<KS, RowTile>(0, 0);
auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const uint local_col = tid / SGS;
const uint seg = tid % SGS;
const uint col = col_tile * 32u + local_col;
const int groups = K / 64;
device const bfloat* scale_row = scales + size_t(col) * groups;
device const bfloat* bias_row = biases + size_t(col) * groups;
device const uint2* w2 = reinterpret_cast<device const uint2*>(w + size_t(col) * (K / 8));
uint2 cur = w2[seg];
float cur_scale = float(scale_row[0]);
float cur_bias = float(bias_row[0]);
const int steps = K / 64;
#pragma unroll 1
for (int step = 0; step < steps; ++step) {
    threadgroup bfloat* dst = stages + (step & 1) * (Cols * Stage) +
        local_col * Stage + seg * 16u;
    giga_qmm_mpp_q4_word(dst + 0, cur.x, cur_scale, cur_bias);
    giga_qmm_mpp_q4_word(dst + 8, cur.y, cur_scale, cur_bias);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < steps) {
        const int next = step + 1;
        cur_scale = float(scale_row[next]);
        cur_bias = float(bias_row[next]);
        cur = w2[next * 4 + int(seg)];
    }
    auto as = a.template slice<KS, RowTile>(step * KS, 0);
    if (step & 1) op.run(as, b1, acc);
    else op.run(as, b0, acc);
}
if (active) {
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            out[size_t(base_row + r) * N + col_tile * 32u + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q6_SHARED: &str = r#"
constexpr ushort RowTile = 32;
constexpr ushort Cols = 32;
constexpr ushort KS = 64;
constexpr ushort Stage = KS + 4;
constexpr uint SGS = 4;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int M = int(x_shape[0]);
const int K = int(x_shape[1]);
const int N = int(w_shape[0]);
threadgroup bfloat stages[2 * Cols * Stage];
const uint col_tile = threadgroup_position_in_grid.x;
if (col_tile >= uint(N / 32)) return;
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
    stages, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
    stages + Cols * Stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, Stage});
auto b0 = bt0.slice<KS, Cols>(0, 0);
auto b1 = bt1.slice<KS, Cols>(0, 0);
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile * SGS) +
    int(sg) * int(RowTile);
const bool active = y_row < M;
const int rows = active ? min(int(RowTile), M - y_row) : 0;
int base_row = active ? y_row + rows - int(RowTile) : M - int(RowTile);
if (base_row < 0) base_row = 0;
device bfloat* xp = const_cast<device bfloat*>(x);
auto a = tensor(xp + size_t(base_row) * K,
    dextents<int, 2>{K, int(RowTile)}, array<int, 2>{1, K});
constexpr auto desc = matmul2d_descriptor(RowTile, Cols, KS, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<1>> op;
auto a0 = a.template slice<KS, RowTile>(0, 0);
auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
const uint local_col = tid / SGS;
const uint seg = tid % SGS;
const uint col = col_tile * 32u + local_col;
const int groups = K / 64;
device const bfloat* scale_row = scales + size_t(col) * groups;
device const bfloat* bias_row = biases + size_t(col) * groups;
device const uint8_t* w_row = reinterpret_cast<device const uint8_t*>(w) +
    size_t(col) * size_t(K * 6 / 8) + seg * 12u;
#pragma unroll 1
for (int step = 0; step < groups; ++step) {
    threadgroup bfloat* dst = stages + (step & 1) * (Cols * Stage) +
        local_col * Stage + seg * 16u;
    device const uint* packed = reinterpret_cast<device const uint*>(w_row + step * 48);
    const float scale = float(scale_row[step]);
    const float bias = float(bias_row[step]);
    giga_qmm_mpp_q6_quads4(dst, packed[0], packed[1], packed[2], scale, bias);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto as = a.template slice<KS, RowTile>(step * KS, 0);
    if (step & 1) op.run(as, b1, acc);
    else op.run(as, b0, acc);
}
if (active) {
    const int shift = y_row - base_row;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto index = acc.get_multidimensional_index(i);
        const int r = int(index[1]);
        const int c = int(index[0]);
        if (r >= shift && r < shift + rows) {
            out[size_t(base_row + r) * N + col_tile * 32u + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;
