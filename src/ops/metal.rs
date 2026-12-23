pub(super) const MPP_Q8_DENSE_HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
inline void giga_qmm_mpp_word(threadgroup bfloat* dst, uint word, float4 scale, float4 bias) {
    float4 values = fma(float4(as_type<uchar4>(word)), scale, bias);
    *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(dst) = metal::vec<bfloat, 4>(values);
}
template <ushort RowTile, int K, int N>
__attribute__((always_inline)) inline void giga_qmm_mpp_run(
    device bfloat* xp,
    device const uint* w,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* out,
    threadgroup bfloat* stage,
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
        w + size_t(column) * (K / 4));
    device const bfloat* scale_row = scales + size_t(column) * groups;
    device const bfloat* bias_row = biases + size_t(column) * groups;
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
        giga_qmm_mpp_word(dst + 0, cur_lo.x, scale4, bias4);
        giga_qmm_mpp_word(dst + 4, cur_lo.y, scale4, bias4);
        giga_qmm_mpp_word(dst + 8, cur_lo.z, scale4, bias4);
        giga_qmm_mpp_word(dst + 12, cur_lo.w, scale4, bias4);
        giga_qmm_mpp_word(dst + 16, cur_hi.x, scale4, bias4);
        giga_qmm_mpp_word(dst + 20, cur_hi.y, scale4, bias4);
        giga_qmm_mpp_word(dst + 24, cur_hi.z, scale4, bias4);
        giga_qmm_mpp_word(dst + 28, cur_hi.w, scale4, bias4);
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
            out[size_t(base_row + r) * N + col_tile * 32 + uint(c)] = bfloat(float(acc[i]));
        }
    }
}
"#;

pub(super) const MPP_Q8_DENSE: &str = r#"
constexpr ushort Cols = 32;
constexpr ushort KS = 32;
threadgroup bfloat stages[SGS * 2 * Cols * KS];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col_tile = threadgroup_position_in_grid.x * SGS + sg;
if (col_tile >= N / 32) return;
const int y_row = int(threadgroup_position_in_grid.y) * int(RowTile);
if (y_row >= M) return;
const int rows = min(int(RowTile), M - y_row);
const uint column = col_tile * 32 + lane;
threadgroup bfloat* stage = stages + sg * (2 * Cols * KS);
device bfloat* xp = const_cast<device bfloat*>(x);
giga_qmm_mpp_run<RowTile, K, N>(
    xp, w, scales, biases, out, stage, int(column), int(col_tile), y_row, rows, lane);
"#;

pub(super) const GATED_NORM_UP_SILU: &str = r#"
#pragma METAL fp math_mode(safe)
// Replicates MLX gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4 for [16, 2560] and
// fused BF16 SiLU. Rows are split across 4 threadgroups of 256 threads.
const uint block = threadgroup_position_in_grid.x;
const uint local = thread_position_in_threadgroup.x;
const uint lane = local & 31u;
const uint sg = local >> 5;
const int out_row = int(block) * 4;
int bn = int(local) * 4;
float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (int iter = 0; iter < 2; ++iter) {
    float v_coeff[4];
    for (int tn = 0; tn < 4; ++tn) {
        v_coeff[tn] = float(normalized[bn + tn]);
    }
    for (int tm = 0; tm < 4; ++tm) {
        const device bfloat* row = up_weight + (out_row + tm) * 2560 + bn;
        for (int tn = 0; tn < 4; ++tn) {
            result[tm] += float(row[tn]) * v_coeff[tn];
        }
    }
    bn += 1024;
}
{
    float v_coeff[4];
    for (int tn = 0; tn < 4; ++tn) {
        const int k = bn + tn;
        v_coeff[tn] = k < 2560 ? float(normalized[k]) : 0.0f;
    }
    for (int tm = 0; tm < 4; ++tm) {
        const int base = (out_row + tm) * 2560;
        for (int tn = 0; tn < 4; ++tn) {
            const int k = bn + tn;
            const bfloat w = k < 2560 ? up_weight[base + k] : bfloat(0.0f);
            result[tm] += float(w) * v_coeff[tn];
        }
    }
}
for (int tm = 0; tm < 4; ++tm) {
    for (int s = 16; s >= 1; s >>= 1) {
        result[tm] += simd_shuffle_down(result[tm], ushort(s));
    }
}
threadgroup float partials[8 * 4];
if (lane == 0u) {
    for (int tm = 0; tm < 4; ++tm) {
        partials[int(sg) * 4 + tm] = result[tm];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u && lane == 0u) {
    for (int sgn = 1; sgn < 8; ++sgn) {
        for (int tm = 0; tm < 4; ++tm) {
            result[tm] += partials[sgn * 4 + tm];
        }
    }
    for (int tm = 0; tm < 4; ++tm) {
        const bfloat h = bfloat(result[tm]);
        auto sy = 1 / (1 + metal::exp(metal::abs(h)));
        const bfloat sig = h < 0 ? sy : 1 - sy;
        hidden[out_row + tm] = h * sig;
    }
}
"#;

pub(super) const GATED_NORM_DOWN_EPILOGUE: &str = r#"
#pragma METAL fp math_mode(safe)
// Replicates MLX gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4 for [2560, 16] and
// fuses the FP32 sigmoid gate, BF16 scaling and optional BF16 residual add.
const uint block = threadgroup_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const int thrM = int(lane / 4u);
const int thrN = int(lane % 4u);
const int out_row = int(block) * 32 + thrM * 4;
const int bn = thrN * 4;
float v_coeff[4];
for (int tn = 0; tn < 4; ++tn) {
    v_coeff[tn] = float(hidden[bn + tn]);
}
float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (int tm = 0; tm < 4; ++tm) {
    const device bfloat* row = down_weight + (out_row + tm) * 16 + bn;
    for (int tn = 0; tn < 4; ++tn) {
        result[tm] += float(row[tn]) * v_coeff[tn];
    }
}
for (int tm = 0; tm < 4; ++tm) {
    result[tm] += simd_shuffle_down(result[tm], 2);
    result[tm] += simd_shuffle_down(result[tm], 1);
}
if (thrN == 0) {
    for (int tm = 0; tm < 4; ++tm) {
        const int row = out_row + tm;
        const bfloat gate = bfloat(result[tm]);
        const float gf = float(gate);
        const float y = 1.0f / (1.0f + metal::exp(metal::abs(gf)));
        const float sf = (gf < 0.0f) ? y : 1.0f - y;
        const bfloat gate_bf = bfloat(sf);
        const bfloat scaled = normalized[row] * bfloat(2.0f);
        bfloat gated = scaled * gate_bf;
        if (ADD_RESIDUAL) {
            gated = residual[row] + gated;
        }
        out[row] = gated;
    }
}
"#;
