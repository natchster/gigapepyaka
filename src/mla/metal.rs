// Metal source for fused exact MLA legacy decode attention.

pub(super) const DECODE_ATTENTION_HEADER: &str = r#"
#pragma METAL fp math_mode(safe)
inline float giga_mla_max_op(float value, float total) {
    if (metal::isnan(value) || metal::isnan(total)) {
        return float(NAN);
    }
    return value > total ? value : total;
}
inline float giga_mla_simd_max(float value) {
    if (simd_any(value != value)) {
        return float(NAN);
    }
    return simd_max(value);
}
inline float giga_mla_col_sum_shared(
    const threadgroup float* probs, int size, uint lane
) {
    if (size == 1) {
        return probs[0];
    }
    if (size < 32) {
        const int rows_per_column = size < 8 ? size : 8;
        float result = 0.0f;
        for (int s = 0; s < size; s += rows_per_column) {
            result = probs[s] + result;
        }
        for (int y = 1; y < rows_per_column; ++y) {
            float partial = 0.0f;
            for (int s = y; s < size; s += rows_per_column) {
                partial = probs[s] + partial;
            }
            result = partial + result;
        }
        return result;
    }
    if (size <= 256) {
        float total = 0.0f;
        for (int s = int(lane); s < size; s += 32) {
            total = probs[s] + total;
        }
        return simd_sum(total);
    }
    float keep = 0.0f;
    for (int block = 0; block < 32; ++block) {
        float total = 0.0f;
        for (int s = block * 32 + int(lane); s < size; s += 1024) {
            total = probs[s] + total;
        }
        const float intermediate = simd_sum(total);
        if (int(lane) == block) {
            keep = intermediate + 0.0f;
        }
    }
    return simd_sum(keep);
}
inline float giga_mla_col_max_shared(
    const threadgroup float* probs, int size, uint lane
) {
    const float negative_infinity = -metal::numeric_limits<float>::infinity();
    if (size == 1) {
        return probs[0];
    }
    if (size < 32) {
        const int rows_per_column = size < 8 ? size : 8;
        float result = negative_infinity;
        for (int s = 0; s < size; s += rows_per_column) {
            result = giga_mla_max_op(probs[s], result);
        }
        for (int y = 1; y < rows_per_column; ++y) {
            float partial = negative_infinity;
            for (int s = y; s < size; s += rows_per_column) {
                partial = giga_mla_max_op(probs[s], partial);
            }
            result = giga_mla_max_op(partial, result);
        }
        return result;
    }
    if (size <= 256) {
        float total = negative_infinity;
        for (int s = int(lane); s < size; s += 32) {
            total = giga_mla_max_op(probs[s], total);
        }
        return giga_mla_simd_max(total);
    }
    float keep = negative_infinity;
    for (int block = 0; block < 32; ++block) {
        float total = negative_infinity;
        for (int s = block * 32 + int(lane); s < size; s += 1024) {
            total = giga_mla_max_op(probs[s], total);
        }
        const float intermediate = giga_mla_simd_max(total);
        if (int(lane) == block) {
            keep = giga_mla_max_op(intermediate, negative_infinity);
        }
    }
    return giga_mla_simd_max(keep);
}
"#;

pub(super) const DECODE_ATTENTION_SHORT: &str = r#"
const int head = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int simd_group = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int history = keys_shape[0];
threadgroup float probs[2048];
threadgroup float scalar_value;

const int query_base = head * 192;
float query_low[4];
for (int i = 0; i < 4; ++i) {
    query_low[i] = float(query[query_base + lane * 4 + i]);
}
float query_high[4];
if (lane < 16) {
    for (int i = 0; i < 4; ++i) {
        query_high[i] = float(query[query_base + 128 + lane * 4 + i]);
    }
}
for (int s = simd_group; s < history; s += 8) {
    const int key_base = (s * 32 + head) * 192;
    float partial = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float product =
            float(keys[key_base + lane * 4 + i]) * query_low[i];
        partial = product + partial;
    }
    if (lane < 16) {
        for (int i = 0; i < 4; ++i) {
            const float product =
                float(keys[key_base + 128 + lane * 4 + i]) * query_high[i];
            partial = product + partial;
        }
    }
    const float dot = simd_sum(partial);
    if (lane == 0) {
        probs[s] = dot * scale;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (history < 32) {
    if (tid == 0) {
        scalar_value = giga_mla_col_max_shared(probs, history, 0);
    }
} else if (simd_group == 0) {
    const float maximum =
        giga_mla_col_max_shared(probs, history, uint(lane));
    if (lane == 0) {
        scalar_value = maximum;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float maximum = scalar_value;
for (int s = tid; s < history; s += 256) {
    const float shifted = probs[s] - maximum;
    probs[s] = metal::precise::exp(shifted);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (history < 32) {
    if (tid == 0) {
        scalar_value = giga_mla_col_sum_shared(probs, history, 0);
    }
} else if (simd_group == 0) {
    const float total = giga_mla_col_sum_shared(probs, history, uint(lane));
    if (lane == 0) {
        scalar_value = total;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = scalar_value;
for (int s = tid; s < history; s += 256) {
    probs[s] = probs[s] / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int output_base = head * 128;
if (history == 1) {
    if (tid < 128) {
        const int d = tid;
        out[output_base + d] = probs[0] * float(values[output_base + d]);
    }
} else if (history < 32) {
    if (tid < 128) {
        const int d = tid;
        const int rows_per_column = history < 8 ? history : 8;
        float result = 0.0f;
        for (int s = 0; s < history; s += rows_per_column) {
            const float product =
                probs[s] * float(values[(s * 32 + head) * 128 + d]);
            result = product + result;
        }
        for (int y = 1; y < rows_per_column; ++y) {
            float partial = 0.0f;
            for (int s = y; s < history; s += rows_per_column) {
                const float product =
                    probs[s] * float(values[(s * 32 + head) * 128 + d]);
                partial = product + partial;
            }
            result = partial + result;
        }
        out[output_base + d] = result;
    }
} else if (history <= 256) {
    for (int group = 0; group < 2; ++group) {
        const int dim_base = simd_group * 16 + group * 8;
        float accumulators[8];
        for (int j = 0; j < 8; ++j) {
            accumulators[j] = 0.0f;
        }
        for (int s = lane; s < history; s += 32) {
            const float probability = probs[s];
            const int value_base = (s * 32 + head) * 128 + dim_base;
            for (int j = 0; j < 8; ++j) {
                const float product = probability * float(values[value_base + j]);
                accumulators[j] = product + accumulators[j];
            }
        }
        for (int j = 0; j < 8; ++j) {
            const float result = simd_sum(accumulators[j]);
            if (lane == 0) {
                out[output_base + dim_base + j] = result;
            }
        }
    }
} else {
    for (int group = 0; group < 2; ++group) {
        const int dim_base = simd_group * 16 + group * 8;
        float keep[8];
        for (int j = 0; j < 8; ++j) {
            keep[j] = 0.0f;
        }
        for (int block = 0; block < 32; ++block) {
            float accumulators[8];
            for (int j = 0; j < 8; ++j) {
                accumulators[j] = 0.0f;
            }
            for (int s = block * 32 + lane; s < history; s += 1024) {
                const float probability = probs[s];
                const int value_base = (s * 32 + head) * 128 + dim_base;
                for (int j = 0; j < 8; ++j) {
                    const float product =
                        probability * float(values[value_base + j]);
                    accumulators[j] = product + accumulators[j];
                }
            }
            for (int j = 0; j < 8; ++j) {
                const float intermediate = simd_sum(accumulators[j]);
                if (lane == block) {
                    keep[j] = intermediate + 0.0f;
                }
            }
        }
        for (int j = 0; j < 8; ++j) {
            const float result = simd_sum(keep[j]);
            if (lane == 0) {
                out[output_base + dim_base + j] = result;
            }
        }
    }
}
"#;

pub(super) const DECODE_ATTENTION_LONG_HEADER: &str = r#"#pragma METAL fp math_mode(safe)
inline float giga_mla_max_op(float value, float total) {
    if (metal::isnan(value) || metal::isnan(total)) {
        return float(NAN);
    }
    return value > total ? value : total;
}
inline float giga_mla_simd_max(float value) {
    if (simd_any(value != value)) {
        return float(NAN);
    }
    return simd_max(value);
}
"#;

pub(super) const DECODE_ATTENTION_LONG: &str = r#"
const int head = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int simd_group = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int history = keys_shape[0];
constexpr int NUM_SG = THREADS / 32;
const int raw_blocks = (history + 31) / 32;
const int active_blocks = raw_blocks < 32 ? raw_blocks : 32;
threadgroup float probs[2048];
threadgroup float block_partials[32];

const int query_base = head * 192;
float query_low[4];
for (int i = 0; i < 4; ++i) {
    query_low[i] = float(query[query_base + lane * 4 + i]);
}
float query_high[4];
if (lane < 16) {
    for (int i = 0; i < 4; ++i) {
        query_high[i] = float(query[query_base + 128 + lane * 4 + i]);
    }
}
for (int s = simd_group; s < history; s += NUM_SG) {
    const int key_base = (s * 32 + head) * 192;
    float partial = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float product =
            float(keys[key_base + lane * 4 + i]) * query_low[i];
        partial = product + partial;
    }
    if (lane < 16) {
        for (int i = 0; i < 4; ++i) {
            const float product =
                float(keys[key_base + 128 + lane * 4 + i]) * query_high[i];
            partial = product + partial;
        }
    }
    const float dot = simd_sum(partial);
    if (lane == 0) {
        probs[s] = dot * scale;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float negative_infinity = -metal::numeric_limits<float>::infinity();
for (int block = simd_group; block < active_blocks; block += NUM_SG) {
    float total = negative_infinity;
    for (int s = block * 32 + lane; s < history; s += 1024) {
        total = giga_mla_max_op(probs[s], total);
    }
    const float intermediate = giga_mla_simd_max(total);
    if (lane == 0) {
        block_partials[block] =
            giga_mla_max_op(intermediate, negative_infinity);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float keep_max =
    lane < active_blocks ? block_partials[lane] : negative_infinity;
const float maximum = giga_mla_simd_max(keep_max);
for (int s = tid; s < history; s += THREADS) {
    const float shifted = probs[s] - maximum;
    probs[s] = metal::precise::exp(shifted);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int block = simd_group; block < active_blocks; block += NUM_SG) {
    float total = 0.0f;
    for (int s = block * 32 + lane; s < history; s += 1024) {
        total = probs[s] + total;
    }
    const float intermediate = simd_sum(total);
    if (lane == 0) {
        block_partials[block] = intermediate + 0.0f;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float keep_sum = lane < active_blocks ? block_partials[lane] : 0.0f;
const float total = simd_sum(keep_sum);
for (int s = tid; s < history; s += THREADS) {
    probs[s] = probs[s] / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int output_base = head * 128;
constexpr int DIMS = 128 / NUM_SG;
constexpr int CHUNK = DIMS < 8 ? DIMS : 8;
float keep[DIMS];
for (int j = 0; j < DIMS; ++j) {
    keep[j] = 0.0f;
}
for (int block = 0; block < active_blocks; ++block) {
    for (int group = 0; group < DIMS; group += CHUNK) {
        const int dim_base = simd_group * DIMS + group;
        float accumulators[CHUNK];
        for (int j = 0; j < CHUNK; ++j) {
            accumulators[j] = 0.0f;
        }
        const int s0 = block * 32 + lane;
        if (history <= 1024) {
            if (s0 < history) {
                const float probability = probs[s0];
                const int value_base = (s0 * 32 + head) * 128 + dim_base;
                for (int j = 0; j < CHUNK; ++j) {
                    const float product =
                        probability * float(values[value_base + j]);
                    accumulators[j] = product + accumulators[j];
                }
            }
        } else {
            const float probability0 = probs[s0];
            const int value_base0 = (s0 * 32 + head) * 128 + dim_base;
            for (int j = 0; j < CHUNK; ++j) {
                const float product =
                    probability0 * float(values[value_base0 + j]);
                accumulators[j] = product + accumulators[j];
            }
            const int s1 = s0 + 1024;
            if (s1 < history) {
                const float probability1 = probs[s1];
                const int value_base1 = (s1 * 32 + head) * 128 + dim_base;
                for (int j = 0; j < CHUNK; ++j) {
                    const float product =
                        probability1 * float(values[value_base1 + j]);
                    accumulators[j] = product + accumulators[j];
                }
            }
        }
        for (int j = 0; j < CHUNK; ++j) {
            const float intermediate = simd_sum(accumulators[j]);
            if (lane == block) {
                keep[group + j] = intermediate + 0.0f;
            }
        }
    }
}
for (int j = 0; j < DIMS; ++j) {
    const float result = simd_sum(keep[j]);
    if (lane == 0) {
        out[output_base + simd_group * DIMS + j] = result;
    }
}
"#;

pub(super) const DENSE_HEADER: &str = r#"#pragma METAL fp math_mode(safe)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline short2 giga_mla_frag_coord(uint lane) {
    const ushort qid = ushort(lane / 4u);
    const short fm = short((qid & 4u) + ((lane / 2u) % 4u));
    const short fn = short((qid & 2u) * 2u + (lane % 2u) * 2u);
    return short2(fn, fm);
}

inline void giga_mla_mma_accum(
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

pub(super) const DENSE_QK: &str = r#"
const int n_tile = int(threadgroup_position_in_grid.x);
const int m_tile = int(threadgroup_position_in_grid.y);
const int head = int(threadgroup_position_in_grid.z);
const int tokens = int(queries_shape[0]);
const int history = int(keys_shape[0]);
const int tid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float As[64 * 20];
threadgroup float Bs[64 * 20];
const int load_row = tid / 2;
const int load_half = tid % 2;
const int m0 = m_tile * 64;
const int n0 = n_tile * 64;
const int position_value = int(position);
if (SKIP_UPPER && n0 > position_value + m0 + 63) {
    return;
}
const short2 coord = giga_mla_frag_coord(uint(lane));
const int fm = int(coord.y);
const int fn = int(coord.x);
const int tm = 8 * (sg / 2);
const int tn = 8 * (sg % 2);
using frag_t = metal::vec<float, 2>;
thread frag_t acc[16];
for (int i = 0; i < 16; ++i) {
    acc[i] = frag_t(0.0f);
}
for (int k_tile = 0; k_tile < 12; ++k_tile) {
    const int k0 = k_tile * 16;
    const int k_load = k0 + load_half * 8;
    const int q_base = ((m0 + load_row) * 32 + head) * 192 + k_load;
    const int k_base = ((n0 + load_row) * 32 + head) * 192 + k_load;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(queries + q_base);
    const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(keys + k_base);
    threadgroup float4* a4 =
        reinterpret_cast<threadgroup float4*>(As + load_row * 20 + load_half * 8);
    threadgroup float4* b4 =
        reinterpret_cast<threadgroup float4*>(Bs + load_row * 20 + load_half * 8);
    a4[0] = float4(q4[0]);
    a4[1] = float4(q4[1]);
    b4[0] = float4(k4[0]);
    b4[1] = float4(k4[1]);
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
                giga_mla_mma_accum(acc[i * 4 + j], afrag[i], bfrag[j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const float scale_value = scale;
if (!SKIP_UPPER) {
    const float neg_inf = -metal::numeric_limits<float>::infinity();
    for (int i = 0; i < 4; ++i) {
        const int row_local = tm + fm + i * 16;
        const int global_row = m0 + row_local;
        const int allowed_col = position_value + global_row;
        for (int j = 0; j < 4; ++j) {
            const int col_base = n0 + tn + fn + j * 16;
            for (int e = 0; e < 2; ++e) {
                const int global_col = col_base + e;
                float value = acc[i * 4 + j][e] * scale_value;
                if (global_col > allowed_col) {
                    value = neg_inf;
                }
                out[(size_t(head) * size_t(tokens) + size_t(global_row)) * size_t(history) + size_t(global_col)] = value;
            }
        }
    }
} else if (n0 + 63 <= position_value + m0) {
    for (int i = 0; i < 4; ++i) {
        const int row_local = tm + fm + i * 16;
        const int global_row = m0 + row_local;
        for (int j = 0; j < 4; ++j) {
            const int col_base = n0 + tn + fn + j * 16;
            for (int e = 0; e < 2; ++e) {
                const int global_col = col_base + e;
                out[(size_t(head) * size_t(tokens) + size_t(global_row)) * size_t(history) + size_t(global_col)] = acc[i * 4 + j][e] * scale_value;
            }
        }
    }
} else {
    for (int i = 0; i < 4; ++i) {
        const int row_local = tm + fm + i * 16;
        const int global_row = m0 + row_local;
        const int allowed_col = position_value + global_row;
        for (int j = 0; j < 4; ++j) {
            const int col_base = n0 + tn + fn + j * 16;
            for (int e = 0; e < 2; ++e) {
                const int global_col = col_base + e;
                if (global_col <= allowed_col) {
                    out[(size_t(head) * size_t(tokens) + size_t(global_row)) * size_t(history) + size_t(global_col)] = acc[i * 4 + j][e] * scale_value;
                }
            }
        }
    }
}
"#;

pub(super) const DENSE_SOFTMAX: &str = r#"
const int gid = int(threadgroup_position_in_grid.x);
const int lid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
const int tokens = int(scores_shape[1]);
const int history = int(scores_shape[2]);
const int head = gid / tokens;
const int row = gid % tokens;
const int allowed_col = int(position) + row;
const int gc = lid * 4;
threadgroup float local_max[32];
threadgroup float local_normalizer[32];
float ld[4];
const float neg_inf = -metal::numeric_limits<float>::infinity();
const size_t input_base =
    (size_t(head) * size_t(tokens) + size_t(row)) * size_t(history);
const bool lane_full = gc + 4 <= history;
if (lane_full && gc + 3 <= allowed_col) {
    const device float4* src =
        reinterpret_cast<const device float4*>(scores + input_base + size_t(gc));
    const float4 values4 = src[0];
    ld[0] = values4.x;
    ld[1] = values4.y;
    ld[2] = values4.z;
    ld[3] = values4.w;
} else {
    for (int i = 0; i < 4; ++i) {
        const int col = gc + i;
        ld[i] = (col < history && col <= allowed_col)
            ? scores[input_base + size_t(col)]
            : neg_inf;
    }
}
if (sg == 0) {
    local_max[lane] = neg_inf;
    local_normalizer[lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float maxval = -metal::numeric_limits<float>::max();
for (int i = 0; i < 4; ++i) {
    maxval = (maxval < ld[i]) ? ld[i] : maxval;
}
maxval = simd_max(maxval);
if (lane == 0) {
    local_max[sg] = maxval;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    maxval = simd_max(local_max[lane]);
    if (lane == 0) {
        local_max[0] = maxval;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
maxval = local_max[0];
float normalizer = 0.0f;
for (int i = 0; i < 4; ++i) {
    const int col = gc + i;
    const float exp_x = (col < history && col <= allowed_col)
        ? fast::exp(ld[i] - maxval)
        : 0.0f;
    ld[i] = exp_x;
    normalizer += exp_x;
}
normalizer = simd_sum(normalizer);
if (lane == 0) {
    local_normalizer[sg] = normalizer;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    normalizer = simd_sum(local_normalizer[lane]);
    if (lane == 0) {
        local_normalizer[0] = normalizer;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
normalizer = 1.0f / local_normalizer[0];
if (lane_full && gc + 3 <= allowed_col) {
    const float4 result = float4(
        ld[0] * normalizer,
        ld[1] * normalizer,
        ld[2] * normalizer,
        ld[3] * normalizer
    );
    *reinterpret_cast<device float4*>(out + input_base + size_t(gc)) = result;
} else {
    for (int i = 0; i < 4; ++i) {
        const int col = gc + i;
        if (col < history && col <= allowed_col) {
            out[input_base + size_t(col)] = ld[i] * normalizer;
        }
    }
}
"#;

pub(super) const DENSE_SOFTMAX_MULTI: &str = r#"
const int gid = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int warp = int(simdgroup_index_in_threadgroup);
const int tokens = int(scores_shape[1]);
const int history = int(scores_shape[2]);
const int head = gid / tokens;
const int row = gid % tokens;
const int allowed_col = int(position) + row;
const int groups = (history + 127) / 128;
threadgroup float local_max[32];
threadgroup float local_normalizer[32];
const float neg_inf = -metal::numeric_limits<float>::infinity();
const size_t input_base =
    (size_t(head) * size_t(tokens) + size_t(row)) * size_t(history);
float ld[4 * SLOTS];
#pragma clang loop unroll(full)
for (int slot = 0; slot < SLOTS; ++slot) {
    const int g = warp + slot * WARPS;
    if (g >= groups) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            ld[slot * 4 + i] = neg_inf;
        }
        continue;
    }
    const int gc = g * 128 + lane * 4;
    const bool lane_full = gc + 4 <= history;
    if (lane_full && gc + 3 <= allowed_col) {
        const device float4* src =
            reinterpret_cast<const device float4*>(scores + input_base + size_t(gc));
        const float4 values4 = src[0];
        ld[slot * 4 + 0] = values4.x;
        ld[slot * 4 + 1] = values4.y;
        ld[slot * 4 + 2] = values4.z;
        ld[slot * 4 + 3] = values4.w;
    } else {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const int col = gc + i;
            ld[slot * 4 + i] = (col < history && col <= allowed_col)
                ? scores[input_base + size_t(col)]
                : neg_inf;
        }
    }
    float maxval = -metal::numeric_limits<float>::max();
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        maxval = (maxval < ld[slot * 4 + i]) ? ld[slot * 4 + i] : maxval;
    }
    maxval = simd_max(maxval);
    if (lane == 0) {
        local_max[g] = maxval;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float maxval =
    simd_max((lane < groups) ? local_max[lane] : neg_inf);
#pragma clang loop unroll(full)
for (int slot = 0; slot < SLOTS; ++slot) {
    const int g = warp + slot * WARPS;
    if (g >= groups) {
        continue;
    }
    const int gc = g * 128 + lane * 4;
    float normalizer = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const int col = gc + i;
        const float exp_x = (col < history && col <= allowed_col)
            ? fast::exp(ld[slot * 4 + i] - maxval)
            : 0.0f;
        ld[slot * 4 + i] = exp_x;
        normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    if (lane == 0) {
        local_normalizer[g] = normalizer;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float normalizer =
    1.0f / simd_sum((lane < groups) ? local_normalizer[lane] : 0.0f);
#pragma clang loop unroll(full)
for (int slot = 0; slot < SLOTS; ++slot) {
    const int g = warp + slot * WARPS;
    if (g >= groups) {
        continue;
    }
    const int gc = g * 128 + lane * 4;
    const bool lane_full = gc + 4 <= history;
    if (lane_full && gc + 3 <= allowed_col) {
        const float4 result = float4(
            ld[slot * 4 + 0] * normalizer,
            ld[slot * 4 + 1] * normalizer,
            ld[slot * 4 + 2] * normalizer,
            ld[slot * 4 + 3] * normalizer
        );
        *reinterpret_cast<device float4*>(out + input_base + size_t(gc)) = result;
    } else {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const int col = gc + i;
            if (col < history && col <= allowed_col) {
                out[input_base + size_t(col)] = ld[slot * 4 + i] * normalizer;
            }
        }
    }
}
"#;

pub(super) const DENSE_PV: &str = r#"
const int m_tile = int(threadgroup_position_in_grid.y);
const int head = int(threadgroup_position_in_grid.z);
const int tokens = int(probs_shape[1]);
const int history = int(probs_shape[2]);
const int tid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float As[64 * 36];
threadgroup float Bs[32 * 132];
const int m0 = m_tile * 64;
const int position_value = int(position);
const short2 coord = giga_mla_frag_coord(uint(lane));
const int fm = int(coord.y);
const int fn = int(coord.x);
const int tm = 8 * (sg / 4);
const int tn = 8 * (sg % 4);
using frag_t = metal::vec<float, 2>;
thread frag_t acc[16];
for (int i = 0; i < 16; ++i) {
    acc[i] = frag_t(0.0f);
}
int k_tiles = (position_value + m0 + 63) / 32 + 1;
if (k_tiles > history / 32) {
    k_tiles = history / 32;
}
for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    const int k0 = k_tile * 32;
    {
        const int load_row = tid / 4;
        const int load_quarter = tid % 4;
        const int row_global = m0 + load_row;
        const int allowed_col = position_value + row_global;
        const int col_base = k0 + load_quarter * 8;
        const size_t p_base =
            (size_t(head) * size_t(tokens) + size_t(row_global)) *
                size_t(history);
        for (int sub = 0; sub < 2; ++sub) {
            const int col = col_base + sub * 4;
            const size_t offset = p_base + size_t(col);
            threadgroup float* dst =
                As + load_row * 36 + load_quarter * 8 + sub * 4;
            if (col + 3 <= allowed_col) {
                const float4 values4 =
                    *reinterpret_cast<const device float4*>(probs + offset);
                *reinterpret_cast<threadgroup float4*>(dst) = values4;
            } else if (col > allowed_col) {
                *reinterpret_cast<threadgroup float4*>(dst) = float4(0.0f);
            } else {
                for (int i = 0; i < 4; ++i) {
                    dst[i] = col + i <= allowed_col ? probs[offset + size_t(i)] : 0.0f;
                }
            }
        }
    }
    {
        const int brow = tid / 8;
        const int bgroup = tid % 8;
        const int k_global = k0 + brow;
        const int n_col = bgroup * 16;
        const size_t v_base =
            (size_t(k_global) * 32 + size_t(head)) * 128 + size_t(n_col);
        threadgroup float* dst = Bs + brow * 132 + n_col;
        const device bfloat4* src =
            reinterpret_cast<const device bfloat4*>(values + v_base);
        threadgroup float4* out4 = reinterpret_cast<threadgroup float4*>(dst);
        out4[0] = float4(src[0]);
        out4[1] = float4(src[1]);
        out4[2] = float4(src[2]);
        out4[3] = float4(src[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kh = 0; kh < 4; ++kh) {
        const int kb = kh * 8;
        const int k_start = k0 + kb;
        frag_t afrag[4];
        frag_t bfrag[4];
        for (int i = 0; i < 4; ++i) {
            const int row = tm + fm + i * 16;
            afrag[i] = frag_t(
                As[row * 36 + kb + fn],
                As[row * 36 + kb + fn + 1]
            );
        }
        for (int j = 0; j < 4; ++j) {
            const int ncol = tn + fn + j * 32;
            bfrag[j] = frag_t(
                Bs[(kb + fm) * 132 + ncol],
                Bs[(kb + fm) * 132 + ncol + 1]
            );
        }
        for (int i = 0; i < 4; ++i) {
            const int allowed_max = position_value + m0 + tm + i * 16 + 7;
            if (k_start <= allowed_max) {
                for (int j = 0; j < 4; ++j) {
                    giga_mla_mma_accum(acc[i * 4 + j], afrag[i], bfrag[j]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int i = 0; i < 4; ++i) {
    const int row = m0 + tm + fm + i * 16;
    for (int j = 0; j < 4; ++j) {
        const int col = tn + fn + j * 32;
        for (int e = 0; e < 2; ++e) {
            out[(size_t(row) * 32 + size_t(head)) * 128 + size_t(col + e)] =
                acc[i * 4 + j][e];
        }
    }
}
"#;
