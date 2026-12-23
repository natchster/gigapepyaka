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

pub(super) const DECODE_ATTENTION: &str = r#"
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
