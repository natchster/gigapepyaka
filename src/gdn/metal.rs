// Metal sources for the Gated DeltaNet bindings in the parent module.

pub(super) const OUTPUT_NORM: &str = r#"
#pragma METAL fp math_mode(safe)
const uint lane = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.x;
const int token = row / HV;
const int head = row % HV;
const int base = row * D + lane * 4;
float values[4];
float acc = 0.0f;
for (int i = 0; i < 4; ++i) {
    values[i] = float(bfloat(out_in[base + i]));
    acc += values[i] * values[i];
}
acc = simd_sum(acc);
const float inv_mean = metal::precise::rsqrt(acc / D + 1e-6f);
const int key_head = head / R;
for (int i = 0; i < 4; ++i) {
    const int dim = lane * 4 + i;
    const float normalized = float(weight[dim]) * (values[i] * inv_mean);
    const int z_index = token * z_strides[0] + key_head * z_strides[1] +
        (head % R) * D + dim;
    const float z_value = float(z[z_index]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(z_value)));
    const float sigmoid = z_value < 0 ? y : 1.0f - y;
    const float scaled = normalized * 2.0f;
    gated[base + i] = bfloat(scaled * sigmoid);
}
"#;

pub(super) const DECODE_PREWORK: &str = r#"
#pragma METAL fp math_mode(safe)
// Adapted from oMLX v0.8.5 qwen35_gdn_prework (Apache-2.0), with GigaChat's
// packed QKVZ layout, BF16 convolution, FP32 normalization, and output gate layout.
constexpr int Hk = 16;
constexpr int Hv = 32;
constexpr int R = Hv / Hk;
constexpr int D = 128;
constexpr int HeadWidth = 2 * D * (1 + R);
constexpr int Mixed = D * (2 * Hk + Hv);
const uint lane = thread_index_in_simdgroup;
const int logical_head = threadgroup_position_in_grid.y;
const bool is_q = logical_head < Hk;
const bool is_k = logical_head >= Hk && logical_head < 2 * Hk;
const int head = is_q ? logical_head : (is_k ? logical_head - Hk : logical_head - 2 * Hk);
const int key_head = is_q || is_k ? head : head / R;
const int repeat = is_q || is_k ? 0 : head % R;
const int channel_base = is_q ? head * D
    : (is_k ? Hk * D + head * D : 2 * Hk * D + head * D);
const int qkv_base = key_head * HeadWidth + (is_q ? 0 : (is_k ? D : 2 * D + repeat * D));
bfloat activated[4];
float values[4];
float sum = 0.0f;
for (int i = 0; i < 4; ++i) {
    const int element = lane * 4 + i;
    const int channel = channel_base + element;
    bfloat x = bfloat(0.0f);
    for (int tap = 0; tap < 4; ++tap) {
        const bfloat value = tap < 3
            ? history_in[tap * Mixed + channel]
            : qkvz[qkv_base + element];
        const bfloat product = value * weight[channel * 4 + tap];
        x = product + x;
    }
    const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
    const bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
    activated[i] = x * sigmoid;
    values[i] = float(activated[i]);
    float square = values[i] * values[i];
    sum = square + sum;
    history_out[channel] = history_in[Mixed + channel];
    history_out[Mixed + channel] = history_in[2 * Mixed + channel];
    history_out[2 * Mixed + channel] = qkvz[qkv_base + element];
}
if (is_q || is_k) {
    sum = simd_sum(sum);
    const float scale = metal::precise::rsqrt(sum + 1e-6f);
    for (int r = 0; r < R; ++r) {
        const int value_head = head * R + r;
        for (int i = 0; i < 4; ++i) {
            const int element = lane * 4 + i;
            const int output_index = value_head * D + element;
            if (is_q) {
                q_out[output_index] = values[i] * scale;
            } else {
                k_out[output_index] = values[i] * scale;
            }
        }
    }
} else {
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        const int output_index = head * D + element;
        v_out[output_index] = activated[i];
        z_out[output_index] = qkvz[key_head * HeadWidth + (2 + R) * D + repeat * D + element];
    }
}
"#;

pub(super) const DECODE_PREWORK_PARAMS_TAIL: &str = r#"
if (logical_head == 2 * Hk) {
    const int param_head = lane;
    const int ba_base = (param_head / R) * (2 * R) + param_head % R;
    float rate = metal::precise::exp(float(a_log[param_head]));
    float a_value = float(ba[ba_base + R]) + float(dt_bias[param_head]);
    float max_value = metal::max(a_value, 0.0f);
    float min_value = metal::min(a_value, 0.0f);
    float exp_value = metal::precise::exp(min_value - max_value);
    float exp_plus_one = 1.0f + exp_value;
    float log1p_value = exp_plus_one == 1.0f
        ? exp_value
        : exp_value * (metal::precise::log(exp_plus_one) / (exp_plus_one - 1.0f));
    float softplus = max_value + log1p_value;
    float log_decay = -(rate * softplus);
    decay_out[param_head] = metal::precise::exp(log_decay);
    bfloat x = ba[ba_base];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
    beta_out[param_head] = x < 0 ? y : bfloat(1.0f) - y;
}
"#;

pub(super) const DECODE_HEAD: &str = r#"
#pragma METAL fp math_mode(safe)
// Fused single-token GDN decode head: convolution/RMS prework, decode
// beta/decay parameters, exact vec2 recurrence, and output RMSNorm/gating.
// One 256-thread threadgroup (8 simdgroups) owns one value head.
constexpr int Hk = 16;
constexpr int Hv = 32;
constexpr int R = Hv / Hk;
constexpr int D = 128;
constexpr int HeadWidth = 2 * D * (1 + R);
constexpr int Mixed = D * (2 * Hk + Hv);
const int head = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const int sg_id = tid / 32;
const int lane = int(thread_index_in_simdgroup);
const int key_head = head / R;
const int repeat = head % R;
threadgroup float q_shared[D];
threadgroup float k_shared[D];
threadgroup float v_shared[D];
threadgroup float z_shared[D];
threadgroup float out_shared[D];
threadgroup float beta_shared;
threadgroup float decay_shared;

if (sg_id == 0) {
    const int channel_base = key_head * D;
    const int qkv_base = key_head * HeadWidth;
    bfloat activated[4];
    float values[4];
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        const int channel = channel_base + element;
        bfloat x = bfloat(0.0f);
        for (int tap = 0; tap < 4; ++tap) {
            const bfloat value = tap < 3
                ? history_in[tap * Mixed + channel]
                : qkvz[qkv_base + element];
            const bfloat product = value * weight[channel * 4 + tap];
            x = product + x;
        }
        const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
        const bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
        activated[i] = x * sigmoid;
        values[i] = float(activated[i]);
        float square = values[i] * values[i];
        sum = square + sum;
        if (repeat == 0) {
            history_out[channel] = history_in[Mixed + channel];
            history_out[Mixed + channel] = history_in[2 * Mixed + channel];
            history_out[2 * Mixed + channel] = qkvz[qkv_base + element];
        }
    }
    sum = simd_sum(sum);
    const float scale = metal::precise::rsqrt(sum + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        q_shared[element] = values[i] * scale;
    }
}

if (sg_id == 1) {
    const int channel_base = Hk * D + key_head * D;
    const int qkv_base = key_head * HeadWidth + D;
    bfloat activated[4];
    float values[4];
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        const int channel = channel_base + element;
        bfloat x = bfloat(0.0f);
        for (int tap = 0; tap < 4; ++tap) {
            const bfloat value = tap < 3
                ? history_in[tap * Mixed + channel]
                : qkvz[qkv_base + element];
            const bfloat product = value * weight[channel * 4 + tap];
            x = product + x;
        }
        const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
        const bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
        activated[i] = x * sigmoid;
        values[i] = float(activated[i]);
        float square = values[i] * values[i];
        sum = square + sum;
        if (repeat == 0) {
            history_out[channel] = history_in[Mixed + channel];
            history_out[Mixed + channel] = history_in[2 * Mixed + channel];
            history_out[2 * Mixed + channel] = qkvz[qkv_base + element];
        }
    }
    sum = simd_sum(sum);
    const float scale = metal::precise::rsqrt(sum + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        k_shared[element] = values[i] * scale;
    }
}

if (sg_id == 2) {
    const int channel_base = 2 * Hk * D + head * D;
    const int qkv_base = key_head * HeadWidth + 2 * D + repeat * D;
    const int z_base = key_head * HeadWidth + (2 + R) * D + repeat * D;
    bfloat activated[4];
    for (int i = 0; i < 4; ++i) {
        const int element = lane * 4 + i;
        const int channel = channel_base + element;
        bfloat x = bfloat(0.0f);
        for (int tap = 0; tap < 4; ++tap) {
            const bfloat value = tap < 3
                ? history_in[tap * Mixed + channel]
                : qkvz[qkv_base + element];
            const bfloat product = value * weight[channel * 4 + tap];
            x = product + x;
        }
        const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
        const bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
        activated[i] = x * sigmoid;
        v_shared[element] = float(activated[i]);
        z_shared[element] = float(qkvz[z_base + element]);
        history_out[channel] = history_in[Mixed + channel];
        history_out[Mixed + channel] = history_in[2 * Mixed + channel];
        history_out[2 * Mixed + channel] = qkvz[qkv_base + element];
    }
}

if (sg_id == 3 && lane == 0) {
    const int param_head = head;
    const int ba_base = (param_head / R) * (2 * R) + param_head % R;
    float rate = metal::precise::exp(float(a_log[param_head]));
    float a_value = float(ba[ba_base + R]) + float(dt_bias[param_head]);
    float max_value = metal::max(a_value, 0.0f);
    float min_value = metal::min(a_value, 0.0f);
    float exp_value = metal::precise::exp(min_value - max_value);
    float exp_plus_one = 1.0f + exp_value;
    float log1p_value = exp_plus_one == 1.0f
        ? exp_value
        : exp_value * (metal::precise::log(exp_plus_one) / (exp_plus_one - 1.0f));
    float softplus = max_value + log1p_value;
    float log_decay = -(rate * softplus);
    decay_shared = metal::precise::exp(log_decay);
    bfloat x = ba[ba_base];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
    bfloat beta = x < 0 ? y : bfloat(1.0f) - y;
    beta_shared = float(beta);
}

threadgroup_barrier(mem_flags::mem_threadgroup);

const int row_in_simdgroup = lane / 4;
const int lane_in_row = lane & 3;
const int value_pair = sg_id * 8 + row_in_simdgroup;
const int value_dim = value_pair * 2;
float values0[32];
float values1[32];
for (int i = 0; i < 32; ++i) {
    int key_dim = lane_in_row * 8 + i / 4 + 32 * (i % 4);
    int index = (head * D + key_dim) * D + value_dim;
    float2 pair = *(device const float2*)(state_in + index);
    values0[i] = pair.x;
    values1[i] = pair.y;
}
const float decay_value = decay_shared;
const float beta_value = beta_shared;
float partial0[8];
float partial1[8];
for (int part = 0; part < 8; ++part) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int element = part * 4 + i;
        int key_dim = lane_in_row * 8 + part + 32 * i;
        const float k_value = k_shared[key_dim];
        values0[element] *= decay_value;
        values1[element] *= decay_value;
        float product0 = values0[element] * k_value;
        float product1 = values1[element] * k_value;
        acc0 += product0;
        acc1 += product1;
    }
    partial0[part] = acc0;
    partial1[part] = acc1;
}
float prediction0 =
    ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
    ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
float prediction1 =
    ((partial1[0] + partial1[1]) + (partial1[2] + partial1[3])) +
    ((partial1[4] + partial1[5]) + (partial1[6] + partial1[7]));
prediction0 += simd_shuffle_xor(prediction0, 1);
prediction1 += simd_shuffle_xor(prediction1, 1);
prediction0 += simd_shuffle_xor(prediction0, 2);
prediction1 += simd_shuffle_xor(prediction1, 2);
float delta0 = (v_shared[value_dim] - prediction0) * beta_value;
float delta1 = (v_shared[value_dim + 1] - prediction1) * beta_value;
for (int part = 0; part < 8; ++part) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int element = part * 4 + i;
        int key_dim = lane_in_row * 8 + part + 32 * i;
        const float k_value = k_shared[key_dim];
        const float q_value = q_shared[key_dim];
        float update0 = k_value * delta0;
        float update1 = k_value * delta1;
        values0[element] += update0;
        values1[element] += update1;
        float product0 = values0[element] * q_value;
        float product1 = values1[element] * q_value;
        acc0 += product0;
        acc1 += product1;
    }
    partial0[part] = acc0;
    partial1[part] = acc1;
}
float result0 =
    ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
    ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
float result1 =
    ((partial1[0] + partial1[1]) + (partial1[2] + partial1[3])) +
    ((partial1[4] + partial1[5]) + (partial1[6] + partial1[7]));
result0 += simd_shuffle_xor(result0, 1);
result1 += simd_shuffle_xor(result1, 1);
result0 += simd_shuffle_xor(result0, 2);
result1 += simd_shuffle_xor(result1, 2);
if (lane_in_row == 0) {
    out_shared[value_dim] = result0 / metal::sqrt(float(D));
    out_shared[value_dim + 1] = result1 / metal::sqrt(float(D));
}
for (int i = 0; i < 32; ++i) {
    int key_dim = lane_in_row * 8 + i / 4 + 32 * (i % 4);
    int index = (head * D + key_dim) * D + value_dim;
    *(device float2*)(state_out + index) = float2(values0[i], values1[i]);
}

threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg_id == 0) {
    float norm_values[4];
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
        norm_values[i] = float(bfloat(out_shared[lane * 4 + i]));
        acc += norm_values[i] * norm_values[i];
    }
    acc = simd_sum(acc);
    const float inv_mean = metal::precise::rsqrt(acc / D + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        const int dim = lane * 4 + i;
        const float normalized = float(norm_weight[dim]) * (norm_values[i] * inv_mean);
        const float z_value = z_shared[dim];
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(z_value)));
        const float sigmoid = z_value < 0 ? y : 1.0f - y;
        const float scaled = normalized * 2.0f;
        gated[head * D + dim] = bfloat(scaled * sigmoid);
    }
}
"#;

pub(super) const DIRECT_CONVOLUTION_STEP: &str = r#"
#pragma METAL fp math_mode(safe)
const uint channel = thread_position_in_grid.x;
const int channels = mixed_shape[0];
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    bfloat value = tap < 3
        ? history_in[tap * channels + channel]
        : mixed[channel];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[channel] = x * sigmoid;
history_out[channel] = history_in[channels + channel];
history_out[channels + channel] = history_in[2 * channels + channel];
history_out[2 * channels + channel] = mixed[channel];
"#;

pub(super) const DIRECT_CONVOLUTION_CHUNK: &str = r#"
#pragma METAL fp math_mode(safe)
const uint channel = thread_position_in_grid.x;
const int token = thread_position_in_grid.y;
const int tokens = mixed_shape[0];
const int channels = mixed_shape[1];
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    bfloat value = source < 3
        ? history_in[source * channels + channel]
        : mixed[(source - 3) * channels + channel];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[token * channels + channel] = x * sigmoid;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        history_out[row * channels + channel] = source < 3
            ? history_in[source * channels + channel]
            : mixed[(source - 3) * channels + channel];
    }
}
"#;

pub(super) const DIRECT_CONVOLUTION_CHUNK_VEC4: &str = r#"
#pragma METAL fp math_mode(safe)
const uint channel = thread_position_in_grid.x * 4;
const int token = thread_position_in_grid.y;
const int tokens = mixed_shape[0];
const int channels = mixed_shape[1];
bfloat4 x = bfloat4(bfloat(0.0f));
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    device const bfloat4* input = source < 3
        ? (device const bfloat4*)(history_in + source * channels + channel)
        : (device const bfloat4*)(mixed + (source - 3) * channels + channel);
    bfloat4 value = *input;
    bfloat4 taps = {
        weight[channel * 4 + tap],
        weight[(channel + 1) * 4 + tap],
        weight[(channel + 2) * 4 + tap],
        weight[(channel + 3) * 4 + tap],
    };
    bfloat4 product = value * taps;
    x = product + x;
}
bfloat4 result;
for (int lane = 0; lane < 4; ++lane) {
    bfloat value = x[lane];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(value)));
    bfloat sigmoid = value < 0 ? y : bfloat(1.0f) - y;
    result[lane] = value * sigmoid;
}
*(device bfloat4*)(conv + token * channels + channel) = result;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        device const bfloat4* input = source < 3
            ? (device const bfloat4*)(history_in + source * channels + channel)
            : (device const bfloat4*)(mixed + (source - 3) * channels + channel);
        *(device bfloat4*)(history_out + row * channels + channel) = *input;
    }
}
"#;

pub(super) const DIRECT_CONVOLUTION_CHUNK_QKVZ: &str = r#"
#pragma METAL fp math_mode(safe)
constexpr int KEY_WIDTH = H * D;
constexpr int QKVZ_HEAD = 2 * D * (1 + R);
const uint channel = thread_position_in_grid.x;
const int token = thread_position_in_grid.y;
const int tokens = qkvz_shape[0];
const int qkvz_width = qkvz_shape[1];
const int channels = history_in_shape[1];
int column;
if (channel < KEY_WIDTH) {
    column = (channel / D) * QKVZ_HEAD + channel % D;
} else if (channel < 2 * KEY_WIDTH) {
    int key = channel - KEY_WIDTH;
    column = (key / D) * QKVZ_HEAD + D + key % D;
} else {
    int value = channel - 2 * KEY_WIDTH;
    column = (value / (D * R)) * QKVZ_HEAD + 2 * D + value % (D * R);
}
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    bfloat value = source < 3
        ? history_in[source * channels + channel]
        : qkvz[(source - 3) * qkvz_width + column];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[token * channels + channel] = x * sigmoid;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        history_out[row * channels + channel] = source < 3
            ? history_in[source * channels + channel]
            : qkvz[(source - 3) * qkvz_width + column];
    }
}
"#;

pub(super) const DIRECT_CONVOLUTION_CHUNK_QKVZ_VEC4: &str = r#"
#pragma METAL fp math_mode(safe)
constexpr int KEY_WIDTH = H * D;
constexpr int QKVZ_HEAD = 2 * D * (1 + R);
const uint channel = thread_position_in_grid.x * 4;
const int token = thread_position_in_grid.y;
const int tokens = qkvz_shape[0];
const int qkvz_width = qkvz_shape[1];
const int channels = history_in_shape[1];
int column;
if (channel < KEY_WIDTH) {
    column = (channel / D) * QKVZ_HEAD + channel % D;
} else if (channel < 2 * KEY_WIDTH) {
    int key = channel - KEY_WIDTH;
    column = (key / D) * QKVZ_HEAD + D + key % D;
} else {
    int value = channel - 2 * KEY_WIDTH;
    column = (value / (D * R)) * QKVZ_HEAD + 2 * D + value % (D * R);
}
device const bfloat4* weight_vectors = (device const bfloat4*)(weight + channel * 4);
bfloat4 w0 = weight_vectors[0];
bfloat4 w1 = weight_vectors[1];
bfloat4 w2 = weight_vectors[2];
bfloat4 w3 = weight_vectors[3];
bfloat4 x = bfloat4(bfloat(0.0f));
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    device const bfloat4* input = source < 3
        ? (device const bfloat4*)(history_in + source * channels + channel)
        : (device const bfloat4*)(qkvz + (source - 3) * qkvz_width + column);
    bfloat4 value = *input;
    bfloat4 taps = { w0[tap], w1[tap], w2[tap], w3[tap] };
    bfloat4 product = value * taps;
    x = product + x;
}
bfloat4 result;
for (int lane = 0; lane < 4; ++lane) {
    bfloat value = x[lane];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(value)));
    bfloat sigmoid = value < 0 ? y : bfloat(1.0f) - y;
    result[lane] = value * sigmoid;
}
*(device bfloat4*)(conv + token * channels + channel) = result;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        device const bfloat4* input = source < 3
            ? (device const bfloat4*)(history_in + source * channels + channel)
            : (device const bfloat4*)(qkvz + (source - 3) * qkvz_width + column);
        *(device bfloat4*)(history_out + row * channels + channel) = *input;
    }
}
"#;

pub(super) const PREFILL_PROLOGUE: &str = r#"
#pragma METAL fp math_mode(safe)
constexpr int Hk = 16;
constexpr int Hv = 32;
constexpr int Dk = 128;
constexpr int Mixed = 8192;
const uint lane = thread_index_in_simdgroup;
const int key_head = thread_position_in_grid.y;
const int token = thread_position_in_grid.z;
float q_values[4];
float k_values[4];
float q_sum = 0.0f;
float k_sum = 0.0f;
for (int i = 0; i < 4; ++i) {
    int element = lane * 4 + i;
    int q_index = token * Mixed + key_head * Dk + element;
    q_values[i] = float(conv[q_index]);
    k_values[i] = float(conv[q_index + Hk * Dk]);
    float q_square = q_values[i] * q_values[i];
    float k_square = k_values[i] * k_values[i];
    q_sum = q_square + q_sum;
    k_sum = k_square + k_sum;
}
q_sum = simd_sum(q_sum);
k_sum = simd_sum(k_sum);
float q_scale = metal::precise::rsqrt(q_sum + 1e-6f);
float k_scale = metal::precise::rsqrt(k_sum + 1e-6f);
for (int repeat = 0; repeat < Hv / Hk; ++repeat) {
    int value_head = key_head * (Hv / Hk) + repeat;
    for (int i = 0; i < 4; ++i) {
        int element = lane * 4 + i;
        int output_index = (token * Hv + value_head) * Dk + element;
        q[output_index] = q_values[i] * q_scale;
        k[output_index] = k_values[i] * k_scale;
    }
}
if (lane < Hv / Hk) {
    int value_head = key_head * (Hv / Hk) + lane;
    int index = token * Hv + value_head;
    float rate = metal::precise::exp(float(a_log[value_head]));
    float a_value = float(a[index]) + float(dt_bias[value_head]);
    float max_value = metal::max(a_value, 0.0f);
    float min_value = metal::min(a_value, 0.0f);
    float exp_value = metal::precise::exp(min_value - max_value);
    float exp_plus_one = 1.0f + exp_value;
    float log1p_value = exp_plus_one == 1.0f
        ? exp_value
        : exp_value * (metal::precise::log(exp_plus_one) / (exp_plus_one - 1.0f));
    float softplus = max_value + log1p_value;
    float log_decay = -(rate * softplus);
    decay[index] = LOG_DECAY ? log_decay : metal::precise::exp(log_decay);
    bfloat x = b[index];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::precise::exp(metal::abs(x)));
    beta[index] = x < 0 ? y : bfloat(1.0f) - y;
}
"#;

pub(super) const RECURRENT_STEP: &str = r#"
constexpr int values_per_lane = (Dk + 31) / 32;
uint lane = thread_position_in_grid.x;
int value_dim = thread_position_in_grid.y;
int head = thread_position_in_grid.z;
float values[values_per_lane];
float prediction = 0.0f;
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = values_per_lane * lane + i;
    if (key_dim < Dk) {
        int index = (head * Dk + key_dim) * Dv + value_dim;
        values[i] = state_in[index] * decay[head];
        prediction += values[i] * k[head * Dk + key_dim];
    } else {
        values[i] = 0.0f;
    }
}
prediction = simd_sum(prediction);
bfloat x = b[head];
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat beta = x < 0 ? y : bfloat(1.0f) - y;
float delta = (float(v[head * Dv + value_dim]) - prediction) * float(beta);
float result = 0.0f;
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = values_per_lane * lane + i;
    if (key_dim < Dk) {
        int index = (head * Dk + key_dim) * Dv + value_dim;
        values[i] += k[head * Dk + key_dim] * delta;
        state_out[index] = values[i];
        result += values[i] * q[head * Dk + key_dim];
    }
}
result = simd_sum(result);
if (lane == 0) {
    out[head * Dv + value_dim] = result / metal::sqrt(float(Dk));
}
"#;

pub(super) const RECURRENT_PREFILL: &str = r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2025 Apple Inc. MIT license.
// Adapted from oxiglade/mlx-rs Qwen3.5 prefill.metal, revision f64029a0.
constexpr int Dk = 128;
constexpr int Dv = 128;
constexpr int Hv = 32;
constexpr int lanes_per_row = 4;
constexpr int rows_per_simdgroup = 32 / lanes_per_row;
constexpr int values_per_lane = Dk / lanes_per_row;
constexpr int partials_per_lane = values_per_lane / 4;
const int T = q_shape[0];
const int head = thread_position_in_grid.z;
const int lane = thread_index_in_simdgroup;
const int row_in_simdgroup = lane / lanes_per_row;
const int lane_in_row = lane & (lanes_per_row - 1);
const int value_dim = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
float values[values_per_lane];
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    values[i] = state_in[(head * Dk + key_dim) * Dv + value_dim];
}
for (int token = 0; token < T; ++token) {
    float partial[partials_per_lane];
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            values[element] *= decay[token * Hv + head];
            float product = values[element] * k[(token * Hv + head) * Dk + key_dim];
            acc += product;
        }
        partial[part] = acc;
    }
    float prediction =
        ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
        ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    prediction += simd_shuffle_xor(prediction, 1);
    prediction += simd_shuffle_xor(prediction, 2);
    float delta = (float(v[(token * Hv + head) * Dv + value_dim]) - prediction) *
        float(beta[token * Hv + head]);
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            float update = k[(token * Hv + head) * Dk + key_dim] * delta;
            values[element] += update;
            float product = values[element] * q[(token * Hv + head) * Dk + key_dim];
            acc += product;
        }
        partial[part] = acc;
    }
    float result =
        ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
        ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    result += simd_shuffle_xor(result, 1);
    result += simd_shuffle_xor(result, 2);
    if (lane_in_row == 0) {
        out[(token * Hv + head) * Dv + value_dim] = result / metal::sqrt(float(Dk));
    }
}
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    state_out[(head * Dk + key_dim) * Dv + value_dim] = values[i];
}
"#;

pub(super) const RECURRENT_PREFILL_VEC2: &str = r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2025 Apple Inc. MIT license.
// Adapted from RECURRENT_PREFILL with two adjacent value dimensions per
// thread, float2 state accesses, and shared q/k loads; each dimension keeps
// the exact original accumulation and shuffle-reduction order.
constexpr int Dk = 128;
constexpr int Dv = 128;
constexpr int Hv = 32;
constexpr int lanes_per_row = 4;
constexpr int rows_per_simdgroup = 32 / lanes_per_row;
constexpr int values_per_lane = Dk / lanes_per_row;
constexpr int partials_per_lane = values_per_lane / 4;
const int T = q_shape[0];
const int head = thread_position_in_grid.z;
const int lane = thread_index_in_simdgroup;
const int row_in_simdgroup = lane / lanes_per_row;
const int lane_in_row = lane & (lanes_per_row - 1);
const int value_pair = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
const int value_dim = value_pair * 2;
float values0[values_per_lane];
float values1[values_per_lane];
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    int index = (head * Dk + key_dim) * Dv + value_dim;
    float2 pair = *(device const float2*)(state_in + index);
    values0[i] = pair.x;
    values1[i] = pair.y;
}
for (int token = 0; token < T; ++token) {
    const float decay_value = decay[token * Hv + head];
    const float beta_value = float(beta[token * Hv + head]);
    float partial0[partials_per_lane];
    float partial1[partials_per_lane];
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            const float k_value = k[(token * Hv + head) * Dk + key_dim];
            values0[element] *= decay_value;
            values1[element] *= decay_value;
            float product0 = values0[element] * k_value;
            float product1 = values1[element] * k_value;
            acc0 += product0;
            acc1 += product1;
        }
        partial0[part] = acc0;
        partial1[part] = acc1;
    }
    float prediction0 =
        ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
        ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
    float prediction1 =
        ((partial1[0] + partial1[1]) + (partial1[2] + partial1[3])) +
        ((partial1[4] + partial1[5]) + (partial1[6] + partial1[7]));
    prediction0 += simd_shuffle_xor(prediction0, 1);
    prediction1 += simd_shuffle_xor(prediction1, 1);
    prediction0 += simd_shuffle_xor(prediction0, 2);
    prediction1 += simd_shuffle_xor(prediction1, 2);
    int v_index = (token * Hv + head) * Dv + value_dim;
    float delta0 = (float(v[v_index]) - prediction0) * beta_value;
    float delta1 = (float(v[v_index + 1]) - prediction1) * beta_value;
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            const float k_value = k[(token * Hv + head) * Dk + key_dim];
            const float q_value = q[(token * Hv + head) * Dk + key_dim];
            float update0 = k_value * delta0;
            float update1 = k_value * delta1;
            values0[element] += update0;
            values1[element] += update1;
            float product0 = values0[element] * q_value;
            float product1 = values1[element] * q_value;
            acc0 += product0;
            acc1 += product1;
        }
        partial0[part] = acc0;
        partial1[part] = acc1;
    }
    float result0 =
        ((partial0[0] + partial0[1]) + (partial0[2] + partial0[3])) +
        ((partial0[4] + partial0[5]) + (partial0[6] + partial0[7]));
    float result1 =
        ((partial1[0] + partial1[1]) + (partial1[2] + partial1[3])) +
        ((partial1[4] + partial1[5]) + (partial1[6] + partial1[7]));
    result0 += simd_shuffle_xor(result0, 1);
    result1 += simd_shuffle_xor(result1, 1);
    result0 += simd_shuffle_xor(result0, 2);
    result1 += simd_shuffle_xor(result1, 2);
    if (lane_in_row == 0) {
        int out_index = (token * Hv + head) * Dv + value_dim;
        out[out_index] = result0 / metal::sqrt(float(Dk));
        out[out_index + 1] = result1 / metal::sqrt(float(Dk));
    }
}
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    int index = (head * Dk + key_dim) * Dv + value_dim;
    *(device float2*)(state_out + index) = float2(values0[i], values1[i]);
}
"#;

pub(super) const CHUNKED_RECURRENT_PREFILL_C8: &str = r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2024 Apple Inc. MIT license.
// Non-NAX C=8 WY algorithm from MLX PR #4020, commit 1b49f198.
#define GIGA_AT(TILE, IDX) TILE.thread_elements()[IDX]
#define GIGA_SUB(TILE0, TILE1, TILE2)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) = GIGA_AT(TILE1, 0) - GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = GIGA_AT(TILE1, 1) - GIGA_AT(TILE2, 1); \
    }
#define GIGA_FMA(TILE0, S, TILE1, TILE2)                          \
    {                                                             \
        GIGA_AT(TILE0, 0) = S * GIGA_AT(TILE1, 0) + GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = S * GIGA_AT(TILE1, 1) + GIGA_AT(TILE2, 1); \
    }
#define GIGA_SCALE(TILE0, S)              \
    {                                     \
        GIGA_AT(TILE0, 0) *= S;           \
        GIGA_AT(TILE0, 1) *= S;           \
    }
#define GIGA_SCALE2(TILE0, S0, S1)        \
    {                                     \
        GIGA_AT(TILE0, 0) *= S0;          \
        GIGA_AT(TILE0, 1) *= S1;          \
    }
#define GIGA_SCALE_TRI(TILE0, S0, S1)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn > fm ? 0.0f : S0;        \
        GIGA_AT(TILE0, 1) *= fn + 1 > fm ? 0.0f : S1;    \
    }
#define GIGA_SCALE_TRIEQ(TILE0, S0, S1)                  \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn >= fm ? 0.0f : S0;       \
        GIGA_AT(TILE0, 1) *= fn + 1 >= fm ? 0.0f : S1;   \
    }
#define GIGA_LOAD_M(M, SRC, LD, B)                                      \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn + 1] : 0.0f);         \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);   \
    }
#define GIGA_LOAD_MT(M, SRC, LD, B)                                     \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fn < valid_rows ? (SRC)[fn * (LD) + fm] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fn + 1 < valid_rows ? (SRC)[(fn + 1) * (LD) + fm] : 0.0f);   \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]); \
    }
#define GIGA_PROCESS_CHUNK(B, VALID)                                               \
    {                                                                              \
        const short valid_rows = VALID;                                             \
        float g_val = thread_index_in_simdgroup < static_cast<uint>(valid_rows)     \
            ? log_decay_[thread_index_in_simdgroup * Hv]                            \
            : 0.0f;                                                                \
        float gamma_val = simd_prefix_inclusive_sum(g_val);                         \
        if (thread_index_in_simdgroup < C) {                                        \
            gamma[thread_index_in_simdgroup] = gamma_val;                           \
        }                                                                          \
        simdgroup_barrier(mem_flags::mem_threadgroup);                              \
        float gamma_fm = metal::fast::exp(gamma[fm]);                               \
        float gamma_fmdfn = metal::fast::exp(                                       \
            metal::min(gamma[fm] - gamma[fn], 0.0f));                               \
        float gamma_fmdfn1 = metal::fast::exp(                                      \
            metal::min(gamma[fm] - gamma[fn + 1], 0.0f));                           \
        float gamma_Cdfn = metal::fast::exp(gamma[C - 1] - gamma[fn]);              \
        float gamma_Cdfn1 = metal::fast::exp(gamma[C - 1] - gamma[fn + 1]);         \
        float gamma_C = metal::fast::exp(gamma[C - 1]);                             \
        float beta_fm = fm < valid_rows                                             \
            ? static_cast<float>(beta_[fm * Hv])                                    \
            : 0.0f;                                                                \
        KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                                \
            GIGA_LOAD_MT(KT_tile, k_ + kk, Dk * Hv, B)                              \
            simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);     \
        }                                                                          \
        KKtK_tile = KKt_tile;                                                       \
        GIGA_SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                               \
        simdgroup_float8x8 Tinv, P;                                                 \
        GIGA_AT(P, 0) = GIGA_AT(KKtK_tile, 0);                                      \
        GIGA_AT(P, 1) = GIGA_AT(KKtK_tile, 1);                                      \
        GIGA_SUB(Tinv, I_tile, KKtK_tile)                                           \
        _Pragma("unroll")                                                           \
        for (int step = 1; (1 << step) < C; ++step) {                               \
            simdgroup_multiply(P, P, P);                                            \
            simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                     \
        }                                                                          \
        WS_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                     \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                                \
            GIGA_SCALE(K_tile, beta_fm)                                             \
            simdgroup_multiply(W_tile, Tinv, K_tile);                               \
            GIGA_SCALE(W_tile, gamma_fm)                                            \
            simdgroup_multiply_accumulate(                                          \
                WS_tile, W_tile, S_tile[kk / 8], WS_tile);                          \
        }                                                                          \
        GIGA_SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                             \
        GIGA_LOAD_M(V_tile, v_, Dv * Hv, B)                                         \
        GIGA_SCALE(V_tile, beta_fm)                                                 \
        simdgroup_multiply(U_tile, Tinv, V_tile);                                   \
        GIGA_SUB(delta_tile, U_tile, WS_tile)                                       \
        tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(Q_tile, q_ + kk, Hv * Dk, B)                                \
            GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                               \
            simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);      \
            GIGA_SCALE(Q_tile, gamma_fm)                                            \
            simdgroup_multiply_accumulate(                                          \
                tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile);                        \
        }                                                                          \
        GIGA_SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                         \
        simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);    \
        if (fm < valid_rows) {                                                       \
            y_[fm * Hv * Dv + fn] = GIGA_AT(out_tile, 0) / metal::sqrt(float(Dk));  \
            y_[fm * Hv * Dv + fn + 1] =                                             \
                GIGA_AT(out_tile, 1) / metal::sqrt(float(Dk));                      \
        }                                                                          \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                               \
            GIGA_SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                            \
            simdgroup_multiply(KD_tile, K_tile, delta_tile);                        \
            GIGA_FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)              \
        }                                                                          \
    }

    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int Hv = 32;
    constexpr int C = 8;
    const int T = q_shape[0];
    const int hv_idx = thread_position_in_grid.z;
    const short qid = thread_index_in_simdgroup / 4;
    const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
    const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;
    const int dv_idx = thread_position_in_grid.y * C;
    const short sg_id = thread_position_in_threadgroup.y;

    auto q_ = q + hv_idx * Dk;
    auto k_ = k + hv_idx * Dk;
    auto v_ = v + hv_idx * Dv + dv_idx;
    auto y_ = out + hv_idx * Dv + dv_idx;
    auto beta_ = beta + hv_idx;
    auto log_decay_ = log_decay + hv_idx;
    auto i_state = state_in + hv_idx * Dk * Dv + dv_idx;
    auto o_state = state_out + hv_idx * Dk * Dv + dv_idx;

    simdgroup_float8x8 S_tile[Dk / 8];
    simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile;
    simdgroup_float8x8 W_tile, U_tile, WS_tile, delta_tile;
    simdgroup_float8x8 tmp_tile, QKt_tile, out_tile, KD_tile;
    simdgroup_float8x8 KKtK_tile, KKt_tile;
    threadgroup float gamma_all[C * 4];
    threadgroup float* gamma = gamma_all + sg_id * C;
    simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);
    GIGA_AT(I_tile, 0) = fm == fn ? 1.0f : 0.0f;
    GIGA_AT(I_tile, 1) = fm == fn + 1 ? 1.0f : 0.0f;

    _Pragma("unroll")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_load(S_tile[kk / 8], i_state + kk * Dv, Dv);
    }

    int t = 0;
    _Pragma("unroll")
    for (; t + C <= T; t += C) {
        GIGA_PROCESS_CHUNK(false, C)
        q_ += C * Hv * Dk;
        k_ += C * Hv * Dk;
        v_ += C * Hv * Dv;
        beta_ += C * Hv;
        log_decay_ += C * Hv;
        y_ += C * Hv * Dv;
    }
    if (t < T) {
        GIGA_PROCESS_CHUNK(true, short(T - t))
    }

    _Pragma("unroll")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_store(S_tile[kk / 8], o_state + kk * Dv, Dv);
    }
#undef GIGA_PROCESS_CHUNK
#undef GIGA_LOAD_MT
#undef GIGA_LOAD_M
#undef GIGA_SCALE_TRIEQ
#undef GIGA_SCALE_TRI
#undef GIGA_SCALE2
#undef GIGA_SCALE
#undef GIGA_FMA
#undef GIGA_SUB
#undef GIGA_AT
"#;

pub(super) const CHUNKED_RECURRENT_PREFILL_C8_SHARED: &str = r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2024 Apple Inc. MIT license.
// Non-NAX C=8 WY algorithm from MLX PR #4020, commit 1b49f198.
// Shared-work variant: one threadgroup holds SGS adjacent value slices. The
// threadgroup computes KKt/Tinv (simdgroup 0), QKt (simdgroup 1), and the
// sixteen W tiles (split across all simdgroups) once instead of redundantly
// in every value-slice simdgroup. Per-slice WS/U/delta/output/state arithmetic
// keeps the original operation and accumulation order. Fixed-trip loops use
// clang loop unroll(full) so S_tile stays in registers instead of dynamic-indexed
// local memory, preserving exact operation order bitwise.
#define GIGA_AT(TILE, IDX) TILE.thread_elements()[IDX]
#define GIGA_SUB(TILE0, TILE1, TILE2)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) = GIGA_AT(TILE1, 0) - GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = GIGA_AT(TILE1, 1) - GIGA_AT(TILE2, 1); \
    }
#define GIGA_FMA(TILE0, S, TILE1, TILE2)                          \
    {                                                             \
        GIGA_AT(TILE0, 0) = S * GIGA_AT(TILE1, 0) + GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = S * GIGA_AT(TILE1, 1) + GIGA_AT(TILE2, 1); \
    }
#define GIGA_SCALE(TILE0, S)              \
    {                                     \
        GIGA_AT(TILE0, 0) *= S;           \
        GIGA_AT(TILE0, 1) *= S;           \
    }
#define GIGA_SCALE2(TILE0, S0, S1)        \
    {                                     \
        GIGA_AT(TILE0, 0) *= S0;          \
        GIGA_AT(TILE0, 1) *= S1;          \
    }
#define GIGA_SCALE_TRI(TILE0, S0, S1)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn > fm ? 0.0f : S0;        \
        GIGA_AT(TILE0, 1) *= fn + 1 > fm ? 0.0f : S1;    \
    }
#define GIGA_SCALE_TRIEQ(TILE0, S0, S1)                  \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn >= fm ? 0.0f : S0;       \
        GIGA_AT(TILE0, 1) *= fn + 1 >= fm ? 0.0f : S1;   \
    }
#define GIGA_LOAD_M(M, SRC, LD, B)                                      \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn + 1] : 0.0f);         \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);   \
    }
#define GIGA_LOAD_MT(M, SRC, LD, B)                                     \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fn < valid_rows ? (SRC)[fn * (LD) + fm] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fn + 1 < valid_rows ? (SRC)[(fn + 1) * (LD) + fm] : 0.0f);   \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]); \
    }
#define GIGA_PROCESS_CHUNK(B, VALID, SLOT)                                         \
    {                                                                              \
        const short valid_rows = VALID;                                             \
        float g_val = thread_index_in_simdgroup < static_cast<uint>(valid_rows)     \
            ? log_decay_[thread_index_in_simdgroup * Hv]                            \
            : 0.0f;                                                                \
        float gamma_val = simd_prefix_inclusive_sum(g_val);                         \
        float gamma_fm_val = simd_shuffle(gamma_val, ushort(fm));                   \
        float gamma_fn_val = simd_shuffle(gamma_val, ushort(fn));                   \
        float gamma_fn1_val = simd_shuffle(gamma_val, ushort(fn + 1));              \
        float gamma_C_val = simd_shuffle(gamma_val, ushort(C - 1));                 \
        float gamma_fm = metal::fast::exp(gamma_fm_val);                            \
        float gamma_fmdfn = metal::fast::exp(                                       \
            metal::min(gamma_fm_val - gamma_fn_val, 0.0f));                         \
        float gamma_fmdfn1 = metal::fast::exp(                                      \
            metal::min(gamma_fm_val - gamma_fn1_val, 0.0f));                        \
        float gamma_Cdfn = metal::fast::exp(gamma_C_val - gamma_fn_val);            \
        float gamma_Cdfn1 = metal::fast::exp(gamma_C_val - gamma_fn1_val);          \
        float gamma_C = metal::fast::exp(gamma_C_val);                              \
        float beta_fm = fm < valid_rows                                             \
            ? static_cast<float>(beta_[fm * Hv])                                    \
            : 0.0f;                                                                 \
        simdgroup_float8x8 K_tile, KT_tile, Q_tile, V_tile, W_tile, U_tile, WS_tile; \
        simdgroup_float8x8 delta_tile, tmp_tile, QKt_tile, out_tile, KD_tile;       \
        const uint sg = thread_position_in_threadgroup.y;                           \
        if (sg == 0) {                                                              \
            simdgroup_float8x8 KKt_tile =                                           \
                make_filled_simdgroup_matrix<float, 8>(0.0f);                       \
            _Pragma("clang loop unroll(full)")                                      \
            for (int kk = 0; kk < Dk; kk += 8) {                                    \
                GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                            \
                GIGA_LOAD_MT(KT_tile, k_ + kk, Dk * Hv, B)                          \
                simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile); \
            }                                                                       \
            simdgroup_float8x8 KKtK_tile = KKt_tile;                                \
            GIGA_SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                           \
            simdgroup_float8x8 P;                                                   \
            GIGA_AT(P, 0) = GIGA_AT(KKtK_tile, 0);                                  \
            GIGA_AT(P, 1) = GIGA_AT(KKtK_tile, 1);                                  \
            simdgroup_float8x8 Tinv_shared_mat;                                     \
            GIGA_SUB(Tinv_shared_mat, I_tile, KKtK_tile)                            \
            _Pragma("clang loop unroll(full)")                                      \
            for (int step = 1; (1 << step) < C; ++step) {                           \
                simdgroup_multiply(P, P, P);                                        \
                simdgroup_multiply_accumulate(                                      \
                    Tinv_shared_mat, Tinv_shared_mat, P, Tinv_shared_mat);          \
            }                                                                       \
            shared_tinv[lane] = GIGA_AT(Tinv_shared_mat, 0);                       \
            shared_tinv[32 + lane] = GIGA_AT(Tinv_shared_mat, 1);                  \
        }                                                                          \
        if (sg == 1) {                                                              \
            QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                \
            _Pragma("clang loop unroll(full)")                                      \
            for (int kk = 0; kk < Dk; kk += 8) {                                    \
                GIGA_LOAD_M(Q_tile, q_ + kk, Hv * Dk, B)                            \
                GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                           \
                simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);  \
            }                                                                       \
            GIGA_SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                     \
            shared_qkt[(SLOT) * 64 + lane] = GIGA_AT(QKt_tile, 0);                 \
            shared_qkt[(SLOT) * 64 + 32 + lane] = GIGA_AT(QKt_tile, 1);            \
        }                                                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
        simdgroup_float8x8 Tinv;                                                    \
        GIGA_AT(Tinv, 0) = shared_tinv[lane];                                       \
        GIGA_AT(Tinv, 1) = shared_tinv[32 + lane];                                  \
        const int tiles_per_sg = (Dk / 8) / SGS;                                    \
        const int tile_base = int(sg) * tiles_per_sg;                               \
        for (int ti = 0; ti < tiles_per_sg; ++ti) {                                 \
            const int tile_idx = tile_base + ti;                                    \
            const int kk = tile_idx * 8;                                            \
            GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                                \
            GIGA_SCALE(K_tile, beta_fm)                                             \
            simdgroup_multiply(W_tile, Tinv, K_tile);                               \
            GIGA_SCALE(W_tile, gamma_fm)                                            \
            shared_w[tile_idx * 64 + lane] = GIGA_AT(W_tile, 0);                   \
            shared_w[tile_idx * 64 + 32 + lane] = GIGA_AT(W_tile, 1);              \
        }                                                                          \
        GIGA_SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
        WS_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                     \
        _Pragma("clang loop unroll(full)")                                          \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_AT(W_tile, 0) = shared_w[(kk / 8) * 64 + lane];                   \
            GIGA_AT(W_tile, 1) = shared_w[(kk / 8) * 64 + 32 + lane];              \
            simdgroup_multiply_accumulate(WS_tile, W_tile, S_tile[kk / 8], WS_tile); \
        }                                                                          \
        GIGA_LOAD_M(V_tile, v_, Dv * Hv, B)                                         \
        GIGA_SCALE(V_tile, beta_fm)                                                 \
        simdgroup_multiply(U_tile, Tinv, V_tile);                                   \
        GIGA_SUB(delta_tile, U_tile, WS_tile)                                       \
        tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        _Pragma("clang loop unroll(full)")                                          \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(Q_tile, q_ + kk, Hv * Dk, B)                                \
            GIGA_SCALE(Q_tile, gamma_fm)                                            \
            simdgroup_multiply_accumulate(tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile); \
        }                                                                          \
        GIGA_AT(QKt_tile, 0) = shared_qkt[(SLOT) * 64 + lane];                     \
        GIGA_AT(QKt_tile, 1) = shared_qkt[(SLOT) * 64 + 32 + lane];                \
        simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);    \
        if (fm < valid_rows) {                                                       \
            y_[fm * Hv * Dv + fn] = GIGA_AT(out_tile, 0) / metal::sqrt(float(Dk));  \
            y_[fm * Hv * Dv + fn + 1] =                                             \
                GIGA_AT(out_tile, 1) / metal::sqrt(float(Dk));                      \
        }                                                                          \
        _Pragma("clang loop unroll(full)")                                          \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                               \
            GIGA_SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                            \
            simdgroup_multiply(KD_tile, K_tile, delta_tile);                        \
            GIGA_FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)              \
        }                                                                          \
    }

    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int Hv = 32;
    constexpr int C = 8;
    const int T = q_shape[0];
    const int hv_idx = thread_position_in_grid.z;
    const short qid = thread_index_in_simdgroup / 4;
    const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
    const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;
    const int dv_idx = thread_position_in_grid.y * C;
    const uint lane = thread_index_in_simdgroup;

    auto q_ = q + hv_idx * Dk;
    auto k_ = k + hv_idx * Dk;
    auto v_ = v + hv_idx * Dv + dv_idx;
    auto y_ = out + hv_idx * Dv + dv_idx;
    auto beta_ = beta + hv_idx;
    auto log_decay_ = log_decay + hv_idx;
    auto i_state = state_in + hv_idx * Dk * Dv + dv_idx;
    auto o_state = state_out + hv_idx * Dk * Dv + dv_idx;

    simdgroup_float8x8 S_tile[Dk / 8];
    // Shared tiles use lane-major storage: element 0 at [lane], element 1 at [32 + lane].
    threadgroup float shared_tinv[64];
    threadgroup float shared_qkt[2 * 64];
    threadgroup float shared_w[(Dk / 8) * 64];
    simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);
    GIGA_AT(I_tile, 0) = fm == fn ? 1.0f : 0.0f;
    GIGA_AT(I_tile, 1) = fm == fn + 1 ? 1.0f : 0.0f;

    _Pragma("clang loop unroll(full)")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_load(S_tile[kk / 8], i_state + kk * Dv, Dv);
    }

    int t = 0;
    int qslot = 0;
    _Pragma("unroll")
    for (; t + C <= T; t += C) {
        GIGA_PROCESS_CHUNK(false, C, qslot)
        qslot ^= 1;
        q_ += C * Hv * Dk;
        k_ += C * Hv * Dk;
        v_ += C * Hv * Dv;
        beta_ += C * Hv;
        log_decay_ += C * Hv;
        y_ += C * Hv * Dv;
    }
    if (t < T) {
        GIGA_PROCESS_CHUNK(true, short(T - t), qslot)
    }

    _Pragma("clang loop unroll(full)")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_store(S_tile[kk / 8], o_state + kk * Dv, Dv);
    }
#undef GIGA_PROCESS_CHUNK
#undef GIGA_LOAD_MT
#undef GIGA_LOAD_M
#undef GIGA_SCALE_TRIEQ
#undef GIGA_SCALE_TRI
#undef GIGA_SCALE2
#undef GIGA_SCALE
#undef GIGA_FMA
#undef GIGA_SUB
#undef GIGA_AT
"#;
