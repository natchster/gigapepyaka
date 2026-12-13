// Paired Q6 tile arithmetic adapted from Gigapepyaka's MLX-derived offset kernel.
constexpr int BN = 32;
constexpr int BK = 32;
constexpr int LDS = 40;
constexpr int TM = BM / 8;
threadgroup bfloat Xs[BM * LDS];
threadgroup bfloat Ws0[BN * LDS];
threadgroup bfloat Ws1[BN * LDS];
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
device const uint8_t* w0_tile = (device const uint8_t*)w0 +
    (size_t(group) * N + n0 + w_row) * (K * 6 / 8) + w_pack * 3;
device const uint8_t* w1_tile = (device const uint8_t*)w1 +
    (size_t(group) * N + n0 + w_row) * (K * 6 / 8) + w_pack * 3;
device const bfloat* scale0_tile = scales0 + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* scale1_tile = scales1 + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* bias0_tile = biases0 + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* bias1_tile = biases1 + (size_t(group) * N + n0 + w_row) * (K / 64);
threadgroup bfloat* x_dst = Xs + x_row * LDS + x_col;
threadgroup bfloat* w0_dst = Ws0 + w_row * LDS + w_pack * 4;
threadgroup bfloat* w1_dst = Ws1 + w_row * LDS + w_pack * 4;
const uint sg = simdgroup_index_in_threadgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tn = 8 * short(sg);
simdgroup_float8x8 acc0[TM][2];
simdgroup_float8x8 acc1[TM][2];
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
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
    float scale0 = float(scale0_tile[k0 / 64]);
    float scale1 = float(scale1_tile[k0 / 64]);
    float bias0 = float(bias0_tile[k0 / 64]);
    float bias1 = float(bias1_tile[k0 / 64]);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
        const int k = k0 + i;
        const device uint8_t* q0 = w0_tile + (k / 4) * 3;
        const device uint8_t* q1 = w1_tile + (k / 4) * 3;
        int value0;
        int value1;
        switch (k % 4) {
            case 0:
                value0 = q0[0] & 0x3f;
                value1 = q1[0] & 0x3f;
                break;
            case 1:
                value0 = ((q0[0] >> 6) & 0x03) + ((q0[1] & 0x0f) << 2);
                value1 = ((q1[0] >> 6) & 0x03) + ((q1[1] & 0x0f) << 2);
                break;
            case 2:
                value0 = ((q0[1] >> 4) & 0x0f) + ((q0[2] & 0x03) << 4);
                value1 = ((q1[1] >> 4) & 0x0f) + ((q1[2] & 0x03) << 4);
                break;
            default:
                value0 = (q0[2] >> 2) & 0x3f;
                value1 = (q1[2] >> 2) & 0x3f;
        }
        w0_dst[i] = bfloat(value0 * scale0 + bias0);
        w1_dst[i] = bfloat(value1 * scale1 + bias1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup bfloat* a_base = Xs + fm * LDS + fn;
    const threadgroup bfloat* b0_base = Ws0 + fm + (tn + fn) * LDS;
    const threadgroup bfloat* b1_base = Ws1 + fm + (tn + fn) * LDS;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 a[TM], b0[2], b1[2];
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
            const threadgroup bfloat* bp0 = b0_base + j * 16 * LDS + kk;
            const threadgroup bfloat* bp1 = b1_base + j * 16 * LDS + kk;
            reinterpret_cast<thread float2&>(b0[j].thread_elements()) =
                float2(float(bp0[0]), float(bp0[LDS]));
            reinterpret_cast<thread float2&>(b1[j].thread_elements()) =
                float2(float(bp1[0]), float(bp1[LDS]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int jj = 0; jj < 2; ++jj) {
                const int j = (i % 2) ? 1 - jj : jj;
                simdgroup_multiply_accumulate(acc0[i][j], a[i], b0[j], acc0[i][j]);
                simdgroup_multiply_accumulate(acc1[i][j], a[i], b1[j], acc1[i][j]);
            }
        }
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        auto elements0 = acc0[i][j].thread_elements();
        auto elements1 = acc1[i][j].thread_elements();
        int row = i * 8 + fm;
        int column = n0 + tn + j * 16 + fn;
        if (row >= rows) continue;
#pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
            out0[size_t(y_row + row) * N + column + c] = bfloat(elements0[c]);
            out1[size_t(y_row + row) * N + column + c] = bfloat(elements1[c]);
        }
    }
}
