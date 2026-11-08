// WeVisOne-VL-2B native Metal 4.1 kernels.
// Includes Imagineer's Qwen3-VL Metal kernel sources by reference (PASSED via -I$(IMAGINEER_KERNELS)).
#include "ImagineerPrimitives.metal"
#include "ImagineerPrimitivesUtility.metal"
#include "ImagineerTextBF16.metal"
#include "ImagineerTextVisionPrimitives.metal"
#include "ImagineerVisionPrimitives.metal"
#include "ImagineerVisionReferencePrimitives.metal"

// ViT block MLP activation: gelu_pytorch_tanh.
kernel void wevis_gelu_tanh_bf16(
    device const bfloat *input [[buffer(0)]],
    device bfloat *output [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= count) return;
    float x = float(input[index]);
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    output[index] = bfloat(0.5f * x * (1.0f + metal::precise::tanh(inner)));
}

struct WeVisUnshuffleTapParams {
    uint gridH;
    uint gridW;
    uint hiddenSize; // 1024
    uint reserved;
};

// Unshuffle 2x2 block-local ViT pre-merge tap [gridH*gridW, 1024] BF16 into CHW [1024, gridH, gridW] FP32.
kernel void wevis_unshuffle_premerge_tap_f32(
    device const bfloat *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant WeVisUnshuffleTapParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint patch = gid.y;
    uint totalPatches = p.gridH * p.gridW;
    if (c >= p.hiddenSize || patch >= totalPatches) return;
    uint blocksW = p.gridW / 2u;
    uint blockIdx = patch / 4u;
    uint within = patch % 4u;
    uint by = blockIdx / blocksW;
    uint bx = blockIdx % blocksW;
    uint ly = within / 2u;
    uint lx = within % 2u;
    uint r = by * 2u + ly;
    uint col = bx * 2u + lx;
    output[(c * p.gridH + r) * p.gridW + col] = float(input[patch * p.hiddenSize + c]);
}

// Token embedding lookup: tokens[rows] -> output[rows, hidden] BF16.
kernel void wevis_embedding_lookup_bf16(
    device const uint *tokens [[buffer(0)]],
    device const bfloat *table [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant LinearParameters &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x, row = gid.y;
    if (col >= p.columns || row >= p.rows) return;
    uint tok = tokens[row];
    if (tok >= p.inner) {
        output[row * p.columns + col] = bfloat(0.0f);
        return;
    }
    output[row * p.columns + col] = table[size_t(tok) * p.columns + col];
}

// Fast coalesced BF16 GEMV for single-row decode projections (rows == 1, inner <= 6144):
// 4 SIMD groups (128 threads) per threadgroup, 1 output column per SIMD group.
kernel void wevis_bf16_gemv(
    device const bfloat *activation [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant LinearParameters &p [[buffer(3)]],
    uint groupPosition [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdgroupIndex [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sharedAct[6144];
    uint K = p.inner;
    for (uint i = threadIndex; i < K; i += 128u) {
        sharedAct[i] = float(activation[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col = groupPosition * 4u + simdgroupIndex;
    if (col >= p.columns) return;

    device const bfloat *wRow = weight + size_t(col) * K;
    float sum = 0.0f;
    for (uint k = lane; k < K; k += 32u) {
        sum += sharedAct[k] * float(wRow[k]);
    }
    float total = simd_sum(sum);
    if (lane == 0u) {
        output[col] = bfloat(total);
    }
}

// Full-vocabulary log-softmax partition of every FP32 logits row, in one reduction per row:
// logits [p.rows, p.columns] FP32 -> partition [p.rows] FP32, the layout the lm head writes. partition[row] is logsumexp over the WHOLE row, so
// logits[row, t] - partition[row] is that token's raw log probability with no subset, threshold or
// top-k truncation anywhere in the partition.
//
// One threadgroup of eight 32-lane SIMD groups per row. Each lane accumulates a strided
// portion of the full vocabulary with compensated FP32 summation. The owning Makefile uses
// safe math, precise FP32 functions and contract-off. Reduction order and resulting error
// remain subject to measurement on the actual device.
kernel void wevis_row_logsumexp_f32(
    device const float *logits [[buffer(0)]],
    device float *partition [[buffer(1)]],
    constant LinearParameters &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdgroupIndex [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint threadCount = 256;
    constexpr uint simdgroupCount = threadCount / 32;
    threadgroup float shared[simdgroupCount];
    threadgroup uint invalid[simdgroupCount];
    uint row = group.x;
    if (row >= p.rows) return;
    device const float *source = logits + size_t(row) * p.columns;

    float localMaximum = -INFINITY;
    uint localNonfinite = 0u;
    for (uint column = threadIndex; column < p.columns; column += threadCount) {
        const float value = source[column];
        localNonfinite |= isfinite(value) ? 0u : 1u;
        localMaximum = max(localMaximum, value);
    }
    float groupMaximum = simd_max(localMaximum);
    uint groupNonfinite = simd_max(localNonfinite);
    if (lane == 0u) {
        shared[simdgroupIndex] = groupMaximum;
        invalid[simdgroupIndex] = groupNonfinite;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = shared[0];
    uint anyNonfinite = 0u;
    for (uint index = 0u; index < simdgroupCount; ++index) {
        maximum = max(maximum, shared[index]);
        anyNonfinite |= invalid[index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Uniform branch across the threadgroup. No invalid vocabulary row may yield
    // finite-looking conditional probabilities, including non-selected logits.
    if (anyNonfinite != 0u) {
        if (threadIndex == 0u) partition[row] = as_type<float>(0x7fc00000u);
        return;
    }

    float sum = 0.0f;
    float compensation = 0.0f;
    for (uint column = threadIndex; column < p.columns; column += threadCount) {
        float term = exp(source[column] - maximum) - compensation;
        float next = sum + term;
        compensation = (next - sum) - term;
        sum = next;
    }
    float groupSum = simd_sum(sum);
    if (lane == 0u) shared[simdgroupIndex] = groupSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadIndex == 0u) {
        float total = 0.0f;
        for (uint index = 0u; index < simdgroupCount; ++index) total += shared[index];
        partition[row] = maximum + log(total);
    }
}

// =================================================================================================
// Prefill GEMM: 64 x 128 MPP tiles over device tensors with dynamic K, four SIMD groups.
// Same FP32 cooperative accumulation and the same per-element bfloat() (or float) store as
// imagineer_bf16_linear; only the tile shape and data movement differ. Requires inner % 32 == 0.
// activation [rows, inner] x weight [columns, inner]^T -> output [rows, columns].
// =================================================================================================
template <typename Output>
inline void wevis_linear_wide(device bfloat *activation, device bfloat *weight, device Output *output,
                              constant LinearParameters &parameters, uint2 tile)
{
    constexpr uint tileRows = 64, tileColumns = 128;
    auto left = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        activation, dextents<int, 2>(int(parameters.inner), int(parameters.rows)));
    auto right = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        weight, dextents<int, 2>(int(parameters.inner), int(parameters.columns)));
    constexpr auto descriptor = matmul2d_descriptor(
        tileRows, tileColumns, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> operation;
    auto a = left.slice(0, int(tile.y * tileRows));
    auto b = right.slice(0, int(tile.x * tileColumns));
    auto product = operation.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(a)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(b)>, float>();
    for (uint16_t index = 0; index < product.get_capacity(); ++index)
        if (product.is_valid_element(index)) product[index] = 0.0f;
    operation.run(a, b, product);
    for (uint16_t index = 0; index < product.get_capacity(); ++index) {
        if (!product.is_valid_element(index)) continue;
        auto coordinates = product.get_multidimensional_index(index);
        uint column = tile.x * tileColumns + uint(coordinates[0]);
        uint row = tile.y * tileRows + uint(coordinates[1]);
        if (row < parameters.rows && column < parameters.columns)
            output[size_t(row) * parameters.columns + column] = Output(product[index]);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void wevis_bf16_linear_wide(device bfloat *activation [[buffer(0)]], device bfloat *weight [[buffer(1)]],
                            device bfloat *output [[buffer(2)]],
                            constant LinearParameters &parameters [[buffer(3)]],
                            uint2 tile [[threadgroup_position_in_grid]])
{
    wevis_linear_wide<bfloat>(activation, weight, output, parameters, tile);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void wevis_bf16_linear_wide_f32(device bfloat *activation [[buffer(0)]], device bfloat *weight [[buffer(1)]],
                                device float *output [[buffer(2)]],
                                constant LinearParameters &parameters [[buffer(3)]],
                                uint2 tile [[threadgroup_position_in_grid]])
{
    wevis_linear_wide<float>(activation, weight, output, parameters, tile);
}

// =================================================================================================
// Decode GEMV over up to 16 activation rows (R-row variants, larger counts in row groups of 4). Every output element has ONE arithmetic definition,
// independent of R, of the column grouping and of the epilogue:
//   K is walked in 256-element passes; pass p belongs to SIMD group p % 4; lane L owns elements
//   [p*256 + L*8, +8). A lane's pass partial is x0*w0 + x1*w1 + ... + x7*w7 added left to right,
//   added to its running FP32 sum in pass order; simd_sum reduces the 32 lanes; the four SIMD
//   group sums are added s0 + s1 + s2 + s3. Contraction is off for the whole library.
// So row r of an R-row pass is bit-identical to the same row computed alone: a teacher-forced
// draft verified in one pass reproduces sequential greedy decoding exactly.
// Weights stream exactly once per pass for all R rows. Requires inner % 256 == 0.
// =================================================================================================
struct WeVisGemvParameters {
    uint rows;        // live activation rows, <= R
    uint columns;     // output columns of this dispatch (per segment for gate/up)
    uint inner;       // K
    uint split1;      // first column of segment 1 (q|k|v split), columns if unused
    uint split2;      // first column of segment 2
    uint outStride0;  // row stride (elements) of output 0
    uint outStride1;
    uint outStride2;
    uint rowGroups;   // ceil(rows / R): threadgroup t computes rows [R * (t % rowGroups), +R)
};

inline float wevis_bf16_lo(uint word) { return as_type<float>(word << 16); }
inline float wevis_bf16_hi(uint word) { return as_type<float>(word & 0xffff0000u); }

inline float wevis_chunk_dot(uint4 x, uint4 w)
{
    float partial = wevis_bf16_lo(x.x) * wevis_bf16_lo(w.x);
    partial = partial + wevis_bf16_hi(x.x) * wevis_bf16_hi(w.x);
    partial = partial + wevis_bf16_lo(x.y) * wevis_bf16_lo(w.y);
    partial = partial + wevis_bf16_hi(x.y) * wevis_bf16_hi(w.y);
    partial = partial + wevis_bf16_lo(x.z) * wevis_bf16_lo(w.z);
    partial = partial + wevis_bf16_hi(x.z) * wevis_bf16_hi(w.z);
    partial = partial + wevis_bf16_lo(x.w) * wevis_bf16_lo(w.w);
    partial = partial + wevis_bf16_hi(x.w) * wevis_bf16_hi(w.w);
    return partial;
}

// Mode 0: bf16 store into up to three column segments (fused q|k|v).
// Mode 1: residual: out = bf16(float(out) + float(bf16(dot))), in place, imagineer_add_bf16's rule.
// Mode 2: gate/up: out = bf16(float(bf16(silu(bf16(gate)))) * float(bf16(up))),
//         imagineer_text_silu_gate_bf16's rule; weight0 = gate, weight1 = up.
// Mode 3: FP32 store (lm_head logits).
template <ushort R, ushort C, ushort Mode>
inline void wevis_gemv_rows(device const bfloat *activation, device const bfloat *weight0,
                            device const bfloat *weight1, device const bfloat *weight2,
                            device void *output0, device void *output1, device void *output2,
                            constant WeVisGemvParameters &p, threadgroup float *reduction,
                            uint group, ushort tid, ushort sg, ushort lane)
{
    constexpr ushort S = 4;
    constexpr ushort W = (Mode == 2) ? 2 * C : C; // weight rows per threadgroup
    // Row groups of one column block are adjacent threadgroups, so a weight block streamed for
    // the first row group is still in cache for the next.
    const uint rowBase = (group % p.rowGroups) * R;
    const uint columnBase = (group / p.rowGroups) * C;
    const uint liveRows = p.rows - rowBase; // > 0 by construction of rowGroups
    activation += size_t(rowBase) * p.inner;
    float acc[R][W];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < R; ++r)
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < W; ++c) acc[r][c] = 0.0f;

    device const uint4 *rowsW[W];
    #pragma clang loop unroll(full)
    for (ushort c = 0; c < W; ++c) {
        uint column = columnBase + (Mode == 2 ? (c % C) : c);
        device const bfloat *base;
        if (Mode == 2) {
            base = (c < C ? weight0 : weight1) + size_t(min(column, p.columns - 1)) * p.inner;
        } else {
            uint clamped = min(column, p.columns - 1);
            if (clamped >= p.split2) base = weight2 + size_t(clamped - p.split2) * p.inner;
            else if (clamped >= p.split1) base = weight1 + size_t(clamped - p.split1) * p.inner;
            else base = weight0 + size_t(clamped) * p.inner;
        }
        rowsW[c] = reinterpret_cast<device const uint4 *>(base);
    }
    const uint passes = p.inner / 256u;
    for (uint pass = sg; pass < passes; pass += S) {
        const uint chunk = pass * 32u + lane; // uint4 index along K
        uint4 w[W];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < W; ++c) w[c] = rowsW[c][chunk];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < R; ++r) {
            if (r >= liveRows) break;
            const uint4 x = reinterpret_cast<device const uint4 *>(activation + size_t(r) * p.inner)[chunk];
            #pragma clang loop unroll(full)
            for (ushort c = 0; c < W; ++c) acc[r][c] = acc[r][c] + wevis_chunk_dot(x, w[c]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < R; ++r)
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < W; ++c) {
            float total = simd_sum(acc[r][c]);
            if (lane == 0) reduction[(sg * R + r) * W + c] = total;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint item = tid; item < uint(R) * C; item += S * 32u) {
        const uint r = item / C, c = item % C;
        const uint column = columnBase + c;
        if (r >= liveRows || column >= p.columns) continue;
        const uint row = rowBase + r;
        float sums[2];
        #pragma clang loop unroll(full)
        for (ushort part = 0; part < (Mode == 2 ? 2 : 1); ++part) {
            const uint wc = c + part * C;
            float total = reduction[(0 * R + r) * W + wc];
            total = total + reduction[(1 * R + r) * W + wc];
            total = total + reduction[(2 * R + r) * W + wc];
            total = total + reduction[(3 * R + r) * W + wc];
            sums[part] = total;
        }
        if (Mode == 0) {
            device bfloat *out;
            uint local;
            if (column >= p.split2) { out = (device bfloat *)output2 + size_t(row) * p.outStride2; local = column - p.split2; }
            else if (column >= p.split1) { out = (device bfloat *)output1 + size_t(row) * p.outStride1; local = column - p.split1; }
            else { out = (device bfloat *)output0 + size_t(row) * p.outStride0; local = column; }
            out[local] = bfloat(sums[0]);
        } else if (Mode == 1) {
            device bfloat *out = (device bfloat *)output0 + size_t(row) * p.outStride0 + column;
            const bfloat projected = bfloat(sums[0]);
            *out = bfloat(float(*out) + float(projected));
        } else if (Mode == 2) {
            const float value = float(bfloat(sums[0]));
            const bfloat activated = bfloat(value / (1.0f + exp(-value)));
            const bfloat up = bfloat(sums[1]);
            ((device bfloat *)output0)[size_t(row) * p.outStride0 + column] = bfloat(float(activated) * float(up));
        } else {
            ((device float *)output0)[size_t(row) * p.outStride0 + column] = sums[0];
        }
    }
}

#define WEVIS_GEMV(NAME, R, C, MODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] \
void NAME(device const bfloat *activation [[buffer(0)]], device const bfloat *weight0 [[buffer(1)]], \
          device const bfloat *weight1 [[buffer(2)]], device const bfloat *weight2 [[buffer(3)]], \
          device void *output0 [[buffer(4)]], device void *output1 [[buffer(5)]], \
          device void *output2 [[buffer(6)]], constant WeVisGemvParameters &p [[buffer(7)]], \
          uint group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float reduction[4 * R * ((MODE == 2) ? 2 * C : C)]; \
    wevis_gemv_rows<R, C, MODE>(activation, weight0, weight1, weight2, output0, output1, output2, p, \
                                reduction, group, tid, sg, lane); \
}
#define WEVIS_GEMV_MODES(SUFFIX, R, C) \
    WEVIS_GEMV(wevis_gemv_store_##SUFFIX, R, C, 0) \
    WEVIS_GEMV(wevis_gemv_residual_##SUFFIX, R, C, 1) \
    WEVIS_GEMV(wevis_gemv_gateup_##SUFFIX, R, ((C) > 1 ? (C) / 2 : 1), 2) \
    WEVIS_GEMV(wevis_gemv_f32_##SUFFIX, R, C, 3)
// Column grouping changes only which threadgroup computes a column, never its arithmetic.
WEVIS_GEMV_MODES(r1, 1, 8)
WEVIS_GEMV_MODES(r1c4, 1, 4)
WEVIS_GEMV_MODES(r1c2, 1, 2)
WEVIS_GEMV_MODES(r2, 2, 4)
WEVIS_GEMV_MODES(r4, 4, 2)

// =================================================================================================
// Decode q/k RMSNorm + interleaved M-RoPE + KV store for R rows, one SIMD group per (row, head).
// Heads 0..15 are query heads, 16..23 key heads (which also store their value head).
// The arithmetic is imagineer_text_rms_bf16 over 128 columns followed by
// imagineer_rope_mrope_interleaved_bf16, statement for statement, including the BF16 store of
// the normalized row before rotation.
// =================================================================================================
struct WeVisQKPrepareParameters {
    uint rows;
    uint startRow;      // KV cache row of input row 0
    uint headDimension; // 128
    float epsilon;
};

kernel void wevis_qk_norm_rope_store_bf16(
    device const bfloat *query [[buffer(0)]],      // [rows, 16, 128]
    device const bfloat *key [[buffer(1)]],        // [rows, 8, 128]
    device const bfloat *value [[buffer(2)]],      // [rows, 8, 128]
    device const bfloat *queryNorm [[buffer(3)]],
    device const bfloat *keyNorm [[buffer(4)]],
    device bfloat *queryRope [[buffer(5)]],        // [rows, 16, 128]
    device bfloat *keyCache [[buffer(6)]],
    device bfloat *valueCache [[buffer(7)]],
    device const uint *mropePositions [[buffer(8)]], // [rows][3]
    constant WeVisQKPrepareParameters &p [[buffer(9)]],
    constant float &theta [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x, unit = group.y;
    if (row >= p.rows || unit >= 24u || p.headDimension != 128u) return;
    const bool isQuery = unit < 16u;
    const uint head = isQuery ? unit : unit - 16u;
    device const bfloat *source = isQuery ? query + (row * 16u + head) * 128u
                                          : key + (row * 8u + head) * 128u;
    device const bfloat *weight = isQuery ? queryNorm : keyNorm;
    float sum = 0;
    for (uint c = lane; c < 128u; c += 32) {
        float v = float(source[c]);
        sum += v * v;
    }
    float inverse = rsqrt(simd_sum(sum) / float(p.headDimension) + p.epsilon);
    bfloat normalized[4];
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + 32u * i;
        bfloat n = bfloat(float(source[c]) * inverse);
        normalized[i] = bfloat(float(n) * float(weight[c]));
    }
    // Lane holds dims lane, lane+32 (first halves) and lane+64, lane+96 (second halves).
    bfloat rotated[4];
    const uint halfDimension = p.headDimension / 2;
    for (uint i = 0; i < 2; ++i) {
        const uint pair = lane + 32u * i;
        const uint axis = pair < 60 ? pair % 3 : 0;
        const float frequency = 1.0f / pow(theta, 2.0f * float(pair) / float(p.headDimension));
        const float angle = float(mropePositions[row * 3 + axis]) * frequency;
        const bfloat cosine = bfloat(cos(angle));
        const bfloat sine = bfloat(sin(angle));
        const float first = float(normalized[i]);
        const float second = float(normalized[i + 2]);
        const bfloat left = bfloat(first * float(cosine));
        const bfloat rot = bfloat(-second * float(sine));
        const bfloat right = bfloat(second * float(cosine));
        const bfloat crossed = bfloat(first * float(sine));
        rotated[i] = bfloat(float(left) + float(rot));
        rotated[i + 2] = bfloat(float(right) + float(crossed));
        (void)halfDimension;
    }
    if (isQuery) {
        device bfloat *out = queryRope + (row * 16u + head) * 128u;
        for (uint i = 0; i < 4; ++i) out[lane + 32u * i] = rotated[i];
    } else {
        const uint cacheBase = (p.startRow + row) * 1024u + head * 128u;
        device const bfloat *v = value + (row * 8u + head) * 128u;
        for (uint i = 0; i < 4; ++i) {
            keyCache[cacheBase + lane + 32u * i] = rotated[i];
            valueCache[cacheBase + lane + 32u * i] = v[lane + 32u * i];
        }
    }
}

// =================================================================================================
// Greedy selection support for R logits rows. Per row: the largest raw logit among tokens NOT
// in `excluded` (ties keep the lowest id, torch.argmax's rule), a nonfinite flag over the WHOLE
// row, and the raw logits of the `gatherCount` listed ids. The host applies the repetition
// penalty to those listed ids and finishes the comparison, so the result equals a full-row
// penalized argmax without copying the row.
// =================================================================================================
struct WeVisSelectParameters {
    uint rows;
    uint vocabulary;
    uint gatherCount;
    uint reserved;
};

struct WeVisSelectResult {
    float value;
    uint token;
    uint nonfinite;
    uint reserved;
};

kernel void wevis_select_rows_f32(
    device const float *logits [[buffer(0)]],
    device const uint *excluded [[buffer(1)]],   // vocabulary bits
    device const uint *gatherIds [[buffer(2)]],
    device WeVisSelectResult *results [[buffer(3)]],
    device float *gathered [[buffer(4)]],        // [rows, gatherCount]
    constant WeVisSelectParameters &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr ushort threads = 1024;
    threadgroup float bestValues[32];
    threadgroup uint bestTokens[32];
    threadgroup uint flags[32];
    if (row >= p.rows) return;
    device const float *source = logits + size_t(row) * p.vocabulary;
    float best = -INFINITY;
    uint bestToken = 0xffffffffu;
    uint nonfinite = 0;
    for (uint token = tid; token < p.vocabulary; token += threads) {
        const float value = source[token];
        nonfinite |= isfinite(value) ? 0u : 1u;
        const bool skip = ((excluded[token >> 5] >> (token & 31u)) & 1u) != 0u;
        if (!skip && (value > best || (value == best && token < bestToken))) { best = value; bestToken = token; }
    }
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const float otherValue = simd_shuffle_down(best, offset);
        const uint otherToken = simd_shuffle_down(bestToken, offset);
        if (otherValue > best || (otherValue == best && otherToken < bestToken)) { best = otherValue; bestToken = otherToken; }
    }
    nonfinite = simd_max(nonfinite);
    if (lane == 0) { bestValues[sg] = best; bestTokens[sg] = bestToken; flags[sg] = nonfinite; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float value = bestValues[0];
        uint token = bestTokens[0];
        uint flag = flags[0];
        for (uint i = 1; i < threads / 32; ++i) {
            if (bestValues[i] > value || (bestValues[i] == value && bestTokens[i] < token)) { value = bestValues[i]; token = bestTokens[i]; }
            flag |= flags[i];
        }
        results[row].value = value;
        results[row].token = token;
        results[row].nonfinite = flag;
        results[row].reserved = 0;
    }
    for (uint i = tid; i < p.gatherCount; i += threads) {
        gathered[size_t(row) * p.gatherCount + i] = source[gatherIds[i]];
    }
}

// =================================================================================================
// Vision tower attention, head dimension 64, all patches of one image (no mask), MPP tensor ops.
// The staged flash structure of Imagineer's flux_attention_staged (16x32x32 BF16 TensorOps with
// FP32 online max/sum and numerator, K/V tiles staged once per threadgroup for its eight SIMD
// groups), specialized to the WeVis 1024-wide, 16-head tower. Strict (not relaxed) TensorOp
// precision, and probabilities enter P*V as a BF16 high part plus a BF16 residual.
// q/k/v/output layout: [patch, 16 heads, 64].
// =================================================================================================
constant constexpr ushort wevis_kt_stride = 48;   // staged K^T [64 d][32 keys]
constant constexpr ushort wevis_v_stride = 80;    // staged V [32 keys][64 d]

struct WeVisVisionAttentionParameters { uint tokens; float scale; uint reserved0; uint reserved1; };

[[kernel, max_total_threads_per_threadgroup(256)]]
void wevis_vision_attention_mpp_bf16(
    device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]], device bfloat *output [[buffer(3)]],
    constant WeVisVisionAttentionParameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr ushort Groups = 8;
    constexpr uint rows = 16, cols = 32, hidden = 1024;
    threadgroup bfloat kt_s[64 * wevis_kt_stride];
    threadgroup bfloat v_s[32 * wevis_v_stride];
    const uint head = group.y;
    const uint queryBase = (group.x * Groups + sg) * rows;
    constexpr auto qkDesc = matmul2d_descriptor(rows, cols, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkDesc, execution_simdgroup> qk;
    constexpr auto pvDesc = matmul2d_descriptor(rows, 32, cols, false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<pvDesc, execution_simdgroup> pv;
    auto qa = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qb = qa;
    auto kt = qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto scores = qk.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(qa)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(kt)>, float>();
    auto probabilities = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    // P is carried as a BF16 high part plus a BF16 residual, so P*V keeps about 16 mantissa bits
    // of each FP32 probability instead of BF16's 8.
    auto probabilitiesLow = probabilities;
    auto vt = pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto n0 = pv.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(probabilities)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(vt)>, float>();
    auto n1 = n0, product = n0;

    const ushort fx = (lane & 1) * 4 + ((lane >> 3) & 1) * 8;
    const ushort fy = ((lane >> 1) & 3) + ((lane >> 4) & 1) * 4;
    #pragma clang loop unroll(full)
    for (ushort g = 0; g < 4; ++g) {
        const uint row = queryBase + fy + (g & 1) * 8;
        const uint column = fx + (g >> 1) * 16;
        bfloat4 a = 0, b = 0;
        if (row < p.tokens) {
            device const bfloat *source = q + ulong(row) * hidden + head * 64 + column;
            a = *(device const bfloat4 *)(source);
            b = *(device const bfloat4 *)(source + 32);
        }
        *(thread bfloat4 *)&qa[g * 4] = a; *(thread bfloat4 *)&qb[g * 4] = b;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) { n0[i] = 0; n1[i] = 0; }
    float maximum0 = -INFINITY, maximum1 = -INFINITY, denominator0 = 0, denominator1 = 0;
    const uint queryRow0 = queryBase + fy, queryRow1 = queryRow0 + 8;

    for (uint keyBase = 0; keyBase < p.tokens; keyBase += cols) {
        // One 8-element K row piece and one 8-element V row piece per thread (256 threads).
        const ushort i = tid;
        const ushort key = i & 31, d0 = (i >> 5) * 8;
        const uint token = keyBase + key;
        bfloat4 kr0 = 0, kr1 = 0;
        if (token < p.tokens) {
            device const bfloat *ks = k + ulong(token) * hidden + head * 64 + d0;
            kr0 = *(device const bfloat4 *)ks; kr1 = *(device const bfloat4 *)(ks + 4);
        }
        const ushort vkey = i >> 3, v0 = (i & 7) * 8;
        const uint vtoken = keyBase + vkey;
        uint4 vr = uint4(0);
        if (vtoken < p.tokens) vr = *(device const uint4 *)(v + ulong(vtoken) * hidden + head * 64 + v0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < 4; ++t) {
            kt_s[(d0 + t) * wevis_kt_stride + key] = kr0[t];
            kt_s[(d0 + 4 + t) * wevis_kt_stride + key] = kr1[t];
        }
        *(threadgroup uint4 *)(v_s + vkey * wevis_v_stride + v0) = vr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort s = 0; s < 16; ++s) scores[s] = 0;
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 2; ++chunk) {
            #pragma clang loop unroll(full)
            for (ushort g = 0; g < 8; ++g) {
                const ushort d = chunk * 32 + fy + (g & 1) * 8 + (g >> 2) * 16;
                const ushort kk = fx + ((g >> 1) & 1) * 16;
                *(thread bfloat4 *)&kt[g * 4] = *(threadgroup const bfloat4 *)(kt_s + d * wevis_kt_stride + kk);
            }
            if (chunk == 0) qk.run(qa, kt, scores);
            else qk.run(qb, kt, scores);
        }
        float values[16];
        float tile0 = -INFINITY, tile1 = -INFINITY;
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < 4; ++g) {
            const bool second = g & 1;
            const uint queryRow = second ? queryRow1 : queryRow0;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const uint keyRow = keyBase + fx + j + (g >> 1) * 16;
                const bool valid = queryRow < p.tokens && keyRow < p.tokens;
                const float score = scores[g * 4 + j] * p.scale;
                values[g * 4 + j] = valid ? score : -INFINITY;
                if (second) tile1 = max(tile1, values[g * 4 + j]);
                else tile0 = max(tile0, values[g * 4 + j]);
            }
        }
        tile0 = max(tile0, simd_shuffle_xor(tile0, ushort(1)));
        tile0 = max(tile0, simd_shuffle_xor(tile0, ushort(8)));
        tile1 = max(tile1, simd_shuffle_xor(tile1, ushort(1)));
        tile1 = max(tile1, simd_shuffle_xor(tile1, ushort(8)));
        const bool empty0 = tile0 == -INFINITY, empty1 = tile1 == -INFINITY;
        const float next0 = empty0 ? maximum0 : max(maximum0, tile0);
        const float next1 = empty1 ? maximum1 : max(maximum1, tile1);
        const float scale0 = empty0 ? 1.0f : exp(maximum0 - next0);
        const float scale1 = empty1 ? 1.0f : exp(maximum1 - next1);
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < 4; ++g) {
            const bool second = g & 1;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const ushort e = g * 4 + j;
                values[e] = (second ? empty1 : empty0) ? 0.0f : exp(values[e] - (second ? next1 : next0));
                probabilities[e] = bfloat(values[e]);
                probabilitiesLow[e] = bfloat(values[e] - float(probabilities[e]));
            }
        }
        float running0 = empty0 ? denominator0 : denominator0 * scale0;
        float running1 = empty1 ? denominator1 : denominator1 * scale1;
        #pragma clang loop unroll(full)
        for (ushort segment = 0; segment < 8; ++segment) {
            const ushort owner = (lane & ~ushort(9)) | (segment & 1) | (((segment >> 1) & 1) << 3);
            if (lane == owner) {
                const ushort g = (segment >> 2) * 2;
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) running0 += values[g * 4 + j];
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) running1 += values[(g + 1) * 4 + j];
            }
            running0 = simd_shuffle(running0, owner);
            running1 = simd_shuffle(running1, owner);
        }
        denominator0 = running0; denominator1 = running1;
        maximum0 = next0; maximum1 = next1;
        #pragma clang loop unroll(full)
        for (ushort s = 0; s < 16; ++s) {
            const float f = ((s >> 2) & 1) ? scale1 : scale0;
            n0[s] *= f; n1[s] *= f;
        }
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 2; ++chunk) {
            #pragma clang loop unroll(full)
            for (ushort g = 0; g < 8; ++g) {
                const ushort kk = fy + (g & 1) * 8 + (g >> 2) * 16;
                const ushort d = chunk * 32 + fx + ((g >> 1) & 1) * 16;
                *(thread bfloat4 *)&vt[g * 4] = *(threadgroup const bfloat4 *)(v_s + kk * wevis_v_stride + d);
            }
            pv.run(probabilities, vt, product);
            #pragma clang loop unroll(full)
            for (ushort s = 0; s < 16; ++s) {
                if (chunk == 0) n0[s] += product[s];
                else n1[s] += product[s];
            }
            pv.run(probabilitiesLow, vt, product);
            #pragma clang loop unroll(full)
            for (ushort s = 0; s < 16; ++s) {
                if (chunk == 0) n0[s] += product[s];
                else n1[s] += product[s];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort g = 0; g < 4; ++g) {
        const bool second = g & 1;
        const uint row = second ? queryRow1 : queryRow0;
        if (row >= p.tokens) continue;
        const float total = second ? denominator1 : denominator0;
        device bfloat *destination = output + ulong(row) * hidden + head * 64 + fx + (g >> 1) * 16;
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 2; ++chunk) {
            bfloat4 out;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const ushort e = g * 4 + j;
                const float numerator = chunk == 0 ? n0[e] : n1[e];
                out[j] = bfloat(numerator / total);
            }
            *(device bfloat4 *)(destination + chunk * 32) = out;
        }
    }
}

// =================================================================================================
// Language-tower prefill attention: causal GQA (16 query heads over 8 KV heads, head dimension
// 128) of `queryCount` new rows against the session KV cache, MPP tensor ops. Query row i sits at
// sequence position queryOffset + i and sees keys [0, queryOffset + i]. Same staged flash
// structure as the vision kernel above; the query layout is [row, 16, 128], the cache layout
// [key, 8, 128].
// =================================================================================================
constant constexpr ushort wevis_kt128_stride = 48;   // staged K^T [128 d][32 keys]
constant constexpr ushort wevis_v128_stride = 144;   // staged V [32 keys][128 d]

struct WeVisCausalPrefillParameters { uint queryCount; uint keyCount; uint queryOffset; float scale; };

[[kernel, max_total_threads_per_threadgroup(256)]]
void wevis_causal_gqa_attention_mpp_bf16(
    device const bfloat *q [[buffer(0)]], device const bfloat *keyCache [[buffer(1)]],
    device const bfloat *valueCache [[buffer(2)]], device bfloat *output [[buffer(3)]],
    constant WeVisCausalPrefillParameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr ushort Groups = 8;
    constexpr uint rows = 16, cols = 32, queryStride = 2048, kvStride = 1024;
    threadgroup bfloat kt_s[128 * wevis_kt128_stride];
    threadgroup bfloat v_s[32 * wevis_v128_stride];
    const uint head = group.y, kvHead = head / 2;
    const uint groupBase = group.x * Groups * rows;
    const uint queryBase = groupBase + sg * rows;
    constexpr auto qkDesc = matmul2d_descriptor(rows, cols, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qkDesc, execution_simdgroup> qk;
    constexpr auto pvDesc = matmul2d_descriptor(rows, 32, cols, false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<pvDesc, execution_simdgroup> pv;
    auto qa = qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qb = qa, qc = qa, qd = qa;
    auto kt = qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto scores = qk.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(qa)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(kt)>, float>();
    auto probabilities = pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    // P is carried as a BF16 high part plus a BF16 residual, so P*V keeps about 16 mantissa bits
    // of each FP32 probability instead of BF16's 8.
    auto probabilitiesLow = probabilities;
    auto vt = pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto n0 = pv.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(probabilities)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(vt)>, float>();
    auto n1 = n0, n2 = n0, n3 = n0, product = n0;

    const ushort fx = (lane & 1) * 4 + ((lane >> 3) & 1) * 8;
    const ushort fy = ((lane >> 1) & 3) + ((lane >> 4) & 1) * 4;
    #pragma clang loop unroll(full)
    for (ushort g = 0; g < 4; ++g) {
        const uint row = queryBase + fy + (g & 1) * 8;
        const uint column = fx + (g >> 1) * 16;
        bfloat4 a = 0, b = 0, c = 0, d = 0;
        if (row < p.queryCount) {
            device const bfloat *source = q + ulong(row) * queryStride + head * 128 + column;
            a = *(device const bfloat4 *)(source);
            b = *(device const bfloat4 *)(source + 32);
            c = *(device const bfloat4 *)(source + 64);
            d = *(device const bfloat4 *)(source + 96);
        }
        *(thread bfloat4 *)&qa[g * 4] = a; *(thread bfloat4 *)&qb[g * 4] = b;
        *(thread bfloat4 *)&qc[g * 4] = c; *(thread bfloat4 *)&qd[g * 4] = d;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) { n0[i] = 0; n1[i] = 0; n2[i] = 0; n3[i] = 0; }
    float maximum0 = -INFINITY, maximum1 = -INFINITY, denominator0 = 0, denominator1 = 0;
    const uint queryRow0 = queryBase + fy, queryRow1 = queryRow0 + 8;
    // Keys any row of this threadgroup can see.
    const uint lastRow = min(groupBase + Groups * rows, p.queryCount) - 1;
    const uint keyLimit = min(p.keyCount, p.queryOffset + lastRow + 1);
    constexpr ushort Items = 2; // 512 eight-element pieces of K and of V per 32-key tile
    for (uint keyBase = 0; keyBase < keyLimit; keyBase += cols) {
        bfloat4 kr0[Items], kr1[Items];
        uint4 vr[Items];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < Items; ++n) {
            const ushort i = tid + n * 256;
            const ushort key = i & 31, d0 = (i >> 5) * 8;
            const uint token = keyBase + key;
            kr0[n] = 0; kr1[n] = 0;
            if (token < keyLimit) {
                device const bfloat *ks = keyCache + ulong(token) * kvStride + kvHead * 128 + d0;
                kr0[n] = *(device const bfloat4 *)ks; kr1[n] = *(device const bfloat4 *)(ks + 4);
            }
            const ushort vkey = i >> 4, v0 = (i & 15) * 8;
            const uint vtoken = keyBase + vkey;
            vr[n] = uint4(0);
            if (vtoken < keyLimit)
                vr[n] = *(device const uint4 *)(valueCache + ulong(vtoken) * kvStride + kvHead * 128 + v0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < Items; ++n) {
            const ushort i = tid + n * 256;
            const ushort key = i & 31, d0 = (i >> 5) * 8;
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < 4; ++t) {
                kt_s[(d0 + t) * wevis_kt128_stride + key] = kr0[n][t];
                kt_s[(d0 + 4 + t) * wevis_kt128_stride + key] = kr1[n][t];
            }
            *(threadgroup uint4 *)(v_s + (i >> 4) * wevis_v128_stride + (i & 15) * 8) = vr[n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort s = 0; s < 16; ++s) scores[s] = 0;
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 4; ++chunk) {
            #pragma clang loop unroll(full)
            for (ushort g = 0; g < 8; ++g) {
                const ushort d = chunk * 32 + fy + (g & 1) * 8 + (g >> 2) * 16;
                const ushort kk = fx + ((g >> 1) & 1) * 16;
                *(thread bfloat4 *)&kt[g * 4] = *(threadgroup const bfloat4 *)(kt_s + d * wevis_kt128_stride + kk);
            }
            if (chunk == 0) qk.run(qa, kt, scores);
            else if (chunk == 1) qk.run(qb, kt, scores);
            else if (chunk == 2) qk.run(qc, kt, scores);
            else qk.run(qd, kt, scores);
        }
        float values[16];
        float tile0 = -INFINITY, tile1 = -INFINITY;
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < 4; ++g) {
            const bool second = g & 1;
            const uint queryRow = second ? queryRow1 : queryRow0;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const uint keyRow = keyBase + fx + j + (g >> 1) * 16;
                const bool valid = queryRow < p.queryCount && keyRow < p.keyCount
                    && keyRow <= p.queryOffset + queryRow;
                const float score = scores[g * 4 + j] * p.scale;
                values[g * 4 + j] = valid ? score : -INFINITY;
                if (second) tile1 = max(tile1, values[g * 4 + j]);
                else tile0 = max(tile0, values[g * 4 + j]);
            }
        }
        tile0 = max(tile0, simd_shuffle_xor(tile0, ushort(1)));
        tile0 = max(tile0, simd_shuffle_xor(tile0, ushort(8)));
        tile1 = max(tile1, simd_shuffle_xor(tile1, ushort(1)));
        tile1 = max(tile1, simd_shuffle_xor(tile1, ushort(8)));
        const bool empty0 = tile0 == -INFINITY, empty1 = tile1 == -INFINITY;
        const float next0 = empty0 ? maximum0 : max(maximum0, tile0);
        const float next1 = empty1 ? maximum1 : max(maximum1, tile1);
        const float scale0 = empty0 ? 1.0f : exp(maximum0 - next0);
        const float scale1 = empty1 ? 1.0f : exp(maximum1 - next1);
        #pragma clang loop unroll(full)
        for (ushort g = 0; g < 4; ++g) {
            const bool second = g & 1;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const ushort e = g * 4 + j;
                values[e] = (second ? empty1 : empty0) ? 0.0f : exp(values[e] - (second ? next1 : next0));
                probabilities[e] = bfloat(values[e]);
                probabilitiesLow[e] = bfloat(values[e] - float(probabilities[e]));
            }
        }
        float running0 = empty0 ? denominator0 : denominator0 * scale0;
        float running1 = empty1 ? denominator1 : denominator1 * scale1;
        #pragma clang loop unroll(full)
        for (ushort segment = 0; segment < 8; ++segment) {
            const ushort owner = (lane & ~ushort(9)) | (segment & 1) | (((segment >> 1) & 1) << 3);
            if (lane == owner) {
                const ushort g = (segment >> 2) * 2;
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) running0 += values[g * 4 + j];
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) running1 += values[(g + 1) * 4 + j];
            }
            running0 = simd_shuffle(running0, owner);
            running1 = simd_shuffle(running1, owner);
        }
        denominator0 = running0; denominator1 = running1;
        maximum0 = next0; maximum1 = next1;
        #pragma clang loop unroll(full)
        for (ushort s = 0; s < 16; ++s) {
            const float f = ((s >> 2) & 1) ? scale1 : scale0;
            n0[s] *= f; n1[s] *= f; n2[s] *= f; n3[s] *= f;
        }
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 4; ++chunk) {
            #pragma clang loop unroll(full)
            for (ushort g = 0; g < 8; ++g) {
                const ushort kk = fy + (g & 1) * 8 + (g >> 2) * 16;
                const ushort d = chunk * 32 + fx + ((g >> 1) & 1) * 16;
                *(thread bfloat4 *)&vt[g * 4] = *(threadgroup const bfloat4 *)(v_s + kk * wevis_v128_stride + d);
            }
            pv.run(probabilities, vt, product);
            #pragma clang loop unroll(full)
            for (ushort s = 0; s < 16; ++s) {
                if (chunk == 0) n0[s] += product[s];
                else if (chunk == 1) n1[s] += product[s];
                else if (chunk == 2) n2[s] += product[s];
                else n3[s] += product[s];
            }
            pv.run(probabilitiesLow, vt, product);
            #pragma clang loop unroll(full)
            for (ushort s = 0; s < 16; ++s) {
                if (chunk == 0) n0[s] += product[s];
                else if (chunk == 1) n1[s] += product[s];
                else if (chunk == 2) n2[s] += product[s];
                else n3[s] += product[s];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort g = 0; g < 4; ++g) {
        const bool second = g & 1;
        const uint row = second ? queryRow1 : queryRow0;
        if (row >= p.queryCount) continue;
        const float total = second ? denominator1 : denominator0;
        device bfloat *destination = output + ulong(row) * queryStride + head * 128 + fx + (g >> 1) * 16;
        #pragma clang loop unroll(full)
        for (ushort chunk = 0; chunk < 4; ++chunk) {
            bfloat4 out;
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 4; ++j) {
                const ushort e = g * 4 + j;
                const float numerator = chunk == 0 ? n0[e] : chunk == 1 ? n1[e] : chunk == 2 ? n2[e] : n3[e];
                out[j] = bfloat(numerator / total);
            }
            *(device bfloat4 *)(destination + chunk * 32) = out;
        }
    }
}

// =================================================================================================
// Decode attention, split over key chunks (flash decoding) for R <= 16 rows. Query row i sees keys
// [0, queryOffset + i]. Pass 1: one SIMD group per (row, head, 64-key chunk) writes its chunk max,
// its exp-sum and its unnormalized P*V. Pass 2: one SIMD group per (row, head) merges the chunks in
// chunk order. Chunking depends only on the row's own key count, so a row's result does not
// depend on how many rows the pass holds.
// =================================================================================================
struct WeVisDecodeAttentionParameters {
    uint rows;
    uint queryOffset;
    uint chunks;      // chunk slots per (row, head) in the partial buffers
    float scale;
    uint treeKeys;    // 0: causal decode rows. Otherwise every row spans keys [0, treeKeys) under
                      // its tree mask: keys below queryOffset are the shared prefix, key
                      // queryOffset + j is suffix row j, visible when bit j of the row's mask is set.
    uint maskWords;   // uint32 words per row of the tree mask
    uint reserved0;
    uint reserved1;
};

constant constexpr uint wevis_decode_chunk = 64;

kernel void wevis_decode_attention_partial_bf16(
    device const bfloat *query [[buffer(0)]],        // [rows, 16, 128]
    device const bfloat *keyCache [[buffer(1)]],     // [key, 8, 128]
    device const bfloat *valueCache [[buffer(2)]],
    device float *partialOut [[buffer(3)]],          // [rows, 16, chunks, 128]
    device float2 *partialStats [[buffer(4)]],       // [rows, 16, chunks] (max, sum)
    constant WeVisDecodeAttentionParameters &p [[buffer(5)]],
    device const uint *treeMask [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x, head = group.y, chunk = group.z;
    if (row >= p.rows || head >= 16u || chunk >= p.chunks) return;
    const uint allowed = p.treeKeys != 0 ? p.treeKeys : p.queryOffset + row + 1;
    const uint begin = chunk * wevis_decode_chunk;
    if (begin >= allowed) return;
    const uint end = min(begin + wevis_decode_chunk, allowed);
    device const uint *maskRow = treeMask + size_t(row) * p.maskWords;
    const uint kvHead = head / 2;
    device const bfloat *q = query + (row * 16u + head) * 128u;
    // Lane L owns dimensions 4L..4L+3 for both the scores and the output.
    const float4 qv = float4(*(device const bfloat4 *)(q + lane * 4));
    // Score of chunk key j is kept by lane j % 32 in slot j / 32.
    float scores[wevis_decode_chunk / 32] = {0.0f, 0.0f};
    float maximum = -INFINITY;
    for (uint key = begin; key < end; ++key) {
        const float4 kv = float4(*(device const bfloat4 *)(keyCache + (size_t(key) * 8u + kvHead) * 128u + lane * 4));
        float partial = qv.x * kv.x;
        partial = partial + qv.y * kv.y;
        partial = partial + qv.z * kv.z;
        partial = partial + qv.w * kv.w;
        float score = simd_sum(partial) * p.scale;
        if (p.treeKeys != 0 && key >= p.queryOffset) {
            const uint suffix = key - p.queryOffset;
            if (((maskRow[suffix >> 5] >> (suffix & 31u)) & 1u) == 0u) score = -INFINITY;
        }
        const uint j = key - begin;
        if (lane == (j & 31u)) scores[j >> 5] = score;
        maximum = max(maximum, score);
    }
    float sum = 0.0f;
    float4 acc = 0.0f;
    const size_t slot0 = (size_t(row) * 16u + head) * p.chunks + chunk;
    if (maximum == -INFINITY) { // a tree chunk with no visible key contributes nothing
        *(device float4 *)(partialOut + slot0 * 128u + lane * 4) = acc;
        if (lane == 0) partialStats[slot0] = float2(-INFINITY, 0.0f);
        return;
    }
    for (uint key = begin; key < end; ++key) {
        const uint j = key - begin;
        const float weight = exp(simd_shuffle(scores[j >> 5], ushort(j & 31u)) - maximum);
        sum += weight;
        const float4 vv = float4(*(device const bfloat4 *)(valueCache + (size_t(key) * 8u + kvHead) * 128u + lane * 4));
        acc = acc + weight * vv;
    }
    const size_t slot = (size_t(row) * 16u + head) * p.chunks + chunk;
    *(device float4 *)(partialOut + slot * 128u + lane * 4) = acc;
    if (lane == 0) partialStats[slot] = float2(maximum, sum);
}

kernel void wevis_decode_attention_merge_bf16(
    device const float *partialOut [[buffer(0)]],
    device const float2 *partialStats [[buffer(1)]],
    device bfloat *output [[buffer(2)]],             // [rows, 16, 128]
    constant WeVisDecodeAttentionParameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x, head = group.y;
    if (row >= p.rows || head >= 16u) return;
    const uint allowed = p.treeKeys != 0 ? p.treeKeys : p.queryOffset + row + 1;
    const uint used = (allowed + wevis_decode_chunk - 1) / wevis_decode_chunk;
    const size_t base = (size_t(row) * 16u + head) * p.chunks;
    float maximum = -INFINITY;
    for (uint c = 0; c < used; ++c) maximum = max(maximum, partialStats[base + c].x);
    float total = 0.0f;
    float4 acc = 0.0f;
    for (uint c = 0; c < used; ++c) {
        const float2 stats = partialStats[base + c];
        if (stats.x == -INFINITY) continue;
        const float factor = exp(stats.x - maximum);
        total += stats.y * factor;
        acc = acc + factor * *(device const float4 *)(partialOut + (base + c) * 128u + lane * 4);
    }
    const float4 result = acc / total;
    *(device bfloat4 *)(output + (row * 16u + head) * 128u + lane * 4) = bfloat4(result);
}
