// WeVisOne-VL-2B native Metal 4.1 kernels.
// Includes Imagineer's Qwen3-VL Metal kernel sources by reference (PASSED via -I$(IMAGINEER_KERNELS)).
#include "ImagineerPrimitives.metal"
#include "ImagineerPrimitivesUtility.metal"
#include "ImagineerTextBF16.metal"
#include "ImagineerTextVisionPrimitives.metal"
#include "ImagineerVisionPrimitives.metal"
#include "ImagineerVisionReferencePrimitives.metal"

// Unbounded online-softmax vision attention for headDimension == 64 (WeVis 1024-wide ViT, 16 heads x 64).
// Works for arbitrary patch counts (both 512 merged tokens = 2,048 patches and 1,960/2,025 merged tokens = 8,100 patches).
kernel void wevis_vision_attention_online_bf16(
    device const bfloat *q [[buffer(0)]],
    device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]],
    device const uint *imageOffsets [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant TextVisionParameters &p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint localQuery = group.x, head = group.y, image = group.z;
    if (image >= p.imageCount || head >= p.headCount) return;

    uint begin = imageOffsets[image], end = imageOffsets[image + 1];
    uint length = end - begin;
    if (localQuery >= length) return;

    uint query = begin + localQuery;
    uint qBase = (query * p.headCount + head) * 64u;

    float q0 = float(q[qBase + lane]);
    float q1 = float(q[qBase + lane + 32u]);

    constexpr float kScale = 0.125f; // 1.0 / sqrt(64.0)

    float runningMax = -INFINITY;
    float runningSum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint localKey = 0; localKey < length; ++localKey) {
        uint key = begin + localKey;
        uint kBase = (key * p.headCount + head) * 64u;

        float partialDot = q0 * float(k[kBase + lane]) + q1 * float(k[kBase + lane + 32u]);
        float score = simd_sum(partialDot) * kScale;

        float newMax = max(runningMax, score);
        float alpha = exp(runningMax - newMax);
        float pWeight = exp(score - newMax);

        runningMax = newMax;
        runningSum = runningSum * alpha + pWeight;
        acc0 = acc0 * alpha + pWeight * float(v[kBase + lane]);
        acc1 = acc1 * alpha + pWeight * float(v[kBase + lane + 32u]);
    }

    float invSum = (runningSum > 0.0f) ? (1.0f / runningSum) : 0.0f;
    output[qBase + lane] = bfloat(acc0 * invSum);
    output[qBase + lane + 32u] = bfloat(acc1 * invSum);
}

struct WeVisTreeAttentionParameters {
    uint queryCount;
    uint keyCount;
    uint queryHeads;
    uint keyValueHeads;
    uint headDimension;
    // Keys [0, sharedKeyCount) are the cached prefix and are visible to every query row; keys
    // [sharedKeyCount, keyCount) are the suffix rows, and query row r owns suffix row r.
    uint sharedKeyCount;
    uint maskWords;        // uint32 words per query row over the suffix rows
    float scoreScale;
    uint reserved;
};

// Tree attention for the WeVis generative candidate likelihood: one shared cached prefix, then a
// per-query-row ancestor mask over the suffix rows. Row `r` sees every prefix key and exactly the
// suffix keys whose bit is set in its own mask word block, so two candidates on the tree never
// read each other's coordinate-token rows.
//
// Arithmetic is imagineer_causal_gqa_attention_bf16's, unchanged: one SIMD group per
// (query row, head), scores and probabilities held in float threadgroup memory, ascending key
// order, the same float accumulation into P*V. A masked-out key stores -INFINITY and therefore
// contributes exp(-inf) = 0 to the sum and 0 * v = 0 to the output, so a query row with a fully
// set mask reproduces that kernel's numbers.
kernel void wevis_tree_gqa_attention_bf16(
    device const bfloat *query [[buffer(0)]],
    device const bfloat *keyCache [[buffer(1)]],
    device const bfloat *valueCache [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant WeVisTreeAttentionParameters &p [[buffer(4)]],
    device const uint *rowMask [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    constexpr uint maximumKeyCount = 8192;
    threadgroup float scores[maximumKeyCount];
    uint queryIndex = group.x;
    uint queryHead = group.y;
    if (queryIndex >= p.queryCount || queryHead >= p.queryHeads
        || p.keyCount > maximumKeyCount
        || (p.headDimension != 64 && p.headDimension != 128)) return;
    uint headsPerKV = p.queryHeads / p.keyValueHeads;
    uint keyValueHead = queryHead / headsPerKV;
    uint dimensionCount = p.headDimension;
    uint queryBase = (queryIndex * p.queryHeads + queryHead) * dimensionCount;
    device const uint *maskRow = rowMask + size_t(queryIndex) * size_t(p.maskWords);
    float localMaximum = -INFINITY;
    for (uint keyIndex = lane; keyIndex < p.keyCount; keyIndex += 32) {
        bool visible = keyIndex < p.sharedKeyCount;
        if (!visible) {
            uint suffixIndex = keyIndex - p.sharedKeyCount;
            visible = ((maskRow[suffixIndex >> 5] >> (suffixIndex & 31u)) & 1u) != 0u;
        }
        float score = -INFINITY;
        if (visible) {
            uint keyBase = (keyIndex * p.keyValueHeads + keyValueHead) * dimensionCount;
            float sum = 0.0f;
            for (uint dimension = 0; dimension < dimensionCount; ++dimension) {
                sum += float(query[queryBase + dimension])
                    * float(keyCache[keyBase + dimension]);
            }
            score = sum * p.scoreScale;
        }
        scores[keyIndex] = score;
        localMaximum = max(localMaximum, scores[keyIndex]);
    }
    float maximum = simd_max(localMaximum);
    float localSum = 0.0f;
    for (uint keyIndex = lane; keyIndex < p.keyCount; keyIndex += 32) {
        float probability = exp(scores[keyIndex] - maximum);
        scores[keyIndex] = probability;
        localSum += scores[keyIndex];
    }
    float inverseSum = 1.0f / simd_sum(localSum);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < dimensionCount; dimension += 32) {
        float result = 0.0f;
        for (uint keyIndex = 0; keyIndex < p.keyCount; ++keyIndex) {
            uint valueBase = (keyIndex * p.keyValueHeads + keyValueHead) * dimensionCount;
            result += scores[keyIndex] * inverseSum * float(valueCache[valueBase + dimension]);
        }
        output[queryBase + dimension] = bfloat(result);
    }
}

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

// Untied lm_head projection producing FP32 logits:
// activation [rows, 2048] BF16 (starting at rowOffset) x weight [152680, 2048] BF16 -> logits [rows, 152680] FP32.
// p.rows = number of rows to project, p.columns = 152680, p.inner = 2048, p.reserved = rowOffset in activation.
kernel void wevis_bf16_lm_head_f32(
    device const bfloat *activation [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant LinearParameters &p [[buffer(3)]],
    uint2 groupPos [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdgroupIndex [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sharedAct[2048];
    uint row = groupPos.y;
    if (row >= p.rows) return;
    uint K = p.inner;
    device const bfloat *actRow = activation + size_t(p.reserved + row) * K;
    for (uint i = threadIndex; i < K; i += 128u) {
        sharedAct[i] = float(actRow[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint col = groupPos.x * 4u + simdgroupIndex;
    if (col >= p.columns) return;

    device const bfloat *wRow = weight + size_t(col) * K;
    float sum = 0.0f;
    for (uint k = lane; k < K; k += 32u) {
        sum += sharedAct[k] * float(wRow[k]);
    }
    float total = simd_sum(sum);
    if (lane == 0u) {
        logits[size_t(row) * p.columns + col] = total;
    }
}

// Full-vocabulary log-softmax partition of every FP32 logits row, in one reduction per row:
// logits [p.rows, p.columns] FP32 -> partition [p.rows] FP32, the exact layout
// wevis_bf16_lm_head_f32 produces. partition[row] is logsumexp over the WHOLE row, so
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
