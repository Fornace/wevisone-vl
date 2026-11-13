// WeVisOne-VL mask decoder, Metal FP32 kernels.
//
// Every kernel mirrors one operator of the released FP32 decoder (the former
// Accelerate CPU port) at the same [C][H][W] channel-major layout with the same
// per-element arithmetic: the bilinear resize recomputes the CPU's source
// coordinates, the norms use the same E[x^2] - mean^2 statistics, the MSDA
// sampling walks the same 16 locations per (query, head), the transposed
// convolution gathers the same four (kh, kw) taps per output pixel. Matmuls run
// in FP32 with tiled threadgroup reduction, so results are numerically close to
// cblas_sgemm without being bit-identical.
//
// Included by wevis_kernels.metal and compiled into wevis_kernels.metallib.

// ---------------------------------------------------------------------------
// Unified conv / transposed-conv / 1x1-block GEMM.
//
// C[q*outC + co][oh][ow] (+ bias) (+ accumulate) = sum_k A[co][k] * B[k][pixel],
// with the k axis decomposed per mode:
//   mode 0 (conv3x3):       k = ci * 9 + (kh * 3 + kw); A = weight[outC][inC*9];
//                           B = X[(q*inC + ci)][oh*stride + kh - 1]
//                              [ow*stride + kw - 1], zero outside the input.
//   mode 1 (tconv 4x4 s2):  k = t * inC + i with t = kh * 4 + kw; the A element
//                           is weight[(i * outC + co) * 16 + t], the PyTorch
//                           ConvTranspose2d [inC][outC][4][4] layout; B =
//                           X[(q*inC + i)][(oh + 1 - kh) / 2][(ow + 1 - kw) / 2],
//                           valid when both differences are even and in range.
//   mode 2 (1x1 blocks):    k enumerates up to five input blocks; block b covers
//                           blockC[b] channels, each either shared across
//                           queries or per-query, laid out [Q * blockC][plane].
//
// Row r = q * outC + co. The host guarantees outC % 16 == 0 whenever a launch
// decodes more than one query, so a 16-row tile never straddles two queries and
// the B gather's query index is uniform across the tile.
//
// Tile: BM=16 rows x BN=128 pixels x BK=16 k, 256 threads; each thread keeps 8
// accumulators. Mode-2 rows of a single shared block load as float4 pairs.
// ---------------------------------------------------------------------------
struct WevisDConvGemm {
    uint rows;       // total output rows = queries * outC
    uint outC;
    uint outH;
    uint outW;
    uint kTotal;
    uint inC;        // mode 0/1 input channels per query
    uint inH;
    uint inW;
    uint planeIn;    // inH * inW for modes 0/1, outH * outW for mode 2
    uint stride;     // mode 0 stride
    uint mode;       // 0 conv, 1 tconv, 2 gemm blocks
    uint qBase;      // query index of row 0 (single-query launches)
    uint blockC[5];
    uint blockPerQ;  // bit b set: block b is per-query
    uint biasFlag;
    uint accum;
};

kernel void wevis_d_conv_gemm_f32(
    device const float *aWeights [[buffer(0)]],
    device const float *b0 [[buffer(1)]],
    device const float *b1 [[buffer(2)]],
    device const float *b2 [[buffer(3)]],
    device const float *b3 [[buffer(4)]],
    device const float *b4 [[buffer(5)]],
    device float *out [[buffer(6)]],
    device const float *bias [[buffer(7)]],
    constant WevisDConvGemm &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]])
{
    constexpr uint BM = 16;
    constexpr uint BN = 128;
    constexpr uint BK = 16;
    const uint r0 = group.y * BM;
    const uint p0 = group.x * BN;
    if (r0 >= p.rows) return;
    const uint plane = p.outH * p.outW;
    const uint rowCount = min(BM, p.rows - r0);
    const uint colCount = min(BN, plane - p0);
    if (colCount == 0u) return;
    const uint rowValid = lane.x < rowCount;
    const uint q = p.qBase + r0 / p.outC;

    const device float *blocks[5] = {b0, b1, b2, b3, b4};

    auto aElement = [&](uint row, uint k) -> float {
        if (p.mode == 1u) {
            // weight[(i * outC + co) * 16 + t] with i = k % inC, t = k / inC.
            const size_t at = (size_t)(k % p.inC) * p.outC + row % p.outC;
            return aWeights[at * 16u + (k / p.inC)];
        }
        // The weight is shared across queries: its row is the per-query output
        // channel, never the batched C row q * outC + co.
        return aWeights[(size_t)(row % p.outC) * p.kTotal + k];
    };

    auto gemmBlock = [&](uint k, uint & b, uint & ci) -> bool {
        uint rem = k;
        for (uint i = 0u; i < 5u; ++i) {
            if (p.blockC[i] == 0u) continue;
            if (rem < p.blockC[i]) {
                b = i;
                ci = rem;
                return true;
            }
            rem -= p.blockC[i];
        }
        return false;
    };

    auto bElement = [&](uint k, uint pix) -> float {
        if (p.mode == 0u) {
            const uint ci = k / 9u;
            const uint t = k % 9u;
            const uint kh = t / 3u;
            const uint kw = t % 3u;
            const int ih = int(pix / p.outW * p.stride + kh) - 1;
            const int iw = int(pix % p.outW * p.stride + kw) - 1;
            if (ih < 0 || ih >= int(p.inH) || iw < 0 || iw >= int(p.inW)) return 0.0f;
            return b0[(size_t)(q * p.inC + ci) * p.planeIn + size_t(ih) * p.inW + iw];
        }
        if (p.mode == 1u) {
            const uint t = k / p.inC;
            const uint i = k % p.inC;
            const int kh = int(t / 4u);
            const uint kw = t % 4u;
            const int dy = int(pix / p.outW) + 1 - kh;
            const int dx = int(pix % p.outW) + 1 - int(kw);
            if (((dy & 1) != 0) || ((dx & 1) != 0)) return 0.0f;
            const int iy = dy >> 1;
            const int ix = dx >> 1;
            if (iy < 0 || iy >= int(p.inH) || ix < 0 || ix >= int(p.inW)) return 0.0f;
            return b0[(size_t)(q * p.inC + i) * p.planeIn + size_t(iy) * p.inW + ix];
        }
        uint b = 0u, ci = 0u;
        if (!gemmBlock(k, b, ci)) return 0.0f;
        size_t ch = ci;
        if ((p.blockPerQ & (1u << b)) != 0u) ch += size_t(q) * p.blockC[b];
        return blocks[b][ch * p.planeIn + pix];
    };

    threadgroup float as[BM][BK];
    threadgroup float bs[BK][BN];
    float acc[8];
    for (uint j = 0; j < 8u; ++j) acc[j] = 0.0f;

    for (uint k0 = 0u; k0 < p.kTotal; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A tile: one element per thread. Row lanes beyond rowCount or k beyond
        // kTotal contribute zeros.
        {
            const uint row = r0 + lane.x;
            const uint k = k0 + lane.y;
            float value = 0.0f;
            if (rowValid && k < p.kTotal) value = aElement(row, k);
            as[lane.x][lane.y] = value;
        }
        // B tile: thread (x, y) loads row k0 + x, columns p0 + y*8 .. +8.
        {
            const uint k = k0 + lane.x;
            if (k < p.kTotal) {
                if (p.mode == 2u) {
                    uint b = 0u, ci = 0u;
                    if (gemmBlock(k, b, ci) && (p.blockPerQ & (1u << b)) == 0u) {
                        // A row of one shared block is contiguous in the pixel
                        // axis: float4 pair per thread when aligned and fully in
                        // plane, scalar tail otherwise.
                        const size_t ch = size_t(ci) * p.planeIn + p0 + lane.y * 8u;
                        if ((ch & 3u) == 0u && p0 + lane.y * 8u + 8u <= plane) {
                            const device float4 *src =
                                reinterpret_cast<const device float4 *>(blocks[b] + ch);
                            bs[lane.x][lane.y * 8u + 0u] = src[0].x;
                            bs[lane.x][lane.y * 8u + 1u] = src[0].y;
                            bs[lane.x][lane.y * 8u + 2u] = src[0].z;
                            bs[lane.x][lane.y * 8u + 3u] = src[0].w;
                            bs[lane.x][lane.y * 8u + 4u] = src[1].x;
                            bs[lane.x][lane.y * 8u + 5u] = src[1].y;
                            bs[lane.x][lane.y * 8u + 6u] = src[1].z;
                            bs[lane.x][lane.y * 8u + 7u] = src[1].w;
                        } else {
                            for (uint j = 0; j < 8u; ++j) {
                                const uint pix = p0 + lane.y * 8u + j;
                                bs[lane.x][lane.y * 8u + j] =
                                    (pix < plane) ? blocks[b][size_t(ci) * p.planeIn + pix] : 0.0f;
                            }
                        }
                    } else {
                        for (uint j = 0; j < 8u; ++j) {
                            const uint pix = p0 + lane.y * 8u + j;
                            bs[lane.x][lane.y * 8u + j] =
                                (pix < plane) ? bElement(k, pix) : 0.0f;
                        }
                    }
                } else {
                    for (uint j = 0; j < 8u; ++j) {
                        const uint pix = p0 + lane.y * 8u + j;
                        bs[lane.x][lane.y * 8u + j] = (pix < plane) ? bElement(k, pix) : 0.0f;
                    }
                }
            } else {
                for (uint j = 0; j < 8u; ++j) bs[lane.x][lane.y * 8u + j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rowValid) {
            for (uint kk = 0u; kk < BK; ++kk) {
                const float a = as[lane.x][kk];
                const float *brow = bs[kk];
                for (uint j = 0; j < 8u; ++j) acc[j] += a * brow[lane.y * 8u + j];
            }
        }
    }

    if (!rowValid) return;
    const uint row = r0 + lane.x;
    const uint co = row % p.outC;
    for (uint j = 0; j < 8u; ++j) {
        const uint pix = p0 + lane.y * 8u + j;
        if (pix >= plane) continue;
        float value = acc[j];
        if (p.biasFlag != 0u) value += bias[co];
        const size_t at = size_t(row) * plane + pix;
        if (p.accum != 0u) value += out[at];
        out[at] = value;
    }
}

// ---------------------------------------------------------------------------
// Row GEMM: y[r][n] (+ bias) (+ accumulate) = sum_k x[r][k] * w[n][k].
// x is row-major [rows][k], w is [n][k], y rows are written at outOffset inside
// a buffer with row stride outRowStride (so one [Q][576] qkv buffer can hold
// three projections). 16x16 tile, BK=16, 256 threads.
// ---------------------------------------------------------------------------
struct WevisDRowGemm {
    uint rows;
    uint n;
    uint k;
    uint xRowOffset;    // element offset of row 0 inside x
    uint outRowStride;
    uint outOffset;     // element offset of row 0 inside y
    uint biasFlag;
    uint accum;
};

kernel void wevis_d_row_gemm_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant WevisDRowGemm &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]])
{
    constexpr uint BK = 16;
    const uint r0 = group.y * 16u;
    const uint n0 = group.x * 16u;
    const uint row = r0 + lane.x;
    const uint col = n0 + lane.y;
    const bool rowValid = row < p.rows;
    const bool colValid = col < p.n;

    threadgroup float xs[16][BK];
    threadgroup float ws[16][BK];
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint kk = k0 + lane.y;
            float value = 0.0f;
            if (rowValid && kk < p.k) value = x[size_t(row) * p.k + p.xRowOffset + kk];
            xs[lane.x][lane.y] = value;
        }
        {
            const uint kk = k0 + lane.x;
            const uint nn = n0 + lane.y;
            float value = 0.0f;
            if (nn < p.n && kk < p.k) value = w[size_t(nn) * p.k + kk];
            ws[lane.y][lane.x] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rowValid && colValid) {
            for (uint kk = 0u; kk < BK; ++kk) acc += xs[lane.x][kk] * ws[lane.y][kk];
        }
    }
    if (!rowValid || !colValid) return;
    float value = acc;
    if (p.biasFlag != 0u) value += bias[col];
    const size_t at = size_t(row) * p.outRowStride + p.outOffset + col;
    if (p.accum != 0u) value += y[at];
    y[at] = value;
}

// ---------------------------------------------------------------------------
// GroupNorm (channel-major [C][plane], groups of contiguous channels).
// stats -> finalize -> apply, three launches. Statistics accumulate in FP32
// trees where the CPU accumulated in double.
// ---------------------------------------------------------------------------
struct WevisDGnStats {
    uint groups;
    uint groupChannels;
    uint plane;
    uint chunkElems;
    uint chunks;
};

kernel void wevis_d_gn_stats_f32(
    device const float *x [[buffer(0)]],
    device float *partials [[buffer(1)]],  // [groups * chunks][2]
    constant WevisDGnStats &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdIndex [[simdgroup_index_in_threadgroup]],
    uint laneIndex [[thread_index_in_simdgroup]])
{
    if (group.x >= p.chunks || group.y >= p.groups) return;
    const size_t total = size_t(p.groupChannels) * p.plane;
    const size_t begin = size_t(group.x) * p.chunkElems;
    const size_t end = min(begin + size_t(p.chunkElems), total);
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (size_t i = begin + threadIndex; i < end; i += 256u) {
        const uint c = uint(i / p.plane);
        const uint e = uint(i % p.plane);
        const float v = x[(size_t(group.y) * p.groupChannels + c) * p.plane + e];
        sum += v;
        sumsq += v * v;
    }
    sum = simd_sum(sum);
    sumsq = simd_sum(sumsq);
    threadgroup float shared[16];
    if (laneIndex == 0u) {
        shared[simdIndex] = sum;
        shared[8u + simdIndex] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadIndex == 0u) {
        float totalSum = 0.0f;
        float totalSq = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            totalSum += shared[s];
            totalSq += shared[8u + s];
        }
        const size_t at = (size_t(group.y) * p.chunks + group.x) * 2u;
        partials[at] = totalSum;
        partials[at + 1u] = totalSq;
    }
}

struct WevisDGnFinal {
    uint groups;
    uint chunks;
    uint groupChannels;
    uint plane;
    float eps;
};

kernel void wevis_d_gn_finalize_f32(
    device const float *partials [[buffer(0)]],
    device float *mean [[buffer(1)]],   // [groups]
    device float *rstd [[buffer(2)]],   // [groups]
    constant WevisDGnFinal &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]])
{
    if (group.x >= p.groups) return;
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (uint c = threadIndex; c < p.chunks; c += 256u) {
        const size_t at = (size_t(group.x) * p.chunks + c) * 2u;
        sum += partials[at];
        sumsq += partials[at + 1u];
    }
    threadgroup float shared[256];
    threadgroup float sharedSq[256];
    shared[threadIndex] = sum;
    sharedSq[threadIndex] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadIndex == 0u) {
        float totalSum = 0.0f;
        float totalSq = 0.0f;
        for (uint i = 0u; i < 256u; ++i) {
            totalSum += shared[i];
            totalSq += sharedSq[i];
        }
        const float count = float(size_t(p.groupChannels) * p.plane);
        const float m = totalSum / count;
        float var = totalSq / count - m * m;
        if (var < 0.0f) var = 0.0f;
        mean[group.x] = m;
        rstd[group.x] = 1.0f / sqrt(var + p.eps);
    }
}

struct WevisDGnApply {
    uint channels;
    uint groupChannels;
    uint plane;
    uint affineChannels;  // 0: per-channel affine spans all channels (shared weights)
};

kernel void wevis_d_gn_apply_f32(
    device float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const float *mean [[buffer(3)]],
    device const float *rstd [[buffer(4)]],
    constant WevisDGnApply &p [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= size_t(p.channels) * p.plane) return;
    const uint c = uint(index / p.plane);
    const uint e = uint(index % p.plane);
    const uint g = c / p.groupChannels;
    // Batched maps share one affine vector across queries: the channel index
    // wraps at the checkpoint's own width.
    const uint a = p.affineChannels != 0u ? c % p.affineChannels : c;
    const float scale = rstd[g] * weight[a];
    const float offset = bias[a] - mean[g] * scale;
    x[index] = x[index] * scale + offset;
}

// ---------------------------------------------------------------------------
// LayerNorm over channels of a [C][plane] map (one token per pixel).
// ---------------------------------------------------------------------------
struct WevisDLnChannels {
    uint channels;
    uint plane;
    float eps;
};

kernel void wevis_d_ln_channels_f32(
    device float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    constant WevisDLnChannels &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint threadIndex [[thread_index_in_threadgroup]],
    uint simdIndex [[simdgroup_index_in_threadgroup]],
    uint laneIndex [[thread_index_in_simdgroup]])
{
    if (group.x >= p.plane) return;
    const uint pixel = group.x;
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (uint c = threadIndex; c < p.channels; c += 64u) {
        const float v = x[size_t(c) * p.plane + pixel];
        sum += v;
        sumsq += v * v;
    }
    sum = simd_sum(sum);
    sumsq = simd_sum(sumsq);
    threadgroup float shared[4];
    threadgroup float sharedSq[4];
    if (laneIndex == 0u) {
        shared[simdIndex] = sum;
        sharedSq[simdIndex] = sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float totalSum = shared[0] + shared[1];
    const float totalSq = sharedSq[0] + sharedSq[1];
    const float count = float(p.channels);
    const float m = totalSum / count;
    float var = totalSq / count - m * m;
    if (var < 0.0f) var = 0.0f;
    const float rstd = 1.0f / sqrt(var + p.eps);
    for (uint c = threadIndex; c < p.channels; c += 64u) {
        const size_t at = size_t(c) * p.plane + pixel;
        x[at] = (x[at] - m) * rstd * weight[c] + bias[c];
    }
}

// ---------------------------------------------------------------------------
// LayerNorm over the trailing axis of [rows][dim] token matrices.
// ---------------------------------------------------------------------------
struct WevisDLnRows {
    uint rows;
    uint dim;
    float eps;
};

kernel void wevis_d_ln_rows_f32(
    device float *x [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    constant WevisDLnRows &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint laneIndex [[thread_index_in_simdgroup]])
{
    if (group.x >= p.rows) return;
    device float *row = x + size_t(group.x) * p.dim;
    float sum = 0.0f;
    float sumsq = 0.0f;
    for (uint i = laneIndex; i < p.dim; i += 32u) {
        const float v = row[i];
        sum += v;
        sumsq += v * v;
    }
    sum = simd_sum(sum);
    sumsq = simd_sum(sumsq);
    const float m = sum / float(p.dim);
    float var = sumsq / float(p.dim) - m * m;
    if (var < 0.0f) var = 0.0f;
    const float rstd = 1.0f / sqrt(var + p.eps);
    for (uint i = laneIndex; i < p.dim; i += 32u) {
        row[i] = (row[i] - m) * rstd * weight[i] + bias[i];
    }
}

// ---------------------------------------------------------------------------
// Elementwise: GELU (erf), sigmoid, add, per-query FiLM condition.
// ---------------------------------------------------------------------------
kernel void wevis_d_gelu_f32(
    device float *x [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= count) return;
    const float v = x[index];
    // MSL has no erf; the Abramowitz-Stegun 7.1.26 rational form (max absolute
    // error 1.5e-7, the same shape the Imagineer merger kernel uses) stands in
    // for the CPU port's erff.
    const float arg = v * 0.70710678118654752440f;
    float erf;
    if (arg == 0.0f) {
        erf = arg;
    } else {
        const float magnitude = abs(arg);
        const float t = 1.0f / (1.0f + 0.5f * magnitude);
        float q = 0.17087277f;
        q = -0.82215223f + t * q; q = 1.48851587f + t * q;
        q = -1.13520398f + t * q; q = 0.27886807f + t * q;
        q = -0.18628806f + t * q; q = 0.09678418f + t * q;
        q = 0.37409196f + t * q; q = 1.00002368f + t * q;
        const float e = t * exp(-magnitude * magnitude - 1.26551223f + t * q);
        const float result = 1.0f - e;
        erf = arg < 0.0f ? -result : result;
    }
    x[index] = 0.5f * v * (1.0f + erf);
}

kernel void wevis_d_sigmoid_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= count) return;
    y[index] = 1.0f / (1.0f + exp(-x[index]));
}

kernel void wevis_d_add_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= count) return;
    y[index] = a[index] + b[index];
}

struct WevisDFilm {
    uint plane;      // one query's map, plane = h * w
    uint channels;   // 48
    uint queries;
};

// scale = 1 + 0.1 * tanh(affine[q][c]); bias = 0.1 * affine[q][48 + c], exactly
// the CPU FiLM the cascade applies between the fuse convolution and its blocks.
kernel void wevis_d_film_f32(
    device float *x [[buffer(0)]],
    device const float *affine [[buffer(1)]],  // [queries][2 * channels]
    constant WevisDFilm &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.plane) return;
    const uint row = gid.y;
    if (row >= p.queries * p.channels) return;
    const uint q = row / p.channels;
    const uint c = row % p.channels;
    const float scale = 1.0f + 0.1f * tanh(affine[size_t(q) * 2u * p.channels + c]);
    const float bias = 0.1f * affine[size_t(q) * 2u * p.channels + p.channels + c];
    const size_t at = size_t(row) * p.plane + gid.x;
    x[at] = x[at] * scale + bias;
}

// ---------------------------------------------------------------------------
// Pixel shuffle 2x: [4C][H][W] -> [C][2H][2W], sub-channel i * 2 + j selected by
// the output pixel's (y, x) parity, as the CPU port does.
// ---------------------------------------------------------------------------
struct WevisDShuffle {
    uint inH;
    uint inW;
    uint outC;
};

kernel void wevis_d_pixel_shuffle_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant WevisDShuffle &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.inW * 2u || gid.y >= p.inH * 2u || gid.z >= p.outC) return;
    const uint c = gid.z;
    const uint yy = gid.y;
    const uint xx = gid.x;
    const uint i = yy & 1u;
    const uint j = xx & 1u;
    const uint srcC = c * 4u + i * 2u + j;
    y[(size_t(c) * p.inH * 2u + yy) * p.inW * 2u + xx] =
        x[(size_t(srcC) * p.inH + (yy >> 1u)) * p.inW + (xx >> 1u)];
}

// ---------------------------------------------------------------------------
// Bilinear resize, recomputing the CPU's source coordinates per output pixel:
// r = scale * (dst + 0.5) - 0.5, clamped, floor, two taps per axis.
// ---------------------------------------------------------------------------
struct WevisDResize {
    uint inH;
    uint inW;
    uint outH;
    uint outW;
    uint channels;
    float sh;
    float sw;
};

kernel void wevis_d_resize_bilinear_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant WevisDResize &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.outW || gid.y >= p.outH || gid.z >= p.channels) return;
    float ry = p.sh * (float(gid.y) + 0.5f) - 0.5f;
    if (ry < 0.0f) ry = 0.0f;
    int y0 = int(ry);
    if (y0 >= int(p.inH)) y0 = int(p.inH) - 1;
    const int y1 = (y0 < int(p.inH) - 1) ? y0 + 1 : y0;
    const float ly = ry - float(y0);
    float rx = p.sw * (float(gid.x) + 0.5f) - 0.5f;
    if (rx < 0.0f) rx = 0.0f;
    int x0 = int(rx);
    if (x0 >= int(p.inW)) x0 = int(p.inW) - 1;
    const int x1 = (x0 < int(p.inW) - 1) ? x0 + 1 : x0;
    const float lx = rx - float(x0);
    const size_t planeIn = size_t(p.inH) * p.inW;
    const device const float *c0 = x + size_t(gid.z) * planeIn;
    const float a0 = c0[size_t(y0) * p.inW + x0];
    const float a1 = c0[size_t(y0) * p.inW + x1];
    const float b0 = c0[size_t(y1) * p.inW + x0];
    const float b1 = c0[size_t(y1) * p.inW + x1];
    const float w0 = 1.0f - lx;
    const float top = w0 * a0 + lx * a1;
    const float bot = w0 * b0 + lx * b1;
    y[(size_t(gid.z) * p.outH + gid.y) * p.outW + gid.x] = (1.0f - ly) * top + ly * bot;
}

// ---------------------------------------------------------------------------
// Adaptive average pool with the CPU's integer bin edges.
// ---------------------------------------------------------------------------
struct WevisDPool {
    uint inH;
    uint inW;
    uint outH;
    uint outW;
    uint channels;
};

kernel void wevis_d_adaptive_pool_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant WevisDPool &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.outW || gid.y >= p.outH || gid.z >= p.channels) return;
    const uint y0 = gid.y * p.inH / p.outH;
    const uint y1 = ((gid.y + 1u) * p.inH + p.outH - 1u) / p.outH;
    const uint x0 = gid.x * p.inW / p.outW;
    const uint x1 = ((gid.x + 1u) * p.inW + p.outW - 1u) / p.outW;
    const device const float *c0 = x + size_t(gid.z) * p.inH * p.inW;
    float acc = 0.0f;
    for (uint yy = y0; yy < y1; ++yy) {
        for (uint xx = x0; xx < x1; ++xx) acc += c0[size_t(yy) * p.inW + xx];
    }
    y[(size_t(gid.z) * p.outH + gid.y) * p.outW + gid.x] =
        acc / float((y1 - y0) * (x1 - x0));
}

// ---------------------------------------------------------------------------
// Depthwise 3x3, zero outside the input, weight [C][3][3].
// ---------------------------------------------------------------------------
struct WevisDDw {
    uint height;
    uint width;
    uint channels;
};

kernel void wevis_d_dwconv3x3_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant WevisDDw &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.channels) return;
    const device const float *src = x + size_t(gid.z) * p.height * p.width;
    const device const float *k = w + size_t(gid.z) * 9u;
    float acc = 0.0f;
    for (uint kh = 0u; kh < 3u; ++kh) {
        const int yy = int(gid.y) + int(kh) - 1;
        if (yy < 0 || yy >= int(p.height)) continue;
        const device const float *sr = src + size_t(yy) * p.width;
        const device const float *kr = k + kh * 3u;
        const int xl = int(gid.x) - 1;
        const int xr = int(gid.x) + 1;
        if (xl >= 0) acc += sr[xl] * kr[0];
        acc += sr[gid.x] * kr[1];
        if (xr < int(p.width)) acc += sr[xr] * kr[2];
    }
    y[(size_t(gid.z) * p.height + gid.y) * p.width + gid.x] = acc;
}

// ---------------------------------------------------------------------------
// Sine position embedding fused with the level-embed bias:
// out[c][y][x] = trig(y or x coordinate / dimt[c]) + levelEmbed[c].
// ---------------------------------------------------------------------------
struct WevisDSine {
    uint height;
    uint width;
    uint level;
};

kernel void wevis_d_sine_pos_f32(
    device const float *levelEmbed [[buffer(0)]],  // [4][192]
    device float *y [[buffer(1)]],
    constant WevisDSine &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    const size_t plane = size_t(p.height) * p.width;
    const size_t at = size_t(gid.y) * p.width + gid.x;
    const float yv = (float(gid.y) + 0.5f) / float(p.height) * 6.28318530717958647692f;
    const float xv = (float(gid.x) + 0.5f) / float(p.width) * 6.28318530717958647692f;
    const device const float *le = levelEmbed + size_t(p.level) * 96u * 2u;
    for (uint m = 0u; m < 48u; ++m) {
        const uint c = 2u * m;
        const float e = (2.0f * float(c / 2u)) / 96.0f;
        const float dimt = pow(10000.0f, e);
        y[size_t(c) * plane + at] = sin(yv / dimt) + le[c];
        y[size_t(c + 1u) * plane + at] = cos(yv / dimt) + le[c + 1u];
        y[size_t(96u + c) * plane + at] = sin(xv / dimt) + le[96u + c];
        y[size_t(96u + c + 1u) * plane + at] = cos(xv / dimt) + le[96u + c + 1u];
    }
}

// ---------------------------------------------------------------------------
// Four-level encoder maps [4][C][T] -> token rows [4 * T][C].
// ---------------------------------------------------------------------------
struct WevisDTranspose {
    uint tokens;
    uint channels;
};

kernel void wevis_d_transpose_levels_to_tokens_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant WevisDTranspose &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.channels || gid.y >= p.tokens) return;
    for (uint l = 0u; l < 4u; ++l) {
        y[(size_t(l) * p.tokens + gid.y) * p.channels + gid.x] =
            x[(size_t(l) * p.channels + gid.x) * p.tokens + gid.y];
    }
}

// ---------------------------------------------------------------------------
// Transformer self-attention over the query rows: one thread per (query, head),
// scores, softmax and the weighted value sum, the same arithmetic as the CPU
// loops. qkv rows are [Q][576] = q | k | v.
// ---------------------------------------------------------------------------
struct WevisDSelfAttn {
    uint queries;
    float scale;
};

kernel void wevis_d_selfattn_f32(
    device const float *qkv [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant WevisDSelfAttn &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 8u || gid.y >= p.queries) return;
    const uint q = gid.y;
    const uint h = gid.x;
    const uint off = h * 24u;
    device const float *qp = qkv + size_t(q) * 576u + off;
    // The K block base: every query's scores run over all K rows, so the row
    // offset of the current query must not shift the key gather.
    device const float *kp = qkv + 192u + off;
    float scores[64];
    float mx = -INFINITY;
    for (uint k = 0u; k < p.queries; ++k) {
        float dot = 0.0f;
        for (uint d = 0u; d < 24u; ++d) dot += qp[d] * kp[size_t(k) * 576u + d];
        dot *= p.scale;
        scores[k] = dot;
        if (dot > mx) mx = dot;
    }
    float sum = 0.0f;
    for (uint k = 0u; k < p.queries; ++k) {
        scores[k] = exp(scores[k] - mx);
        sum += scores[k];
    }
    const float inv = 1.0f / sum;
    float acc[24];
    for (uint d = 0u; d < 24u; ++d) acc[d] = 0.0f;
    for (uint k = 0u; k < p.queries; ++k) {
        const float a = scores[k] * inv;
        device const float *vk = qkv + size_t(k) * 576u + 384u + off;
        for (uint d = 0u; d < 24u; ++d) acc[d] += a * vk[d];
    }
    device float *dst = y + size_t(q) * 192u + off;
    for (uint d = 0u; d < 24u; ++d) dst[d] = acc[d];
}

// ---------------------------------------------------------------------------
// Multi-scale deformable attention: one thread per (query, head). Softmax over
// the head's 16 attention weights, locations from the reference box and the
// sampling offsets, bilinear gathers from the [4 * T][192] value rows.
// ---------------------------------------------------------------------------
struct WevisDMsda {
    uint gridH;
    uint gridW;
    uint levelTokens;  // gridH * gridW
    uint queries;
};

kernel void wevis_d_msda_f32(
    device const float *offsets [[buffer(0)]],   // [Q][256]
    device const float *attnRaw [[buffer(1)]],   // [Q][128]
    device const float *ref [[buffer(2)]],       // [Q][4] cx, cy, w, h
    device const float *value [[buffer(3)]],     // [4 * levelTokens][192]
    device float *y [[buffer(4)]],               // [Q][192]
    constant WevisDMsda &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 8u || gid.y >= p.queries) return;
    const uint q = gid.y;
    const uint h = gid.x;
    device const float *wv = attnRaw + size_t(q) * 128u + size_t(h) * 16u;
    float weights[16];
    float mx = -INFINITY;
    for (uint i = 0u; i < 16u; ++i) {
        weights[i] = wv[i];
        if (weights[i] > mx) mx = weights[i];
    }
    float sum = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        weights[i] = exp(weights[i] - mx);
        sum += weights[i];
    }
    const float inv = 1.0f / sum;
    for (uint i = 0u; i < 16u; ++i) weights[i] *= inv;

    const float cx = ref[size_t(q) * 4u + 0u];
    const float cy = ref[size_t(q) * 4u + 1u];
    const float bw = ref[size_t(q) * 4u + 2u];
    const float bh = ref[size_t(q) * 4u + 3u];
    float acc[24];
    for (uint d = 0u; d < 24u; ++d) acc[d] = 0.0f;
    for (uint oi = 0u; oi < 16u; ++oi) {
        const float wgt = weights[oi];
        if (wgt == 0.0f) continue;
        const uint l = oi / 4u;
        const device float *off = offsets + size_t(q) * 256u + size_t(h) * 32u + size_t(oi) * 2u;
        const float gx = cx + off[0] / 4.0f * bw * 0.5f;
        const float gy = cy + off[1] / 4.0f * bh * 0.5f;
        const float ix = gx * float(p.gridW) - 0.5f;
        const float iy = gy * float(p.gridH) - 0.5f;
        const int x0 = int(floor(ix));
        const int y0 = int(floor(iy));
        const float fx = ix - float(x0);
        const float fy = iy - float(y0);
        for (uint cyi = 0u; cyi < 2u; ++cyi) {
            const int yy = y0 + int(cyi);
            if (yy < 0 || yy >= int(p.gridH)) continue;
            const float wy = cyi != 0u ? fy : 1.0f - fy;
            for (uint cxi = 0u; cxi < 2u; ++cxi) {
                const int xx = x0 + int(cxi);
                if (xx < 0 || xx >= int(p.gridW)) continue;
                const float wx = cxi != 0u ? fx : 1.0f - fx;
                const float f = wgt * wx * wy;
                device const float *fmap =
                    value + (size_t(l) * p.levelTokens + size_t(yy) * p.gridW + xx) * 192u
                         + size_t(h) * 24u;
                for (uint d = 0u; d < 24u; ++d) acc[d] += f * fmap[d];
            }
        }
    }
    device float *dst = y + size_t(q) * 192u + size_t(h) * 24u;
    for (uint d = 0u; d < 24u; ++d) dst[d] = acc[d];
}

// ---------------------------------------------------------------------------
// Mask predictor: one alpha logit plane per query as
// coarse[q][p] = sum_c kernel[q][c] * pixelFeature[c][p] + kernel[q][64].
// ---------------------------------------------------------------------------
struct WevisDMaskPredictor {
    uint plane;
    uint queries;
};

kernel void wevis_d_mask_predictor_f32(
    device const float *kernelRows [[buffer(0)]],  // [Q][65]
    device const float *feature [[buffer(1)]],     // [64][plane]
    device float *y [[buffer(2)]],                 // [Q][plane]
    constant WevisDMaskPredictor &p [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= p.plane) return;
    for (uint q = 0u; q < p.queries; ++q) {
        device const float *kq = kernelRows + size_t(q) * 65u;
        float acc = kq[64u];
        for (uint c = 0u; c < 64u; ++c) {
            acc += kq[c] * feature[size_t(c) * p.plane + index];
        }
        y[size_t(q) * p.plane + index] = acc;
    }
}

// Flat FP32 copy, used for the cascade block residual leg.
kernel void wevis_d_copy_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= count) return;
    y[index] = x[index];
}
