// WeVisOne-VL mask decoder: Metal FP32 port of trainer/wevis/mask_decoder.py.
//
// The operator set and per-element arithmetic mirror the PyTorch reference (and
// the released Accelerate CPU port this file replaces): convolution, group
// norm, layer norm, erf GELU, pixel shuffle, bilinear resize, adaptive average
// pool, transposed convolution, multi-head self attention and multi-scale
// deformable attention, all FP32 on the [C][H][W] channel-major layout. The
// weights are mmapped from the released safetensors artifact, wrapped in one
// no-copy shared Metal buffer and never copied (a tensor whose payload offset
// is not 16-byte aligned gets one staged copy on first use). Every box of a
// request is decoded together: the visual encoder, pixel fusion and mask
// predictor run once per image, and the alpha cascade runs as query-batched
// command buffers, chunked only by a memory budget.
//
// The kernels live in wevis_decoder_kernels.metal inside the same
// wevis_kernels.metallib as the VLM kernels; the device, command queue and
// library are the runtime's own, passed in at load. The tensor names, shapes
// and the all-tensors-consumed audit are those of the released checkpoint.

#include "wevis_decoder.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace wevis {
namespace {

// ---------------------------------------------------------------------------
// Released geometry (Qwen3VLSegConfig defaults with the 9.6M checkpoint).
// ---------------------------------------------------------------------------
constexpr int kHidden = 192;
constexpr int kMaskDim = 64;
constexpr int kFourier = 32;
constexpr int kFourierDim = 4 * 2 * kFourier; // 256
constexpr int kLevels = 4;
constexpr int kVisionDim = 1024;
constexpr int kLlmDim = 2048;
constexpr int kHeads = 8;
constexpr int kHeadDim = kHidden / kHeads; // 24
constexpr int kPoints = 4;
constexpr int kOutPoints = kLevels * kPoints; // 16
constexpr int kFfn = 768;
constexpr int kGnGroups = 32;
constexpr int kEncoderLayers = 3;
constexpr int kDecoderLayers = 6;
constexpr int kPosFeats = kHidden / 2; // 96
constexpr int kCascade = 48;
constexpr int kCascadeBlocks = 2;
constexpr int kLatent = 512; // S/2 canvas and coarse canvas
constexpr int kImage = 1024; // S/1 canvas
constexpr int kStem = 512;   // RGB stem output
constexpr float kGnEps = 1e-5f;
constexpr float kLnEps = 1e-5f;
constexpr size_t kExpectedTensors = 296;
constexpr size_t kExpectedParams = 9511460;
// One cascade query's peak working set (two S/1 maps plus the S/2 and S/4
// fuse/block/upsample maps), rounded up, used to size query batches.
constexpr double kCascadeBytesPerQuery = 700.0 * 1024.0 * 1024.0;
constexpr double kCascadeSharedBytes = 800.0 * 1024.0 * 1024.0;

template <class... A>
std::string fmt(const char * f, A... a) {
    char buf[224];
    std::snprintf(buf, sizeof(buf), f, a...);
    return std::string(buf);
}

// Cancellation probe for the decode path. Every call site sits between two
// command buffer phases, so a stopped decode leaves no operand that a later
// stage could consume; committed phases are always joined before it fires.
void check_cancelled(const std::atomic<bool> * cancellation, const char * stage) {
    if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
        throw std::runtime_error(std::string("cancelled: mask decoder ") + stage);
    }
}

// ---------------------------------------------------------------------------
// safetensors table.
// ---------------------------------------------------------------------------
struct TensorEntry {
    std::vector<int64_t> shape;
    int64_t begin = 0;
    int64_t end = 0;
    const float * data = nullptr;
    mutable bool used = false;
};

struct Table {
    std::vector<TensorEntry> entries;
    std::map<std::string, size_t> index;
    mutable bool fully_consumed = false;

    const TensorEntry & need(const std::string & name, const std::vector<int64_t> & shape) const {
        auto it = index.find(name);
        if (it == index.end()) {
            throw std::runtime_error("wevis_decoder: missing tensor " + name);
        }
        const TensorEntry & e = entries[it->second];
        if (e.shape != shape) {
            std::string got;
            for (int64_t d : e.shape) got += std::to_string(d) + "x";
            std::string want;
            for (int64_t d : shape) want += std::to_string(d) + "x";
            throw std::runtime_error(
                "wevis_decoder: shape mismatch for " + name + ": file " + got + " expected " + want);
        }
        e.used = true;
        return e;
    }
};

// ---------------------------------------------------------------------------
// Minimal JSON reader for the safetensors header.
// ---------------------------------------------------------------------------
struct JsonReader {
    const char * p;
    const char * end;
    const char * base;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    void expect(char c) {
        ws();
        if (p >= end || *p != c) {
            char msg[96];
            std::snprintf(msg, sizeof(msg),
                          "wevis_decoder: malformed safetensors header at byte %lld near '%.16s'",
                          static_cast<long long>(p - base), p < end ? p : "<eof>");
            throw std::runtime_error(msg);
        }
        ++p;
    }
    bool peek(char c) {
        ws();
        return p < end && *p == c;
    }
    std::string str() {
        ws();
        if (p >= end || *p != '"') throw std::runtime_error("wevis_decoder: malformed JSON string");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            char c = *p++;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("wevis_decoder: truncated JSON escape");
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 4) throw std::runtime_error("wevis_decoder: truncated JSON escape");
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = *p++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                            else throw std::runtime_error("wevis_decoder: bad JSON escape");
                        }
                        if (cp < 0x80) out.push_back(char(cp));
                        else throw std::runtime_error("wevis_decoder: unsupported non-ASCII header key");
                        break;
                    }
                    default: throw std::runtime_error("wevis_decoder: bad JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        if (p >= end) throw std::runtime_error("wevis_decoder: unterminated JSON string");
        ++p;
        return out;
    }
    int64_t integer() {
        ws();
        bool neg = false;
        if (p < end && (*p == '-' || *p == '+')) { neg = (*p == '-'); ++p; }
        int64_t v = 0;
        bool any = false;
        while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; any = true; }
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
            throw std::runtime_error("wevis_decoder: non-integer JSON number in header");
        }
        if (!any) throw std::runtime_error("wevis_decoder: expected JSON integer");
        return neg ? -v : v;
    }
    void skip() {
        ws();
        if (p >= end) throw std::runtime_error("wevis_decoder: truncated JSON");
        if (*p == '"') { str(); return; }
        if (*p == '{') {
            ++p;
            if (peek('}')) { ++p; return; }
            for (;;) {
                str();
                expect(':');
                skip();
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                expect('}');
                return;
            }
        }
        if (*p == '[') {
            ++p;
            if (peek(']')) { ++p; return; }
            for (;;) {
                skip();
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                expect(']');
                return;
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
    }
};

int gn_groups(int channels, int requested) {
    int g = std::min(requested, channels);
    while (g > 1 && (channels % g) != 0) --g;
    return g;
}

// ---------------------------------------------------------------------------
// Metal context.
// ---------------------------------------------------------------------------
struct Phase {
    id<MTLCommandBuffer> commandBuffer = nil;
    id<MTLComputeCommandEncoder> encoder = nil;

    // An exception between begin() and finish() must not leave an open encoder:
    // ending it here lets the failure surface as its own error instead of a
    // Metal assertion abort.
    ~Phase() {
        if (encoder != nil) {
            [encoder endEncoding];
            encoder = nil;
        }
    }

    Phase() = default;
    Phase(const Phase &) = delete;
    Phase &operator=(const Phase &) = delete;
    Phase(Phase &&other) : commandBuffer(other.commandBuffer), encoder(other.encoder) {
        other.commandBuffer = nil;
        other.encoder = nil;
    }
    Phase &operator=(Phase &&other) {
        if (this != &other) {
            if (encoder != nil) [encoder endEncoding];
            commandBuffer = other.commandBuffer;
            encoder = other.encoder;
            other.commandBuffer = nil;
            other.encoder = nil;
        }
        return *this;
    }
};

struct Gpu {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    mutable std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
    mutable std::unordered_map<std::string, id<MTLBuffer>> staged;
    mutable std::unordered_map<std::string, id<MTLBuffer>> pool;
    id<MTLBuffer> weights = nil;
    const Table * table = nullptr;
    size_t payloadBase = 0;

    static void fail(const std::string &message) { throw std::runtime_error(message); }

    id<MTLComputePipelineState> pipeline(const char *name) const {
        auto iterator = pipelines.find(name);
        if (iterator != pipelines.end()) return iterator->second;
        id<MTLFunction> function = [library newFunctionWithName:@(name)];
        if (function == nil) fail(std::string("metallib is missing kernel ") + name);
        NSError *error = nil;
        id<MTLComputePipelineState> built =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (built == nil) {
            fail(std::string("pipeline ") + name + ": "
                 + (error.localizedDescription != nil ? error.localizedDescription.UTF8String
                                                      : "unknown error"));
        }
        pipelines.emplace(name, built);
        return built;
    }

    id<MTLBuffer> allocate(size_t bytes) const {
        if (bytes == 0) bytes = 16;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared];
        if (buffer == nil) fail("Metal allocation of " + std::to_string(bytes) + " bytes failed");
        return buffer;
    }

    // Grow-only scratch reused by every serialized decode; every pooled buffer
    // is fully written by the stage that reads it.
    id<MTLBuffer> pooled(const std::string &key, size_t bytes) const {
        if (bytes == 0) bytes = 16;
        auto found = pool.find(key);
        if (found != pool.end() && found->second.length >= bytes) return found->second;
        id<MTLBuffer> buffer = allocate(bytes);
        pool[key] = buffer;
        return buffer;
    }

    // Binds one released tensor; payload offsets that are not 16-byte aligned
    // get one staged copy, cached for the lifetime of the loaded artifact.
    void bind(id<MTLComputeCommandEncoder> encoder, const TensorEntry &entry, NSUInteger index,
              size_t extraBytes = 0) const {
        const size_t offset = payloadBase + static_cast<size_t>(entry.begin) + extraBytes;
        const size_t bytes = static_cast<size_t>(entry.end - entry.begin);
        if (extraBytes == 0 && (offset & 0xF) == 0) {
            [encoder setBuffer:weights offset:(NSUInteger)offset atIndex:index];
            return;
        }
        if (extraBytes != 0 && (offset & 0xF) == 0) {
            [encoder setBuffer:weights offset:(NSUInteger)offset atIndex:index];
            return;
        }
        if ((extraBytes & 0xF) != 0) fail("sliced decoder tensor offset is not 16-byte aligned");
        const std::string key = std::to_string(entry.begin);
        auto found = staged.find(key);
        if (found == staged.end()) {
            id<MTLBuffer> copy = [device newBufferWithBytes:entry.data
                                                    length:(NSUInteger)bytes
                                                   options:MTLResourceStorageModeShared];
            if (copy == nil) fail("cannot stage an aligned decoder tensor copy");
            found = staged.emplace(key, copy).first;
        }
        [encoder setBuffer:found->second offset:(NSUInteger)extraBytes atIndex:index];
    }

    Phase begin() const {
        Phase phase;
        phase.commandBuffer = [queue commandBuffer];
        if (phase.commandBuffer == nil) fail("Metal command buffer creation failed");
        phase.encoder = [phase.commandBuffer computeCommandEncoder];
        if (phase.encoder == nil) fail("Metal compute encoder creation failed");
        return phase;
    }

    // Commits the phase, joins it and returns its GPU milliseconds. Cancellation
    // is checked on both sides of the commit; a committed buffer is never
    // abandoned.
    double finish(Phase &phase, const std::atomic<bool> *cancellation,
                  const char *stage) const {
        [phase.encoder endEncoding];
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            phase.encoder = nil;
            phase.commandBuffer = nil;
            throw std::runtime_error(std::string("cancelled: mask decoder ") + stage);
        }
        [phase.commandBuffer commit];
        [phase.commandBuffer waitUntilCompleted];
        if (phase.commandBuffer.error != nil) {
            fail(std::string("command buffer: ")
                 + phase.commandBuffer.error.localizedDescription.UTF8String);
        }
        const CFTimeInterval start = phase.commandBuffer.GPUStartTime;
        const CFTimeInterval end = phase.commandBuffer.GPUEndTime;
        phase.encoder = nil;
        phase.commandBuffer = nil;
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            throw std::runtime_error(std::string("cancelled: mask decoder ") + stage);
        }
        return end > start ? (end - start) * 1000.0 : 0.0;
    }

    static void bindConstant(id<MTLComputeCommandEncoder> encoder, const void *bytes, size_t length,
                             NSUInteger index) {
        [encoder setBytes:bytes length:length atIndex:index];
    }

    void launch(Phase &phase, const char *kernel, MTLSize groups, MTLSize threadsPerGroup) const {
        [phase.encoder setComputePipelineState:pipeline(kernel)];
        [phase.encoder dispatchThreadgroups:groups threadsPerThreadgroup:threadsPerGroup];
    }

    void launchThreads(Phase &phase, const char *kernel, MTLSize threads,
                       MTLSize threadsPerGroup) const {
        [phase.encoder setComputePipelineState:pipeline(kernel)];
        [phase.encoder dispatchThreads:threads threadsPerThreadgroup:threadsPerGroup];
    }
};

// ---------------------------------------------------------------------------
// Kernel parameter blocks, laid out exactly like the Metal structs.
// ---------------------------------------------------------------------------
struct ConvGemmParams {
    uint32_t rows, outC, outH, outW, kTotal;
    uint32_t inC, inH, inW, planeIn, stride, mode, qBase;
    uint32_t blockC[5];
    uint32_t blockPerQ, biasFlag, accum;
};
struct RowGemmParams {
    uint32_t rows, n, k, xRowOffset, outRowStride, outOffset, biasFlag, accum;
};
struct GnStatsParams { uint32_t groups, groupChannels, plane, chunkElems, chunks; };
struct GnFinalParams { uint32_t groups, chunks, groupChannels, plane; float eps; };
struct GnApplyParams { uint32_t channels, groupChannels, plane, affineChannels; };
struct LnChannelsParams { uint32_t channels, plane; float eps; };
struct LnRowsParams { uint32_t rows, dim; float eps; };
struct FilmParams { uint32_t plane, channels, queries; };
struct ShuffleParams { uint32_t inH, inW, outC; };
struct ResizeParams { uint32_t inH, inW, outH, outW, channels; float sh, sw; };
struct PoolParams { uint32_t inH, inW, outH, outW, channels; };
struct DwParams { uint32_t height, width, channels; };
struct SineParams { uint32_t height, width, level; };
struct TransposeParams { uint32_t tokens, channels; };
struct SelfAttnParams { uint32_t queries; float scale; };
struct MsdaParams { uint32_t gridH, gridW, levelTokens, queries; };
struct FourierParams { uint32_t queries; };
struct MaskPredictorParams { uint32_t plane, queries; };

// ---------------------------------------------------------------------------
// One decoder forward. Stage helpers mirror the released CPU Runner stage by
// stage; buffers come from the grow-only pool and are keyed by role.
// ---------------------------------------------------------------------------
struct Forward {
    Gpu &g;
    const Table &T;
    const std::atomic<bool> *cancellation;
    double gpuMs = 0.0;

    const TensorEntry &need(const std::string &name, const std::vector<int64_t> &shape) const {
        return T.need(name, shape);
    }

    double commit(Phase &phase, const char *stage) {
        const double ms = g.finish(phase, cancellation, stage);
        gpuMs += ms;
        return ms;
    }

    // -- unified conv / transposed conv / 1x1-block GEMM ----------------------
    // `rows` is the total output row count (queries * outC for batched stages).
    // B blocks may sit at byte offsets inside larger buffers; a per-query
    // block's byte offset is the slice of its first query, so the kernel's
    // chunk-local q indexes land inside the slice.
    void convGemm(
        Phase &ph, uint32_t rows, uint32_t outC, uint32_t outH, uint32_t outW,
        const std::string &weightName, const std::vector<int64_t> &weightShape,
        const std::array<id<MTLBuffer>, 5> &blocks, const size_t blockOffsets[5],
        const uint32_t blockC[5], uint32_t blockPerQ,
        uint32_t mode, uint32_t inC, uint32_t inH, uint32_t inW, uint32_t stride, uint32_t qBase,
        id<MTLBuffer> out, size_t outByteOffset,
        const std::string &biasName = std::string(), const std::vector<int64_t> &biasShape = {},
        size_t weightByteOffset = 0, size_t biasByteOffset = 0, bool accum = false) const
    {
        const TensorEntry &weight = need(weightName, weightShape);
        const uint32_t plane = outH * outW;
        ConvGemmParams p{};
        p.rows = rows;
        p.outC = outC;
        p.outH = outH;
        p.outW = outW;
        p.inC = inC;
        p.inH = inH;
        p.inW = inW;
        p.stride = stride;
        p.mode = mode;
        p.qBase = qBase;
        p.planeIn = mode == 2u ? plane : inH * inW;
        p.blockPerQ = blockPerQ;
        p.biasFlag = biasName.empty() ? 0u : 1u;
        p.accum = accum ? 1u : 0u;
        if (mode == 2u) {
            uint32_t total = 0;
            for (int i = 0; i < 5; ++i) {
                p.blockC[i] = blockC[i];
                total += blockC[i];
            }
            p.kTotal = total;
        } else {
            for (int i = 0; i < 5; ++i) p.blockC[i] = 0u;
            p.kTotal = inC * (mode == 0u ? 9u : 16u);
        }
        // A row tile must never straddle two queries: batched callers use
        // outC % 16 == 0, and single-query launches (qBase != 0) decode one row.
        if (rows / (outC == 0u ? 1u : outC) > 1u && (outC & 0xFu) != 0u) {
            Gpu::fail("batched decode needs outC % 16 == 0");
        }
        g.bind(ph.encoder, weight, 0, weightByteOffset);
        for (int i = 0; i < 5; ++i) {
            [ph.encoder setBuffer:blocks[i] offset:(NSUInteger)blockOffsets[i] atIndex:(NSUInteger)(1 + i)];
        }
        [ph.encoder setBuffer:out offset:(NSUInteger)outByteOffset atIndex:6];
        if (!biasName.empty()) {
            g.bind(ph.encoder, need(biasName, biasShape), 7, biasByteOffset);
        } else {
            [ph.encoder setBuffer:g.pooled("dummy.bias", 16) offset:0 atIndex:7];
        }
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 8);
        g.launch(ph, "wevis_d_conv_gemm_f32",
                 MTLSizeMake((plane + 127) / 128, (rows + 15) / 16, 1),
                 MTLSizeMake(16, 16, 1));
    }

    // 3x3 convolution, one image (rows == outC).
    void conv3x3(Phase &ph, const std::string &weightName, id<MTLBuffer> x, id<MTLBuffer> out,
                 uint32_t inC, uint32_t outC, uint32_t inH, uint32_t inW, uint32_t stride = 1,
                 const std::string &biasName = std::string(),
                 const std::vector<int64_t> &biasShape = {}, bool accum = false) const {
        const uint32_t outH = (inH + 2 - 3) / stride + 1;
        const uint32_t outW = (inW + 2 - 3) / stride + 1;
        std::array<id<MTLBuffer>, 5> blocks = {x, x, x, x, x};
        const size_t offsets[5] = {0, 0, 0, 0, 0};
        uint32_t blockC[5] = {inC, 0, 0, 0, 0};
        convGemm(ph, outC, outC, outH, outW, weightName,
                 {int64_t(outC), int64_t(inC), 3, 3}, blocks, offsets, blockC, 0, 0, inC, inH, inW,
                 stride, 0, out, 0, biasName, biasShape, 0, 0, accum);
    }

    // Batched 3x3 over queries: x [q*inC][inH][inW], out [q*outC][outH][outW].
    void conv3x3Batch(Phase &ph, const std::string &weightName, id<MTLBuffer> x, id<MTLBuffer> out,
                      uint32_t queries, uint32_t inC, uint32_t outC, uint32_t inH,
                      uint32_t inW) const {
        std::array<id<MTLBuffer>, 5> blocks = {x, x, x, x, x};
        const size_t offsets[5] = {0, 0, 0, 0, 0};
        uint32_t blockC[5] = {inC, 0, 0, 0, 0};
        convGemm(ph, queries * outC, outC, inH, inW, weightName,
                 {int64_t(outC), int64_t(inC), 3, 3}, blocks, offsets, blockC, 0, 0, inC, inH, inW,
                 1, 0, out, 0);
    }

    // Transposed 4x4 stride-2 convolution, batched over queries.
    void tconv(Phase &ph, const std::string &weightName, id<MTLBuffer> x, id<MTLBuffer> out,
               uint32_t queries, uint32_t channels, uint32_t inH, uint32_t inW) const {
        std::array<id<MTLBuffer>, 5> blocks = {x, x, x, x, x};
        const size_t offsets[5] = {0, 0, 0, 0, 0};
        uint32_t blockC[5] = {channels, 0, 0, 0, 0};
        convGemm(ph, queries * channels, channels, inH * 2, inW * 2, weightName,
                 {int64_t(channels), int64_t(channels), 4, 4}, blocks, offsets, blockC, 0, 1,
                 channels, inH, inW, 1, 0, out, 0);
    }

    // 1x1 conv / linear over one shared input, optionally byte-offset slices on
    // both sides: shape is the checkpoint's own ({outC, inC} or {outC, inC, 1, 1}).
    void gemm1x1(Phase &ph, const std::string &weightName, const std::vector<int64_t> &shape,
                 id<MTLBuffer> x, size_t xByteOffset, id<MTLBuffer> out, size_t outByteOffset,
                 uint32_t outC, uint32_t height, uint32_t width,
                 const std::string &biasName = std::string(),
                 const std::vector<int64_t> &biasShape = {}) const {
        const uint32_t inC = static_cast<uint32_t>(shape[1]);
        std::array<id<MTLBuffer>, 5> blocks = {x, x, x, x, x};
        const size_t offsets[5] = {xByteOffset, xByteOffset, xByteOffset, xByteOffset,
                                   xByteOffset};
        uint32_t blockC[5] = {inC, 0, 0, 0, 0};
        convGemm(ph, outC, outC, height, width, weightName, shape, blocks, offsets, blockC, 0, 2,
                 inC, height, width, 1, 0, out, outByteOffset, biasName, biasShape);
    }

    // 1x1 fuse over up to five blocks (shared or per-query). blocks[i] with
    // blockC[i] == 0 is ignored; per-query blocks carry their chunk's byte offset.
    void gemmBlocks(Phase &ph, const std::string &weightName, id<MTLBuffer> out, uint32_t outC,
                    uint32_t height, uint32_t width, const std::array<id<MTLBuffer>, 5> &blocks,
                    const size_t blockOffsets[5], const uint32_t blockC[5], uint32_t blockPerQ,
                    uint32_t rows) const {
        uint32_t total = 0;
        for (int i = 0; i < 5; ++i) total += blockC[i];
        convGemm(ph, rows, outC, height, width, weightName,
                 {int64_t(outC), int64_t(total), 1, 1}, blocks, blockOffsets, blockC, blockPerQ, 2,
                 0, height, width, 1, 0, out, 0);
    }

    // -- row GEMM --------------------------------------------------------------
    void rowGemm(
        Phase &ph, uint32_t rows, uint32_t n, uint32_t k, id<MTLBuffer> x, size_t xOffsetElems,
        const std::string &weightName, const std::vector<int64_t> &weightShape,
        size_t weightByteOffset, id<MTLBuffer> y, uint32_t yRowStride, size_t yOffsetElems,
        const std::string &biasName = std::string(), const std::vector<int64_t> &biasShape = {},
        size_t biasByteOffset = 0, bool accum = false) const
    {
        RowGemmParams p{};
        p.rows = rows;
        p.n = n;
        p.k = k;
        p.xRowOffset = static_cast<uint32_t>(xOffsetElems);
        p.outRowStride = yRowStride;
        p.outOffset = static_cast<uint32_t>(yOffsetElems);
        p.biasFlag = biasName.empty() ? 0u : 1u;
        p.accum = accum ? 1u : 0u;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        g.bind(ph.encoder, need(weightName, weightShape), 1, weightByteOffset);
        if (!biasName.empty()) {
            g.bind(ph.encoder, need(biasName, biasShape), 2, biasByteOffset);
        } else {
            [ph.encoder setBuffer:g.pooled("dummy.bias", 16) offset:0 atIndex:2];
        }
        [ph.encoder setBuffer:y offset:0 atIndex:3];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 4);
        g.launch(ph, "wevis_d_row_gemm_f32", MTLSizeMake((n + 15) / 16, (rows + 15) / 16, 1),
                 MTLSizeMake(16, 16, 1));
    }

    // -- norms ------------------------------------------------------------------
    // `groupsOverride != 0` fixes the group count (batched maps normalize each
    // query's channels independently: groups = queries * gn_groups(outC)).
    void groupNorm(Phase &ph, id<MTLBuffer> x, uint32_t channels, uint32_t plane,
                   const std::string &weightName, const std::string &biasName,
                   uint32_t groupsOverride = 0, uint32_t affineChannels = 0) const {
        // Batched maps normalize each query's channels independently but share
        // the checkpoint's affine vectors: affineChannels is the tensor width.
        if (affineChannels == 0u) affineChannels = channels;
        const uint32_t groups = groupsOverride != 0u
            ? groupsOverride
            : static_cast<uint32_t>(gn_groups(static_cast<int>(channels), kGnGroups));
        if (channels % groups != 0) Gpu::fail("group norm channels do not divide into groups");
        const uint32_t gs = channels / groups;
        const uint32_t chunkElems = 32768;
        const uint32_t chunks =
            static_cast<uint32_t>((static_cast<uint64_t>(gs) * plane + chunkElems - 1) / chunkElems);
        id<MTLBuffer> partials = g.pooled("gn.partials",
                                          static_cast<size_t>(groups) * chunks * 2 * sizeof(float));
        id<MTLBuffer> mean = g.pooled("gn.mean", groups * sizeof(float));
        id<MTLBuffer> rstd = g.pooled("gn.rstd", groups * sizeof(float));
        GnStatsParams sp{};
        sp.groups = groups;
        sp.groupChannels = gs;
        sp.plane = plane;
        sp.chunkElems = chunkElems;
        sp.chunks = chunks;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:partials offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &sp, sizeof(sp), 2);
        g.launch(ph, "wevis_d_gn_stats_f32", MTLSizeMake(chunks, groups, 1),
                 MTLSizeMake(256, 1, 1));
        GnFinalParams fp{};
        fp.groups = groups;
        fp.chunks = chunks;
        fp.groupChannels = gs;
        fp.plane = plane;
        fp.eps = kGnEps;
        [ph.encoder setBuffer:partials offset:0 atIndex:0];
        [ph.encoder setBuffer:mean offset:0 atIndex:1];
        [ph.encoder setBuffer:rstd offset:0 atIndex:2];
        Gpu::bindConstant(ph.encoder, &fp, sizeof(fp), 3);
        g.launch(ph, "wevis_d_gn_finalize_f32", MTLSizeMake(groups, 1, 1), MTLSizeMake(256, 1, 1));
        GnApplyParams ap{};
        ap.channels = channels;
        ap.groupChannels = gs;
        ap.plane = plane;
        ap.affineChannels = affineChannels != channels ? affineChannels : 0u;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        g.bind(ph.encoder, need(weightName, {int64_t(affineChannels)}), 1);
        g.bind(ph.encoder, need(biasName, {int64_t(affineChannels)}), 2);
        [ph.encoder setBuffer:mean offset:0 atIndex:3];
        [ph.encoder setBuffer:rstd offset:0 atIndex:4];
        Gpu::bindConstant(ph.encoder, &ap, sizeof(ap), 5);
        g.launchThreads(ph, "wevis_d_gn_apply_f32",
                        MTLSizeMake(static_cast<NSUInteger>(channels) * plane, 1, 1),
                        MTLSizeMake(256, 1, 1));
    }

    void lnChannels(Phase &ph, id<MTLBuffer> x, uint32_t channels, uint32_t plane,
                    const std::string &weightName, const std::string &biasName) const {
        LnChannelsParams p{};
        p.channels = channels;
        p.plane = plane;
        p.eps = kLnEps;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        g.bind(ph.encoder, need(weightName, {int64_t(channels)}), 1);
        g.bind(ph.encoder, need(biasName, {int64_t(channels)}), 2);
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 3);
        g.launch(ph, "wevis_d_ln_channels_f32", MTLSizeMake(plane, 1, 1), MTLSizeMake(64, 1, 1));
    }

    void lnRows(Phase &ph, id<MTLBuffer> x, uint32_t rows, uint32_t dim, const std::string &weightName,
                const std::string &biasName) const {
        LnRowsParams p{};
        p.rows = rows;
        p.dim = dim;
        p.eps = kLnEps;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        g.bind(ph.encoder, need(weightName, {int64_t(dim)}), 1);
        g.bind(ph.encoder, need(biasName, {int64_t(dim)}), 2);
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 3);
        g.launch(ph, "wevis_d_ln_rows_f32", MTLSizeMake(rows, 1, 1), MTLSizeMake(32, 1, 1));
    }

    // -- elementwise --------------------------------------------------------------
    void copy(Phase &ph, id<MTLBuffer> x, id<MTLBuffer> y, size_t count) const {
        uint32_t n = static_cast<uint32_t>(count);
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &n, sizeof(n), 2);
        g.launchThreads(ph, "wevis_d_copy_f32", MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void gelu(Phase &ph, id<MTLBuffer> x, size_t count) const {
        uint32_t n = static_cast<uint32_t>(count);
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        Gpu::bindConstant(ph.encoder, &n, sizeof(n), 1);
        g.launchThreads(ph, "wevis_d_gelu_f32", MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void sigmoid(Phase &ph, id<MTLBuffer> x, id<MTLBuffer> y, size_t count) const {
        uint32_t n = static_cast<uint32_t>(count);
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &n, sizeof(n), 2);
        g.launchThreads(ph, "wevis_d_sigmoid_f32", MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void add(Phase &ph, id<MTLBuffer> a, size_t aByteOffset, id<MTLBuffer> b, size_t bByteOffset,
             id<MTLBuffer> y, size_t yByteOffset, size_t count) const {
        uint32_t n = static_cast<uint32_t>(count);
        [ph.encoder setBuffer:a offset:(NSUInteger)aByteOffset atIndex:0];
        [ph.encoder setBuffer:b offset:(NSUInteger)bByteOffset atIndex:1];
        [ph.encoder setBuffer:y offset:(NSUInteger)yByteOffset atIndex:2];
        Gpu::bindConstant(ph.encoder, &n, sizeof(n), 3);
        g.launchThreads(ph, "wevis_d_add_f32", MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
    }

    // -- geometry -------------------------------------------------------------------
    void resize(Phase &ph, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t channels, uint32_t inH,
                uint32_t inW, uint32_t outH, uint32_t outW) const {
        if (inH == outH && inW == outW && x != y) {
            // Identity resize is a copy; the CPU port copied the Mat.
            add(ph, x, 0, x, 0, y, 0, static_cast<size_t>(channels) * inH * inW);
            return;
        }
        ResizeParams p{};
        p.inH = inH;
        p.inW = inW;
        p.outH = outH;
        p.outW = outW;
        p.channels = channels;
        // The CPU divides float(in) / float(out) once per axis.
        p.sh = static_cast<float>(inH) / static_cast<float>(outH);
        p.sw = static_cast<float>(inW) / static_cast<float>(outW);
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
        g.launchThreads(ph, "wevis_d_resize_bilinear_f32",
                        MTLSizeMake(outW, outH, channels), MTLSizeMake(8, 8, 4));
    }

    void adaptivePool(Phase &ph, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t channels, uint32_t inH,
                      uint32_t inW, uint32_t outH, uint32_t outW) const {
        PoolParams p{};
        p.inH = inH;
        p.inW = inW;
        p.outH = outH;
        p.outW = outW;
        p.channels = channels;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
        g.launchThreads(ph, "wevis_d_adaptive_pool_f32",
                        MTLSizeMake(outW, outH, channels), MTLSizeMake(8, 8, 4));
    }

    void pixelShuffle(Phase &ph, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t outC, uint32_t inH,
                      uint32_t inW) const {
        ShuffleParams p{};
        p.inH = inH;
        p.inW = inW;
        p.outC = outC;
        [ph.encoder setBuffer:x offset:0 atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
        g.launchThreads(ph, "wevis_d_pixel_shuffle_f32",
                        MTLSizeMake(inW * 2, inH * 2, outC), MTLSizeMake(8, 8, 4));
    }

    // ---------------------------------------------------------------------------
    // Visual encoder: four taps -> four [192][T] level maps (written into one
    // [4][192][T] buffer so the memory transpose is one kernel).
    // ---------------------------------------------------------------------------
    void visualEncoder(const std::array<id<MTLBuffer>, 4> &taps, id<MTLBuffer> enc, int gh,
                       int gw) {
        const uint32_t T = static_cast<uint32_t>(gh) * gw;
        Phase ph = g.begin();
        id<MTLBuffer> posAll = g.pooled("enc.pos", static_cast<size_t>(4) * kHidden * T * 4);
        id<MTLBuffer> t = g.pooled("enc.t", static_cast<size_t>(kHidden) * T * 4);
        id<MTLBuffer> dw = g.pooled("enc.dw", static_cast<size_t>(kHidden) * T * 4);
        id<MTLBuffer> ffn = g.pooled("enc.ffn", static_cast<size_t>(kFfn) * T * 4);
        id<MTLBuffer> h2 = g.pooled("enc.h2", static_cast<size_t>(kHidden) * T * 4);
        for (int l = 0; l < kLevels; ++l) {
            const size_t slice = static_cast<size_t>(l) * kHidden * T * 4;
            // input_proj: 1x1 over the [1024][T] tap, then GroupNorm.
            gemm1x1(ph, fmt("visual_encoder.input_proj.%d.0.weight", l),
                    {kHidden, kVisionDim, 1, 1}, taps[l], 0, enc, slice, kHidden, gh, gw);
            // GroupNorm over the slice.
            groupNormSlice(ph, enc, slice, kHidden, T,
                           fmt("visual_encoder.input_proj.%d.1.weight", l),
                           fmt("visual_encoder.input_proj.%d.1.bias", l));
            // Sine position + level embed, one map per level.
            SineParams sp{};
            sp.height = static_cast<uint32_t>(gh);
            sp.width = static_cast<uint32_t>(gw);
            sp.level = static_cast<uint32_t>(l);
            g.bind(ph.encoder, need("visual_encoder.level_embed", {kLevels, kHidden}), 0);
            [ph.encoder setBuffer:posAll
                            offset:(NSUInteger)(static_cast<size_t>(l) * kHidden * T * 4)
                           atIndex:1];
            Gpu::bindConstant(ph.encoder, &sp, sizeof(sp), 2);
            g.launchThreads(ph, "wevis_d_sine_pos_f32",
                            MTLSizeMake(gw, gh, 1), MTLSizeMake(16, 16, 1));
        }
        for (int layer = 0; layer < kEncoderLayers; ++layer) {
          for (int l = 0; l < kLevels; ++l) {
                const size_t slice = static_cast<size_t>(l) * kHidden * T * 4;
                add(ph, enc, slice, posAll, slice, t, 0, static_cast<size_t>(kHidden) * T);
                // Depthwise 3x3 + GELU + pointwise 1x1.
                {
                    DwParams dp{};
                    dp.height = static_cast<uint32_t>(gh);
                    dp.width = static_cast<uint32_t>(gw);
                    dp.channels = kHidden;
                    [ph.encoder setBuffer:t offset:0 atIndex:0];
                    g.bind(ph.encoder,
                           need(fmt("visual_encoder.encoder.layers.%d.depthwise.weight", layer),
                                {kHidden, 1, 3, 3}), 1);
                    [ph.encoder setBuffer:dw offset:0 atIndex:2];
                    Gpu::bindConstant(ph.encoder, &dp, sizeof(dp), 3);
                    g.launchThreads(ph, "wevis_d_dwconv3x3_f32",
                                    MTLSizeMake(gw, gh, kHidden), MTLSizeMake(8, 8, 4));
                }
                gelu(ph, dw, static_cast<size_t>(kHidden) * T);
                gemm1x1(ph, fmt("visual_encoder.encoder.layers.%d.pointwise.weight", layer),
                        {kHidden, kHidden, 1, 1}, dw, 0, t, 0, kHidden, gh, gw);
                // proj += mixed; LayerNorm; FFN; proj += h2; LayerNorm.
                add(ph, enc, slice, t, 0, enc, slice, static_cast<size_t>(kHidden) * T);
                lnChannelsSlice(ph, enc, slice, kHidden, T,
                                fmt("visual_encoder.encoder.layers.%d.norm1.weight", layer),
                                fmt("visual_encoder.encoder.layers.%d.norm1.bias", layer));
                gemm1x1(ph, fmt("visual_encoder.encoder.layers.%d.linear1.weight", layer),
                        {kFfn, kHidden}, enc, slice, ffn, 0, kFfn, gh, gw,
                        fmt("visual_encoder.encoder.layers.%d.linear1.bias", layer), {kFfn});
                gelu(ph, ffn, static_cast<size_t>(kFfn) * T);
                gemm1x1(ph, fmt("visual_encoder.encoder.layers.%d.linear2.weight", layer),
                        {kHidden, kFfn}, ffn, 0, h2, 0, kHidden, gh, gw,
                        fmt("visual_encoder.encoder.layers.%d.linear2.bias", layer), {kHidden});
                add(ph, enc, slice, h2, 0, enc, slice, static_cast<size_t>(kHidden) * T);
                lnChannelsSlice(ph, enc, slice, kHidden, T,
                                fmt("visual_encoder.encoder.layers.%d.norm2.weight", layer),
                                fmt("visual_encoder.encoder.layers.%d.norm2.bias", layer));
            }
        }
        commit(ph, "visual encoder");
    }

    // GroupNorm/LayerNorm over a byte-offset slice of a larger buffer.
    void groupNormSlice(Phase &ph, id<MTLBuffer> x, size_t byteOffset, uint32_t channels,
                        uint32_t plane, const std::string &weightName,
                        const std::string &biasName) const {
        const uint32_t affineChannels = channels;
        // The apply kernel reads x with the same offset trick as every other
        // dispatch: bind the buffer at its slice offset.
        const uint32_t groups =
            static_cast<uint32_t>(gn_groups(static_cast<int>(channels), kGnGroups));
        const uint32_t gs = channels / groups;
        const uint32_t chunkElems = 32768;
        const uint32_t chunks =
            static_cast<uint32_t>((static_cast<uint64_t>(gs) * plane + chunkElems - 1) / chunkElems);
        id<MTLBuffer> partials = g.pooled("gn.partials",
                                          static_cast<size_t>(groups) * chunks * 2 * sizeof(float));
        id<MTLBuffer> mean = g.pooled("gn.mean", groups * sizeof(float));
        id<MTLBuffer> rstd = g.pooled("gn.rstd", groups * sizeof(float));
        GnStatsParams sp{};
        sp.groups = groups;
        sp.groupChannels = gs;
        sp.plane = plane;
        sp.chunkElems = chunkElems;
        sp.chunks = chunks;
        [ph.encoder setBuffer:x offset:(NSUInteger)byteOffset atIndex:0];
        [ph.encoder setBuffer:partials offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &sp, sizeof(sp), 2);
        g.launch(ph, "wevis_d_gn_stats_f32", MTLSizeMake(chunks, groups, 1),
                 MTLSizeMake(256, 1, 1));
        GnFinalParams fp{};
        fp.groups = groups;
        fp.chunks = chunks;
        fp.groupChannels = gs;
        fp.plane = plane;
        fp.eps = kGnEps;
        [ph.encoder setBuffer:partials offset:0 atIndex:0];
        [ph.encoder setBuffer:mean offset:0 atIndex:1];
        [ph.encoder setBuffer:rstd offset:0 atIndex:2];
        Gpu::bindConstant(ph.encoder, &fp, sizeof(fp), 3);
        g.launch(ph, "wevis_d_gn_finalize_f32", MTLSizeMake(groups, 1, 1), MTLSizeMake(256, 1, 1));
        GnApplyParams ap{};
        ap.channels = channels;
        ap.groupChannels = gs;
        ap.plane = plane;
        ap.affineChannels = 0u;
        [ph.encoder setBuffer:x offset:(NSUInteger)byteOffset atIndex:0];
        g.bind(ph.encoder, need(weightName, {int64_t(affineChannels)}), 1);
        g.bind(ph.encoder, need(biasName, {int64_t(affineChannels)}), 2);
        [ph.encoder setBuffer:mean offset:0 atIndex:3];
        [ph.encoder setBuffer:rstd offset:0 atIndex:4];
        Gpu::bindConstant(ph.encoder, &ap, sizeof(ap), 5);
        g.launchThreads(ph, "wevis_d_gn_apply_f32",
                        MTLSizeMake(static_cast<NSUInteger>(channels) * plane, 1, 1),
                        MTLSizeMake(256, 1, 1));
    }

    void lnChannelsSlice(Phase &ph, id<MTLBuffer> x, size_t byteOffset, uint32_t channels,
                         uint32_t plane, const std::string &weightName,
                         const std::string &biasName) const {
        LnChannelsParams p{};
        p.channels = channels;
        p.plane = plane;
        p.eps = kLnEps;
        [ph.encoder setBuffer:x offset:(NSUInteger)byteOffset atIndex:0];
        g.bind(ph.encoder, need(weightName, {int64_t(channels)}), 1);
        g.bind(ph.encoder, need(biasName, {int64_t(channels)}), 2);
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 3);
        g.launch(ph, "wevis_d_ln_channels_f32", MTLSizeMake(plane, 1, 1), MTLSizeMake(64, 1, 1));
    }

    // ---------------------------------------------------------------------------
    // Query builder + transformer: enc -> memory, t_seg + boxes -> queries.
    // ---------------------------------------------------------------------------
    void transformer(id<MTLBuffer> enc, id<MTLBuffer> memory, id<MTLBuffer> tseg,
                     id<MTLBuffer> boxes, id<MTLBuffer> ref, id<MTLBuffer> queries, int gh, int gw,
                     int Q) {
        const uint32_t T = static_cast<uint32_t>(gh) * gw;
        const uint32_t rows = static_cast<uint32_t>(Q);
        Phase ph = g.begin();
        // memory = transpose(enc): [4][192][T] -> [4T][192].
        {
            TransposeParams p{};
            p.tokens = T;
            p.channels = kHidden;
            [ph.encoder setBuffer:enc offset:0 atIndex:0];
            [ph.encoder setBuffer:memory offset:0 atIndex:1];
            Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
            g.launchThreads(ph, "wevis_d_transpose_levels_to_tokens_f32",
                            MTLSizeMake(kHidden, T, 1), MTLSizeMake(16, 16, 1));
        }
        id<MTLBuffer> content = g.pooled("qb.content", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> boxfeat = g.pooled("qb.boxfeat", static_cast<size_t>(rows) * kFourierDim * 4);
        id<MTLBuffer> h1 = g.pooled("qb.h1", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> queryPos = g.pooled("qb.pos", static_cast<size_t>(rows) * kHidden * 4);
        rowGemm(ph, rows, kHidden, kLlmDim, tseg, 0, "query_builder.content_proj.weight",
                {kHidden, kLlmDim}, 0, content, kHidden, 0, "query_builder.content_proj.bias",
                {kHidden});
        lnRows(ph, content, rows, kHidden, "query_builder.content_norm.weight",
               "query_builder.content_norm.bias");
        rowGemm(ph, rows, kHidden, kFourierDim, boxfeat, 0, "query_builder.box_position.mlp.0.weight",
                {kHidden, kFourierDim}, 0, h1, kHidden, 0, "query_builder.box_position.mlp.0.bias",
                {kHidden});
        gelu(ph, h1, static_cast<size_t>(rows) * kHidden);
        rowGemm(ph, rows, kHidden, kHidden, h1, 0, "query_builder.box_position.mlp.2.weight",
                {kHidden, kHidden}, 0, queryPos, kHidden, 0,
                "query_builder.box_position.mlp.2.bias", {kHidden});
        lnRows(ph, queryPos, rows, kHidden, "query_builder.position_norm.weight",
               "query_builder.position_norm.bias");
        // queries = content.
        id<MTLBuffer> zero = g.pooled("qb.zero", static_cast<size_t>(rows) * kHidden * 4);
        std::memset(zero.contents, 0, static_cast<size_t>(rows) * kHidden * 4);
        add(ph, content, 0, zero, 0, queries, 0, static_cast<size_t>(rows) * kHidden);

        id<MTLBuffer> qkv = g.pooled("tf.qkv", static_cast<size_t>(rows) * 3 * kHidden * 4);
        id<MTLBuffer> qk = g.pooled("tf.qk", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> selfOut = g.pooled("tf.self", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> proj = g.pooled("tf.proj", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> value = g.pooled("tf.value",
                                       static_cast<size_t>(4) * T * kHidden * 4);
        id<MTLBuffer> offsets = g.pooled("tf.offsets", static_cast<size_t>(rows) * 256 * 4);
        id<MTLBuffer> attnRaw = g.pooled("tf.raw", static_cast<size_t>(rows) * 128 * 4);
        id<MTLBuffer> cross = g.pooled("tf.cross", static_cast<size_t>(rows) * kHidden * 4);
        id<MTLBuffer> ffnH = g.pooled("tf.ffn", static_cast<size_t>(rows) * kFfn * 4);
        const size_t slice = static_cast<size_t>(kHidden) * kHidden * 4;
        const size_t biasSlice = static_cast<size_t>(kHidden) * 4;
        for (int layer = 0; layer < kDecoderLayers; ++layer) {
            const std::string root = fmt("transformer.layers.%d", layer);
            add(ph, queries, 0, queryPos, 0, qk, 0, static_cast<size_t>(rows) * kHidden);
            rowGemm(ph, rows, kHidden, kHidden, qk, 0, root + ".self_attn.in_proj_weight",
                    {3 * kHidden, kHidden}, 0, qkv, 3 * kHidden, 0,
                    root + ".self_attn.in_proj_bias", {3 * kHidden}, 0);
            rowGemm(ph, rows, kHidden, kHidden, qk, 0, root + ".self_attn.in_proj_weight",
                    {3 * kHidden, kHidden}, slice, qkv, 3 * kHidden, kHidden,
                    root + ".self_attn.in_proj_bias", {3 * kHidden}, biasSlice);
            rowGemm(ph, rows, kHidden, kHidden, queries, 0, root + ".self_attn.in_proj_weight",
                    {3 * kHidden, kHidden}, 2 * slice, qkv, 3 * kHidden, 2 * kHidden,
                    root + ".self_attn.in_proj_bias", {3 * kHidden}, 2 * biasSlice);
            {
                SelfAttnParams p{};
                p.queries = rows;
                p.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
                [ph.encoder setBuffer:qkv offset:0 atIndex:0];
                [ph.encoder setBuffer:selfOut offset:0 atIndex:1];
                Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
                g.launchThreads(ph, "wevis_d_selfattn_f32", MTLSizeMake(kHeads, rows, 1),
                                MTLSizeMake(8, 8, 1));
            }
            rowGemm(ph, rows, kHidden, kHidden, selfOut, 0, root + ".self_attn.out_proj.weight",
                    {kHidden, kHidden}, 0, proj, kHidden, 0, root + ".self_attn.out_proj.bias",
                    {kHidden});
            add(ph, queries, 0, proj, 0, queries, 0, static_cast<size_t>(rows) * kHidden);
            lnRows(ph, queries, rows, kHidden, root + ".norm1.weight", root + ".norm1.bias");

            add(ph, queries, 0, queryPos, 0, qk, 0, static_cast<size_t>(rows) * kHidden);
            rowGemm(ph, 4 * T, kHidden, kHidden, memory, 0, root + ".cross_attn.value_proj.weight",
                    {kHidden, kHidden}, 0, value, kHidden, 0,
                    root + ".cross_attn.value_proj.bias", {kHidden});
            rowGemm(ph, rows, kHeads * kOutPoints * 2, kHidden, qk, 0,
                    root + ".cross_attn.sampling_offsets.weight",
                    {kHeads * kOutPoints * 2, kHidden}, 0, offsets, kHeads * kOutPoints * 2, 0,
                    root + ".cross_attn.sampling_offsets.bias", {kHeads * kOutPoints * 2});
            rowGemm(ph, rows, kHeads * kOutPoints, kHidden, qk, 0,
                    root + ".cross_attn.attention_weights.weight",
                    {kHeads * kOutPoints, kHidden}, 0, attnRaw, kHeads * kOutPoints, 0,
                    root + ".cross_attn.attention_weights.bias", {kHeads * kOutPoints});
            {
                MsdaParams p{};
                p.gridH = static_cast<uint32_t>(gh);
                p.gridW = static_cast<uint32_t>(gw);
                p.levelTokens = T;
                p.queries = rows;
                [ph.encoder setBuffer:offsets offset:0 atIndex:0];
                [ph.encoder setBuffer:attnRaw offset:0 atIndex:1];
                [ph.encoder setBuffer:ref offset:0 atIndex:2];
                [ph.encoder setBuffer:value offset:0 atIndex:3];
                [ph.encoder setBuffer:cross offset:0 atIndex:4];
                Gpu::bindConstant(ph.encoder, &p, sizeof(p), 5);
                g.launchThreads(ph, "wevis_d_msda_f32", MTLSizeMake(kHeads, rows, 1),
                                MTLSizeMake(8, 8, 1));
            }
            rowGemm(ph, rows, kHidden, kHidden, cross, 0, root + ".cross_attn.output_proj.weight",
                    {kHidden, kHidden}, 0, proj, kHidden, 0,
                    root + ".cross_attn.output_proj.bias", {kHidden});
            add(ph, queries, 0, proj, 0, queries, 0, static_cast<size_t>(rows) * kHidden);
            lnRows(ph, queries, rows, kHidden, root + ".norm2.weight", root + ".norm2.bias");

            rowGemm(ph, rows, kFfn, kHidden, queries, 0, root + ".linear1.weight", {kFfn, kHidden},
                    0, ffnH, kFfn, 0, root + ".linear1.bias", {kFfn});
            gelu(ph, ffnH, static_cast<size_t>(rows) * kFfn);
            rowGemm(ph, rows, kHidden, kFfn, ffnH, 0, root + ".linear2.weight", {kHidden, kFfn}, 0,
                    proj, kHidden, 0, root + ".linear2.bias", {kHidden});
            add(ph, queries, 0, proj, 0, queries, 0, static_cast<size_t>(rows) * kHidden);
            lnRows(ph, queries, rows, kHidden, root + ".norm3.weight", root + ".norm3.bias");
        }
        commit(ph, "transformer");
    }

    // ---------------------------------------------------------------------------
    // Pixel fusion: enc -> pixel_feature [64][512][512].
    // ---------------------------------------------------------------------------
    id<MTLBuffer> pixelFusion(id<MTLBuffer> enc, id<MTLBuffer> rgb, int gh, int gw) {
        const uint32_t T = static_cast<uint32_t>(gh) * gw;
        const uint32_t H2 = static_cast<uint32_t>(gh) * 2;
        const uint32_t W2 = static_cast<uint32_t>(gw) * 2;
        const uint32_t H4 = static_cast<uint32_t>(gh) * 4;
        const uint32_t W4 = static_cast<uint32_t>(gw) * 4;
        const uint32_t stemHalf = static_cast<uint32_t>(kStem) / 2; // 256
        const uint32_t stemHalfPlane = stemHalf * stemHalf;
        const uint32_t stemPlane = static_cast<uint32_t>(kStem) * kStem;
        Phase ph = g.begin();
        id<MTLBuffer> fused = g.pooled("pf.fused", static_cast<size_t>(kHidden) * T * 4);
        id<MTLBuffer> scratch = g.pooled("pf.lat", static_cast<size_t>(kHidden) * T * 4);
        id<MTLBuffer> conv = g.pooled("pf.conv", static_cast<size_t>(kHidden) * T * 4);
        gemm1x1(ph, fmt("pixel_fusion.fpn.lateral.%d.weight", kLevels - 1),
                {kHidden, kHidden, 1, 1}, enc,
                3 * static_cast<size_t>(kHidden) * T * 4, fused, 0, kHidden, gh, gw);
        for (int l = kLevels - 2; l >= 0; --l) {
            const int oi = kLevels - 2 - l;
            gemm1x1(ph, fmt("pixel_fusion.fpn.lateral.%d.weight", l), {kHidden, kHidden, 1, 1},
                    enc, static_cast<size_t>(l) * kHidden * T * 4, scratch, 0, kHidden, gh, gw);
            add(ph, fused, 0, scratch, 0, fused, 0, static_cast<size_t>(kHidden) * T);
            conv3x3(ph, fmt("pixel_fusion.fpn.output.%d.0.weight", oi), fused, conv, kHidden,
                    kHidden, gh, gw);
            groupNorm(ph, conv, kHidden, T, fmt("pixel_fusion.fpn.output.%d.1.weight", oi),
                      fmt("pixel_fusion.fpn.output.%d.1.bias", oi));
            gelu(ph, conv, static_cast<size_t>(kHidden) * T);
            std::swap(fused, conv);
        }
        // Two residual pixel-shuffle upsamples: T -> 4T -> 16T pixels.
        id<MTLBuffer> up = g.pooled("pf.up", static_cast<size_t>(4) * kHidden * T * 4);
        id<MTLBuffer> shuf = g.pooled("pf.shuf", static_cast<size_t>(kHidden) * 4 * T * 4);
        conv3x3(ph, "pixel_fusion.upsample.0.conv.weight", fused, up, kHidden, 4 * kHidden, gh, gw,
                1, "pixel_fusion.upsample.0.conv.bias", {4 * kHidden});
        pixelShuffle(ph, up, shuf, kHidden, gh, gw);
        gelu(ph, shuf, static_cast<size_t>(kHidden) * 4 * T);
        id<MTLBuffer> up2 = g.pooled("pf.up2", static_cast<size_t>(4 * kMaskDim) * 4 * T * 4);
        id<MTLBuffer> shuf2 = g.pooled("pf.shuf2", static_cast<size_t>(kMaskDim) * 16 * T * 4);
        conv3x3(ph, "pixel_fusion.upsample.1.conv.weight", shuf, up2, kHidden, 4 * kMaskDim, H2, W2,
                1, "pixel_fusion.upsample.1.conv.bias", {4 * kMaskDim});
        pixelShuffle(ph, up2, shuf2, kMaskDim, H2, W2);
        gelu(ph, shuf2, static_cast<size_t>(kMaskDim) * 16 * T);

        // Resize chain to the fixed 256 x 256 stem input.
        id<MTLBuffer> resized = shuf2;
        uint32_t resH = H4;
        uint32_t resW = W4;
        if (resH != stemHalf || resW != stemHalf) {
            const uint32_t ph2 = std::min(resH, stemHalf);
            const uint32_t pw2 = std::min(resW, stemHalf);
            id<MTLBuffer> pooledBuf = shuf2;
            if (ph2 != resH || pw2 != resW) {
                id<MTLBuffer> pooled2 = g.pooled("pf.pool",
                                                 static_cast<size_t>(kMaskDim) * ph2 * pw2 * 4);
                adaptivePool(ph, shuf2, pooled2, kMaskDim, resH, resW, ph2, pw2);
                pooledBuf = pooled2;
                resH = ph2;
                resW = pw2;
            }
            id<MTLBuffer> out = g.pooled("pf.resized",
                                         static_cast<size_t>(kMaskDim) * stemHalfPlane * 4);
            resize(ph, pooledBuf, out, kMaskDim, resH, resW, stemHalf, stemHalf);
            resized = out;
        }
        // Smooth stage.
        id<MTLBuffer> proj = g.pooled("pf.proj", static_cast<size_t>(kMaskDim) * stemHalfPlane * 4);
        gemm1x1(ph, "pixel_fusion.fpn_proj.weight", {kMaskDim, kMaskDim, 1, 1}, resized, 0, proj,
                0, kMaskDim, stemHalf, stemHalf);
        groupNorm(ph, proj, kMaskDim, stemHalfPlane, "pixel_fusion.smooth.0.weight",
                  "pixel_fusion.smooth.0.bias");
        gelu(ph, proj, static_cast<size_t>(kMaskDim) * stemHalfPlane);
        id<MTLBuffer> smoothed =
            g.pooled("pf.smooth", static_cast<size_t>(kMaskDim) * stemHalfPlane * 4);
        conv3x3(ph, "pixel_fusion.smooth.2.weight", proj, smoothed, kMaskDim, kMaskDim, stemHalf,
                stemHalf);

        // Residual upsample: bilinear 2x base plus learned subpixel residual.
        id<MTLBuffer> base = g.pooled("pf.base", static_cast<size_t>(kMaskDim) * stemPlane * 4);
        resize(ph, smoothed, base, kMaskDim, stemHalf, stemHalf, kStem, kStem);
        id<MTLBuffer> rconv =
            g.pooled("pf.rconv", static_cast<size_t>(4 * kMaskDim) * stemHalfPlane * 4);
        conv3x3(ph, "pixel_fusion.s2_upsample.conv.weight", smoothed, rconv, kMaskDim,
                4 * kMaskDim, stemHalf, stemHalf, 1, "pixel_fusion.s2_upsample.conv.bias",
                {4 * kMaskDim});
        id<MTLBuffer> rshuf = g.pooled("pf.rshuf", static_cast<size_t>(kMaskDim) * stemPlane * 4);
        pixelShuffle(ph, rconv, rshuf, kMaskDim, stemHalf, stemHalf);
        id<MTLBuffer> pixelFeature = g.pooled("pf.out", static_cast<size_t>(kMaskDim) * stemPlane * 4);
        add(ph, base, 0, rshuf, 0, pixelFeature, 0, static_cast<size_t>(kMaskDim) * stemPlane);

        // RGB stem and its channel projection.
        id<MTLBuffer> stem0 = g.pooled("pf.stem0", static_cast<size_t>(128) * stemPlane * 4);
        conv3x3(ph, "pixel_fusion.cnn.net.0.weight", rgb, stem0, 3, 128, kImage, kImage, 2);
        groupNorm(ph, stem0, 128, stemPlane, "pixel_fusion.cnn.net.1.weight",
                  "pixel_fusion.cnn.net.1.bias");
        gelu(ph, stem0, static_cast<size_t>(128) * stemPlane);
        id<MTLBuffer> stem1 = g.pooled("pf.stem1", static_cast<size_t>(kMaskDim) * stemPlane * 4);
        conv3x3(ph, "pixel_fusion.cnn.net.3.weight", stem0, stem1, 128, kMaskDim, kStem, kStem, 1);
        groupNorm(ph, stem1, kMaskDim, stemPlane, "pixel_fusion.cnn.net.4.weight",
                  "pixel_fusion.cnn.net.4.bias");
        gelu(ph, stem1, static_cast<size_t>(kMaskDim) * stemPlane);
        id<MTLBuffer> cnn = g.pooled("pf.cnn", static_cast<size_t>(kMaskDim) * stemPlane * 4);
        gemm1x1(ph, "pixel_fusion.cnn_proj.weight", {kMaskDim, kMaskDim, 1, 1}, stem1, 0, cnn, 0,
                kMaskDim, kStem, kStem);
        add(ph, pixelFeature, 0, cnn, 0, pixelFeature, 0,
            static_cast<size_t>(kMaskDim) * stemPlane);
        commit(ph, "pixel fusion");
        return pixelFeature;
    }
    // ---------------------------------------------------------------------------
    // Cascade helpers: shared/per-query 48-channel refinements at S/4 (256^2),
    // S/2 (512^2) and S/1 (1024^2).
    // ---------------------------------------------------------------------------

    // project: conv3x3 + GroupNorm + GELU over one shared [C][h][w] map.
    id<MTLBuffer> project(Phase &ph, const std::string &prefix, id<MTLBuffer> src, uint32_t inC,
                          const std::string &key, uint32_t h, uint32_t w) {
        id<MTLBuffer> out = g.pooled(key, static_cast<size_t>(kCascade) * h * w * 4);
        conv3x3(ph, prefix + ".0.weight", src, out, inC, kCascade, h, w);
        groupNorm(ph, out, kCascade, h * w, prefix + ".1.weight", prefix + ".1.bias");
        gelu(ph, out, static_cast<size_t>(kCascade) * h * w);
        return out;
    }

    // project over a per-query [qc][1][h][w] input: conv3x3 with one per-query
    // block of one channel, then GroupNorm over each query's 48 channels.
    id<MTLBuffer> projectQuery(Phase &ph, const std::string &prefix, id<MTLBuffer> src,
                               size_t srcByteOffset, uint32_t qc, const std::string &key,
                               uint32_t h, uint32_t w) {
        id<MTLBuffer> out = g.pooled(key, static_cast<size_t>(qc) * kCascade * h * w * 4);
        std::array<id<MTLBuffer>, 5> blocks = {src, src, src, src, src};
        const size_t offsets[5] = {srcByteOffset, 0, 0, 0, 0};
        uint32_t blockC[5] = {1, 0, 0, 0, 0};
        convGemm(ph, qc * kCascade, kCascade, h, w, prefix + ".0.weight",
                 {kCascade, 1, 3, 3}, blocks, offsets, blockC, 1, 0, 1, h, w, 1, 0, out, 0);
        const uint32_t perQueryGroups =
            static_cast<uint32_t>(gn_groups(kCascade, kGnGroups)); // 16
        groupNorm(ph, out, qc * kCascade, h * w, prefix + ".1.weight", prefix + ".1.bias",
                  qc * perQueryGroups, kCascade);
        gelu(ph, out, static_cast<size_t>(qc) * kCascade * h * w);
        return out;
    }

    // Two residual blocks over a [qc*48][h][w] feature map. The CPU port keeps
    // the un-normalized feature as the residual: t = feature; GN(t); GELU(t);
    // c1 = conv3x3(t); GN(c1); GELU(c1); feature += conv3x3(c1). The residual
    // add is the accumulation epilogue of the second convolution.
    void cascadeBlocks(Phase &ph, const std::string &prefix, id<MTLBuffer> feature,
                       id<MTLBuffer> leg, id<MTLBuffer> scratch, uint32_t qc, uint32_t h,
                       uint32_t w) {
        const uint32_t perQueryGroups =
            static_cast<uint32_t>(gn_groups(kCascade, kGnGroups));
        for (int b = 0; b < kCascadeBlocks; ++b) {
            const std::string root = fmt("%s.%d", prefix.c_str(), b);
            copy(ph, feature, leg, static_cast<size_t>(qc) * kCascade * h * w);
            groupNorm(ph, leg, qc * kCascade, h * w, root + ".net.0.weight",
                      root + ".net.0.bias", qc * perQueryGroups, kCascade);
            gelu(ph, leg, static_cast<size_t>(qc) * kCascade * h * w);
            conv3x3Batch(ph, root + ".net.2.weight", leg, scratch, qc, kCascade, kCascade, h, w);
            groupNorm(ph, scratch, qc * kCascade, h * w, root + ".net.3.weight",
                      root + ".net.3.bias", qc * perQueryGroups, kCascade);
            gelu(ph, scratch, static_cast<size_t>(qc) * kCascade * h * w);
            // feature += conv(scratch)
            std::array<id<MTLBuffer>, 5> blocks = {scratch, scratch, scratch, scratch, scratch};
            const size_t offsets[5] = {0, 0, 0, 0, 0};
            uint32_t blockC[5] = {kCascade, 0, 0, 0, 0};
            convGemm(ph, qc * kCascade, kCascade, h, w, root + ".net.5.weight",
                     {kCascade, kCascade, 3, 3}, blocks, offsets, blockC, 0, 0, kCascade, h, w, 1,
                     0, feature, 0, std::string(), {}, 0, 0, true);
        }
    }

    // FiLM condition from each query's [192] state: affine [qc][96] then the
    // per-channel scale/bias map.
    void condition(Phase &ph, id<MTLBuffer> queries, size_t queryByteOffset, id<MTLBuffer> feature,
                   const std::string &weightName, const std::string &biasName, uint32_t qc,
                   const std::string &affineKey, uint32_t h, uint32_t w) {
        id<MTLBuffer> affine = g.pooled(affineKey, static_cast<size_t>(qc) * 2 * kCascade * 4);
        rowGemm(ph, qc, 2 * kCascade, kHidden, queries, queryByteOffset / 4, weightName,
                {2 * kCascade, kHidden}, 0, affine, 2 * kCascade, 0, biasName, {2 * kCascade});
        FilmParams p{};
        p.plane = h * w;
        p.channels = kCascade;
        p.queries = qc;
        [ph.encoder setBuffer:feature offset:0 atIndex:0];
        [ph.encoder setBuffer:affine offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
        g.launchThreads(ph, "wevis_d_film_f32",
                        MTLSizeMake(p.plane, qc * kCascade, 1), MTLSizeMake(32, 8, 1));
    }

    // Per-query 1x1 output head into a [qc][h][w] delta map. The input block is
    // the full [Q*48] feature buffer; the kernel's qBase selects the query, so
    // no double offset is applied.
    void cascadeDelta(Phase &ph, const std::string &weightName, const std::string &biasName,
                      id<MTLBuffer> feature, id<MTLBuffer> delta, uint32_t qc, uint32_t h,
                      uint32_t w) {
        for (uint32_t q = 0; q < qc; ++q) {
            std::array<id<MTLBuffer>, 5> blocks = {feature, feature, feature, feature, feature};
            const size_t offsets[5] = {0, 0, 0, 0, 0};
            uint32_t blockC[5] = {kCascade, 0, 0, 0, 0};
            convGemm(ph, 1, 1, h, w, weightName, {1, kCascade, 1, 1}, blocks, offsets, blockC, 1,
                     2, kCascade, h, w, 1, q, delta, static_cast<size_t>(q) * h * w * 4, biasName,
                     {1});
        }
    }

    // One query chunk of the alpha cascade. All [qc*48] buffers are chunk-local;
    // the coarse canvas, queries, and the S/1 and S/2 outputs are addressed at
    // their chunk byte offsets.
    void runCascade(id<MTLBuffer> pixelFeature, id<MTLBuffer> rgb, id<MTLBuffer> coarse,
                    id<MTLBuffer> queries, id<MTLBuffer> s1Out, id<MTLBuffer> s2Out, uint32_t q0,
                    uint32_t qc) {
        const uint32_t s2 = kLatent;          // 512
        const uint32_t s4 = kLatent / 2;      // 256
        const uint32_t s1 = kImage;           // 1024
        const size_t s4Plane = static_cast<size_t>(s4) * s4;
        const size_t s2Plane = static_cast<size_t>(s2) * s2;
        const size_t s1Plane = static_cast<size_t>(s1) * s1;

        // Shared projections: once per image (first chunk).
        if (q0 == 0) {
            Phase ph = g.begin();
            id<MTLBuffer> sem2 =
                project(ph, "highres_refine.semantic", pixelFeature, kMaskDim, "c.sem2", s2, s2);
            id<MTLBuffer> img4 = g.pooled("c.img4", static_cast<size_t>(3) * s4Plane * 4);
            resize(ph, rgb, img4, 3, s1, s1, s4, s4);
            id<MTLBuffer> rgb4 = project(ph, "highres_refine.rgb_s4", img4, 3, "c.rgb4", s4, s4);
            id<MTLBuffer> img2 = g.pooled("c.img2", static_cast<size_t>(3) * s2Plane * 4);
            resize(ph, rgb, img2, 3, s1, s1, s2, s2);
            id<MTLBuffer> rgb2 = project(ph, "highres_refine.rgb_s2", img2, 3, "c.rgb2", s2, s2);
            id<MTLBuffer> sem4 = g.pooled("c.sem4", static_cast<size_t>(kCascade) * s4Plane * 4);
            resize(ph, sem2, sem4, kCascade, s2, s2, s4, s4);
            id<MTLBuffer> sem1 = g.pooled("c.sem1", static_cast<size_t>(kCascade) * s1Plane * 4);
            resize(ph, sem2, sem1, kCascade, s2, s2, s1, s1);
            id<MTLBuffer> rgb1 = project(ph, "highres_refine.rgb_s1", rgb, 3, "c.rgb1", s1, s1);
            (void)rgb4;
            (void)rgb2;
            commit(ph, "cascade shared projections");
        }
        const size_t coarseOffset = q0 * s2Plane * 4;

        // S/4: coarse down to 256^2, fuse semantic + rgb + coarse, blocks, delta.
        {
            Phase ph = g.begin();
            id<MTLBuffer> coarse4 = g.pooled("c.coarse4", qc * s4Plane * 4);
            resizeOffset(ph, coarse, coarseOffset, coarse4, qc, s2, s2, s4, s4);
            id<MTLBuffer> cs4 =
                projectQuery(ph, "highres_refine.coarse_s4", coarse4, 0, qc, "c.cs4", s4, s4);
            id<MTLBuffer> sem4 = g.pooled("c.sem4", static_cast<size_t>(kCascade) * s4Plane * 4);
            id<MTLBuffer> rgb4 = g.pooled("c.rgb4", static_cast<size_t>(kCascade) * s4Plane * 4);
            id<MTLBuffer> feat4 = g.pooled("c.feat4", qc * kCascade * s4Plane * 4);
            {
                std::array<id<MTLBuffer>, 5> blocks = {sem4, rgb4, cs4, cs4, cs4};
                const size_t offsets[5] = {0, 0, 0, 0, 0};
                uint32_t blockC[5] = {kCascade, kCascade, kCascade, 0, 0};
                gemmBlocks(ph, "highres_refine.fuse_s4.weight", feat4, kCascade, s4, s4, blocks,
                           offsets, blockC, 4, qc * kCascade);
            }
            condition(ph, queries, static_cast<size_t>(q0) * kHidden * 4, feat4,
                      "highres_refine.query_s4.weight", "highres_refine.query_s4.bias", qc,
                      "c.aff4", s4, s4);
            id<MTLBuffer> leg4 = g.pooled("c.leg4", qc * kCascade * s4Plane * 4);
            id<MTLBuffer> scratch = g.pooled("c.b4", qc * kCascade * s4Plane * 4);
            cascadeBlocks(ph, "highres_refine.blocks_s4", feat4, leg4, scratch, qc, s4, s4);
            id<MTLBuffer> delta4 = g.pooled("c.delta4", qc * s4Plane * 4);
            cascadeDelta(ph, "highres_refine.output_s4.weight", "highres_refine.output_s4.bias",
                         feat4, delta4, qc, s4, s4);
            add(ph, coarse4, 0, delta4, 0, coarse4, 0, qc * s4Plane);
            commit(ph, "cascade s4");
        }

        // S/2: upsampled S/4 feature, semantic, rgb, coarse, previous sigmoid.
        id<MTLBuffer> feat2;
        {
            Phase ph = g.begin();
            id<MTLBuffer> coarse4 = g.pooled("c.coarse4", qc * s4Plane * 4);
            id<MTLBuffer> feat4 = g.pooled("c.feat4", qc * kCascade * s4Plane * 4);
            id<MTLBuffer> prev2 = g.pooled("c.prev2", qc * s2Plane * 4);
            resize(ph, coarse4, prev2, qc, s4, s4, s2, s2);
            id<MTLBuffer> sig2 = g.pooled("c.sig2", qc * s2Plane * 4);
            sigmoid(ph, prev2, sig2, qc * s2Plane);
            id<MTLBuffer> ps2 =
                projectQuery(ph, "highres_refine.previous_s2", sig2, 0, qc, "c.ps2", s2, s2);
            id<MTLBuffer> cs2 = projectQuery(ph, "highres_refine.coarse_s2", coarse, coarseOffset,
                                             qc, "c.cs2", s2, s2);
            id<MTLBuffer> sem2 = g.pooled("c.sem2", static_cast<size_t>(kCascade) * s2Plane * 4);
            id<MTLBuffer> rgb2 = g.pooled("c.rgb2", static_cast<size_t>(kCascade) * s2Plane * 4);
            id<MTLBuffer> up42 = g.pooled("c.up42", qc * kCascade * s2Plane * 4);
            tconv(ph, "highres_refine.up_s4_to_s2.weight", feat4, up42, qc, kCascade, s4, s4);
            feat2 = g.pooled("c.feat2", qc * kCascade * s2Plane * 4);
            {
                std::array<id<MTLBuffer>, 5> blocks = {up42, sem2, rgb2, cs2, ps2};
                const size_t offsets[5] = {0, 0, 0, 0, 0};
                uint32_t blockC[5] = {kCascade, kCascade, kCascade, kCascade, kCascade};
                gemmBlocks(ph, "highres_refine.fuse_s2.weight", feat2, kCascade, s2, s2, blocks,
                           offsets, blockC, 0b11001, qc * kCascade);
            }
            condition(ph, queries, static_cast<size_t>(q0) * kHidden * 4, feat2,
                      "highres_refine.query_s2.weight", "highres_refine.query_s2.bias", qc,
                      "c.aff2", s2, s2);
            id<MTLBuffer> leg2 = g.pooled("c.leg2", qc * kCascade * s2Plane * 4);
            id<MTLBuffer> scratch = g.pooled("c.b2", qc * kCascade * s2Plane * 4);
            cascadeBlocks(ph, "highres_refine.blocks_s2", feat2, leg2, scratch, qc, s2, s2);
            id<MTLBuffer> delta2 = g.pooled("c.delta2", qc * s2Plane * 4);
            cascadeDelta(ph, "highres_refine.output_s2.weight", "highres_refine.output_s2.bias",
                         feat2, delta2, qc, s2, s2);
            add(ph, coarse, coarseOffset, delta2, 0, s2Out, q0 * s2Plane * 4, qc * s2Plane);
            commit(ph, "cascade s2");
        }

        // S/1: the 1024^2 refinement whose logits are the published alpha.
        {
            Phase ph = g.begin();
            id<MTLBuffer> prev1 = g.pooled("c.prev1", qc * s1Plane * 4);
            resizeOffset(ph, s2Out, q0 * s2Plane * 4, prev1, qc, s2, s2, s1, s1);
            id<MTLBuffer> sig1 = g.pooled("c.sig1", qc * s1Plane * 4);
            sigmoid(ph, prev1, sig1, qc * s1Plane);
            id<MTLBuffer> ps1 =
                projectQuery(ph, "highres_refine.previous_s1", sig1, 0, qc, "c.ps1", s1, s1);
            id<MTLBuffer> feat2 = g.pooled("c.feat2", qc * kCascade * s2Plane * 4);

            id<MTLBuffer> up21 = g.pooled("c.up21", qc * kCascade * s1Plane * 4);
            tconv(ph, "highres_refine.up_s2_to_s1.weight", feat2, up21, qc, kCascade, s2, s2);
            id<MTLBuffer> sem1 = g.pooled("c.sem1", static_cast<size_t>(kCascade) * s1Plane * 4);
            id<MTLBuffer> rgb1 = g.pooled("c.rgb1", static_cast<size_t>(kCascade) * s1Plane * 4);
            id<MTLBuffer> feat1 = g.pooled("c.feat1", qc * kCascade * s1Plane * 4);
            {
                std::array<id<MTLBuffer>, 5> blocks = {up21, sem1, rgb1, ps1, ps1};
                const size_t offsets[5] = {0, 0, 0, 0, 0};
                uint32_t blockC[5] = {kCascade, kCascade, kCascade, kCascade, 0};
                gemmBlocks(ph, "highres_refine.fuse_s1.weight", feat1, kCascade, s1, s1, blocks,
                           offsets, blockC, 0b1001, qc * kCascade);
            }
            condition(ph, queries, static_cast<size_t>(q0) * kHidden * 4, feat1,
                      "highres_refine.query_s1.weight", "highres_refine.query_s1.bias", qc,
                      "c.aff1", s1, s1);
            id<MTLBuffer> leg1 = g.pooled("c.leg1", qc * kCascade * s1Plane * 4);
            id<MTLBuffer> scratch = g.pooled("c.b1", qc * kCascade * s1Plane * 4);
            cascadeBlocks(ph, "highres_refine.blocks_s1", feat1, leg1, scratch, qc, s1, s1);
            id<MTLBuffer> delta1 = g.pooled("c.delta1", qc * s1Plane * 4);
            cascadeDelta(ph, "highres_refine.output_s1.weight", "highres_refine.output_s1.bias",
                         feat1, delta1, qc, s1, s1);
            add(ph, prev1, 0, delta1, 0, s1Out, q0 * s1Plane * 4, qc * s1Plane);
            commit(ph, "cascade s1");
        }
    }

    // resize whose input planes sit at a byte offset (per-query canvas slices).
    void resizeOffset(Phase &ph, id<MTLBuffer> x, size_t xByteOffset, id<MTLBuffer> y,
                      uint32_t channels, uint32_t inH, uint32_t inW, uint32_t outH,
                      uint32_t outW) const {
        ResizeParams p{};
        p.inH = inH;
        p.inW = inW;
        p.outH = outH;
        p.outW = outW;
        p.channels = channels;
        p.sh = static_cast<float>(inH) / static_cast<float>(outH);
        p.sw = static_cast<float>(inW) / static_cast<float>(outW);
        [ph.encoder setBuffer:x offset:(NSUInteger)xByteOffset atIndex:0];
        [ph.encoder setBuffer:y offset:0 atIndex:1];
        Gpu::bindConstant(ph.encoder, &p, sizeof(p), 2);
        g.launchThreads(ph, "wevis_d_resize_bilinear_f32",
                        MTLSizeMake(outW, outH, channels), MTLSizeMake(8, 8, 4));
    }
};

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------
struct DecoderImpl {
    Table table;
    size_t payloadBase = 0;
    Gpu gpu;
};

} // namespace

WeVisMaskDecoder::~WeVisMaskDecoder() {
    delete static_cast<DecoderImpl *>(table_);
    table_ = nullptr;
    if (mapped_base_ != nullptr) {
        munmap(mapped_base_, mapped_size_);
        mapped_base_ = nullptr;
    }
    mapped_size_ = 0;
}

bool WeVisMaskDecoder::load(const std::string & safetensors_path,
                            void * metal_device, void * metal_queue, void * metal_library,
                            const std::atomic<bool> * cancellation,
                            std::string & error) {
    error.clear();
    delete static_cast<DecoderImpl *>(table_);
    table_ = nullptr;
    if (mapped_base_ != nullptr) {
        munmap(mapped_base_, mapped_size_);
        mapped_base_ = nullptr;
    }
    mapped_size_ = 0;
    num_parameters_ = 0;
    num_tensors_ = 0;

    if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
        error = "cancelled: decoder load";
        return false;
    }

    DecoderImpl * impl = new DecoderImpl();
    std::unique_ptr<DecoderImpl> guard(impl);

    const int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        error = "wevis_decoder: cannot open " + safetensors_path;
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        error = "wevis_decoder: cannot stat " + safetensors_path;
        return false;
    }
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t size = static_cast<size_t>(st.st_size);
    const size_t mappedSize = (size + page - 1) / page * page;
    void * base = mmap(nullptr, mappedSize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) {
        error = "wevis_decoder: mmap failed for " + safetensors_path;
        return false;
    }
    if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
        munmap(base, mappedSize);
        error = "cancelled: decoder mapping";
        return false;
    }

    bool ok = true;
    try {
        const unsigned char * bytes = static_cast<const unsigned char *>(base);
        uint64_t header_len = 0;
        std::memcpy(&header_len, bytes, sizeof(header_len));
        if (header_len == 0 || header_len > size - 8) {
            throw std::runtime_error("wevis_decoder: bad safetensors header length");
        }
        impl->payloadBase = 8 + header_len;
        const char * hp = reinterpret_cast<const char *>(bytes + 8);
        const char * hend = hp + header_len;
        JsonReader r {hp, hend, hp};
        r.expect('{');
        int64_t cursor = 0;
        for (;;) {
            const std::string key = r.str();
            r.expect(':');
            if (key == "__metadata__") {
                r.skip();
            } else {
                TensorEntry e;
                std::string dtype;
                r.expect('{');
                if (r.peek('}')) {
                    r.expect('}');
                } else {
                    for (;;) {
                        const std::string field = r.str();
                        r.expect(':');
                        if (field == "dtype") {
                            dtype = r.str();
                        } else if (field == "shape") {
                            r.expect('[');
                            if (r.peek(']')) {
                                r.expect(']');
                            } else {
                                for (;;) {
                                    e.shape.push_back(r.integer());
                                    r.ws();
                                    if (r.p < r.end && *r.p == ',') { ++r.p; continue; }
                                    r.expect(']');
                                    break;
                                }
                            }
                        } else if (field == "data_offsets") {
                            r.expect('[');
                            e.begin = r.integer();
                            r.ws();
                            if (r.p < r.end && *r.p == ',') ++r.p;
                            e.end = r.integer();
                            r.expect(']');
                        } else {
                            r.skip();
                        }
                        r.ws();
                        if (r.p < r.end && *r.p == ',') { ++r.p; continue; }
                        r.expect('}');
                        break;
                    }
                }
                if (dtype != "F32") throw std::runtime_error("wevis_decoder: tensor " + key + " is not F32");
                if (e.shape.empty()) throw std::runtime_error("wevis_decoder: tensor " + key + " has no shape");
                int64_t numel = 1;
                for (int64_t d : e.shape) {
                    if (d <= 0) throw std::runtime_error("wevis_decoder: tensor " + key + " has a bad shape");
                    numel *= d;
                }
                if (e.end - e.begin != numel * 4) {
                    throw std::runtime_error("wevis_decoder: tensor " + key + " byte range mismatch");
                }
                if (e.begin != cursor) {
                    throw std::runtime_error("wevis_decoder: tensor " + key + " is not contiguous");
                }
                cursor = e.end;
                e.data = reinterpret_cast<const float *>(bytes + 8 + header_len + e.begin);
                impl->table.index[key] = impl->table.entries.size();
                impl->table.entries.push_back(std::move(e));
            }
            r.ws();
            if (r.p < r.end && *r.p == ',') { ++r.p; continue; }
            r.expect('}');
            break;
        }
        if (cursor != static_cast<int64_t>(size) - static_cast<int64_t>(8 + header_len)) {
            throw std::runtime_error("wevis_decoder: safetensors payload is not fully described");
        }
        size_t params = 0;
        for (const TensorEntry & e : impl->table.entries) {
            int64_t numel = 1;
            for (int64_t d : e.shape) numel *= d;
            params += static_cast<size_t>(numel);
        }
        if (impl->table.entries.size() != kExpectedTensors) {
            throw std::runtime_error("wevis_decoder: expected 296 tensors, found " +
                                     std::to_string(impl->table.entries.size()));
        }
        if (params != kExpectedParams) {
            throw std::runtime_error("wevis_decoder: expected 9511460 parameters, found " +
                                     std::to_string(params));
        }
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            throw std::runtime_error("cancelled: decoder load");
        }
        num_parameters_ = params;
        num_tensors_ = impl->table.entries.size();
    } catch (const std::exception & e) {
        error = e.what();
        ok = false;
    }
    if (!ok) {
        munmap(base, mappedSize);
        return false;
    }

    // Metal context: the runtime's device, queue and library, one no-copy
    // buffer over the mmap, and every decoder pipeline compiled up front.
    try {
        impl->gpu.device = (__bridge id<MTLDevice>)metal_device;
        impl->gpu.queue = (__bridge id<MTLCommandQueue>)metal_queue;
        impl->gpu.library = (__bridge id<MTLLibrary>)metal_library;
        if (impl->gpu.device == nil || impl->gpu.queue == nil || impl->gpu.library == nil) {
            Gpu::fail("wevis_decoder: the runtime did not supply its Metal device, queue and library");
        }
        if (mappedSize > static_cast<size_t>([impl->gpu.device maxBufferLength])) {
            Gpu::fail(safetensors_path + ": decoder artifact exceeds this device's maximum buffer length");
        }
        impl->gpu.weights = [impl->gpu.device newBufferWithBytesNoCopy:base
                                                                length:mappedSize
                                                               options:MTLResourceStorageModeShared
                                                           deallocator:nil];
        if (impl->gpu.weights == nil) {
            Gpu::fail(safetensors_path + ": the decoder mapping cannot back a Metal buffer");
        }
        impl->gpu.table = &impl->table;
        impl->gpu.payloadBase = impl->payloadBase;
        static const char * const kKernels[] = {
            "wevis_d_conv_gemm_f32",      "wevis_d_row_gemm_f32",
            "wevis_d_gn_stats_f32",       "wevis_d_gn_finalize_f32",
            "wevis_d_gn_apply_f32",       "wevis_d_ln_channels_f32",
            "wevis_d_ln_rows_f32",        "wevis_d_gelu_f32",
            "wevis_d_sigmoid_f32",        "wevis_d_add_f32",
            "wevis_d_film_f32",           "wevis_d_pixel_shuffle_f32",
            "wevis_d_resize_bilinear_f32", "wevis_d_adaptive_pool_f32",
            "wevis_d_dwconv3x3_f32",      "wevis_d_sine_pos_f32",
            "wevis_d_transpose_levels_to_tokens_f32", "wevis_d_selfattn_f32",
            "wevis_d_msda_f32",           "wevis_d_mask_predictor_f32",
        };
        for (const char *name : kKernels) {
            (void)impl->gpu.pipeline(name);
        }
    } catch (const std::exception & e) {
        error = e.what();
        munmap(base, mappedSize);
        return false;
    }

    guard.release();
    table_ = impl;
    mapped_base_ = base;
    mapped_size_ = mappedSize;
    return true;
}

bool WeVisMaskDecoder::forward(
    const float * image_rgb_1024,
    const float * const visual_taps_4[4],
    int grid_h,
    int grid_w,
    const float * t_seg,
    const float * boxes01,
    int num_queries,
    bool tap_channels_last,
    const std::atomic<bool> * cancellation,
    DecoderOutput & out,
    std::string & error) const {
    const auto started = std::chrono::steady_clock::now();
    error.clear();
    out = DecoderOutput();
    DecoderImpl * impl = static_cast<DecoderImpl *>(table_);
    if (mapped_base_ == nullptr || impl == nullptr) {
        error = "wevis_decoder: model is not loaded";
        return false;
    }
    if (image_rgb_1024 == nullptr || visual_taps_4 == nullptr || t_seg == nullptr ||
        boxes01 == nullptr) {
        error = "wevis_decoder: null input pointer";
        return false;
    }
    if (num_queries < 1) {
        error = "wevis_decoder: num_queries must be >= 1";
        return false;
    }
    if (grid_h < 1 || grid_w < 1) {
        error = "wevis_decoder: grid dimensions must be >= 1";
        return false;
    }
    for (int l = 0; l < 4; ++l) {
        if (visual_taps_4[l] == nullptr) {
            error = "wevis_decoder: null visual tap";
            return false;
        }
    }
    double forwardGpuMs = 0.0;
    try {
        check_cancelled(cancellation, "forward start");
        if (!impl->table.fully_consumed) {
            for (TensorEntry &entry : impl->table.entries) entry.used = false;
        }
        Gpu &g = impl->gpu;
        const uint32_t Q = static_cast<uint32_t>(num_queries);
        const uint32_t T = static_cast<uint32_t>(grid_h) * grid_w;

        // -- uploads (shared buffers, memcpy into the pool) ----------------------
        id<MTLBuffer> rgb = g.pooled("in.rgb", static_cast<size_t>(3) * kImage * kImage * 4);
        std::memcpy(rgb.contents, image_rgb_1024, static_cast<size_t>(3) * kImage * kImage * 4);
        std::array<id<MTLBuffer>, 4> taps;
        std::vector<float> transposed;
        for (int l = 0; l < 4; ++l) {
            taps[l] = g.pooled(fmt("in.tap%d", l), static_cast<size_t>(kVisionDim) * T * 4);
            if (tap_channels_last) {
                check_cancelled(cancellation, "tap transpose");
                transposed.assign(static_cast<size_t>(kVisionDim) * T, 0.0f);
                const float * src = visual_taps_4[l];
                for (uint32_t pi = 0; pi < T; ++pi) {
                    for (int c = 0; c < kVisionDim; ++c) {
                        transposed[static_cast<size_t>(c) * T + pi] =
                            src[static_cast<size_t>(pi) * kVisionDim + c];
                    }
                }
                std::memcpy(taps[l].contents, transposed.data(),
                            static_cast<size_t>(kVisionDim) * T * 4);
            } else {
                std::memcpy(taps[l].contents, visual_taps_4[l],
                            static_cast<size_t>(kVisionDim) * T * 4);
            }
        }
        id<MTLBuffer> tseg = g.pooled("in.tseg", static_cast<size_t>(Q) * kLlmDim * 4);
        std::memcpy(tseg.contents, t_seg, static_cast<size_t>(Q) * kLlmDim * 4);
        id<MTLBuffer> boxes = g.pooled("in.boxes", static_cast<size_t>(Q) * 4 * 4);
        std::memcpy(boxes.contents, boxes01, static_cast<size_t>(Q) * 4 * 4);
        // Reference boxes, computed with the CPU port's exact float expressions.
        id<MTLBuffer> ref = g.pooled("in.ref", static_cast<size_t>(Q) * 4 * 4);
        {
            float * r = static_cast<float *>(ref.contents);
            for (uint32_t q = 0; q < Q; ++q) {
                const float * b = boxes01 + static_cast<size_t>(q) * 4;
                float x1 = std::min(std::max(b[0], 0.0f), 1.0f);
                float y1 = std::min(std::max(b[1], 0.0f), 1.0f);
                float x2 = std::min(std::max(b[2], 0.0f), 1.0f);
                float y2 = std::min(std::max(b[3], 0.0f), 1.0f);
                r[q * 4 + 0] = (x1 + x2) * 0.5f;
                r[q * 4 + 1] = (y1 + y2) * 0.5f;
                r[q * 4 + 2] = std::max(x2 - x1, 1e-4f);
                r[q * 4 + 3] = std::max(y2 - y1, 1e-4f);
            }
        }

        Forward run {g, impl->table, cancellation};

        // BoxFourierEncoder on the host: the encoding multiplies the box values
        // by frequencies up to 2^31, where one ulp of the argument changes the
        // trigonometric result completely, so it must be the same libm sinf the
        // released CPU decoder used, not a GPU transcendental.
        id<MTLBuffer> boxfeat = g.pooled("qb.boxfeat", static_cast<size_t>(Q) * kFourierDim * 4);
        {
            float *out = static_cast<float *>(boxfeat.contents);
            for (uint32_t q = 0; q < Q; ++q) {
                const float *box = boxes01 + static_cast<size_t>(q) * 4;
                const float width = std::max(box[2] - box[0], 1e-6f);
                const float height = std::max(box[3] - box[1], 1e-6f);
                const float encW = 0.2f * std::log(width) + 0.5f;
                const float encH = 0.2f * std::log(height) + 0.5f;
                const float values[4] = {box[0], box[1], encW, encH};
                float *row = out + static_cast<size_t>(q) * kFourierDim;
                for (int k = 0; k < 4; ++k) {
                    const float v = values[k];
                    for (int i = 0; i < kFourier; ++i) {
                        const float freq = powf(2.0f, static_cast<float>(i));
                        const float ang = 6.28318530717958647692f * v * freq;
                        row[k * 2 * kFourier + i] = sinf(ang);
                        row[k * 2 * kFourier + kFourier + i] = cosf(ang);
                    }
                }
            }
        }

        // -- visual encoder -------------------------------------------------------
        check_cancelled(cancellation, "vision encoder");
        id<MTLBuffer> enc = g.pooled("enc", static_cast<size_t>(4) * kHidden * T * 4);
        run.visualEncoder(taps, enc, grid_h, grid_w);

        // -- query builder and transformer ---------------------------------------
        check_cancelled(cancellation, "transformer");
        id<MTLBuffer> memory = g.pooled("tf.memory", static_cast<size_t>(4) * T * kHidden * 4);
        id<MTLBuffer> queries = g.pooled("tf.queries", static_cast<size_t>(Q) * kHidden * 4);
        run.transformer(enc, memory, tseg, boxes, ref, queries, grid_h, grid_w, num_queries);

        // -- pixel fusion ---------------------------------------------------------
        check_cancelled(cancellation, "pixel fusion");
        id<MTLBuffer> pixelFeature = run.pixelFusion(enc, rgb, grid_h, grid_w);

        // -- cascade, query-batched in memory-budget chunks ------------------------
        // -- mask predictor -------------------------------------------------------
        check_cancelled(cancellation, "mask predictor");
        id<MTLBuffer> coarse = g.pooled("mp.coarse", static_cast<size_t>(Q) * kLatent * kLatent * 4);
        {
            Phase ph = g.begin();
            id<MTLBuffer> h1 = g.pooled("mp.h1", static_cast<size_t>(Q) * kHidden * 4);
            id<MTLBuffer> kernel = g.pooled("mp.k", static_cast<size_t>(Q) * (kMaskDim + 1) * 4);
            run.rowGemm(ph, Q, kHidden, kHidden, queries, 0, "mask_predictor.kernel.0.weight",
                        {kHidden, kHidden}, 0, h1, kHidden, 0, "mask_predictor.kernel.0.bias",
                        {kHidden});
            run.gelu(ph, h1, static_cast<size_t>(Q) * kHidden);
            run.rowGemm(ph, Q, kMaskDim + 1, kHidden, h1, 0, "mask_predictor.kernel.2.weight",
                        {kMaskDim + 1, kHidden}, 0, kernel, kMaskDim + 1, 0,
                        "mask_predictor.kernel.2.bias", {kMaskDim + 1});
            MaskPredictorParams p{};
            p.plane = kLatent * kLatent;
            p.queries = Q;
            [ph.encoder setBuffer:kernel offset:0 atIndex:0];
            [ph.encoder setBuffer:pixelFeature offset:0 atIndex:1];
            [ph.encoder setBuffer:coarse offset:0 atIndex:2];
            Gpu::bindConstant(ph.encoder, &p, sizeof(p), 3);
            g.launchThreads(ph, "wevis_d_mask_predictor_f32", MTLSizeMake(p.plane, 1, 1),
                            MTLSizeMake(256, 1, 1));
            run.commit(ph, "mask predictor");
        }

        // -- cascade, query-batched in memory-budget chunks ------------------------
        check_cancelled(cancellation, "cascade prelude");
        const int64_t budget = std::max<int64_t>(
            1024 * 1024 * 1024,
            std::min<int64_t>(6ll << 30,
                              static_cast<int64_t>([g.device recommendedMaxWorkingSetSize]) / 4));
        int chunk = static_cast<int>(
            std::max<int64_t>(1, (budget - static_cast<int64_t>(kCascadeSharedBytes)
                                  - static_cast<int64_t>(Q) * 3 * 1024 * 1024)
                                     / static_cast<int64_t>(kCascadeBytesPerQuery)));
        chunk = std::min(chunk, num_queries);
        id<MTLBuffer> s1Out = g.pooled("c.s1", static_cast<size_t>(Q) * kImage * kImage * 4);
        id<MTLBuffer> s2Out = g.pooled("c.s2", static_cast<size_t>(Q) * kLatent * kLatent * 4);
        for (int q0 = 0; q0 < num_queries; q0 += chunk) {
            check_cancelled(cancellation, "cascade chunk");
            const uint32_t qc = std::min(chunk, num_queries - q0);
            run.runCascade(pixelFeature, rgb, coarse, queries, s1Out, s2Out,
                           static_cast<uint32_t>(q0), qc);
        }

        check_cancelled(cancellation, "output");
        // -- readback ---------------------------------------------------------------
        out.num_queries = num_queries;
        out.height = kImage;
        out.width = kImage;
        const size_t s1Plane = static_cast<size_t>(kImage) * kImage;
        const size_t s2Plane = static_cast<size_t>(kLatent) * kLatent;
        out.mask_logits.assign(s1Plane * num_queries, 0.0f);
        out.mask_logits_aux.assign(s2Plane * num_queries, 0.0f);
        out.mask_logits_coarse.assign(s2Plane * num_queries, 0.0f);
        std::memcpy(out.mask_logits.data(), s1Out.contents, s1Plane * num_queries * 4);
        std::memcpy(out.mask_logits_aux.data(), s2Out.contents, s2Plane * num_queries * 4);
        std::memcpy(out.mask_logits_coarse.data(), coarse.contents, s2Plane * num_queries * 4);

        if (!impl->table.fully_consumed) {
            std::string unused;
            size_t missing = 0;
            for (const auto & kv : impl->table.index) {
                if (!impl->table.entries[kv.second].used) {
                    if (missing++ < 4) unused += " " + kv.first;
                }
            }
            if (missing != 0) {
                throw std::runtime_error("wevis_decoder: " + std::to_string(missing) +
                                         " tensors were never consumed:" + unused);
            }
            impl->table.fully_consumed = true;
        }
        forwardGpuMs = run.gpuMs;
    } catch (const std::exception & e) {
        out = DecoderOutput();
        error = e.what();
        return false;
    } catch (...) {
        out = DecoderOutput();
        error = "wevis_decoder: unknown failure";
        return false;
    }
    const auto finished = std::chrono::steady_clock::now();
    out.forward_gpu_ms = forwardGpuMs;
    out.forward_ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(finished - started)
            .count();
    return true;
}

} // namespace wevis
