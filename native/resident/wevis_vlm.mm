// Native WeVisOne-VL-2B: Qwen3-VL vision tower (24 blocks, four pre-merge mergers), the
// 28-layer Qwen3-VL language tower over a per-image prefix KV cache, the untied lm_head, and
// the WeVisOneMaskDecoder driven by captured <OBJ> states.
//
// This file is the engine behind wevis_vlm.h. It dispatches exactly the kernels in
// wevis_kernels.metal (which includes Imagineer's MSL primitives by reference), so every
// arithmetic boundary here is a boundary those kernels already hold.
//
// Weights: the released model.safetensors is mmap'd PROT_READ / MAP_PRIVATE over its
// page-rounded length and wrapped once in a single MTLBuffer with
// newBufferWithBytesNoCopy. Every tensor is then bound with setBuffer:offset:atIndex: at its
// safetensors payload offset; those offsets are all multiples of 16 in this archive (each
// tensor's byte length is a multiple of 16). A tensor that ever failed a 16-byte payload
// offset is staged into its own shared MTLBuffer instead, so a repacked archive cannot
// silently mis-bind.
//
// Image prompt contract (checked against transformers 5.19 get_rope_index and
// Qwen2VLImageProcessor.patchify):
//   prefix = system_and_vision_start_tokens, merged_tokens <|image_pad|> rows, <|vision_end|>
//            (prefix_tokens = S + merged_tokens + 1)
//   suffix = vision_end_and_task_tokens, then whatever a step appends. A leading
//            <|vision_end|> in that list is the prefix's closing token, not a second one, so
//            both call conventions assemble the same sequence.
//   M-RoPE: text token i < S gets (i, i, i); merged token (y, x) gets (S, S + y, S + x);
//           <|vision_end|> gets S + max(Hm, Wm) on all three axes, and text then resumes at
//           that position + 1, which is prefix_next_mrope_pos.
//
// Sessions are not reentrant: the image cache and the session KV scratch belong to the
// runtime, so a caller serialises its own calls (the same rule the Mask2Alpha engine states).
//
// Cached state is bound to what actually produced it. An image entry is keyed by the model
// digest, the preprocessing identity below, the image digest and the pixel budget, and it records
// the exact system_and_vision_start token list its prefix KV was built from. The image-derived
// half (ViT taps, 1024 canvas, geometry) is a pure function of that key, so the mask-decoder path
// looks an entry up by the key alone and finds exactly one. A request whose prefix token list
// differs cannot reuse the entry: it is dropped and rebuilt, never reused with a foreign KV.
//
// Cancellation: the caller binds a flag with set_cancellation_flag() and keeps it bound while it
// owns the runtime. Every command buffer is checked before its commit (an uncommitted buffer is
// released and runs nothing) and after its completion (the wait has already happened, so no GPU
// work is ever abandoned), each decode iteration, and between native mask-decoder operations.
// A cancelled prefix is never inserted into the cache.
//
// Resource model: this engine is a classic tracked-resource Metal host. Shaders are compiled as
// Metal 4.1 (see the Makefile) but every buffer is an MTLBuffer whose memory the CPU mmaps or
// allocates, every submission is an MTLCommandQueue command buffer, and resource lifetime is
// Metal's own residency tracking through those references. There is no MTL4 queue, no argument
// table, no residency set and no explicit hazard-tracking opt-out here: the dispatches of one
// encoder are ordered by Metal's default hazard tracking of these tracked buffers, exactly like
// any other classic MTLCommandQueue client.

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "wevis_vlm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------
// Pinned geometry: released config.json / processor_config.json values and the shapes of
// model.safetensors. Every tensor bind re-checks the byte count those shapes imply.
// ---------------------------------------------------------------------------------------------
constexpr int kVisionDepth = 24;
constexpr int kVisionHidden = 1024;
constexpr int kVisionIntermediate = 4096;
constexpr int kVisionHeads = 16;
constexpr int kVisionHeadDimension = 64;
constexpr int kPatchVector = 3 * 2 * 16 * 16; // channel * temporal * 16 * 16
constexpr int kPatchSize = 16;
constexpr int kMergeSize = 2;
constexpr int kPositionTableSide = 48; // pos_embed 2304 rows = 48 x 48
constexpr int kMergeFactor = kPatchSize * kMergeSize;

constexpr int kLanguageLayers = 28;
constexpr int kLanguageHidden = 2048;
constexpr int kLanguageIntermediate = 6144;
constexpr int kLanguageHeads = 16;
constexpr int kKeyValueHeads = 8;
constexpr int kLanguageHeadDimension = 128;
constexpr int kVocabulary = 152680;
constexpr int kKeyValueWidth = kKeyValueHeads * kLanguageHeadDimension; // 1024, the KV row width

constexpr int kCanvas = 1024; // mask decoder stem canvas

constexpr int32_t kImagePadToken = 151655;
constexpr int32_t kVisionEndToken = 151653;
// The two ids in generation_config.json eos_token_id: <|im_end|> and <|endoftext|> (which is also
// the pad id). 151645 was previously named kImageEndToken, which named a token that does not
// exist in this vocabulary: 151645 is <|im_end|>.
constexpr int32_t kImEndToken = 151645;
constexpr int32_t kEndOfTextToken = 151643;
constexpr int32_t kCoordBaseToken = 151669;
constexpr int32_t kCoordTokenCount = 1001;
constexpr int32_t kRefToken = 152670;
constexpr int32_t kRefEndToken = 152671;
constexpr int32_t kBoxToken = 152672;
constexpr int32_t kPointToken = 152674;
constexpr int32_t kObjToken = 152678;
constexpr int32_t kLastSpecialToken = 152678; // top of the exempt repetition-penalty range

// Explicit absence, in the exact shape the released grammar admits it: WevisTokens.swift treats an
// answer, or a <box>/<point> body, whose decoded text is "none" or "null" after whitespace
// trimming, compared case-insensitively, as an explicit absence. The installed tokenizer.json
// (sha256 3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e) carries exactly these
// sixteen single tokens whose decoded text, whitespace stripped, is one of those two words, so this
// is every single-token absence spelling in the vocabulary and one forward sees all of them at a
// divergence row. The comment after each id is the text the token decodes to, with a leading space
// or tab spelled out because the parser trims it before comparing.
// A spelling that needs several tokens (for example "no" + "ne") is not a single alternative at
// one row: it stays in the unlabelled remainder and is never folded into the absence mass.
constexpr int32_t kAbsenceTokens[] = {
    845 /* " null" */,    1770 /* " NULL" */,  2240 /* " None" */,  2921 /* "null" */,
    3280 /* "Null" */,    4064 /* "None" */,   4576 /* "NULL" */,   6697 /* "none" */,
    6857 /* " none" */,   18084 /* " Null" */, 31190 /* "\tNULL" */, 40910 /* "\tNull" */,
    42869 /* " NONE" */,  45425 /* "NONE" */,   60274 /* "\tnull" */, 84754 /* "\tNone" */};
constexpr int kAbsenceTokenCount =
    static_cast<int>(sizeof(kAbsenceTokens) / sizeof(kAbsenceTokens[0]));
// Slack for the [0, 1] checks on the presence masses below. A softmax row sums to one in exact
// arithmetic, so a subset can land a few ulps above one when the rest of the row underflows to
// zero; widening the bound by this much keeps that rounding from stopping a call while a real
// scoping bug still fails. It widens the check only: no reported mass is rewritten by it.
constexpr double kProbabilitySlack = 1e-12;

constexpr float kLayerNormEpsilon = 1e-6f;
constexpr float kRmsEpsilon = 1e-6f;
constexpr float kLanguageScoreScale = 0.0883883476f; // 1 / sqrt(128)
constexpr float kRopeTheta = 5000000.0f;

// imagineer_causal_gqa_attention_bf16 keeps its scores in a fixed threadgroup array and
// returns without computing anything above this key count, so the runtime refuses instead.
constexpr int kAttentionKeyCapacity = 8192;
// Each 2x2 patch block contributes one key row, so the key capacity bounds the patch grid any
// admitted request can present. A cached patch-word vector never exceeds this.
constexpr size_t kMaxCapturePatches =
    static_cast<size_t>(kAttentionKeyCapacity) * kMergeSize * kMergeSize;
constexpr size_t kImageCacheCapacity = 4;

const char *const kPinnedModelSha256 =
    "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e";
constexpr size_t kPinnedTensorCount = 626;

// Identity of the host-side preprocessing that produces every cached image plane: the CGBitmap
// sRGB/upright decode, Pillow's bicubic (a = -0.5) resampler for both the model grid and the
// 1024 canvas, the factor-32 smart_resize, the (channel, temporal, 16, 16) patch packing with the
// fused (pixel - 127.5) / 127.5 normalisation rounded once to BF16, and the CHW [0, 1] canvas the
// mask decoder consumes. Change any of those arithmetic steps and this string must change with
// them, because the cached taps and canvas are only valid for this exact chain.
const char *const kPreprocessingIdentity =
    "decode=cgimage-srgb-upright|resize=pillow-bicubic-a-0.5|grid=factor32-smart-resize"
    "|patch=chw-3x2x16x16-(p-127.5)/127.5-bf16|canvas=bicubic-1024-rgb01-chw";

const char *const kNameLanguageNorm = "model.language_model.norm.weight";
const char *const kNameLmHead = "lm_head.weight";
const char *const kNameEmbedding = "model.language_model.embed_tokens.weight";
const char *const kNamePatchWeight = "model.visual.patch_embed.proj.weight";
const char *const kNamePatchBias = "model.visual.patch_embed.proj.bias";
const char *const kNamePositionTable = "model.visual.pos_embed.weight";
const char *const kNameFinalMerger = "model.visual.merger";
const char *const kNameDeepstackMerger = "model.visual.deepstack_merger_list";

// Pre-merge ViT taps the mask decoder consumes, in the order wevis_decoder.h documents.
const int kTapBlocks[4] = {5, 11, 17, 23};
const int kDeepstackBlocks[3] = {5, 11, 17};

// ---------------------------------------------------------------------------------------------
// Kernel parameter blocks; byte-identical to the structs in the MSL sources.
// ---------------------------------------------------------------------------------------------
struct LinearParameters {
    uint32_t rows;
    uint32_t columns;
    uint32_t inner;
    uint32_t reserved;
};

struct TextVisionParameters {
    uint32_t patchCount;
    uint32_t imageCount;
    uint32_t maximumImagePatches;
    uint32_t hiddenSize;
    uint32_t headCount;
    uint32_t headDimension;
    uint32_t mergedTokenCount;
    uint32_t reserved;
};

struct CausalAttentionParameters {
    uint32_t queryCount;
    uint32_t keyCount;
    uint32_t queryHeads;
    uint32_t keyValueHeads;
    uint32_t headDimension;
    uint32_t queryPositionOffset;
    float scoreScale;
    uint32_t causal;
};

struct TextMropeParameters {
    uint32_t sequence;
    uint32_t heads;
    uint32_t headDimension;
    uint32_t reserved;
};

struct WeVisUnshuffleTapParameters {
    uint32_t gridH;
    uint32_t gridW;
    uint32_t hiddenSize;
    uint32_t reserved;
};

struct NativeTextScatterParameters {
    uint32_t tokenCount;
    uint32_t width;
    uint32_t sequenceLength;
    uint32_t reserved;
};

// Mirrors of the decode / vision structs in wevis_kernels.metal.
struct WeVisCausalPrefillParameters {
    uint32_t queryCount;
    uint32_t keyCount;
    uint32_t queryOffset;
    float scale;
};

struct WeVisVisionAttentionParameters {
    uint32_t tokens;
    float scale;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct WeVisGemvParameters {
    uint32_t rows;
    uint32_t columns;
    uint32_t inner;
    uint32_t split1;
    uint32_t split2;
    uint32_t outStride0;
    uint32_t outStride1;
    uint32_t outStride2;
    uint32_t rowGroups;
};

struct WeVisQKPrepareParameters {
    uint32_t rows;
    uint32_t startRow;
    uint32_t headDimension;
    float epsilon;
};

struct WeVisSelectParameters {
    uint32_t rows;
    uint32_t vocabulary;
    uint32_t gatherCount;
    uint32_t reserved;
};

struct WeVisSelectResult {
    float value;
    uint32_t token;
    uint32_t nonfinite;
    uint32_t reserved;
};
static_assert(sizeof(WeVisSelectResult) == 16, "WeVisSelectResult layout");

struct WeVisDecodeAttentionParameters {
    uint32_t rows;
    uint32_t queryOffset;
    uint32_t chunks;
    float scale;
    uint32_t treeKeys;
    uint32_t maskWords;
    uint32_t reserved0;
    uint32_t reserved1;
};
constexpr uint32_t kDecodeAttentionChunk = 64; // wevis_decode_chunk
constexpr int kDecodeAttentionChunks = 128;     // 8192 keys / 64

// Decode passes hold at most this many rows: the last generated token plus a teacher-forced draft.
constexpr int kMaxDecodeRows = 16;
// Distinct ids whose penalty the host applies per row (every id seen or drafted in one request).
constexpr int kMaxGatherIds = 8448;
// Session KV rows reserved beyond a freshly built prefix (the released 4096-token decode budget
// plus a prompt suffix), so an ordinary request on that image
// reuses the prefix already in the session instead of reallocating and copying it back.
constexpr int kSessionHeadroomRows = 4096 + 256;
constexpr int32_t kBoxEndToken = 152673;  // </box>
constexpr int32_t kPointEndToken = 152675; // </point>

// ---------------------------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------------------------
[[noreturn]] void fail(const std::string &message) { throw std::runtime_error(message); }

inline int64_t ceilDiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

// Round-to-nearest-even BF16 conversion, matching the MSL `bfloat(float)` boundary and
// PyTorch's BF16 cast: NaN stays a quiet NaN, infinities stay infinities.
inline uint16_t bf16FromFloat(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) bits = 0x7FC00000u;
    } else {
        bits += 0x7FFFu + ((bits >> 16) & 1u);
    }
    return static_cast<uint16_t>(bits >> 16);
}

inline float floatFromBf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

inline uint8_t clip8(double value) {
    const long rounded = lround(value);
    if (rounded < 0) return 0;
    if (rounded > 255) return 255;
    return static_cast<uint8_t>(rounded);
}

// SHA-256 over `size` bytes. `cancellation`, when non-null, is the model-load flag: it is polled
// per chunk so the 4.88 GB weights digest can be abandoned. Callers hashing request data pass
// null and keep the previous behaviour.
std::string sha256Hex(const void *bytes, size_t size, const std::atomic<bool> *cancellation) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    const uint8_t *cursor = static_cast<const uint8_t *>(bytes);
    for (;;) {
        // Polled at every chunk boundary, including before the digest is finalised: a requested
        // flag aborts the hash as a hard failure, so no digest is ever published for bytes the
        // load did not read.
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            fail("cancelled: model weights sha256");
        }
        if (size == 0) break;
        const CC_LONG chunk = static_cast<CC_LONG>(std::min<size_t>(size, size_t(1) << 24));
        CC_SHA256_Update(&context, cursor, chunk);
        cursor += chunk;
        size -= chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int index = 0; index < CC_SHA256_DIGEST_LENGTH; ++index) {
        snprintf(hex + index * 2, 3, "%02x", digest[index]);
    }
    return std::string(hex, CC_SHA256_DIGEST_LENGTH * 2);
}

using Clock = std::chrono::steady_clock;

double millisecondsSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// ---------------------------------------------------------------------------------------------
// Image decode: PNG/JPEG/BMP -> upright sRGB RGB8 at the source pixel size.
// ---------------------------------------------------------------------------------------------
struct Rgb8Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // width * height * 3
};

bool decodeImage(const uint8_t *bytes, size_t length, Rgb8Image &out, std::string &error) {
    if (bytes == nullptr || length == 0) {
        error = "image bytes are empty";
        return false;
    }
    @autoreleasepool {
        NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
        CGImageSourceRef source = CGImageSourceCreateWithData((CFDataRef)data, nullptr);
        if (source == nullptr) {
            error = "image does not decode as an image source";
            return false;
        }
        CFStringRef type = CGImageSourceGetType(source);
        const bool knownType = type != nullptr
            && (CFStringCompare(type, CFSTR("public.png"), 0) == kCFCompareEqualTo
                || CFStringCompare(type, CFSTR("public.jpeg"), 0) == kCFCompareEqualTo
                || CFStringCompare(type, CFSTR("com.microsoft.bmp"), 0) == kCFCompareEqualTo);
        if (!knownType) {
            CFRelease(source);
            error = "image must be PNG, JPEG or BMP";
            return false;
        }
        NSDictionary *properties =
            CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr));
        NSNumber *widthNumber = properties[(NSString *)kCGImagePropertyPixelWidth];
        NSNumber *heightNumber = properties[(NSString *)kCGImagePropertyPixelHeight];
        if (widthNumber == nil || heightNumber == nil) {
            CFRelease(source);
            error = "image properties do not report a pixel size";
            return false;
        }
        const int width = widthNumber.intValue;
        const int height = heightNumber.intValue;
        if (width <= 0 || height <= 0) {
            CFRelease(source);
            error = "image pixel size is not positive";
            return false;
        }
        NSNumber *orientation = properties[(NSString *)kCGImagePropertyOrientation];
        if (orientation != nil && orientation.intValue != 1) {
            CFRelease(source);
            error = "image carries a non-upright EXIF orientation; normalize its pixels first";
            return false;
        }
        CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
        CFRelease(source);
        if (image == nullptr) {
            error = "image does not decode to pixels";
            return false;
        }
        out.width = width;
        out.height = height;
        // Core Graphics has no 24-bit RGB bitmap context here, so the draw target is 32-bit
        // RGBX and the unused channel is dropped afterwards. kCGBlendModeCopy keeps a source
        // alpha channel from being composited over anything.
        std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4, 0);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (space == nullptr) {
            CGImageRelease(image);
            error = "sRGB colour space is unavailable";
            return false;
        }
        CGContextRef context = CGBitmapContextCreate(
            rgba.data(), static_cast<size_t>(width), static_cast<size_t>(height), 8,
            static_cast<size_t>(width) * 4, space,
            (CGBitmapInfo)(kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(space);
        if (context == nullptr) {
            CGImageRelease(image);
            error = "32-bit RGBX bitmap context is unavailable";
            return false;
        }
        CGContextSetBlendMode(context, kCGBlendModeCopy);
        // A CGBitmapContext stores row 0 at the top, so drawing without a flip keeps the rows in
        // file order.
        CGContextDrawImage(
            context, CGRectMake(0.0, 0.0, static_cast<CGFloat>(width), static_cast<CGFloat>(height)),
            image);
        CGContextRelease(context);
        CGImageRelease(image);
        out.pixels.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 3, 0);
        const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
        for (size_t index = 0; index < count; ++index) {
            out.pixels[index * 3] = rgba[index * 4];
            out.pixels[index * 3 + 1] = rgba[index * 4 + 1];
            out.pixels[index * 3 + 2] = rgba[index * 4 + 2];
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Pillow bicubic resampling (a = -0.5): separable, Pillow's released semantics — normalized
// double coefficients quantized to 22 fractional bits, int32 accumulation biased by half a step,
// one uint8 rounding per pass. This mirrors Pillow's Resample.c coefficients exactly as
// llama.cpp's mtmd-image.cpp resize_pillow carries them; both axes use the same pixel-center
// mapping whether the axis is upsampled or downsampled.
// ---------------------------------------------------------------------------------------------
constexpr int kResamplePrecisionBits = 32 - 8 - 2; // 22 fractional bits, Pillow COEFFS precision
constexpr int32_t kResampleRoundBias = int32_t(1) << (kResamplePrecisionBits - 1);

double bicubicWeight(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct Contrib {
    int start = 0;
    std::vector<int32_t> weights; // normalized weight * 2^22, rounded away from zero
};

void precomputeContribs(int inSize, int outSize, std::vector<Contrib> &contribs) {
    contribs.assign(static_cast<size_t>(outSize), Contrib());
    const double scale = static_cast<double>(inSize) / static_cast<double>(outSize);
    const double filterScale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filterScale;
    const double weightScale = std::ldexp(1.0, kResamplePrecisionBits);
    for (int out = 0; out < outSize; ++out) {
        const double center = (static_cast<double>(out) + 0.5) * scale;
        int start = static_cast<int>(center - support + 0.5);
        if (start < 0) start = 0;
        int end = static_cast<int>(center + support + 0.5);
        if (end > inSize) end = inSize;
        if (end <= start) {
            start = std::min(std::max(start, 0), std::max(inSize - 1, 0));
            end = start + 1;
        }
        const int count = end - start;
        std::vector<double> weights(static_cast<size_t>(count));
        double total = 0.0;
        for (int index = 0; index < count; ++index) {
            const double weight = bicubicWeight(
                (static_cast<double>(index + start) + 0.5 - center) / filterScale);
            weights[static_cast<size_t>(index)] = weight;
            total += weight;
        }
        Contrib &contrib = contribs[static_cast<size_t>(out)];
        contrib.start = start;
        contrib.weights.resize(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            double weight = weights[static_cast<size_t>(index)];
            if (total != 0.0) weight /= total;
            // Pillow adds +/- 0.5 and truncates toward zero, so an exact half rounds away from zero.
            contrib.weights[static_cast<size_t>(index)] = static_cast<int32_t>(
                weight * weightScale + (weight < 0.0 ? -0.5 : 0.5));
        }
    }
}

inline uint8_t clipFixed8(int32_t value) {
    if (value < 0) return 0;
    if (value > 255) return 255;
    return static_cast<uint8_t>(value);
}

void resampleRgbBicubic(const uint8_t *source, int sourceWidth, int sourceHeight,
                        uint8_t *destination, int destinationWidth, int destinationHeight) {
    std::vector<Contrib> horizontal;
    std::vector<Contrib> vertical;
    precomputeContribs(sourceWidth, destinationWidth, horizontal);
    precomputeContribs(sourceHeight, destinationHeight, vertical);
    std::vector<uint8_t> intermediate(
        static_cast<size_t>(sourceHeight) * static_cast<size_t>(destinationWidth) * 3);
    for (int y = 0; y < sourceHeight; ++y) {
        const uint8_t *row = source + static_cast<size_t>(y) * static_cast<size_t>(sourceWidth) * 3;
        uint8_t *outRow = intermediate.data()
            + static_cast<size_t>(y) * static_cast<size_t>(destinationWidth) * 3;
        for (int x = 0; x < destinationWidth; ++x) {
            const Contrib &contrib = horizontal[static_cast<size_t>(x)];
            for (int channel = 0; channel < 3; ++channel) {
                int32_t sum = kResampleRoundBias;
                for (size_t index = 0; index < contrib.weights.size(); ++index) {
                    sum += static_cast<int32_t>(row[(static_cast<size_t>(contrib.start) + index) * 3
                                                    + static_cast<size_t>(channel)])
                        * contrib.weights[index];
                }
                outRow[static_cast<size_t>(x) * 3 + static_cast<size_t>(channel)] =
                    clipFixed8(sum >> kResamplePrecisionBits);
            }
        }
    }
    for (int y = 0; y < destinationHeight; ++y) {
        const Contrib &contrib = vertical[static_cast<size_t>(y)];
        uint8_t *outRow =
            destination + static_cast<size_t>(y) * static_cast<size_t>(destinationWidth) * 3;
        for (int x = 0; x < destinationWidth; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                int32_t sum = kResampleRoundBias;
                for (size_t index = 0; index < contrib.weights.size(); ++index) {
                    sum += static_cast<int32_t>(
                               intermediate[((static_cast<size_t>(contrib.start) + index)
                                             * static_cast<size_t>(destinationWidth)
                                             + static_cast<size_t>(x))
                                                * 3
                                            + static_cast<size_t>(channel)])
                        * contrib.weights[index];
                }
                outRow[static_cast<size_t>(x) * 3 + static_cast<size_t>(channel)] =
                    clipFixed8(sum >> kResamplePrecisionBits);
            }
        }
    }
}

// Bilinear with align_corners = false, the mapping torch's
// F.interpolate(mode="bilinear", align_corners=False) uses for the mask upsample.
void resampleBilinearFloat(const float *source, int sourceWidth, int sourceHeight, float *destination,
                           int destinationWidth, int destinationHeight) {
    const double scaleX = static_cast<double>(sourceWidth) / static_cast<double>(destinationWidth);
    const double scaleY = static_cast<double>(sourceHeight) / static_cast<double>(destinationHeight);
    for (int y = 0; y < destinationHeight; ++y) {
        double sourceY = (static_cast<double>(y) + 0.5) * scaleY - 0.5;
        if (sourceY < 0.0) sourceY = 0.0;
        if (sourceY > static_cast<double>(sourceHeight - 1)) {
            sourceY = static_cast<double>(sourceHeight - 1);
        }
        const int y0 = static_cast<int>(std::floor(sourceY));
        const int y1 = std::min(y0 + 1, sourceHeight - 1);
        const double fy = sourceY - static_cast<double>(y0);
        for (int x = 0; x < destinationWidth; ++x) {
            double sourceX = (static_cast<double>(x) + 0.5) * scaleX - 0.5;
            if (sourceX < 0.0) sourceX = 0.0;
            if (sourceX > static_cast<double>(sourceWidth - 1)) {
                sourceX = static_cast<double>(sourceWidth - 1);
            }
            const int x0 = static_cast<int>(std::floor(sourceX));
            const int x1 = std::min(x0 + 1, sourceWidth - 1);
            const double fx = sourceX - static_cast<double>(x0);
            const double top = (1.0 - fx) * static_cast<double>(source[y0 * sourceWidth + x0])
                + fx * static_cast<double>(source[y0 * sourceWidth + x1]);
            const double bottom = (1.0 - fx) * static_cast<double>(source[y1 * sourceWidth + x0])
                + fx * static_cast<double>(source[y1 * sourceWidth + x1]);
            destination[static_cast<size_t>(y) * destinationWidth + x]
                = static_cast<float>((1.0 - fy) * top + fy * bottom);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Qwen3-VL smart_resize: factor 32, round half to even, min/max pixel budget.
// ---------------------------------------------------------------------------------------------
bool smartResize(int height, int width, int factor, int minPixels, int maxPixels, int &outHeight,
                 int &outWidth, std::string &error) {
    if (height <= 0 || width <= 0) {
        error = "image pixel size is not positive";
        return false;
    }
    const double ratio = static_cast<double>(std::max(height, width))
        / static_cast<double>(std::min(height, width));
    if (!(ratio <= 200.0)) {
        error = "image absolute aspect ratio exceeds 200";
        return false;
    }
    if (minPixels <= 0 || maxPixels < minPixels) {
        error = "min_pixels must be positive and must not exceed max_pixels";
        return false;
    }
    int heightBar = static_cast<int>(std::nearbyint(static_cast<double>(height) / factor)) * factor;
    int widthBar = static_cast<int>(std::nearbyint(static_cast<double>(width) / factor)) * factor;
    const double pixels = static_cast<double>(heightBar) * static_cast<double>(widthBar);
    if (pixels > static_cast<double>(maxPixels)) {
        const double beta = std::sqrt(static_cast<double>(height) * static_cast<double>(width)
                                      / static_cast<double>(maxPixels));
        heightBar = std::max(
            factor,
            static_cast<int>(std::floor(static_cast<double>(height) / beta / factor)) * factor);
        widthBar = std::max(
            factor,
            static_cast<int>(std::floor(static_cast<double>(width) / beta / factor)) * factor);
    } else if (pixels < static_cast<double>(minPixels)) {
        const double beta = std::sqrt(static_cast<double>(minPixels)
                                      / (static_cast<double>(height) * static_cast<double>(width)));
        heightBar = static_cast<int>(std::ceil(static_cast<double>(height) * beta / factor)) * factor;
        widthBar = static_cast<int>(std::ceil(static_cast<double>(width) * beta / factor)) * factor;
    }
    if (heightBar <= 0 || widthBar <= 0) {
        error = "smart_resize produced a non-positive size";
        return false;
    }
    outHeight = heightBar;
    outWidth = widthBar;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Patch packing. Qwen3-VL flattens patches in [h/2, w/2, 2, 2] block-local order and each
// patch vector is (channel, temporal, 16, 16) of (pixel / 127.5 - 1), BF16.
// ---------------------------------------------------------------------------------------------
// transformers 5.19 fuses rescale and normalize (image_processing_backends
// `_fuse_mean_std_and_rescale_factor`): mean and std become `mean * (1 / rescale_factor)`, so the
// released arithmetic is `(pixel - 127.5) / 127.5`, rounded once to BF16 by the model's cast.
// This reproduces the released processor's BF16 patch words exactly.
constexpr float kNormalizeOffset = 127.5f;

void packPatches(const uint8_t *rgb, int targetWidth, int gridHeight, int gridWidth,
                 std::vector<uint16_t> &out) {
    const int blocksWide = gridWidth / kMergeSize;
    const size_t patches = static_cast<size_t>(gridHeight) * static_cast<size_t>(gridWidth);
    out.assign(patches * kPatchVector, 0);
    for (int blockY = 0; blockY < gridHeight / kMergeSize; ++blockY) {
        for (int blockX = 0; blockX < blocksWide; ++blockX) {
            for (int localY = 0; localY < kMergeSize; ++localY) {
                for (int localX = 0; localX < kMergeSize; ++localX) {
                    const size_t patchIndex =
                        ((static_cast<size_t>(blockY) * blocksWide + blockX) * kMergeSize + localY)
                            * kMergeSize
                        + localX;
                    const int rowBase = (blockY * kMergeSize + localY) * kPatchSize;
                    const int colBase = (blockX * kMergeSize + localX) * kPatchSize;
                    uint16_t *destination = out.data() + patchIndex * kPatchVector;
                    for (int channel = 0; channel < 3; ++channel) {
                        for (int temporal = 0; temporal < 2; ++temporal) {
                            for (int h = 0; h < kPatchSize; ++h) {
                                const size_t sourceRow =
                                    static_cast<size_t>(rowBase + h) * static_cast<size_t>(targetWidth);
                                for (int w = 0; w < kPatchSize; ++w) {
                                    const uint8_t pixel =
                                        rgb[(sourceRow + static_cast<size_t>(colBase + w)) * 3
                                            + static_cast<size_t>(channel)];
                                    const size_t inner =
                                        (static_cast<size_t>(channel) * 2
                                         + static_cast<size_t>(temporal)) * 256
                                        + static_cast<size_t>(h) * 16 + static_cast<size_t>(w);
                                    destination[inner] = bf16FromFloat(
                                        (static_cast<float>(pixel) - kNormalizeOffset)
                                        / kNormalizeOffset);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Learned positions: the 48 x 48 table sampled with the corner pairing, weights and
// interpolation order imagineer_text_vision_add_position_bf16 applies.
void visionPositionCorners(int gridHeight, int gridWidth, std::vector<uint32_t> &cornerIndices,
                           std::vector<float> &cornerWeights) {
    cornerIndices.clear();
    cornerWeights.clear();
    cornerIndices.reserve(static_cast<size_t>(gridHeight) * gridWidth * 4);
    cornerWeights.reserve(static_cast<size_t>(gridHeight) * gridWidth * 4);
    const int blocksWide = gridWidth / kMergeSize;
    for (int blockY = 0; blockY < gridHeight / kMergeSize; ++blockY) {
        for (int blockX = 0; blockX < blocksWide; ++blockX) {
            for (int localY = 0; localY < kMergeSize; ++localY) {
                for (int localX = 0; localX < kMergeSize; ++localX) {
                    const int h = blockY * kMergeSize + localY;
                    const int w = blockX * kMergeSize + localX;
                    const float highY = gridHeight == 1
                        ? 0.0f
                        : static_cast<float>(h) * 47.0f / static_cast<float>(gridHeight - 1);
                    const float wideX = gridWidth == 1
                        ? 0.0f
                        : static_cast<float>(w) * 47.0f / static_cast<float>(gridWidth - 1);
                    const int h0 = static_cast<int>(std::floor(highY));
                    const int w0 = static_cast<int>(std::floor(wideX));
                    const int h1 = std::min(h0 + 1, kPositionTableSide - 1);
                    const int w1 = std::min(w0 + 1, kPositionTableSide - 1);
                    const float hFraction = highY - static_cast<float>(h0);
                    const float wFraction = wideX - static_cast<float>(w0);
                    cornerIndices.push_back(static_cast<uint32_t>(h0 * kPositionTableSide + w0));
                    cornerIndices.push_back(static_cast<uint32_t>(h0 * kPositionTableSide + w1));
                    cornerIndices.push_back(static_cast<uint32_t>(h1 * kPositionTableSide + w0));
                    cornerIndices.push_back(static_cast<uint32_t>(h1 * kPositionTableSide + w1));
                    cornerWeights.push_back((1.0f - hFraction) * (1.0f - wFraction));
                    cornerWeights.push_back((1.0f - hFraction) * wFraction);
                    cornerWeights.push_back(hFraction * (1.0f - wFraction));
                    cornerWeights.push_back(hFraction * wFraction);
                }
            }
        }
    }
}

// M-RoPE for the cached prefix: S text tokens, the merged image grid, then <|vision_end|>.
void prefixPositions(int textTokens, int mergedHeight, int mergedWidth,
                     std::vector<uint32_t> &positions, int &nextPosition) {
    const size_t merged = static_cast<size_t>(mergedHeight) * static_cast<size_t>(mergedWidth);
    positions.assign((static_cast<size_t>(textTokens) + merged + 1) * 3, 0);
    uint32_t *cursor = positions.data();
    for (int token = 0; token < textTokens; ++token) {
        for (int axis = 0; axis < 3; ++axis) cursor[axis] = static_cast<uint32_t>(token);
        cursor += 3;
    }
    const uint32_t origin = static_cast<uint32_t>(textTokens);
    for (int y = 0; y < mergedHeight; ++y) {
        for (int x = 0; x < mergedWidth; ++x) {
            cursor[0] = origin;
            cursor[1] = origin + static_cast<uint32_t>(y);
            cursor[2] = origin + static_cast<uint32_t>(x);
            cursor += 3;
        }
    }
    const uint32_t end =
        origin + static_cast<uint32_t>(std::max(mergedHeight, mergedWidth));
    cursor[0] = end;
    cursor[1] = end;
    cursor[2] = end;
    nextPosition = static_cast<int>(end) + 1;
}

// Quantised coordinate bin for a normalised value: trainer/wevis uses Python's `round`, which is
// round half to even, so a tie keeps the even bin.
int32_t coordinateBin(float value) {
    if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
        fail("normalized coordinates must be finite and inside [0, 1]");
    }
    const long bin = static_cast<long>(std::nearbyint(static_cast<double>(value) * 1000.0));
    return static_cast<int32_t>(std::min<long>(1000, std::max<long>(0, bin)));
}

// ---------------------------------------------------------------------------------------------
// Near-bin coordinate lattice for the generative candidate likelihood
// (trainer/wevis/jev_primitives.py: _neighbour_bins, build_30node_box_lattice_tree,
// score_box_lattice_tree).
//
// A normalized coordinate lies between two integer bins: low = floor(value * 1000) clamped into
// 0...1000, then high = min(1000, low + 1), with the high bin carrying weight
// w = value * 1000 - low clamped into [0, 1]. Four coordinates therefore span 16 corners and a
// corner's weight is the product of its per-coordinate (1 - w) or w. Corner `corner` picks the
// high bin of depth d exactly when bit (3 - d) of `corner` is set, which is the reference's
// node_index(corner, depth) = offset[depth] + (corner >> (3 - depth)).
//
// Only depths 0, 1 and 2 need a row of their own: the row that predicts the coordinate token at
// depth d is the row of the depth d - 1 node, so the four coordinate tokens are read from the
// `<box>` head row and the three scored depths. The reference's depth-3 leaves carry only the
// fourth token's interpolation weight; that token's log probability is read from the depth-2 row.
constexpr int kLatticeDepths = 4;
constexpr int kLatticeCorners = 16;
constexpr int kScoredDepths = 3;
constexpr int kLatticeLocals = 8; // depth 2 holds the most nodes of a scored depth

struct NeighbourBins {
    int32_t low[kLatticeDepths] = {0, 0, 0, 0};
    int32_t high[kLatticeDepths] = {0, 0, 0, 0};
    double weightHigh[kLatticeDepths] = {0.0, 0.0, 0.0, 0.0};
};

NeighbourBins neighbourBins(const float box01[4]) {
    NeighbourBins bins;
    for (int depth = 0; depth < kLatticeDepths; ++depth) {
        const double value = static_cast<double>(box01[depth]);
        if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
            fail("normalized coordinates must be finite and inside [0, 1]");
        }
        const double scaled = value * 1000.0;
        const double floorValue = std::min(1000.0, std::max(0.0, std::floor(scaled)));
        const int32_t low = static_cast<int32_t>(floorValue);
        bins.low[depth] = low;
        bins.high[depth] = std::min(1000, low + 1);
        bins.weightHigh[depth] = std::min(1.0, std::max(0.0, scaled - floorValue));
    }
    return bins;
}

// The coordinate-token rows every candidate needs, ancestors before descendants, with a row shared
// whenever two paths continue from the same row with the same token. Sharing is exact: a row's
// hidden state is a function of that token and its ancestor path, and both are in the sharing key.
struct CandidateLattice {
    std::vector<int32_t> tokens;    // [treeRows] the row's own coordinate token
    std::vector<int32_t> depths;    // [treeRows] depth of that token (0..2)
    std::vector<int32_t> parents;   // [treeRows] parent row, -1 for the `<box>` head row
    std::vector<int32_t> nodeIndex; // [candidates * kScoredDepths * kLatticeLocals], -1 unused
    std::vector<NeighbourBins> bins; // [candidates]
    std::vector<int> nearestCorner; // [candidates] the quantized box as one lattice corner

    int32_t node(int candidate, int depth, int local) const {
        return nodeIndex[(static_cast<size_t>(candidate) * kScoredDepths
                          + static_cast<size_t>(depth))
                             * kLatticeLocals
                         + static_cast<size_t>(local)];
    }
};

CandidateLattice buildCandidateLattice(
    const std::vector<std::vector<float>> & candidateBoxes01) {
    CandidateLattice lattice;
    const size_t count = candidateBoxes01.size();
    lattice.bins.resize(count);
    lattice.nearestCorner.resize(count);
    for (size_t candidate = 0; candidate < count; ++candidate) {
        const std::vector<float> &box = candidateBoxes01[candidate];
        if (box.size() != 4) fail("every candidate box needs four coordinates");
        const NeighbourBins bins = neighbourBins(box.data());
        lattice.bins[candidate] = bins;
        // The quantized box, in the same token terms every other primitive teacher-forces:
        // coordinateBin's round half to even. That bin is always one of this coordinate's two
        // lattice bins (they coincide on bin 1000, where floor and high are the same and the high
        // weight is zero), so the quantized box is a corner of the same lattice and needs no
        // separate forward.
        int corner = 0;
        for (int depth = 0; depth < kLatticeDepths; ++depth) {
            const int32_t rounded = coordinateBin(box[static_cast<size_t>(depth)]);
            if (bins.high[depth] == bins.low[depth]) continue;
            if (rounded != bins.high[depth] && rounded != bins.low[depth]) {
                fail("internal candidate lattice bin is outside its own pair");
            }
            if (rounded == bins.high[depth]) corner |= 1 << (kLatticeDepths - 1 - depth);
        }
        lattice.nearestCorner[candidate] = corner;
    }
    lattice.nodeIndex.assign(count * kScoredDepths * kLatticeLocals, -1);

    // Depth-major, so every parent is already in `tokens` before a child looks it up.
    std::unordered_map<uint64_t, int32_t> shared;
    for (int depth = 0; depth < kScoredDepths; ++depth) {
        const int locals = 1 << (depth + 1);
        for (size_t candidate = 0; candidate < count; ++candidate) {
            const NeighbourBins &bins = lattice.bins[candidate];
            for (int local = 0; local < locals; ++local) {
                const bool highBit = (local & 1) != 0;
                const int32_t bin = highBit ? bins.high[depth] : bins.low[depth];
                const int32_t token = kCoordBaseToken + bin;
                int32_t parent = -1;
                if (depth > 0) {
                    parent = lattice.node(static_cast<int>(candidate), depth - 1, local >> 1);
                    if (parent < 0) fail("internal candidate lattice parent is missing");
                }
                // parent -1 (the <box> head row) maps to key component 0.
                const uint64_t key = (static_cast<uint64_t>(parent + 1) << 32)
                    | static_cast<uint64_t>(static_cast<uint32_t>(token));
                const auto found = shared.find(key);
                int32_t index = 0;
                if (found == shared.end()) {
                    index = static_cast<int32_t>(lattice.tokens.size());
                    lattice.tokens.push_back(token);
                    lattice.depths.push_back(depth);
                    lattice.parents.push_back(parent);
                    shared.emplace(key, index);
                } else {
                    index = found->second;
                }
                lattice.nodeIndex[(candidate * kScoredDepths + static_cast<size_t>(depth))
                                      * kLatticeLocals
                                  + static_cast<size_t>(local)] = index;
            }
        }
    }
    return lattice;
}

// Product of the per-coordinate weights this corner selects: (1 - w) for a low bin, w for a high
// one. A corner on the lattice always has a positive weight; the reference skips the others.
double latticeCornerWeight(const NeighbourBins &bins, int corner) {
    double weight = 1.0;
    for (int depth = 0; depth < kLatticeDepths; ++depth) {
        const bool highBit = ((corner >> (kLatticeDepths - 1 - depth)) & 1) != 0;
        weight *= highBit ? bins.weightHigh[depth] : 1.0 - bins.weightHigh[depth];
    }
    return weight;
}

// Ancestor mask for one forward: one uint32 word block per query row over the suffix rows
// [0, headRows + treeRows). Head row j sees head rows 0..j; a tree row sees every head row, itself
// and its own ancestors, and nothing else, so no candidate can read another candidate's rows.
// The cached prefix is not in the mask: it is visible to every suffix row by construction.
std::vector<uint32_t> buildCandidateMask(size_t headRows, const CandidateLattice &lattice,
                                         int &maskWords) {
    const size_t rows = headRows + lattice.tokens.size();
    maskWords = static_cast<int>((rows + 31) / 32);
    std::vector<uint32_t> mask(rows * static_cast<size_t>(maskWords), 0u);
    const auto setBit = [&mask, maskWords](size_t row, size_t key) {
        mask[row * static_cast<size_t>(maskWords) + (key >> 5)]
            |= static_cast<uint32_t>(1) << (key & 31);
    };
    for (size_t row = 0; row < headRows; ++row) {
        for (size_t key = 0; key <= row; ++key) setBit(row, key);
    }
    for (size_t node = 0; node < lattice.tokens.size(); ++node) {
        const size_t row = headRows + node;
        for (size_t key = 0; key < headRows; ++key) setBit(row, key);
        setBit(row, row);
        int32_t parent = lattice.parents[node];
        while (parent >= 0) {
            if (static_cast<size_t>(parent) >= node) {
                fail("internal candidate lattice parent is not an ancestor");
            }
            setBit(row, headRows + static_cast<size_t>(parent));
            parent = lattice.parents[static_cast<size_t>(parent)];
        }
    }
    return mask;
}

// Distinct token ids already consumed, in first-seen order: the repetition penalty visits each
// id once, exactly as a gather/scatter over a duplicated index list does.
struct SeenTokens {
    std::vector<uint8_t> seen;
    std::vector<int32_t> order;

    explicit SeenTokens(int vocabulary) : seen(static_cast<size_t>(vocabulary), 0) {
        order.reserve(1024);
    }

    void observe(int32_t token) {
        if (token < 0 || static_cast<size_t>(token) >= seen.size()) return;
        if (seen[static_cast<size_t>(token)] != 0) return;
        seen[static_cast<size_t>(token)] = 1;
        order.push_back(token);
    }
};

// Greedy argmax over the raw logits with the exempt repetition penalty applied in place.
// Ties keep the lowest id, which is torch.argmax's rule.
int32_t sampleGreedy(float *logits, int vocabulary, const SeenTokens &seen, float penalty,
                     bool exemptCoordinates) {
    for (int index = 0; index < vocabulary; ++index) {
        if (!std::isfinite(logits[index])) fail("nonfinite raw generation logit at " + std::to_string(index));
    }
    for (int32_t token : seen.order) {
        if (exemptCoordinates && token >= kCoordBaseToken && token <= kLastSpecialToken) continue;
        const float value = logits[token];
        logits[token] = value < 0.0f ? value * penalty : value / penalty;
        if (!std::isfinite(logits[token])) fail("nonfinite penalized generation logit at " + std::to_string(token));
    }
    int32_t best = 0;
    float bestValue = logits[0];
    for (int index = 1; index < vocabulary; ++index) {
        if (logits[index] > bestValue) {
            bestValue = logits[index];
            best = index;
        }
    }
    return best;
}

void softmaxRow(const float *logits, int vocabulary, std::vector<double> &probabilities) {
    double maximum = -INFINITY;
    for (int index = 0; index < vocabulary; ++index) {
        if (!std::isfinite(logits[index])) fail("nonfinite primitive logit at " + std::to_string(index));
        if (logits[index] > maximum) maximum = static_cast<double>(logits[index]);
    }
    probabilities.assign(static_cast<size_t>(vocabulary), 0.0);
    double total = 0.0;
    for (int index = 0; index < vocabulary; ++index) {
        const double value = std::exp(static_cast<double>(logits[index]) - maximum);
        probabilities[static_cast<size_t>(index)] = value;
        total += value;
    }
    if (!(total > 0.0) || !std::isfinite(total)) fail("softmax denominator is nonfinite or not positive");
    for (int index = 0; index < vocabulary; ++index) {
        probabilities[static_cast<size_t>(index)] /= total;
    }
}

bool isAbsenceToken(int32_t token) {
    for (int index = 0; index < kAbsenceTokenCount; ++index) {
        if (kAbsenceTokens[index] == token) return true;
    }
    return false;
}

// Sum of the absence-token probabilities at one row. Each id belongs to the absence contract, so
// an id outside the row, a duplicate entry or a non-probability total is a programming error and
// fails the call rather than silently reading as zero.
double absenceMass(const std::vector<double> &probabilities) {
    double mass = 0.0;
    for (int index = 0; index < kAbsenceTokenCount; ++index) {
        const int32_t token = kAbsenceTokens[index];
        if (token < 0 || static_cast<size_t>(token) >= probabilities.size()) {
            fail("absence token id is outside the vocabulary: " + std::to_string(token));
        }
        for (int earlier = 0; earlier < index; ++earlier) {
            if (kAbsenceTokens[earlier] == token) {
                fail("duplicate absence token id: " + std::to_string(token));
            }
        }
        mass += probabilities[static_cast<size_t>(token)];
    }
    if (!std::isfinite(mass) || mass < 0.0 || mass > 1.0 + kProbabilitySlack) {
        fail("absence mass is not a probability in [0, 1]: " + std::to_string(mass));
    }
    return mass;
}

// Probability a row puts outside the alternatives it labels: summed over the remaining vocabulary
// entries instead of subtracting labelled mass from a total of one, so a labelled id that was
// dropped, or a difference that rounds negative, cannot hide or invent unresolved mass. The
// labelled set is the absence tokens above, the two `structural` ids and the inclusive
// rangeFirst..rangeLast id range; pass -1 for an unused id and rangeFirst > rangeLast for an
// unused range.
double unlabelledRowMass(const std::vector<double> &probabilities, int32_t structuralFirst,
                         int32_t structuralSecond, int32_t rangeFirst, int32_t rangeLast) {
    double mass = 0.0;
    for (size_t token = 0; token < probabilities.size(); ++token) {
        const int32_t id = static_cast<int32_t>(token);
        if (id == structuralFirst || id == structuralSecond) continue;
        if (id >= rangeFirst && id <= rangeLast) continue;
        if (isAbsenceToken(id)) continue;
        mass += probabilities[token];
    }
    if (!std::isfinite(mass) || mass < 0.0 || mass > 1.0 + kProbabilitySlack) {
        fail("unlabelled row mass is not a probability in [0, 1]: " + std::to_string(mass));
    }
    return mass;
}

// Decoder mask logits -> alpha bytes at the source image size: sigmoid on the 1024 canvas, then
// the same bilinear upsample trainer/wevis uses for `_masks_from_logits`.
void alphaFromMaskLogits(const float *logits, int canvasWidth, int canvasHeight, int width,
                         int height, std::vector<uint8_t> &alpha) {
    const size_t count = static_cast<size_t>(canvasWidth) * static_cast<size_t>(canvasHeight);
    std::vector<float> probability(count);
    for (size_t index = 0; index < count; ++index) {
        if (!std::isfinite(logits[index])) fail("nonfinite decoder logit at " + std::to_string(index));
        probability[index] = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(logits[index]))));
    }
    std::vector<float> resized(static_cast<size_t>(width) * static_cast<size_t>(height));
    resampleBilinearFloat(probability.data(), canvasWidth, canvasHeight, resized.data(), width,
                          height);
    alpha.resize(resized.size());
    for (size_t index = 0; index < resized.size(); ++index) {
        alpha[index] = clip8(static_cast<double>(resized[index]) * 255.0);
    }
}

// A training capture publishes planes a training job consumes as targets, so a wrong element
// count or a non-finite value fails the call instead of being written out as a corrupt example.
// The scan is also a cancellation point on the multi-megabyte planes, so an abandoned capture
// stops before the next copy rather than after it.
void requireFinitePlane(const float *data, size_t count, const char *name,
                        const std::atomic<bool> *cancellation, const char *cancelStage) {
    constexpr size_t kPollInterval = size_t(1) << 20;
    for (size_t index = 0; index < count; ++index) {
        if (!std::isfinite(data[index])) {
            fail(std::string(name) + " has a non-finite value at index "
                 + std::to_string(index));
        }
        if ((index % kPollInterval) == 0 && cancellation != nullptr
            && cancellation->load(std::memory_order_relaxed)) {
            fail(std::string("cancelled: ") + cancelStage);
        }
    }
}

// Same scan for the cached BF16 patch words. A word with the all-ones exponent (NaN or infinity)
// fails the capture exactly as a non-finite FP32 plane does, and the scan is a cancellation point
// so an abandoned capture stops before the copy rather than after it.
void requireFiniteBf16Plane(const uint16_t *data, size_t count, const char *name,
                            const std::atomic<bool> *cancellation, const char *cancelStage) {
    constexpr size_t kPollInterval = size_t(1) << 20;
    for (size_t index = 0; index < count; ++index) {
        if ((data[index] & 0x7F80u) == 0x7F80u) {
            fail(std::string(name) + " has a non-finite BF16 word at index "
                 + std::to_string(index));
        }
        if ((index % kPollInterval) == 0 && cancellation != nullptr
            && cancellation->load(std::memory_order_relaxed)) {
            fail(std::string("cancelled: ") + cancelStage);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Cached image entry: everything a repeated prompt on the same image reuses.
// ---------------------------------------------------------------------------------------------
namespace wevis {

struct WeVisTensorSlice {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct WeVisImageCacheEntry {
    // Identity of everything the image-derived planes depend on: the model digest, the
    // preprocessing identity, the image digest and the pixel budget. Exactly one entry exists per
    // key, so the mask-decoder lookup is unambiguous.
    std::string key;
    // Exact system_and_vision_start token list this entry's prefix KV was built from. A prefix
    // built for another token list is never reused: the entry is dropped and rebuilt.
    std::string prefixIdentity;
    std::string imageSha256;
    int minPixels = 0;
    int maxPixels = 0;
    int sourceWidth = 0;
    int sourceHeight = 0;
    int targetWidth = 0;
    int targetHeight = 0;
    int gridHeight = 0;
    int gridWidth = 0;
    int mergedTokens = 0;
    int prefixTokens = 0;
    int prefixNextPosition = 0;
    uint64_t stamp = 0;
    std::vector<float> taps[4];   // [1024 * gridHeight * gridWidth] CHW, pre-merge
    std::vector<float> rgbCanvas; // [3 * 1024 * 1024] CHW in [0, 1]
    // The exact BF16 words packPatches produced for this entry and encodeVision consumed,
    // [gridHeight * gridWidth * kPatchVector]. Kept so a training capture publishes the encoder's
    // own input instead of re-packing pixels through a second path.
    std::vector<uint16_t> patchWords;
    NSMutableArray<id<MTLBuffer>> *keys = nil;   // 28 x [prefixTokens * 1024] BF16
    NSMutableArray<id<MTLBuffer>> *values = nil; // 28 x [prefixTokens * 1024] BF16
};

} // namespace wevis

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------
struct wevis::WeVisNativeRuntime::Impl {
    // -- device and kernels --------------------------------------------------------------
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    // Pipelines are built on first use from the loaded library, so a cold load compiles only the
    // kernels a request actually dispatches. Calls are serialized by the caller.
    id<MTLLibrary> library = nil;
    mutable std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    // -- weight archive ------------------------------------------------------------------
    int weightFd = -1;
    void *weightBase = nullptr;
    size_t weightSize = 0;
    size_t weightMappingSize = 0;
    id<MTLBuffer> weightBuffer = nil;
    std::unordered_map<std::string, WeVisTensorSlice> tensors;
    // Filled only by a bind that cannot use the shared archive buffer, so it stays logically
    // const while a bind records the staged copy.
    mutable std::unordered_map<std::string, id<MTLBuffer>> stagedTensors;
    std::string modelSha256;

    // -- mask decoder --------------------------------------------------------------------
    WeVisMaskDecoder decoder;
    std::string decoderSha256;
    bool digestsVerified = false;
    bool loaded = false;
    double loadMilliseconds = 0.0;

    // -- per-image cache -----------------------------------------------------------------
    std::vector<WeVisImageCacheEntry> imageCache;
    uint64_t cacheStamp = 0;

    // -- session KV scratch, grown as needed and reused by every call --------------------
    NSMutableArray<id<MTLBuffer>> *sessionKeys = nil;
    NSMutableArray<id<MTLBuffer>> *sessionValues = nil;
    int sessionCapacity = 0;
    // Identity (entry key + prefix token list) of the prefix rows the session currently holds in
    // [0, prefixTokens). Requests only write rows at or above prefixTokens, so the rows stay valid
    // until another prefix is built or loaded, or the session is reallocated. Empty when unknown.
    mutable std::string sessionPrefix;

    Impl() = default;
    ~Impl() { closeWeights(); }

    Impl(const Impl &) = delete;
    Impl &operator=(const Impl &) = delete;

    // ---------------------------------------------------------------------------------
    // Loading
    // ---------------------------------------------------------------------------------
    void closeWeights() {
        weightBuffer = nil;
        stagedTensors.clear();
        if (weightBase != nullptr) {
            munmap(weightBase, weightMappingSize);
            weightBase = nullptr;
        }
        if (weightFd >= 0) {
            close(weightFd);
            weightFd = -1;
        }
        weightSize = 0;
        weightMappingSize = 0;
        tensors.clear();
    }

    void openWeights(const std::string &path, bool verifyDigest) {
        closeWeights();
        throwIfCancelled("model weights open");
        weightFd = ::open(path.c_str(), O_RDONLY);
        if (weightFd < 0) fail(path + ": " + strerror(errno));
        struct stat status;
        if (fstat(weightFd, &status) != 0) fail(path + ": " + strerror(errno));
        if (status.st_size < 8) fail(path + ": archive is shorter than its length field");
        weightSize = static_cast<size_t>(status.st_size);
        const size_t pageSize = static_cast<size_t>(getpagesize());
        weightMappingSize = ceilDiv(static_cast<int64_t>(weightSize), static_cast<int64_t>(pageSize))
            * pageSize;
        throwIfCancelled("model weights mapping");
        weightBase = mmap(nullptr, weightMappingSize, PROT_READ, MAP_PRIVATE, weightFd, 0);
        if (weightBase == MAP_FAILED) {
            weightBase = nullptr;
            weightMappingSize = 0;
            fail(path + ": mmap failed: " + strerror(errno));
        }
        modelSha256 = sha256Hex(weightBase, weightSize, cancellation);
        if (verifyDigest && modelSha256 != kPinnedModelSha256) {
            fail(path + ": sha256 " + modelSha256 + " != required " + kPinnedModelSha256);
        }

        uint64_t headerLength = 0;
        memcpy(&headerLength, weightBase, sizeof(headerLength));
        if (headerLength == 0 || headerLength > weightSize - 8) {
            fail(path + ": safetensors header length is out of bounds");
        }
        @autoreleasepool {
            NSData *headerData = [NSData dataWithBytesNoCopy:(void *)((const uint8_t *)weightBase + 8)
                                                      length:(NSUInteger)headerLength
                                                freeWhenDone:NO];
            NSError *jsonError = nil;
            id header = [NSJSONSerialization JSONObjectWithData:headerData options:0 error:&jsonError];
            if (![header isKindOfClass:[NSDictionary class]] || [header count] == 0) {
                fail(path + ": safetensors header is not a non-empty object");
            }
            NSDictionary *root = (NSDictionary *)header;
            const uint64_t payloadBase = 8 + headerLength;
            const uint64_t payloadLength = weightSize - payloadBase;
            for (NSString *name in root) {
                if ([name isEqualToString:@"__metadata__"]) continue;
                NSDictionary *entry = root[name];
                if (![entry isKindOfClass:[NSDictionary class]]) {
                    fail(path + ": " + name.UTF8String + " header entry is not an object");
                }
                if (![(NSString *)entry[@"dtype"] isEqualToString:@"BF16"]) {
                    fail(path + ": " + name.UTF8String + " is not BF16");
                }
                NSArray *offsets = entry[@"data_offsets"];
                NSArray *shape = entry[@"shape"];
                if (![offsets isKindOfClass:[NSArray class]] || offsets.count != 2
                    || ![shape isKindOfClass:[NSArray class]]) {
                    fail(path + ": " + name.UTF8String + " lacks shape/data_offsets");
                }
                uint64_t elements = 1;
                for (NSNumber *dimension in shape) {
                    if (![dimension isKindOfClass:[NSNumber class]] || dimension.longLongValue < 0) {
                        fail(path + ": " + name.UTF8String + " has an invalid shape entry");
                    }
                    elements *= static_cast<uint64_t>(dimension.longLongValue);
                }
                const long long start = [offsets[0] longLongValue];
                const long long end = [offsets[1] longLongValue];
                if (start < 0 || end < start || static_cast<uint64_t>(end) > payloadLength) {
                    fail(path + ": " + name.UTF8String + " bytes lie outside the payload");
                }
                if (static_cast<uint64_t>(end - start) != elements * 2) {
                    fail(path + ": " + name.UTF8String + " payload is not BF16 elements");
                }
                WeVisTensorSlice slice;
                slice.offset = payloadBase + static_cast<uint64_t>(start);
                slice.bytes = static_cast<uint64_t>(end - start);
                tensors[name.UTF8String] = slice;
            }
        }
        if (tensors.size() != kPinnedTensorCount) {
            fail(path + ": archive holds " + std::to_string(tensors.size())
                 + " tensors, the released model has " + std::to_string(kPinnedTensorCount));
        }
        if (static_cast<NSUInteger>(weightMappingSize) > [device maxBufferLength]) {
            fail(path + ": " + std::to_string(weightMappingSize)
                 + " bytes exceed this device's maximum buffer length");
        }
        weightBuffer = [device newBufferWithBytesNoCopy:weightBase
                                                 length:weightMappingSize
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (weightBuffer == nil) {
            fail(path + ": the weight mapping cannot back a Metal buffer");
        }
    }

    const WeVisTensorSlice &tensor(const std::string &name, uint64_t expectedBytes) const {
        auto iterator = tensors.find(name);
        if (iterator == tensors.end()) fail("missing released tensor " + name);
        if (iterator->second.bytes != expectedBytes) {
            fail(name + ": payload holds " + std::to_string(iterator->second.bytes) + " bytes, "
                 + std::to_string(expectedBytes) + " expected");
        }
        return iterator->second;
    }

    void bindTensor(id<MTLComputeCommandEncoder> encoder, const std::string &name, NSUInteger index,
                    uint64_t expectedBytes) const {
        const WeVisTensorSlice &slice = tensor(name, expectedBytes);
        if (slice.offset % 16 == 0) {
            [encoder setBuffer:weightBuffer offset:(NSUInteger)slice.offset atIndex:index];
            return;
        }
        auto iterator = stagedTensors.find(name);
        if (iterator == stagedTensors.end()) {
            id<MTLBuffer> copy =
                [device newBufferWithBytes:(const void *)((const uint8_t *)weightBase + slice.offset)
                                    length:(NSUInteger)slice.bytes
                                   options:MTLResourceStorageModeShared];
            if (copy == nil) fail(name + ": cannot stage an aligned copy");
            iterator = stagedTensors.emplace(name, copy).first;
        }
        [encoder setBuffer:iterator->second offset:0 atIndex:index];
    }

    void openDevice(const std::string &metallibPath) {
        device = MTLCreateSystemDefaultDevice();
        if (device == nil) fail("no Metal device");
        queue = [device newCommandQueue];
        if (queue == nil) fail("no Metal command queue");
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@(metallibPath.c_str())];
        library = [device newLibraryWithURL:url error:&error];
        if (library == nil) {
            fail(metallibPath + ": "
                 + (error.localizedDescription != nil ? error.localizedDescription.UTF8String
                                                      : "metallib cannot be loaded"));
        }
        pipelines.clear();
    }

    id<MTLComputePipelineState> pipeline(const char *name) const {
        auto iterator = pipelines.find(name);
        if (iterator != pipelines.end()) return iterator->second;
        id<MTLFunction> function = [library newFunctionWithName:@(name)];
        if (function == nil) fail(std::string("metallib is missing kernel ") + name);
        NSError *error = nil;
        id<MTLComputePipelineState> built = [device newComputePipelineStateWithFunction:function error:&error];
        if (built == nil) {
            fail(std::string("pipeline ") + name + ": "
                 + (error.localizedDescription != nil ? error.localizedDescription.UTF8String : "unknown error"));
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

    // Grow-only scratch reused by every serialized call: a new image or request no longer pays
    // fresh page-faulting allocations. Every pooled buffer is fully written by the phase that
    // reads it, and no pooled buffer outlives the call that filled it.
    mutable std::unordered_map<std::string, id<MTLBuffer>> pool;
    id<MTLBuffer> pooled(const std::string &key, size_t bytes) const {
        if (bytes == 0) bytes = 16;
        auto found = pool.find(key);
        if (found != pool.end() && found->second.length >= bytes) return found->second;
        id<MTLBuffer> buffer = allocate(bytes);
        pool[key] = buffer;
        return buffer;
    }

    // ---------------------------------------------------------------------------------
    // Cancellation: the caller owns the flag and keeps it alive while it owns the runtime.
    // ---------------------------------------------------------------------------------
    const std::atomic<bool> *cancellation = nullptr;

    bool cancellationRequested() const {
        return cancellation != nullptr && cancellation->load(std::memory_order_relaxed);
    }

    void throwIfCancelled(const char *stage) const {
        if (cancellationRequested()) fail(std::string("cancelled: ") + stage);
    }

    // ---------------------------------------------------------------------------------
    // Command phases
    // ---------------------------------------------------------------------------------
    struct Phase {
        id<MTLCommandBuffer> commandBuffer = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
    };

    Phase begin() const {
        Phase phase;
        phase.commandBuffer = [queue commandBuffer];
        if (phase.commandBuffer == nil) fail("Metal command buffer creation failed");
        phase.encoder = [phase.commandBuffer computeCommandEncoder];
        if (phase.encoder == nil) fail("Metal compute encoder creation failed");
        return phase;
    }

    // Commits the phase and returns its GPU milliseconds.
    //
    // Cancellation is checked on both sides of the commit, and no GPU work is ever abandoned:
    // before the commit the encoded buffer is released uncommitted, so nothing is enqueued; after
    // the commit the buffer is always waited on to completion before the failure is raised.
    double finish(Phase &phase, const char *stage) const {
        [phase.encoder endEncoding];
        if (cancellationRequested()) {
            phase.encoder = nil;
            phase.commandBuffer = nil;
            fail(std::string("cancelled before GPU commit: ") + stage);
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
        if (cancellationRequested()) fail(std::string("cancelled after GPU completion: ") + stage);
        return end > start ? (end - start) * 1000.0 : 0.0;
    }

    // Ends and commits a phase without waiting. Cancellation before the commit releases it
    // uncommitted; a committed buffer must be passed to join().
    id<MTLCommandBuffer> commit(Phase &phase, const char *stage) const {
        [phase.encoder endEncoding];
        id<MTLCommandBuffer> commandBuffer = phase.commandBuffer;
        phase.encoder = nil;
        phase.commandBuffer = nil;
        if (cancellationRequested()) fail(std::string("cancelled before GPU commit: ") + stage);
        [commandBuffer commit];
        return commandBuffer;
    }

    // Waits for a committed buffer to complete and returns its GPU milliseconds.
    double join(id<MTLCommandBuffer> commandBuffer, const char *stage) const {
        [commandBuffer waitUntilCompleted];
        if (commandBuffer.error != nil) {
            fail(std::string("command buffer: ") + commandBuffer.error.localizedDescription.UTF8String);
        }
        const CFTimeInterval start = commandBuffer.GPUStartTime;
        const CFTimeInterval end = commandBuffer.GPUEndTime;
        if (cancellationRequested()) fail(std::string("cancelled after GPU completion: ") + stage);
        return end > start ? (end - start) * 1000.0 : 0.0;
    }

    // ---------------------------------------------------------------------------------
    // Dispatch helpers
    // ---------------------------------------------------------------------------------
    void launch(Phase &phase, const char *kernel, MTLSize groups, MTLSize threadsPerGroup) const {
        [phase.encoder setComputePipelineState:pipeline(kernel)];
        [phase.encoder dispatchThreadgroups:groups threadsPerThreadgroup:threadsPerGroup];
    }

    void launchThreads(Phase &phase, const char *kernel, MTLSize threads,
                       MTLSize threadsPerGroup) const {
        [phase.encoder setComputePipelineState:pipeline(kernel)];
        [phase.encoder dispatchThreads:threads threadsPerThreadgroup:threadsPerGroup];
    }

    static void bindConstant(id<MTLComputeCommandEncoder> encoder, const void *bytes, size_t length,
                             NSUInteger index) {
        [encoder setBytes:bytes length:length atIndex:index];
    }

    // rows > 1: imagineer_bf16_linear (32x256 threadgroup tiles).
    // rows == 1: wevis_bf16_gemv (four SIMD groups, one column each, inner <= 6144).
    void linear(Phase &phase, const std::string &weight, id<MTLBuffer> input, id<MTLBuffer> output,
                uint32_t rows, uint32_t columns, uint32_t inner) const {
        LinearParameters parameters{rows, columns, inner, 0};
        [phase.encoder setBuffer:input offset:0 atIndex:0];
        bindTensor(phase.encoder, weight, 1, static_cast<uint64_t>(columns) * inner * 2);
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        if (rows == 1 && inner <= 6144) {
            launch(phase, "wevis_bf16_gemv", MTLSizeMake((columns + 3) / 4, 1, 1),
                   MTLSizeMake(128, 1, 1));
            return;
        }
        if (inner % 32 == 0) {
            launch(phase, "wevis_bf16_linear_wide",
                   MTLSizeMake((columns + 127) / 128, (rows + 63) / 64, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        launch(phase, "imagineer_bf16_linear",
               MTLSizeMake((columns + 31) / 32, (rows + 255) / 256, 1), MTLSizeMake(256, 1, 1));
    }

    void linearWithBias(Phase &phase, const std::string &weight, const std::string &bias,
                        id<MTLBuffer> input, id<MTLBuffer> output, uint32_t rows, uint32_t columns,
                        uint32_t inner) const {
        linear(phase, weight, input, output, rows, columns, inner);
        addBias(phase, bias, output, rows, columns);
    }

    void addBias(Phase &phase, const std::string &bias, id<MTLBuffer> inout, uint32_t rows,
                 uint32_t columns) const {
        LinearParameters parameters{rows, columns, 0, 0};
        [phase.encoder setBuffer:inout offset:0 atIndex:0];
        bindTensor(phase.encoder, bias, 1, static_cast<uint64_t>(columns) * 2);
        [phase.encoder setBuffer:inout offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launchThreads(phase, "imagineer_text_add_bias_bf16", MTLSizeMake(columns, rows, 1),
                      MTLSizeMake(32, 8, 1));
    }

    // RMSNorm over `rows` rows of `columns`; `inputRowOffset` normalises a contiguous span that
    // starts inside a larger activation buffer.
    void rmsNorm(Phase &phase, const std::string &weight, id<MTLBuffer> input, uint32_t inputRowOffset,
                 id<MTLBuffer> output, uint32_t rows, uint32_t columns, float epsilon) const {
        LinearParameters parameters{rows, columns, 0, 0};
        [phase.encoder setBuffer:input
                          offset:(NSUInteger)inputRowOffset * columns * 2
                         atIndex:0];
        bindTensor(phase.encoder, weight, 1, static_cast<uint64_t>(columns) * 2);
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        bindConstant(phase.encoder, &epsilon, sizeof(epsilon), 4);
        launch(phase, "imagineer_text_rms_bf16", MTLSizeMake((rows + 7) / 8, 1, 1),
               MTLSizeMake(256, 1, 1));
    }

    void affineLayerNorm(Phase &phase, const std::string &weight, const std::string &bias,
                         id<MTLBuffer> input, id<MTLBuffer> output, uint32_t rows, uint32_t columns,
                         float epsilon) const {
        LinearParameters parameters{rows, columns, 0, 0};
        [phase.encoder setBuffer:input offset:0 atIndex:0];
        bindTensor(phase.encoder, weight, 1, static_cast<uint64_t>(columns) * 2);
        bindTensor(phase.encoder, bias, 2, static_cast<uint64_t>(columns) * 2);
        [phase.encoder setBuffer:output offset:0 atIndex:3];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 4);
        bindConstant(phase.encoder, &epsilon, sizeof(epsilon), 5);
        launch(phase, "imagineer_text_affine_layer_norm_bf16", MTLSizeMake((rows + 7) / 8, 1, 1),
               MTLSizeMake(256, 1, 1));
    }

    void elementwise(Phase &phase, const char *kernel, id<MTLBuffer> input, id<MTLBuffer> output,
                     uint32_t count) const {
        [phase.encoder setBuffer:input offset:0 atIndex:0];
        [phase.encoder setBuffer:output offset:0 atIndex:1];
        bindConstant(phase.encoder, &count, sizeof(count), 2);
        launchThreads(phase, kernel, MTLSizeMake(count, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void add(Phase &phase, id<MTLBuffer> left, id<MTLBuffer> right, id<MTLBuffer> output,
             uint32_t count) const {
        [phase.encoder setBuffer:left offset:0 atIndex:0];
        [phase.encoder setBuffer:right offset:0 atIndex:1];
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &count, sizeof(count), 3);
        launchThreads(phase, "imagineer_add_bf16", MTLSizeMake(count, 1, 1),
                      MTLSizeMake(256, 1, 1));
    }

    void siluGate(Phase &phase, id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> output,
                  uint32_t count) const {
        [phase.encoder setBuffer:gate offset:0 atIndex:0];
        [phase.encoder setBuffer:up offset:0 atIndex:1];
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &count, sizeof(count), 3);
        launchThreads(phase, "imagineer_text_silu_gate_bf16", MTLSizeMake(count, 1, 1),
                      MTLSizeMake(256, 1, 1));
    }

    void geluTanh(Phase &phase, id<MTLBuffer> input, id<MTLBuffer> output, uint32_t count) const {
        elementwise(phase, "wevis_gelu_tanh_bf16", input, output, count);
    }

    void geluErf(Phase &phase, id<MTLBuffer> input, id<MTLBuffer> output, uint32_t count) const {
        elementwise(phase, "imagineer_vision_merger_gelu_erf_bf16", input, output, count);
    }

    void embedding(Phase &phase, id<MTLBuffer> tokens, id<MTLBuffer> output, uint32_t rows) const {
        LinearParameters parameters{rows, static_cast<uint32_t>(kLanguageHidden),
                                    static_cast<uint32_t>(kVocabulary), 0};
        [phase.encoder setBuffer:tokens offset:0 atIndex:0];
        bindTensor(phase.encoder, kNameEmbedding, 1,
                   static_cast<uint64_t>(kVocabulary) * kLanguageHidden * 2);
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launchThreads(phase, "wevis_embedding_lookup_bf16",
                      MTLSizeMake(kLanguageHidden, rows, 1), MTLSizeMake(32, 8, 1));
    }

    void scatterText(Phase &phase, const char *kernel, id<MTLBuffer> text, id<MTLBuffer> source,
                     id<MTLBuffer> tokenIndices, uint32_t tokens, uint32_t sequenceLength) const {
        NativeTextScatterParameters parameters{tokens, static_cast<uint32_t>(kLanguageHidden),
                                               sequenceLength, 0};
        [phase.encoder setBuffer:text offset:0 atIndex:0];
        [phase.encoder setBuffer:source offset:0 atIndex:1];
        [phase.encoder setBuffer:tokenIndices offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launchThreads(phase, kernel, MTLSizeMake(kLanguageHidden, tokens, 1),
                      MTLSizeMake(32, 8, 1));
    }

    // Interleaved M-RoPE: 20 (T, H, W) triples then four T-only pairs over head_dim 128.
    void ropeMrope(Phase &phase, id<MTLBuffer> input, id<MTLBuffer> output, uint32_t rows,
                   uint32_t heads, id<MTLBuffer> positions) const {
        TextMropeParameters parameters{rows, heads, static_cast<uint32_t>(kLanguageHeadDimension), 0};
        [phase.encoder setBuffer:input offset:0 atIndex:0];
        [phase.encoder setBuffer:output offset:0 atIndex:1];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 2);
        bindConstant(phase.encoder, &kRopeTheta, sizeof(kRopeTheta), 3);
        [phase.encoder setBuffer:positions offset:0 atIndex:4];
        launchThreads(phase, "imagineer_rope_mrope_interleaved_bf16",
                      MTLSizeMake(kLanguageHeadDimension / 2, heads, rows),
                      MTLSizeMake(32, 1, 1));
    }

    void storeKeyValue(Phase &phase, id<MTLBuffer> key, id<MTLBuffer> value,
                       id<MTLBuffer> keyCache, id<MTLBuffer> valueCache, uint32_t rows,
                       uint32_t startRow) const {
        LinearParameters parameters{rows, static_cast<uint32_t>(kKeyValueWidth), startRow, 0};
        [phase.encoder setBuffer:key offset:0 atIndex:0];
        [phase.encoder setBuffer:value offset:0 atIndex:1];
        [phase.encoder setBuffer:keyCache offset:0 atIndex:2];
        [phase.encoder setBuffer:valueCache offset:0 atIndex:3];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 4);
        launchThreads(phase, "imagineer_store_kv_bf16", MTLSizeMake(kKeyValueWidth, rows, 1),
                      MTLSizeMake(32, 8, 1));
    }

    void causalAttention(Phase &phase, id<MTLBuffer> query, id<MTLBuffer> keyCache,
                         id<MTLBuffer> valueCache, id<MTLBuffer> output, uint32_t queryRows,
                         uint32_t keyCount, uint32_t queryOffset) const {
        CausalAttentionParameters parameters{queryRows,
                                             keyCount,
                                             static_cast<uint32_t>(kLanguageHeads),
                                             static_cast<uint32_t>(kKeyValueHeads),
                                             static_cast<uint32_t>(kLanguageHeadDimension),
                                             queryOffset,
                                             kLanguageScoreScale,
                                             1};
        [phase.encoder setBuffer:query offset:0 atIndex:0];
        [phase.encoder setBuffer:keyCache offset:0 atIndex:1];
        [phase.encoder setBuffer:valueCache offset:0 atIndex:2];
        [phase.encoder setBuffer:output offset:0 atIndex:3];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 4);
        launch(phase, "imagineer_causal_gqa_attention_bf16",
               MTLSizeMake(queryRows, kLanguageHeads, 1), MTLSizeMake(32, 1, 1));
    }

    // Prefill rows (prefix and prompt suffix): MPP flash attention over the same query and cache
    // layouts and the same causal rule as causalAttention. Decode passes keep causalAttention,
    // whose per-row arithmetic does not depend on how many rows a pass holds.
    void prefillAttention(Phase &phase, id<MTLBuffer> query, id<MTLBuffer> keyCache,
                          id<MTLBuffer> valueCache, id<MTLBuffer> output, uint32_t queryRows,
                          uint32_t keyCount, uint32_t queryOffset) const {
        const WeVisCausalPrefillParameters parameters{queryRows, keyCount, queryOffset, kLanguageScoreScale};
        [phase.encoder setBuffer:query offset:0 atIndex:0];
        [phase.encoder setBuffer:keyCache offset:0 atIndex:1];
        [phase.encoder setBuffer:valueCache offset:0 atIndex:2];
        [phase.encoder setBuffer:output offset:0 atIndex:3];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 4);
        launch(phase, "wevis_causal_gqa_attention_mpp_bf16",
               MTLSizeMake((queryRows + 127) / 128, kLanguageHeads, 1), MTLSizeMake(256, 1, 1));
    }

    // Candidate-lattice rows: every row sees the shared prefix [0, sharedKeyCount) and exactly the
    // suffix rows set in its own ancestor mask. Split over 64-key chunks like decode attention;
    // a chunk with no visible key for a row contributes nothing.
    void treeAttention(Phase &phase, id<MTLBuffer> query, id<MTLBuffer> keyCache,
                       id<MTLBuffer> valueCache, id<MTLBuffer> output, uint32_t queryRows,
                       uint32_t keyCount, uint32_t sharedKeyCount, id<MTLBuffer> rowMask,
                       uint32_t maskWords) const {
        const uint32_t chunks = (keyCount + kDecodeAttentionChunk - 1) / kDecodeAttentionChunk;
        const WeVisDecodeAttentionParameters parameters{queryRows, sharedKeyCount, chunks,
                                                        kLanguageScoreScale, keyCount, maskWords, 0, 0};
        id<MTLBuffer> partial = pooled("tree.partial", static_cast<size_t>(queryRows) * kLanguageHeads
                                                           * chunks * kLanguageHeadDimension * 4);
        id<MTLBuffer> stats = pooled("tree.stats", static_cast<size_t>(queryRows) * kLanguageHeads * chunks * 8);
        [phase.encoder setBuffer:query offset:0 atIndex:0];
        [phase.encoder setBuffer:keyCache offset:0 atIndex:1];
        [phase.encoder setBuffer:valueCache offset:0 atIndex:2];
        [phase.encoder setBuffer:partial offset:0 atIndex:3];
        [phase.encoder setBuffer:stats offset:0 atIndex:4];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 5);
        [phase.encoder setBuffer:rowMask offset:0 atIndex:6];
        launch(phase, "wevis_decode_attention_partial_bf16", MTLSizeMake(queryRows, kLanguageHeads, chunks),
               MTLSizeMake(32, 1, 1));
        [phase.encoder setBuffer:partial offset:0 atIndex:0];
        [phase.encoder setBuffer:stats offset:0 atIndex:1];
        [phase.encoder setBuffer:output offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launch(phase, "wevis_decode_attention_merge_bf16", MTLSizeMake(queryRows, kLanguageHeads, 1),
               MTLSizeMake(32, 1, 1));
    }

    // FP32 logits for `rows` activation rows starting at `rowOffset`. Up to kMaxDecodeRows rows
    // stream the 625 MB head once through the decode GEMV; larger blocks use the MPP GEMM.
    void lmHead(Phase &phase, id<MTLBuffer> activation, id<MTLBuffer> logits, uint32_t rows,
                uint32_t rowOffset) const {
        const NSUInteger activationOffset =
            static_cast<NSUInteger>(rowOffset) * kLanguageHidden * 2;
        if (rows <= static_cast<uint32_t>(kMaxDecodeRows)) {
            gemv(phase, 3, activation, activationOffset, rows, kVocabulary, kLanguageHidden,
                 {kNameLmHead}, logits, nil, nil, kVocabulary, 0, 0);
            return;
        }
        LinearParameters parameters{rows, static_cast<uint32_t>(kVocabulary),
                                    static_cast<uint32_t>(kLanguageHidden), 0};
        [phase.encoder setBuffer:activation offset:activationOffset atIndex:0];
        bindTensor(phase.encoder, kNameLmHead, 1,
                   static_cast<uint64_t>(kVocabulary) * kLanguageHidden * 2);
        [phase.encoder setBuffer:logits offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launch(phase, "wevis_bf16_linear_wide_f32",
               MTLSizeMake((kVocabulary + 127) / 128, (rows + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    }

    // Decode GEMV over `rows` <= kMaxDecodeRows activation rows (see wevis_gemv_rows in
    // wevis_kernels.metal). mode 0 stores bf16 into up to three column segments, 1 adds into
    // `out0` in place, 2 is the fused gate/up SiLU (weights[0] gate, weights[1] up), 3 stores FP32.
    void gemv(Phase &phase, int mode, id<MTLBuffer> activation, NSUInteger activationOffset,
              uint32_t rows, uint32_t columns, uint32_t inner,
              std::initializer_list<std::string> weights, id<MTLBuffer> out0, id<MTLBuffer> out1,
              id<MTLBuffer> out2, uint32_t stride0, uint32_t stride1, uint32_t stride2,
              uint32_t split1 = 0, uint32_t split2 = 0) const {
        if (rows == 0 || rows > static_cast<uint32_t>(kMaxDecodeRows)) fail("decode GEMV row count out of range");
        if (inner % 256 != 0) fail("decode GEMV needs inner % 256 == 0");
        static const char *const kNames[4][3] = {
            {"wevis_gemv_store_r1", "wevis_gemv_store_r2", "wevis_gemv_store_r4"},
            {"wevis_gemv_residual_r1", "wevis_gemv_residual_r2", "wevis_gemv_residual_r4"},
            {"wevis_gemv_gateup_r1", "wevis_gemv_gateup_r2", "wevis_gemv_gateup_r4"},
            {"wevis_gemv_f32_r1", "wevis_gemv_f32_r2", "wevis_gemv_f32_r4"}};
        static const uint32_t kColumnsPerGroup[3] = {8, 4, 2};
        static const uint32_t kRowsPerGroup[3] = {1, 2, 4};
        // One to four rows use their own variant; more rows run as groups of four. Every variant
        // holds the same per-element arithmetic, so the choice never changes a value.
        const int variant = rows <= 1 ? 0 : rows <= 2 ? 1 : 2;
        const uint32_t rowGroups = (rows + kRowsPerGroup[variant] - 1) / kRowsPerGroup[variant];
        uint32_t perGroup = kColumnsPerGroup[variant];
        const char *name = kNames[mode][variant];
        // One-row passes: at most 2048 or 4096 columns get narrower column groups, so the
        // projection spreads over at least 1024 threadgroups instead of 256 or 512.
        static const char *const kNarrow[4][2] = {
            {"wevis_gemv_store_r1c2", "wevis_gemv_store_r1c4"},
            {"wevis_gemv_residual_r1c2", "wevis_gemv_residual_r1c4"},
            {"wevis_gemv_gateup_r1c2", "wevis_gemv_gateup_r1c4"},
            {"wevis_gemv_f32_r1c2", "wevis_gemv_f32_r1c4"}};
        if (variant == 0 && columns <= 4096) {
            const int narrow = columns <= 2048 ? 0 : 1;
            name = kNarrow[mode][narrow];
            perGroup = narrow == 0 ? 2 : 4;
        }
        if (mode == 2) perGroup = perGroup > 1 ? perGroup / 2 : 1;
        const uint32_t segmentColumns[3] = {split1 != 0 ? split1 : columns,
                                            split2 != 0 ? split2 - split1 : 0,
                                            split2 != 0 ? columns - split2 : 0};
        WeVisGemvParameters parameters{rows, columns, inner,
                                       split1 != 0 ? split1 : columns, split2 != 0 ? split2 : columns,
                                       stride0, stride1, stride2, rowGroups};
        [phase.encoder setBuffer:activation offset:activationOffset atIndex:0];
        int index = 0;
        for (const std::string &name : weights) {
            const uint32_t weightRows = mode == 2 ? columns : segmentColumns[index];
            bindTensor(phase.encoder, name, 1 + index, static_cast<uint64_t>(weightRows) * inner * 2);
            ++index;
        }
        for (; index < 3; ++index) {
            // Unused weight slots still need a bound buffer; they are never dereferenced.
            [phase.encoder setBuffer:weightBuffer offset:0 atIndex:1 + index];
        }
        [phase.encoder setBuffer:out0 offset:0 atIndex:4];
        [phase.encoder setBuffer:(out1 != nil ? out1 : out0) offset:0 atIndex:5];
        [phase.encoder setBuffer:(out2 != nil ? out2 : out0) offset:0 atIndex:6];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 7);
        launch(phase, name,
               MTLSizeMake(rowGroups * ((columns + perGroup - 1) / perGroup), 1, 1), MTLSizeMake(128, 1, 1));
    }

    // ---------------------------------------------------------------------------------
    // Decode passes: persistent buffers and one command buffer per pass of <= 16 rows.
    // ---------------------------------------------------------------------------------
    struct DecodeBuffers {
        id<MTLBuffer> tokens = nil;    // uint32 [16]
        id<MTLBuffer> positions = nil; // uint32 [16 * 3]
        id<MTLBuffer> hidden = nil;    // bf16 [16, 2048], residual stream (pre-final-norm after a pass)
        id<MTLBuffer> norm = nil;      // bf16 [16, 2048]
        id<MTLBuffer> query = nil;     // bf16 [16, 2048]
        id<MTLBuffer> key = nil;       // bf16 [16, 1024]
        id<MTLBuffer> value = nil;     // bf16 [16, 1024]
        id<MTLBuffer> queryRope = nil; // bf16 [16, 2048]
        id<MTLBuffer> attention = nil; // bf16 [16, 2048]
        id<MTLBuffer> gated = nil;     // bf16 [16, 6144]
        id<MTLBuffer> logits = nil;    // f32 [16, vocabulary]
        id<MTLBuffer> excluded = nil;  // uint32 vocabulary bits
        id<MTLBuffer> gatherIds = nil; // uint32 [kMaxGatherIds]
        id<MTLBuffer> gathered = nil;  // f32 [16, kMaxGatherIds]
        id<MTLBuffer> selected = nil;  // WeVisSelectResult [16]
        id<MTLBuffer> attentionPartial = nil; // f32 [16, 16, kDecodeAttentionChunks, 128]
        id<MTLBuffer> attentionStats = nil;   // float2 [16, 16, kDecodeAttentionChunks]
    };
    DecodeBuffers dec;

    void prepareDecodeBuffers() {
        if (dec.tokens != nil) return;
        const size_t rows = kMaxDecodeRows;
        dec.tokens = allocate(rows * 4);
        dec.positions = allocate(rows * 3 * 4);
        dec.hidden = allocate(rows * kLanguageHidden * 2);
        dec.norm = allocate(rows * kLanguageHidden * 2);
        dec.query = allocate(rows * kLanguageHidden * 2);
        dec.key = allocate(rows * kKeyValueWidth * 2);
        dec.value = allocate(rows * kKeyValueWidth * 2);
        dec.queryRope = allocate(rows * kLanguageHidden * 2);
        dec.attention = allocate(rows * kLanguageHidden * 2);
        dec.gated = allocate(rows * kLanguageIntermediate * 2);
        dec.logits = allocate(rows * static_cast<size_t>(kVocabulary) * 4);
        dec.excluded = allocate(static_cast<size_t>((kVocabulary + 31) / 32) * 4);
        dec.gatherIds = allocate(static_cast<size_t>(kMaxGatherIds) * 4);
        dec.gathered = allocate(rows * static_cast<size_t>(kMaxGatherIds) * 4);
        dec.selected = allocate(rows * sizeof(WeVisSelectResult));
        dec.attentionPartial = allocate(rows * kLanguageHeads * kDecodeAttentionChunks * kLanguageHeadDimension * 4);
        dec.attentionStats = allocate(rows * kLanguageHeads * kDecodeAttentionChunks * 8);
    }

    // Split-K decode attention (wevis_decode_attention_partial_bf16 + _merge_bf16).
    void decodeAttention(Phase &phase, uint32_t rows, uint32_t startRow, int layer) const {
        const WeVisDecodeAttentionParameters parameters{rows, startRow,
                                                        static_cast<uint32_t>(kDecodeAttentionChunks),
                                                        kLanguageScoreScale, 0, 0, 0, 0};
        const uint32_t usedChunks = (startRow + rows + kDecodeAttentionChunk - 1) / kDecodeAttentionChunk;
        if (usedChunks > static_cast<uint32_t>(kDecodeAttentionChunks)) fail("decode attention exceeds its key capacity");
        [phase.encoder setBuffer:dec.queryRope offset:0 atIndex:0];
        [phase.encoder setBuffer:sessionKeys[layer] offset:0 atIndex:1];
        [phase.encoder setBuffer:sessionValues[layer] offset:0 atIndex:2];
        [phase.encoder setBuffer:dec.attentionPartial offset:0 atIndex:3];
        [phase.encoder setBuffer:dec.attentionStats offset:0 atIndex:4];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 5);
        [phase.encoder setBuffer:dec.attentionStats offset:0 atIndex:6]; // tree mask unused
        launch(phase, "wevis_decode_attention_partial_bf16", MTLSizeMake(rows, kLanguageHeads, usedChunks),
               MTLSizeMake(32, 1, 1));
        [phase.encoder setBuffer:dec.attentionPartial offset:0 atIndex:0];
        [phase.encoder setBuffer:dec.attentionStats offset:0 atIndex:1];
        [phase.encoder setBuffer:dec.attention offset:0 atIndex:2];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 3);
        launch(phase, "wevis_decode_attention_merge_bf16", MTLSizeMake(rows, kLanguageHeads, 1),
               MTLSizeMake(32, 1, 1));
    }

    // Embedding, 28 layers, final norm, head and greedy-selection support for `rows` tokens that
    // land at KV rows [startRow, startRow + rows). The caller has written dec.tokens,
    // dec.positions, dec.excluded and dec.gatherIds; every per-row operation is independent of
    // `rows`, so a row's logits equal a one-row pass at the same position.
    void encodeDecodeRows(Phase &phase, uint32_t rows, uint32_t startRow, uint32_t gatherCount) const {
        embedding(phase, dec.tokens, dec.hidden, rows);
        for (int layer = 0; layer < kLanguageLayers; ++layer) {
            const std::string root = "model.language_model.layers." + std::to_string(layer) + ".";
            rmsNorm(phase, root + "input_layernorm.weight", dec.hidden, 0, dec.norm, rows,
                    kLanguageHidden, kRmsEpsilon);
            gemv(phase, 0, dec.norm, 0, rows, kLanguageHidden + 2 * kKeyValueWidth, kLanguageHidden,
                 {root + "self_attn.q_proj.weight", root + "self_attn.k_proj.weight",
                  root + "self_attn.v_proj.weight"},
                 dec.query, dec.key, dec.value, kLanguageHidden, kKeyValueWidth, kKeyValueWidth,
                 kLanguageHidden, kLanguageHidden + kKeyValueWidth);
            {
                const WeVisQKPrepareParameters parameters{rows, startRow,
                                                          static_cast<uint32_t>(kLanguageHeadDimension),
                                                          kRmsEpsilon};
                [phase.encoder setBuffer:dec.query offset:0 atIndex:0];
                [phase.encoder setBuffer:dec.key offset:0 atIndex:1];
                [phase.encoder setBuffer:dec.value offset:0 atIndex:2];
                bindTensor(phase.encoder, root + "self_attn.q_norm.weight", 3, kLanguageHeadDimension * 2);
                bindTensor(phase.encoder, root + "self_attn.k_norm.weight", 4, kLanguageHeadDimension * 2);
                [phase.encoder setBuffer:dec.queryRope offset:0 atIndex:5];
                [phase.encoder setBuffer:sessionKeys[layer] offset:0 atIndex:6];
                [phase.encoder setBuffer:sessionValues[layer] offset:0 atIndex:7];
                [phase.encoder setBuffer:dec.positions offset:0 atIndex:8];
                bindConstant(phase.encoder, &parameters, sizeof(parameters), 9);
                bindConstant(phase.encoder, &kRopeTheta, sizeof(kRopeTheta), 10);
                launch(phase, "wevis_qk_norm_rope_store_bf16", MTLSizeMake(rows, 24, 1),
                       MTLSizeMake(32, 1, 1));
            }
            decodeAttention(phase, rows, startRow, layer);
            gemv(phase, 1, dec.attention, 0, rows, kLanguageHidden, kLanguageHidden,
                 {root + "self_attn.o_proj.weight"}, dec.hidden, nil, nil, kLanguageHidden, 0, 0);
            rmsNorm(phase, root + "post_attention_layernorm.weight", dec.hidden, 0, dec.norm, rows,
                    kLanguageHidden, kRmsEpsilon);
            gemv(phase, 2, dec.norm, 0, rows, kLanguageIntermediate, kLanguageHidden,
                 {root + "mlp.gate_proj.weight", root + "mlp.up_proj.weight"}, dec.gated, nil, nil,
                 kLanguageIntermediate, 0, 0);
            gemv(phase, 1, dec.gated, 0, rows, kLanguageHidden, kLanguageIntermediate,
                 {root + "mlp.down_proj.weight"}, dec.hidden, nil, nil, kLanguageHidden, 0, 0);
        }
        rmsNorm(phase, kNameLanguageNorm, dec.hidden, 0, dec.norm, rows, kLanguageHidden, kRmsEpsilon);
        lmHead(phase, dec.norm, dec.logits, rows, 0);
        encodeSelect(phase, rows, gatherCount);
    }

    void encodeSelect(Phase &phase, uint32_t rows, uint32_t gatherCount) const {
        const WeVisSelectParameters parameters{rows, static_cast<uint32_t>(kVocabulary), gatherCount, 0};
        [phase.encoder setBuffer:dec.logits offset:0 atIndex:0];
        [phase.encoder setBuffer:dec.excluded offset:0 atIndex:1];
        [phase.encoder setBuffer:dec.gatherIds offset:0 atIndex:2];
        [phase.encoder setBuffer:dec.selected offset:0 atIndex:3];
        [phase.encoder setBuffer:dec.gathered offset:0 atIndex:4];
        bindConstant(phase.encoder, &parameters, sizeof(parameters), 5);
        launch(phase, "wevis_select_rows_f32", MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1));
    }

    // ---------------------------------------------------------------------------------
    // Vision tower
    // ---------------------------------------------------------------------------------
    struct LayerScratch {
        id<MTLBuffer> a = nil;
        id<MTLBuffer> b = nil;
        id<MTLBuffer> norm = nil;
        id<MTLBuffer> query = nil;
        id<MTLBuffer> key = nil;
        id<MTLBuffer> value = nil;
        id<MTLBuffer> queryNorm = nil;
        id<MTLBuffer> keyNorm = nil;
        id<MTLBuffer> queryRope = nil;
        id<MTLBuffer> keyRope = nil;
        id<MTLBuffer> attention = nil;
        id<MTLBuffer> projected = nil;
        id<MTLBuffer> gate = nil;
        id<MTLBuffer> up = nil;
        id<MTLBuffer> gated = nil;
    };

    LayerScratch allocateLayerScratch(uint32_t rows) const {
        const size_t hidden = static_cast<size_t>(rows) * kLanguageHidden * 2;
        const size_t keyValue = static_cast<size_t>(rows) * kKeyValueWidth * 2;
        const size_t intermediate = static_cast<size_t>(rows) * kLanguageIntermediate * 2;
        LayerScratch scratch;
        scratch.a = pooled("layer.a", hidden);
        scratch.b = pooled("layer.b", hidden);
        scratch.norm = pooled("layer.norm", hidden);
        scratch.query = pooled("layer.query", hidden);
        scratch.key = pooled("layer.key", keyValue);
        scratch.value = pooled("layer.value", keyValue);
        scratch.queryNorm = pooled("layer.queryNorm", hidden);
        scratch.keyNorm = pooled("layer.keyNorm", keyValue);
        scratch.queryRope = pooled("layer.queryRope", hidden);
        scratch.keyRope = pooled("layer.keyRope", keyValue);
        scratch.attention = pooled("layer.attention", hidden);
        scratch.projected = pooled("layer.projected", hidden);
        scratch.gate = pooled("layer.gate", intermediate);
        scratch.up = pooled("layer.up", intermediate);
        scratch.gated = pooled("layer.gated", intermediate);
        return scratch;
    }

    // Runs all 28 layers for `rows` query rows whose keys land at [start, start + rows).
    // `deepstack` holds the three pre-merged vision features that enter the residual after
    // layers 0, 1 and 2 at the image pad rows; it is empty for suffix and decode rows, whose
    // sequence holds no image pads.
    // `treeMask` (with its word count) selects the masked per-row attention used by the candidate
    // lattice instead of the causal range: keys [0, start) are the shared prefix and stay visible
    // to every row. The layer body is otherwise identical, so both paths hold the same numerics.
    id<MTLBuffer> runLayers(Phase &phase, LayerScratch &scratch, id<MTLBuffer> hidden, uint32_t rows,
                            uint32_t start, uint32_t keyCount, id<MTLBuffer> positions,
                            id<MTLBuffer> imageRows, uint32_t imageTokenCount,
                            NSArray<id<MTLBuffer>> *deepstack, id<MTLBuffer> treeMask = nil,
                            uint32_t treeMaskWords = 0) const {
        id<MTLBuffer> current = hidden;
        id<MTLBuffer> alternate = (hidden == scratch.a) ? scratch.b : scratch.a;
        for (int layer = 0; layer < kLanguageLayers; ++layer) {
            const std::string root =
                "model.language_model.layers." + std::to_string(layer) + ".";
            rmsNorm(phase, root + "input_layernorm.weight", current, 0, scratch.norm, rows,
                    kLanguageHidden, kRmsEpsilon);
            linear(phase, root + "self_attn.q_proj.weight", scratch.norm, scratch.query, rows,
                   kLanguageHidden, kLanguageHidden);
            linear(phase, root + "self_attn.k_proj.weight", scratch.norm, scratch.key, rows,
                   kKeyValueWidth, kLanguageHidden);
            linear(phase, root + "self_attn.v_proj.weight", scratch.norm, scratch.value, rows,
                   kKeyValueWidth, kLanguageHidden);
            rmsNorm(phase, root + "self_attn.q_norm.weight", scratch.query, 0, scratch.queryNorm,
                    rows * kLanguageHeads, kLanguageHeadDimension, kRmsEpsilon);
            rmsNorm(phase, root + "self_attn.k_norm.weight", scratch.key, 0, scratch.keyNorm,
                    rows * kKeyValueHeads, kLanguageHeadDimension, kRmsEpsilon);
            ropeMrope(phase, scratch.queryNorm, scratch.queryRope, rows, kLanguageHeads, positions);
            ropeMrope(phase, scratch.keyNorm, scratch.keyRope, rows, kKeyValueHeads, positions);
            storeKeyValue(phase, scratch.keyRope, scratch.value, sessionKeys[layer],
                          sessionValues[layer], rows, start);
            if (treeMask != nil) {
                treeAttention(phase, scratch.queryRope, sessionKeys[layer], sessionValues[layer],
                              scratch.attention, rows, keyCount, start, treeMask, treeMaskWords);
            } else {
                prefillAttention(phase, scratch.queryRope, sessionKeys[layer], sessionValues[layer],
                                 scratch.attention, rows, keyCount, start);
            }
            linear(phase, root + "self_attn.o_proj.weight", scratch.attention, scratch.projected,
                   rows, kLanguageHidden, kLanguageHidden);
            add(phase, current, scratch.projected, alternate, rows * kLanguageHidden);
            std::swap(current, alternate);
            rmsNorm(phase, root + "post_attention_layernorm.weight", current, 0, scratch.norm,
                    rows, kLanguageHidden, kRmsEpsilon);
            linear(phase, root + "mlp.gate_proj.weight", scratch.norm, scratch.gate, rows,
                   kLanguageIntermediate, kLanguageHidden);
            linear(phase, root + "mlp.up_proj.weight", scratch.norm, scratch.up, rows,
                   kLanguageIntermediate, kLanguageHidden);
            siluGate(phase, scratch.gate, scratch.up, scratch.gated, rows * kLanguageIntermediate);
            linear(phase, root + "mlp.down_proj.weight", scratch.gated, scratch.projected, rows,
                   kLanguageHidden, kLanguageIntermediate);
            add(phase, current, scratch.projected, alternate, rows * kLanguageHidden);
            std::swap(current, alternate);
            if (deepstack != nil && layer < static_cast<int>(deepstack.count)) {
                scatterText(phase, "imagineer_text_scatter_add_bf16", current,
                            deepstack[static_cast<NSUInteger>(layer)], imageRows, imageTokenCount,
                            rows);
            }
        }
        return current;
    }

    struct VisionConditioning {
        id<MTLBuffer> merged = nil;                     // [mergedTokens, 2048] BF16
        NSMutableArray<id<MTLBuffer>> *deepstack = nil; // three [mergedTokens, 2048] BF16
        std::vector<float> taps[4];                     // CHW FP32 pre-merge taps
        double gpuMilliseconds = 0.0;
        id<MTLCommandBuffer> commandBuffer = nil;       // committed, joined by completeVision
        id<MTLBuffer> tapBuffers[4] = {nil, nil, nil, nil};
        uint32_t patchCount = 0;
    };

    VisionConditioning encodeVision(const std::vector<uint16_t> &patches, int gridHeight,
                                    int gridWidth) {
        const uint32_t patchCount = static_cast<uint32_t>(gridHeight) * gridWidth;
        const uint32_t mergedTokens = patchCount / (kMergeSize * kMergeSize);
        if (patchCount == 0 || patchCount % (kMergeSize * kMergeSize) != 0) {
            fail("vision grid is not divisible by the 2x2 merge");
        }
        VisionConditioning result;
        result.deepstack = [NSMutableArray array];

        TextVisionParameters visionParameters{patchCount,
                                              1,
                                              patchCount,
                                              kVisionHidden,
                                              kVisionHeads,
                                              kVisionHeadDimension,
                                              mergedTokens,
                                              0};

        @autoreleasepool {
            id<MTLBuffer> patchInput =
                [device newBufferWithBytes:patches.data()
                                    length:(NSUInteger)(patches.size() * sizeof(uint16_t))
                                   options:MTLResourceStorageModeShared];
            if (patchInput == nil) fail("vision patch buffer allocation failed");
            std::vector<uint32_t> cornerIndices;
            std::vector<float> cornerWeights;
            visionPositionCorners(gridHeight, gridWidth, cornerIndices, cornerWeights);
            id<MTLBuffer> cornerIndexBuffer =
                [device newBufferWithBytes:cornerIndices.data()
                                    length:(NSUInteger)(cornerIndices.size() * sizeof(uint32_t))
                                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> cornerWeightBuffer =
                [device newBufferWithBytes:cornerWeights.data()
                                    length:(NSUInteger)(cornerWeights.size() * sizeof(float))
                                   options:MTLResourceStorageModeShared];
            if (cornerIndexBuffer == nil || cornerWeightBuffer == nil) {
                fail("vision position buffers could not be created");
            }
            std::vector<uint32_t> hPositions(patchCount, 0);
            std::vector<uint32_t> wPositions(patchCount, 0);
            const int blocksWide = gridWidth / kMergeSize;
            for (int blockY = 0; blockY < gridHeight / kMergeSize; ++blockY) {
                for (int blockX = 0; blockX < blocksWide; ++blockX) {
                    for (int localY = 0; localY < kMergeSize; ++localY) {
                        for (int localX = 0; localX < kMergeSize; ++localX) {
                            const size_t index = ((static_cast<size_t>(blockY) * blocksWide + blockX)
                                                  * kMergeSize + localY)
                                    * kMergeSize
                                + localX;
                            hPositions[index] = static_cast<uint32_t>(blockY * kMergeSize + localY);
                            wPositions[index] = static_cast<uint32_t>(blockX * kMergeSize + localX);
                        }
                    }
                }
            }
            id<MTLBuffer> hBuffer =
                [device newBufferWithBytes:hPositions.data()
                                    length:(NSUInteger)(hPositions.size() * sizeof(uint32_t))
                                   options:MTLResourceStorageModeShared];
            id<MTLBuffer> wBuffer =
                [device newBufferWithBytes:wPositions.data()
                                    length:(NSUInteger)(wPositions.size() * sizeof(uint32_t))
                                   options:MTLResourceStorageModeShared];
            if (hBuffer == nil || wBuffer == nil) {
                fail("vision rotary buffers could not be created");
            }

            const size_t patchHiddenBytes = static_cast<size_t>(patchCount) * kVisionHidden * 2;
            const size_t patchIntermediateBytes =
                static_cast<size_t>(patchCount) * kVisionIntermediate * 2;
            const size_t mergedBytes = static_cast<size_t>(mergedTokens) * kLanguageHidden * 2;
            id<MTLBuffer> streamA = pooled("vision.streamA", patchHiddenBytes);
            id<MTLBuffer> streamB = pooled("vision.streamB", patchHiddenBytes);
            id<MTLBuffer> normalized = pooled("vision.normalized", patchHiddenBytes);
            id<MTLBuffer> qkv = pooled("vision.qkv", patchHiddenBytes * 3);
            id<MTLBuffer> query = pooled("vision.query", patchHiddenBytes);
            id<MTLBuffer> key = pooled("vision.key", patchHiddenBytes);
            id<MTLBuffer> value = pooled("vision.value", patchHiddenBytes);
            id<MTLBuffer> attention = pooled("vision.attention", patchHiddenBytes);
            id<MTLBuffer> projected = pooled("vision.projected", patchHiddenBytes);
            id<MTLBuffer> mlp = pooled("vision.mlp", patchIntermediateBytes);
            id<MTLBuffer> activated = pooled("vision.activated", patchIntermediateBytes);
            id<MTLBuffer> mergeNorm = pooled("vision.mergeNorm", patchHiddenBytes); // [mergedTokens, 4096]
            id<MTLBuffer> mergeActivated = pooled("vision.mergeActivated", patchHiddenBytes);
            id<MTLBuffer> tapBuffers[4] = {nil, nil, nil, nil};
            for (int tap = 0; tap < 4; ++tap) {
                tapBuffers[tap] =
                    pooled("vision.tap" + std::to_string(tap), static_cast<size_t>(kVisionHidden) * patchCount * sizeof(float));
            }

            throwIfCancelled("before vision tower");
            Phase phase = begin();
            linear(phase, kNamePatchWeight, patchInput, streamA, patchCount, kVisionHidden,
                   kPatchVector);
            addBias(phase, kNamePatchBias, streamA, patchCount, kVisionHidden);
            {
                [phase.encoder setBuffer:streamA offset:0 atIndex:0];
                bindTensor(phase.encoder, kNamePositionTable, 1,
                           static_cast<uint64_t>(kPositionTableSide) * kPositionTableSide
                               * kVisionHidden * 2);
                [phase.encoder setBuffer:cornerIndexBuffer offset:0 atIndex:2];
                [phase.encoder setBuffer:cornerWeightBuffer offset:0 atIndex:3];
                [phase.encoder setBuffer:streamA offset:0 atIndex:4];
                bindConstant(phase.encoder, &visionParameters, sizeof(visionParameters), 5);
                launchThreads(phase, "imagineer_text_vision_add_position_bf16",
                              MTLSizeMake(kVisionHidden, patchCount, 1), MTLSizeMake(32, 8, 1));
            }

            id<MTLBuffer> current = streamA;
            id<MTLBuffer> alternate = streamB;
            const uint32_t patchHiddenCount = patchCount * kVisionHidden;
            const uint32_t patchIntermediateCount = patchCount * kVisionIntermediate;
            int deepstackIndex = 0;
            for (int block = 0; block < kVisionDepth; ++block) {
                const std::string root = "model.visual.blocks." + std::to_string(block) + ".";
                affineLayerNorm(phase, root + "norm1.weight", root + "norm1.bias", current,
                                normalized, patchCount, kVisionHidden, kLayerNormEpsilon);
                linear(phase, root + "attn.qkv.weight", normalized, qkv, patchCount,
                       3 * kVisionHidden, kVisionHidden);
                {
                    [phase.encoder setBuffer:qkv offset:0 atIndex:0];
                    bindTensor(phase.encoder, root + "attn.qkv.bias", 1,
                               static_cast<uint64_t>(3) * kVisionHidden * 2);
                    [phase.encoder setBuffer:hBuffer offset:0 atIndex:2];
                    [phase.encoder setBuffer:wBuffer offset:0 atIndex:3];
                    [phase.encoder setBuffer:query offset:0 atIndex:4];
                    [phase.encoder setBuffer:key offset:0 atIndex:5];
                    [phase.encoder setBuffer:value offset:0 atIndex:6];
                    bindConstant(phase.encoder, &visionParameters, sizeof(visionParameters), 7);
                    launchThreads(phase, "imagineer_text_vision_qkv_rope_bf16",
                                  MTLSizeMake(patchHiddenCount, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    // One image per tower call: all patches attend to all patches.
                    const WeVisVisionAttentionParameters attentionParameters{patchCount, 0.125f, 0, 0};
                    [phase.encoder setBuffer:query offset:0 atIndex:0];
                    [phase.encoder setBuffer:key offset:0 atIndex:1];
                    [phase.encoder setBuffer:value offset:0 atIndex:2];
                    [phase.encoder setBuffer:attention offset:0 atIndex:3];
                    bindConstant(phase.encoder, &attentionParameters, sizeof(attentionParameters), 4);
                    launch(phase, "wevis_vision_attention_mpp_bf16",
                           MTLSizeMake((patchCount + 127) / 128, kVisionHeads, 1),
                           MTLSizeMake(256, 1, 1));
                }
                linearWithBias(phase, root + "attn.proj.weight", root + "attn.proj.bias", attention,
                               projected, patchCount, kVisionHidden, kVisionHidden);
                add(phase, current, projected, alternate, patchHiddenCount);
                std::swap(current, alternate);
                affineLayerNorm(phase, root + "norm2.weight", root + "norm2.bias", current,
                                normalized, patchCount, kVisionHidden, kLayerNormEpsilon);
                linearWithBias(phase, root + "mlp.linear_fc1.weight", root + "mlp.linear_fc1.bias",
                               normalized, mlp, patchCount, kVisionIntermediate, kVisionHidden);
                geluTanh(phase, mlp, activated, patchIntermediateCount);
                linearWithBias(phase, root + "mlp.linear_fc2.weight", root + "mlp.linear_fc2.bias",
                               activated, projected, patchCount, kVisionHidden,
                               kVisionIntermediate);
                add(phase, current, projected, alternate, patchHiddenCount);
                std::swap(current, alternate);

                for (int tap = 0; tap < 4; ++tap) {
                    if (kTapBlocks[tap] != block) continue;
                    WeVisUnshuffleTapParameters tapParameters{static_cast<uint32_t>(gridHeight),
                                                              static_cast<uint32_t>(gridWidth),
                                                              kVisionHidden, 0};
                    [phase.encoder setBuffer:current offset:0 atIndex:0];
                    [phase.encoder setBuffer:tapBuffers[tap] offset:0 atIndex:1];
                    bindConstant(phase.encoder, &tapParameters, sizeof(tapParameters), 2);
                    launchThreads(phase, "wevis_unshuffle_premerge_tap_f32",
                                  MTLSizeMake(kVisionHidden, patchCount, 1),
                                  MTLSizeMake(16, 16, 1));
                }
                if (deepstackIndex < 3 && block == kDeepstackBlocks[deepstackIndex]) {
                    const std::string merger =
                        std::string(kNameDeepstackMerger) + "." + std::to_string(deepstackIndex);
                    id<MTLBuffer> output =
                        pooled("vision.deepstack" + std::to_string(deepstackIndex), mergedBytes);
                    // postShuffleNorm: LayerNorm over 4 * 1024 applied to the merged rows.
                    affineLayerNorm(phase, merger + ".norm.weight", merger + ".norm.bias", current,
                                    mergeNorm, mergedTokens, 4 * kVisionHidden, kLayerNormEpsilon);
                    linearWithBias(phase, merger + ".linear_fc1.weight",
                                   merger + ".linear_fc1.bias", mergeNorm, mergeActivated,
                                   mergedTokens, 4 * kVisionHidden, 4 * kVisionHidden);
                    geluErf(phase, mergeActivated, mergeActivated,
                            mergedTokens * 4 * kVisionHidden);
                    linearWithBias(phase, merger + ".linear_fc2.weight",
                                   merger + ".linear_fc2.bias", mergeActivated, output, mergedTokens,
                                   kLanguageHidden, 4 * kVisionHidden);
                    [result.deepstack addObject:output];
                    ++deepstackIndex;
                }
            }
            if (deepstackIndex != 3) {
                fail("vision tower did not reach all three deepstack mergers");
            }
            // Final merger: not post-shuffle, so the LayerNorm runs over 1024 on the patch rows
            // and 2x2 block-local pairs are then memory-identical to [mergedTokens, 4096].
            result.merged = pooled("vision.merged", mergedBytes);
            affineLayerNorm(phase, std::string(kNameFinalMerger) + ".norm.weight",
                            std::string(kNameFinalMerger) + ".norm.bias", current, mergeNorm,
                            patchCount, kVisionHidden, kLayerNormEpsilon);
            linearWithBias(phase, std::string(kNameFinalMerger) + ".linear_fc1.weight",
                           std::string(kNameFinalMerger) + ".linear_fc1.bias", mergeNorm,
                           mergeActivated, mergedTokens, 4 * kVisionHidden, 4 * kVisionHidden);
            geluErf(phase, mergeActivated, mergeActivated, mergedTokens * 4 * kVisionHidden);
            linearWithBias(phase, std::string(kNameFinalMerger) + ".linear_fc2.weight",
                           std::string(kNameFinalMerger) + ".linear_fc2.bias", mergeActivated,
                           result.merged, mergedTokens, kLanguageHidden, 4 * kVisionHidden);
            // Committed without a wait: the prefix command buffer is encoded and committed behind
            // it on the same queue, and completeVision() joins it.
            result.commandBuffer = commit(phase, "vision tower");
            for (int tap = 0; tap < 4; ++tap) result.tapBuffers[tap] = tapBuffers[tap];
            result.patchCount = patchCount;
        }
        return result;
    }

    // Joins a committed vision tower and copies its taps out. Always waits, so a vision command
    // buffer is never abandoned, including when the prefix that follows it failed.
    void completeVision(VisionConditioning &vision) const {
        if (vision.commandBuffer == nil) return;
        vision.gpuMilliseconds = join(vision.commandBuffer, "vision tower");
        vision.commandBuffer = nil;
        for (int tap = 0; tap < 4; ++tap) {
            const size_t count = static_cast<size_t>(kVisionHidden) * vision.patchCount;
            vision.taps[tap].resize(count);
            memcpy(vision.taps[tap].data(), vision.tapBuffers[tap].contents, count * sizeof(float));
        }
    }

    // ---------------------------------------------------------------------------------
    // Session KV scratch and prefix transfer
    // ---------------------------------------------------------------------------------
    void prepareSession(int capacity) {
        if (capacity < 1) capacity = 1;
        if (sessionKeys != nil && sessionCapacity >= capacity) return;
        sessionPrefix.clear();
        sessionKeys = [NSMutableArray array];
        sessionValues = [NSMutableArray array];
        for (int layer = 0; layer < kLanguageLayers; ++layer) {
            [sessionKeys addObject:allocate(static_cast<size_t>(capacity) * kKeyValueWidth * 2)];
            [sessionValues addObject:allocate(static_cast<size_t>(capacity) * kKeyValueWidth * 2)];
        }
        sessionCapacity = capacity;
    }

    struct BlitPhase {
        id<MTLCommandBuffer> commandBuffer = nil;
        id<MTLBlitCommandEncoder> encoder = nil;
    };

    BlitPhase beginBlit() const {
        BlitPhase phase;
        phase.commandBuffer = [queue commandBuffer];
        if (phase.commandBuffer == nil) fail("Metal command buffer creation failed");
        phase.encoder = [phase.commandBuffer blitCommandEncoder];
        if (phase.encoder == nil) fail("Metal blit encoder creation failed");
        return phase;
    }

    void finishBlit(BlitPhase &phase) const {
        [phase.encoder endEncoding];
        if (cancellationRequested()) {
            phase.encoder = nil;
            phase.commandBuffer = nil;
            fail("cancelled before GPU commit: prefix KV transfer");
        }
        [phase.commandBuffer commit];
        [phase.commandBuffer waitUntilCompleted];
        if (phase.commandBuffer.error != nil) {
            fail(std::string("blit command buffer: ")
                 + phase.commandBuffer.error.localizedDescription.UTF8String);
        }
        phase.encoder = nil;
        phase.commandBuffer = nil;
        if (cancellationRequested()) {
            fail("cancelled after GPU completion: prefix KV transfer");
        }
    }

    // Copies the prefix rows out of the session cache into the entry's own buffers, and back.
    void storePrefixIntoEntry(const WeVisImageCacheEntry &entry) const {
        const NSUInteger bytes =
            static_cast<NSUInteger>(entry.prefixTokens) * kKeyValueWidth * 2;
        BlitPhase phase = beginBlit();
        for (NSUInteger layer = 0; layer < (NSUInteger)kLanguageLayers; ++layer) {
            [phase.encoder copyFromBuffer:sessionKeys[layer]
                             sourceOffset:0
                                 toBuffer:entry.keys[layer]
                        destinationOffset:0
                                     size:bytes];
            [phase.encoder copyFromBuffer:sessionValues[layer]
                             sourceOffset:0
                                 toBuffer:entry.values[layer]
                        destinationOffset:0
                                     size:bytes];
        }
        finishBlit(phase);
    }

    void loadPrefixFromEntry(const WeVisImageCacheEntry &entry) const {
        const std::string identity = entry.key + "#" + entry.prefixIdentity;
        if (sessionPrefix == identity) return;
        sessionPrefix.clear();
        const NSUInteger bytes =
            static_cast<NSUInteger>(entry.prefixTokens) * kKeyValueWidth * 2;
        BlitPhase phase = beginBlit();
        for (NSUInteger layer = 0; layer < (NSUInteger)kLanguageLayers; ++layer) {
            [phase.encoder copyFromBuffer:entry.keys[layer]
                             sourceOffset:0
                                 toBuffer:sessionKeys[layer]
                        destinationOffset:0
                                     size:bytes];
            [phase.encoder copyFromBuffer:entry.values[layer]
                             sourceOffset:0
                                 toBuffer:sessionValues[layer]
                        destinationOffset:0
                                     size:bytes];
        }
        finishBlit(phase);
        sessionPrefix = identity;
    }

    // ---------------------------------------------------------------------------------
    // Prefix prefill: system tokens, image pads (replaced by the merged vision vectors),
    // <|vision_end|>, writing the KV rows a later suffix reuses.
    // ---------------------------------------------------------------------------------
    double buildPrefix(WeVisImageCacheEntry &entry,
                       const std::vector<int32_t> &systemAndVisionStartTokens,
                       VisionConditioning &vision) {
        const int textTokens = static_cast<int>(systemAndVisionStartTokens.size());
        const int mergedHeight = entry.gridHeight / kMergeSize;
        const int mergedWidth = entry.gridWidth / kMergeSize;
        const int mergedTokens = entry.mergedTokens;
        entry.prefixTokens = textTokens + mergedTokens + 1;
        throwIfCancelled("before prefix prefill");

        id<MTLBuffer> tokenBuffer = allocate(static_cast<size_t>(entry.prefixTokens) * 4);
        uint32_t *tokens = static_cast<uint32_t *>(tokenBuffer.contents);
        for (int index = 0; index < textTokens; ++index) {
            tokens[index] = static_cast<uint32_t>(systemAndVisionStartTokens[index]);
        }
        for (int index = 0; index < mergedTokens; ++index) {
            tokens[textTokens + index] = static_cast<uint32_t>(kImagePadToken);
        }
        tokens[entry.prefixTokens - 1] = static_cast<uint32_t>(kVisionEndToken);

        std::vector<uint32_t> positions;
        prefixPositions(textTokens, mergedHeight, mergedWidth, positions,
                        entry.prefixNextPosition);
        id<MTLBuffer> positionBuffer =
            [device newBufferWithBytes:positions.data()
                                length:(NSUInteger)(positions.size() * sizeof(uint32_t))
                               options:MTLResourceStorageModeShared];
        if (positionBuffer == nil) fail("prefix position buffer allocation failed");

        id<MTLBuffer> imageRowBuffer = allocate(static_cast<size_t>(mergedTokens) * 4);
        uint32_t *imageRows = static_cast<uint32_t *>(imageRowBuffer.contents);
        for (int index = 0; index < mergedTokens; ++index) {
            imageRows[index] = static_cast<uint32_t>(textTokens + index);
        }

        LayerScratch scratch = allocateLayerScratch(static_cast<uint32_t>(entry.prefixTokens));
        entry.keys = [NSMutableArray array];
        entry.values = [NSMutableArray array];
        for (int layer = 0; layer < kLanguageLayers; ++layer) {
            [entry.keys addObject:allocate(static_cast<size_t>(entry.prefixTokens) * kKeyValueWidth
                                           * 2)];
            [entry.values addObject:allocate(static_cast<size_t>(entry.prefixTokens)
                                             * kKeyValueWidth * 2)];
        }
        // Headroom beyond the prefix lets the request that follows reuse the prefix rows already
        // in the session instead of reallocating the session and copying them back.
        prepareSession(entry.prefixTokens + kSessionHeadroomRows);

        id<MTLCommandBuffer> prefixBuffer = nil;
        try {
            Phase phase = begin();
            embedding(phase, tokenBuffer, scratch.a, static_cast<uint32_t>(entry.prefixTokens));
            scatterText(phase, "imagineer_text_scatter_replace_bf16", scratch.a, vision.merged,
                        imageRowBuffer, static_cast<uint32_t>(mergedTokens),
                        static_cast<uint32_t>(entry.prefixTokens));
            runLayers(phase, scratch, scratch.a, static_cast<uint32_t>(entry.prefixTokens), 0,
                      static_cast<uint32_t>(entry.prefixTokens), positionBuffer, imageRowBuffer,
                      static_cast<uint32_t>(mergedTokens), vision.deepstack);
            // The entry's own copy of the prefix rows is encoded behind the prefill in the same
            // command buffer; a cancelled or failed buffer leaves no usable KV because the
            // caller records the token-list identity only after this returns.
            [phase.encoder endEncoding];
            phase.encoder = nil;
            id<MTLBlitCommandEncoder> blit = [phase.commandBuffer blitCommandEncoder];
            if (blit == nil) fail("Metal blit encoder creation failed");
            const NSUInteger bytes = static_cast<NSUInteger>(entry.prefixTokens) * kKeyValueWidth * 2;
            for (NSUInteger layer = 0; layer < (NSUInteger)kLanguageLayers; ++layer) {
                [blit copyFromBuffer:sessionKeys[layer] sourceOffset:0 toBuffer:entry.keys[layer]
                   destinationOffset:0 size:bytes];
                [blit copyFromBuffer:sessionValues[layer] sourceOffset:0 toBuffer:entry.values[layer]
                   destinationOffset:0 size:bytes];
            }
            [blit endEncoding];
            prefixBuffer = phase.commandBuffer;
            phase.commandBuffer = nil;
            if (cancellationRequested()) {
                prefixBuffer = nil;
                fail("cancelled before GPU commit: prefix prefill");
            }
            [prefixBuffer commit];
            const double gpuMilliseconds = join(prefixBuffer, "prefix prefill");
            prefixBuffer = nil;
            completeVision(vision);
            return gpuMilliseconds;
        } catch (...) {
            // Never abandon committed GPU work: join both buffers before the failure leaves.
            if (prefixBuffer != nil && prefixBuffer.status >= MTLCommandBufferStatusCommitted) {
                [prefixBuffer waitUntilCompleted];
            }
            if (vision.commandBuffer != nil) {
                [vision.commandBuffer waitUntilCompleted];
                vision.commandBuffer = nil;
            }
            throw;
        }
    }

    // ---------------------------------------------------------------------------------
    // Image acquisition: digest, decode, smart_resize, patching, vision encode, prefix
    // ---------------------------------------------------------------------------------
    void fillStats(ImagePrefixStats &stats, const WeVisImageCacheEntry &entry, bool visionHit,
                   bool prefixHit, double decodeImageMilliseconds, double visionMilliseconds,
                   double prefixMilliseconds) const {
        stats.image_sha256 = entry.imageSha256;
        stats.src_width = entry.sourceWidth;
        stats.src_height = entry.sourceHeight;
        stats.target_width = entry.targetWidth;
        stats.target_height = entry.targetHeight;
        stats.grid_h = entry.gridHeight;
        stats.grid_w = entry.gridWidth;
        stats.merged_tokens = entry.mergedTokens;
        stats.min_pixels = entry.minPixels;
        stats.max_pixels = entry.maxPixels;
        stats.vision_cache_hit = visionHit;
        stats.prefix_kv_cache_hit = prefixHit;
        stats.decode_image_ms = decodeImageMilliseconds;
        stats.vision_encode_ms = visionMilliseconds;
        stats.prefix_prefill_ms = prefixMilliseconds;
    }

    // Identity of everything the cached image planes depend on. One runtime holds one immutable
    // model, so the model digest is a constant here, but it is part of the key because the planes
    // are only valid for those weights.
    std::string imageIdentity(const std::string &digest, int minPixels, int maxPixels) const {
        return modelSha256 + "|" + kPreprocessingIdentity + "|" + digest + "|"
            + std::to_string(minPixels) + "|" + std::to_string(maxPixels);
    }

    // Exact token list the prefix KV was built from, spelled out rather than hashed so a mismatch
    // is diagnosable.
    static std::string prefixTokenIdentity(
        const std::vector<int32_t> &systemAndVisionStartTokens) {
        std::string identity = "system+vision_start:";
        identity += std::to_string(systemAndVisionStartTokens.size());
        for (int32_t token : systemAndVisionStartTokens) {
            identity += ",";
            identity += std::to_string(token);
        }
        return identity;
    }

    WeVisImageCacheEntry &acquireImage(const uint8_t *imageBytes, size_t imageLength, int minPixels,
                                       int maxPixels,
                                       const std::vector<int32_t> &systemAndVisionStartTokens,
                                       ImagePrefixStats &stats) {
        const Clock::time_point start = Clock::now();
        const std::string digest = sha256Hex(imageBytes, imageLength, nullptr);
        const std::string key = imageIdentity(digest, minPixels, maxPixels);
        const std::string prefixIdentity = prefixTokenIdentity(systemAndVisionStartTokens);
        for (size_t index = 0; index < imageCache.size(); ++index) {
            WeVisImageCacheEntry &cached = imageCache[index];
            if (cached.key != key) continue;
            if (cached.prefixIdentity == prefixIdentity) {
                cached.stamp = ++cacheStamp;
                fillStats(stats, cached, true, true, 0.0, 0.0, 0.0);
                return cached;
            }
            // Same image, different prefix token list: the cached KV rows were built for the other
            // list and cannot serve this request. Dropping the entry keeps one entry per image
            // identity, which is what makes the mask-decoder lookup unambiguous.
            imageCache.erase(imageCache.begin() + static_cast<long>(index));
            break;
        }

        throwIfCancelled("before image prepare");
        Rgb8Image image;
        std::string decodeError;
        if (!decodeImage(imageBytes, imageLength, image, decodeError)) fail(decodeError);
        int targetHeight = 0;
        int targetWidth = 0;
        if (!smartResize(image.height, image.width, kMergeFactor, minPixels, maxPixels, targetHeight,
                         targetWidth, decodeError)) {
            fail(decodeError);
        }
        const int64_t imageRows = (static_cast<int64_t>(targetWidth) / kPatchSize)
            * (static_cast<int64_t>(targetHeight) / kPatchSize) / (kMergeSize * kMergeSize);
        if (imageRows + static_cast<int64_t>(systemAndVisionStartTokens.size()) + 1
            >= kAttentionKeyCapacity) {
            fail("image prefix exceeds native 8192-key attention capacity");
        }
        std::vector<uint8_t> resized(static_cast<size_t>(targetWidth) * targetHeight * 3);
        resampleRgbBicubic(image.pixels.data(), image.width, image.height, resized.data(),
                           targetWidth, targetHeight);
        const int gridHeight = targetHeight / kPatchSize;
        const int gridWidth = targetWidth / kPatchSize;
        std::vector<uint16_t> patches;
        packPatches(resized.data(), targetWidth, gridHeight, gridWidth, patches);
        // The cached patch words are the encoder's own input, so they are moved into the entry and
        // the encoder reads them from there. Nothing re-packs them later.
        const size_t patchCount = static_cast<size_t>(gridHeight) * static_cast<size_t>(gridWidth);
        if (patchCount > kMaxCapturePatches
            || patches.size() != patchCount * static_cast<size_t>(kPatchVector)) {
            fail("packed " + std::to_string(patches.size()) + " patch words for "
                 + std::to_string(patchCount) + " patches, expected "
                 + std::to_string(patchCount * static_cast<size_t>(kPatchVector)));
        }
        // The mask decoder's 1024 canvas is a pure CPU product of the decoded pixels. It is built
        // on another thread while the GPU runs the vision tower and prefix, and joined before the
        // entry is published. The resampler writes interleaved RGB8 rows; the mask decoder
        // consumes [3 * 1024 * 1024] FP32 in channel-height-width order (wevis_decoder.mm reads
        // channel c at image + c * 1024 * 1024), so the transpose happens there too.
        std::vector<float> rgbCanvas(static_cast<size_t>(3) * kCanvas * kCanvas);
        auto buildCanvas = [&image, &rgbCanvas]() {
            std::vector<uint8_t> canvas(static_cast<size_t>(kCanvas) * kCanvas * 3);
            resampleRgbBicubic(image.pixels.data(), image.width, image.height, canvas.data(), kCanvas,
                               kCanvas);
            for (int y = 0; y < kCanvas; ++y) {
                for (int x = 0; x < kCanvas; ++x) {
                    const size_t pixel = static_cast<size_t>(y) * kCanvas + static_cast<size_t>(x);
                    for (int channel = 0; channel < 3; ++channel) {
                        rgbCanvas[(static_cast<size_t>(channel) * kCanvas + static_cast<size_t>(y))
                                      * kCanvas
                                  + static_cast<size_t>(x)] =
                            static_cast<float>(canvas[pixel * 3 + static_cast<size_t>(channel)])
                            / 255.0f;
                    }
                }
            }
        };
        const double decodeMilliseconds = millisecondsSince(start);

        WeVisImageCacheEntry entry;
        entry.key = key;
        entry.imageSha256 = digest;
        entry.minPixels = minPixels;
        entry.maxPixels = maxPixels;
        entry.sourceWidth = image.width;
        entry.sourceHeight = image.height;
        entry.targetWidth = targetWidth;
        entry.targetHeight = targetHeight;
        entry.gridHeight = gridHeight;
        entry.gridWidth = gridWidth;
        entry.mergedTokens = gridHeight * gridWidth / (kMergeSize * kMergeSize);
        entry.patchWords = std::move(patches);

        std::thread canvasThread(buildCanvas);
        VisionConditioning vision;
        double prefixMilliseconds = 0.0;
        try {
            vision = encodeVision(entry.patchWords, gridHeight, gridWidth);
            prefixMilliseconds = buildPrefix(entry, systemAndVisionStartTokens, vision);
        } catch (...) {
            if (vision.commandBuffer != nil) [vision.commandBuffer waitUntilCompleted];
            sessionPrefix.clear();
            canvasThread.join();
            throw;
        }
        canvasThread.join();
        entry.rgbCanvas = std::move(rgbCanvas);
        for (int tap = 0; tap < 4; ++tap) entry.taps[tap] = std::move(vision.taps[tap]);
        // Recorded only once the prefix command buffer completed and its rows were copied out, so a
        // cancelled or failed build can never be reused.
        entry.prefixIdentity = prefixIdentity;
        entry.stamp = ++cacheStamp;
        // The session rows [0, prefixTokens) now hold exactly this entry's prefix.
        sessionPrefix = entry.key + "#" + prefixIdentity;

        if (imageCache.size() >= kImageCacheCapacity) {
            size_t oldest = 0;
            for (size_t index = 1; index < imageCache.size(); ++index) {
                if (imageCache[index].stamp < imageCache[oldest].stamp) oldest = index;
            }
            imageCache.erase(imageCache.begin() + static_cast<long>(oldest));
        }
        imageCache.push_back(std::move(entry));
        fillStats(stats, imageCache.back(), false, false, decodeMilliseconds,
                  vision.gpuMilliseconds, prefixMilliseconds);
        return imageCache.back();
    }

    // ---------------------------------------------------------------------------------
    // Language steps
    // ---------------------------------------------------------------------------------
    // A prompt suffix. It carries no <OBJ> capture: a <OBJ> written by the caller is a prompt
    // marker, not a state the mask decoder is allowed to consume.
    struct SuffixRun {
        id<MTLBuffer> hidden = nil;
        uint32_t rows = 0;
    };

    // Checked before any session allocation, so an oversized request never allocates a cache it
    // cannot use.
    void checkAttentionCapacity(const WeVisImageCacheEntry &entry, size_t rows) const {
        const size_t total = static_cast<size_t>(entry.prefixTokens) + rows;
        if (total > static_cast<size_t>(kAttentionKeyCapacity)) {
            fail("sequence of " + std::to_string(total)
                 + " rows exceeds the 8192-key causal attention capacity");
        }
    }

    void requireSessionCapacity(const WeVisImageCacheEntry &entry, size_t rows) const {
        const size_t total = static_cast<size_t>(entry.prefixTokens) + rows;
        if (total > static_cast<size_t>(sessionCapacity)) {
            fail("sequence of " + std::to_string(total) + " rows exceeds the session KV capacity of "
                 + std::to_string(sessionCapacity));
        }
    }

    SuffixRun prefillSuffix(Phase &phase, LayerScratch &scratch, const WeVisImageCacheEntry &entry,
                            const std::vector<int32_t> &tokens) const {
        const uint32_t rows = static_cast<uint32_t>(tokens.size());
        if (rows == 0) fail("suffix token list is empty");
        const uint32_t start = static_cast<uint32_t>(entry.prefixTokens);
        id<MTLBuffer> tokenBuffer = [device newBufferWithBytes:tokens.data()
                                                        length:(NSUInteger)(tokens.size() * 4)
                                                       options:MTLResourceStorageModeShared];
        if (tokenBuffer == nil) fail("suffix token buffer allocation failed");
        id<MTLBuffer> positionBuffer = allocate(static_cast<size_t>(rows) * 3 * 4);
        uint32_t *positions = static_cast<uint32_t *>(positionBuffer.contents);
        for (uint32_t index = 0; index < rows; ++index) {
            const uint32_t position =
                static_cast<uint32_t>(entry.prefixNextPosition + static_cast<int>(index));
            positions[index * 3] = position;
            positions[index * 3 + 1] = position;
            positions[index * 3 + 2] = position;
        }
        embedding(phase, tokenBuffer, scratch.a, rows);
        SuffixRun run;
        run.rows = rows;
        run.hidden = runLayers(phase, scratch, scratch.a, rows, start, start + rows, positionBuffer,
                               nil, 0, nil);
        return run;
    }

    // One forward over the candidate lattice: the `<ref>{label}</ref><box>` head rows followed by
    // the coordinate-token tree, all of them attending to the cached prefix and only to their own
    // ancestors. Every row is scored in this single pass; no head row and no other candidate's row
    // is ever recomputed for a different candidate.
    struct TreeRun {
        id<MTLBuffer> hidden = nil;
        uint32_t rows = 0;
        uint32_t headRows = 0;
        // [(rows - headRows + 1) * kVocabulary] FP32 raw logits, starting at the row that predicts
        // the first coordinate token (the last head row), so logits row 0 is that head row and
        // logits row 1 + t is tree row t.
        id<MTLBuffer> logits = nil;
        // [(rows - headRows + 1)] FP32 full-vocabulary log-softmax partition, one per projected
        // logits row, reduced on the GPU in the same command buffer (wevis_row_logsumexp_f32).
        // partition[row] = logsumexp(logits[row, 0 ... kVocabulary)).
        id<MTLBuffer> partition = nil;
        uint32_t projectedRows = 0;
    };

    TreeRun prefillTree(Phase &phase, LayerScratch &scratch, const WeVisImageCacheEntry &entry,
                        const std::vector<int32_t> &tokens, uint32_t headRows,
                        const std::vector<int32_t> &depths, id<MTLBuffer> rowMask,
                        uint32_t maskWords) const {
        const uint32_t rows = static_cast<uint32_t>(tokens.size());
        if (rows == 0) fail("candidate lattice token list is empty");
        if (headRows == 0 || headRows > rows) {
            fail("candidate lattice head row count is out of range");
        }
        if (depths.size() != static_cast<size_t>(rows - headRows)) {
            fail("candidate lattice depth list does not match its tree row count");
        }
        const uint32_t start = static_cast<uint32_t>(entry.prefixTokens);
        id<MTLBuffer> tokenBuffer = [device newBufferWithBytes:tokens.data()
                                                        length:(NSUInteger)(tokens.size() * 4)
                                                       options:MTLResourceStorageModeShared];
        if (tokenBuffer == nil) fail("candidate lattice token buffer allocation failed");
        id<MTLBuffer> positionBuffer = allocate(static_cast<size_t>(rows) * 3 * 4);
        uint32_t *positions = static_cast<uint32_t *>(positionBuffer.contents);
        for (uint32_t row = 0; row < rows; ++row) {
            // Position follows the path, not the row index: head row j occupies sequence position
            // prefixNextPosition + j, and a tree node at depth d occupies prefixNextPosition +
            // headRows + d. Siblings at one depth therefore share one position, which is what makes
            // the tree a single joint conditional instead of a flat, longer sequence.
            const uint32_t offset = row < headRows
                ? row
                : headRows + static_cast<uint32_t>(depths[row - headRows]);
            const uint32_t position = static_cast<uint32_t>(
                entry.prefixNextPosition + static_cast<int>(offset));
            positions[row * 3] = position;
            positions[row * 3 + 1] = position;
            positions[row * 3 + 2] = position;
        }
        embedding(phase, tokenBuffer, scratch.a, rows);
        TreeRun run;
        run.rows = rows;
        run.headRows = headRows;
        run.hidden = runLayers(phase, scratch, scratch.a, rows, start, start + rows, positionBuffer,
                               nil, 0, nil, rowMask, maskWords);
        // The tree rows predict the next coordinate token and the last head row predicts the first
        // one, so the projection starts at that head row and covers every tree row.
        const uint32_t projectedRows = rows - headRows + 1;
        run.projectedRows = projectedRows;
        id<MTLBuffer> normalized = allocate(static_cast<size_t>(rows) * kLanguageHidden * 2);
        id<MTLBuffer> logits =
            allocate(static_cast<size_t>(projectedRows) * kVocabulary * sizeof(float));
        rmsNorm(phase, kNameLanguageNorm, run.hidden, 0, normalized, rows, kLanguageHidden,
                kRmsEpsilon);
        lmHead(phase, normalized, logits, projectedRows, headRows - 1);
        // The full-vocabulary log-softmax partition of each projected row, reduced on the GPU in
        // this same command buffer: the host never scans a vocabulary row, and the reduction's GPU
        // time is part of the phase that finish() reports.
        id<MTLBuffer> partition = allocate(static_cast<size_t>(projectedRows) * sizeof(float));
        LinearParameters reduction{projectedRows, static_cast<uint32_t>(kVocabulary), 0, 0};
        [phase.encoder setBuffer:logits offset:0 atIndex:0];
        [phase.encoder setBuffer:partition offset:0 atIndex:1];
        bindConstant(phase.encoder, &reduction, sizeof(reduction), 2);
        constexpr NSUInteger reductionThreads = 256;
        id<MTLComputePipelineState> reductionPipeline = pipeline("wevis_row_logsumexp_f32");
        if (reductionPipeline.threadExecutionWidth != 32
            || reductionPipeline.maxTotalThreadsPerThreadgroup < reductionThreads) {
            fail("candidate logsumexp requires eight 32-lane SIMD groups per threadgroup");
        }
        [phase.encoder setComputePipelineState:reductionPipeline];
        [phase.encoder dispatchThreadgroups:MTLSizeMake(projectedRows, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(reductionThreads, 1, 1)];
        run.logits = logits;
        run.partition = partition;
        return run;
    }

    // `obj_states` receives one [2048] FP32 pre-final-RMSNorm row per consumed <OBJ>.
    // `rows` are rows of a decode step, i.e. tokens this engine generated itself and has just fed
    // back into the model. A <OBJ> in a caller-supplied prompt is a marker, not a capture point.
    void captureObjectRows(id<MTLBuffer> hidden, const std::vector<uint32_t> &rows,
                           std::vector<float> &objStates) const {
        const uint16_t *source = static_cast<const uint16_t *>(hidden.contents);
        for (uint32_t row : rows) {
            const size_t base = objStates.size();
            objStates.resize(base + kLanguageHidden);
            for (int column = 0; column < kLanguageHidden; ++column) {
                objStates[base + static_cast<size_t>(column)] =
                    floatFromBf16(source[static_cast<size_t>(row) * kLanguageHidden
                                         + static_cast<size_t>(column)]);
            }
        }
    }

    // Exact greedy selection over a full logits row without copying it. The GPU returns, per
    // row, the best raw logit among ids outside `union` (every id seen or drafted in this request)
    // and the raw logits of the union ids; the host applies the released repetition penalty to
    // the seen ids and finishes the comparison. Ties keep the lowest id, sampleGreedy's rule.
    struct GreedySelector {
        const Impl &impl;
        const SeenTokens &seen;
        float penalty;
        bool exemptCoordinates;
        std::vector<int32_t> ids;       // sorted union
        std::vector<int32_t> published; // the ids the last encoded selection gathers, in order
        uint32_t *bits;

        GreedySelector(const Impl &owner, const SeenTokens &seenTokens, float repetitionPenalty,
                       bool exempt)
            : impl(owner), seen(seenTokens), penalty(repetitionPenalty), exemptCoordinates(exempt) {
            bits = static_cast<uint32_t *>(impl.dec.excluded.contents);
            memset(bits, 0, static_cast<size_t>((kVocabulary + 31) / 32) * 4);
            for (int32_t token : seen.order) add(token);
        }

        void add(int32_t token) {
            if (token < 0 || token >= kVocabulary) fail("token id outside the vocabulary");
            uint32_t &word = bits[token >> 5];
            const uint32_t bit = 1u << (token & 31);
            if ((word & bit) != 0u) return;
            word |= bit;
            ids.insert(std::upper_bound(ids.begin(), ids.end(), token), token);
            if (ids.size() > static_cast<size_t>(kMaxGatherIds)) fail("too many distinct request tokens");
        }

        uint32_t publish() {
            published = ids;
            uint32_t *out = static_cast<uint32_t *>(impl.dec.gatherIds.contents);
            for (size_t index = 0; index < published.size(); ++index) {
                out[index] = static_cast<uint32_t>(published[index]);
            }
            return static_cast<uint32_t>(published.size());
        }

        int32_t pick(uint32_t row) const {
            const WeVisSelectResult &result =
                static_cast<const WeVisSelectResult *>(impl.dec.selected.contents)[row];
            if (result.nonfinite != 0u) fail("nonfinite raw generation logit");
            float bestValue = result.value;
            uint32_t bestToken = result.token;
            const float *gathered =
                static_cast<const float *>(impl.dec.gathered.contents) + static_cast<size_t>(row) * published.size();
            for (size_t index = 0; index < published.size(); ++index) {
                const int32_t token = published[index];
                float value = gathered[index];
                const bool exempt = exemptCoordinates && token >= kCoordBaseToken && token <= kLastSpecialToken;
                if (seen.seen[static_cast<size_t>(token)] != 0 && !exempt) {
                    value = value < 0.0f ? value * penalty : value / penalty;
                    if (!std::isfinite(value)) fail("nonfinite penalized generation logit at " + std::to_string(token));
                }
                if (value > bestValue || (value == bestValue && static_cast<uint32_t>(token) < bestToken)) {
                    bestValue = value;
                    bestToken = static_cast<uint32_t>(token);
                }
            }
            if (bestToken >= static_cast<uint32_t>(kVocabulary)) fail("greedy selection found no token");
            return static_cast<int32_t>(bestToken);
        }
    };

    // Draft for the next pass: the caller's expected answer head while the output still follows
    // it, otherwise the closing structure of a complete box or point. A draft never changes what
    // is emitted; it only lets one pass confirm several tokens.
    static std::vector<int32_t> proposeDraft(const std::vector<int32_t> &generated,
                                             const std::vector<int32_t> &answer) {
        const size_t count = generated.size();
        if (count > 0 && count < answer.size()
            && std::equal(generated.begin(), generated.end(), answer.begin())) {
            return std::vector<int32_t>(answer.begin() + static_cast<long>(count), answer.end());
        }
        if (count == 0) return {};
        const int32_t last = generated.back();
        if (last == kBoxEndToken || last == kPointEndToken) return {kImEndToken};
        size_t coordinates = 0;
        while (coordinates < count) {
            const int32_t token = generated[count - 1 - coordinates];
            if (token < kCoordBaseToken || token >= kCoordBaseToken + kCoordTokenCount) break;
            ++coordinates;
        }
        if (coordinates == 4 && count >= 5 && generated[count - 5] == kBoxToken) {
            return {kBoxEndToken, kImEndToken};
        }
        if (coordinates == 2 && count >= 3 && generated[count - 3] == kPointToken) {
            return {kPointEndToken, kImEndToken};
        }
        return {};
    }

    static void stripLeadingVisionEnd(const std::vector<int32_t> &tokens,
                                       std::vector<int32_t> &out) {
        out = tokens;
        if (!out.empty() && out.front() == kVisionEndToken) out.erase(out.begin());
    }

    void observePrefixContext(const WeVisImageCacheEntry &entry,
                              const std::vector<int32_t> &systemAndVisionStartTokens,
                              SeenTokens &seen) const {
        for (int32_t token : systemAndVisionStartTokens) seen.observe(token);
        for (int index = 0; index < entry.mergedTokens; ++index) seen.observe(kImagePadToken);
        seen.observe(kVisionEndToken);
    }

    // ---------------------------------------------------------------------------------
    // Mask decoder helpers
    // ---------------------------------------------------------------------------------
    void runDecoder(const WeVisImageCacheEntry &entry, const float *tSeg, const float *boxes01,
                    int numQueries, DecoderOutput &decoded) const {
        const float *taps[4] = {entry.taps[0].data(), entry.taps[1].data(), entry.taps[2].data(),
                                entry.taps[3].data()};
        decoded = DecoderOutput();
        throwIfCancelled("before mask decoder");
        std::string decoderError;
        if (!decoder.forward(entry.rgbCanvas.data(), taps, entry.gridHeight, entry.gridWidth, tSeg,
                             boxes01, numQueries, false, cancellation, decoded, decoderError)) {
            if (decoderError.rfind("cancelled", 0) == 0) fail(decoderError);
            fail("mask decoder: " + decoderError);
        }
        throwIfCancelled("after mask decoder");
    }

    // Image-derived state only: the mask decoder never reads the prefix KV, so this lookup is
    // keyed by the image identity alone. Exactly one entry exists per key (acquireImage drops an
    // entry whose prefix token list no longer matches), so the match is unambiguous.
    WeVisImageCacheEntry &findCachedImage(const std::string &digest, int minPixels, int maxPixels) {
        const std::string key = imageIdentity(digest, minPixels, maxPixels);
        for (WeVisImageCacheEntry &cached : imageCache) {
            if (cached.key == key) {
                cached.stamp = ++cacheStamp;
                return cached;
            }
        }
        fail("no cached image for sha256 " + digest + " with min_pixels " + std::to_string(minPixels)
             + " and max_pixels " + std::to_string(maxPixels));
    }
};

// =================================================================================================
// Public API
// =================================================================================================

wevis::WeVisNativeRuntime::WeVisNativeRuntime() : impl_(new Impl()) {}

wevis::WeVisNativeRuntime::~WeVisNativeRuntime() { delete impl_; }

bool wevis::WeVisNativeRuntime::load(const std::string &modelSafetensorsPath,
                                     const std::string &metallibPath,
                                     const std::string &decoderSafetensorsPath, bool verifyDigests,
                                     std::string &error) {
    @autoreleasepool {
        try {
            const Clock::time_point start = Clock::now();
            impl_->loaded = false;
            impl_->imageCache.clear();
            impl_->sessionPrefix.clear();
            impl_->sessionKeys = nil;
            impl_->sessionValues = nil;
            impl_->sessionCapacity = 0;
            impl_->digestsVerified = false;
            impl_->decoderSha256.clear();
            // A cold load can run for minutes; each boundary below is a point where the caller's
            // cancellation flag stops it before the next expensive phase starts.
            impl_->throwIfCancelled("session load start");
            impl_->openDevice(metallibPath);
            const double deviceMilliseconds = millisecondsSince(start);
            impl_->throwIfCancelled("model weights");
            impl_->openWeights(modelSafetensorsPath, verifyDigests);
            const double weightsMilliseconds = millisecondsSince(start) - deviceMilliseconds;
            impl_->throwIfCancelled("mask decoder");
            std::string decoderError;
            const bool decoderLoaded =
                impl_->decoder.load(decoderSafetensorsPath, impl_->cancellation, decoderError);
            fprintf(stderr, "WEVIS_LOAD_PHASES device_and_pipelines_ms=%.1f weights_map_and_sha256_ms=%.1f decoder_ms=%.1f\n",
                    deviceMilliseconds, weightsMilliseconds,
                    millisecondsSince(start) - deviceMilliseconds - weightsMilliseconds);
            if (!decoderLoaded) {
                // A cancelled decoder load keeps its own wording instead of being decorated with
                // a path that suggests a decoder defect; a real decoder failure is reported as is.
                if (decoderError.rfind("cancelled", 0) == 0) {
                    error = decoderError;
                } else {
                    error = "mask decoder " + decoderSafetensorsPath + ": " + decoderError;
                }
                impl_->closeWeights();
                return false;
            }
            impl_->throwIfCancelled("session ready");
            impl_->decoderSha256 = impl_->decoder.weights_sha256();
            impl_->digestsVerified = verifyDigests;
            impl_->loadMilliseconds = millisecondsSince(start);
            impl_->loaded = true;
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            impl_->loaded = false;
            impl_->closeWeights();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::is_loaded() const { return impl_ != nullptr && impl_->loaded; }

std::string wevis::WeVisNativeRuntime::device_name() const {
    if (impl_ == nullptr || impl_->device == nil) return std::string();
    const char *name = impl_->device.name.UTF8String;
    return name != nullptr ? std::string(name) : std::string();
}

std::string wevis::WeVisNativeRuntime::model_sha256() const {
    return impl_ != nullptr ? impl_->modelSha256 : std::string();
}

std::string wevis::WeVisNativeRuntime::decoder_sha256() const {
    if (impl_ == nullptr || impl_->decoderSha256.empty()) {
        return impl_ != nullptr ? impl_->decoder.weights_sha256() : std::string();
    }
    return impl_->decoderSha256;
}

bool wevis::WeVisNativeRuntime::digests_verified() const {
    return impl_ != nullptr && impl_->digestsVerified;
}

double wevis::WeVisNativeRuntime::load_ms() const {
    return impl_ != nullptr ? impl_->loadMilliseconds : 0.0;
}

void wevis::WeVisNativeRuntime::set_cancellation_flag(const std::atomic<bool> *flag) {
    if (impl_ != nullptr) impl_->cancellation = flag;
}

void wevis::WeVisNativeRuntime::clear_cache() {
    if (impl_ != nullptr) {
        impl_->imageCache.clear();
        impl_->sessionPrefix.clear();
    }
}

bool wevis::WeVisNativeRuntime::generate(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens, const GenerateOptions &opts,
    GenerateOutput &out, std::string &error) {
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (opts.max_new_tokens <= 0) fail("max_new_tokens must be positive");
            if (!std::isfinite(opts.repetition_penalty) || opts.repetition_penalty <= 0.0f) {
                fail("repetition_penalty must be finite and positive");
            }
            if (system_and_vision_start_tokens.empty()) {
                fail("system_and_vision_start tokens are empty");
            }
            if (vision_end_and_task_tokens.empty()) {
                fail("vision_end_and_task tokens are empty");
            }
            out = GenerateOutput();
            const Clock::time_point totalStart = Clock::now();

            std::vector<int32_t> suffixTokens;
            Impl::stripLeadingVisionEnd(vision_end_and_task_tokens, suffixTokens);
            if (suffixTokens.empty()) fail("vision_end_and_task tokens carry no task prompt");
            const size_t needed = static_cast<size_t>(suffixTokens.size())
                + static_cast<size_t>(opts.max_new_tokens);

            WeVisImageCacheEntry &entry = impl_->acquireImage(
                image_bytes, image_len, opts.min_pixels, opts.max_pixels,
                system_and_vision_start_tokens, out.prefix);
            impl_->checkAttentionCapacity(entry, needed);
            impl_->prepareSession(entry.prefixTokens + static_cast<int>(needed));
            impl_->requireSessionCapacity(entry, needed);
            impl_->loadPrefixFromEntry(entry);
            impl_->prepareDecodeBuffers();

            Impl::LayerScratch scratch = impl_->allocateLayerScratch(
                static_cast<uint32_t>(std::max<size_t>(suffixTokens.size(), 1)));
            SeenTokens seen(kVocabulary);
            impl_->observePrefixContext(entry, system_and_vision_start_tokens, seen);
            for (int32_t token : suffixTokens) seen.observe(token);
            Impl::GreedySelector selector(*impl_, seen, opts.repetition_penalty,
                                          opts.exempt_coord_penalty);

            double suffixMilliseconds = 0.0;
            {
                Impl::Phase phase = impl_->begin();
                Impl::SuffixRun run = impl_->prefillSuffix(phase, scratch, entry, suffixTokens);
                impl_->rmsNorm(phase, kNameLanguageNorm, run.hidden, run.rows - 1, impl_->dec.norm, 1,
                               kLanguageHidden, kRmsEpsilon);
                impl_->lmHead(phase, impl_->dec.norm, impl_->dec.logits, 1, 0);
                impl_->encodeSelect(phase, 1, selector.publish());
                // suffix_prefill_ms is the GPU span of this one command buffer; the host work of
                // building it and of the selection is not folded into it.
                suffixMilliseconds = impl_->finish(phase, "suffix prefill");
            }
            // No <OBJ> capture here: every row of the prompt suffix was written by the caller, and
            // a prompt marker is not a state the mask decoder may consume. Only rows fed with
            // tokens this loop generated itself capture object states.
            out.suffix_prefill_ms = suffixMilliseconds;

            // Greedy decoding in passes. A pass feeds the last generated token plus an optional
            // teacher-forced draft (the caller's expected answer head, then the box/point
            // closing structure) and keeps the longest draft prefix the model itself selects.
            // Every row's logits equal a one-row pass at that position (see wevis_gemv_rows), and
            // each row is selected with exactly the tokens seen before it, so the emitted ids are
            // the ids sequential greedy decoding emits; a rejected draft only costs its rows.
            const bool drafting = getenv("WEVIS_NO_DRAFT") == nullptr;
            const Clock::time_point decodeStart = Clock::now();
            const uint32_t suffixRows = static_cast<uint32_t>(suffixTokens.size());
            uint32_t nextRow = static_cast<uint32_t>(entry.prefixTokens) + suffixRows;
            int produced = 0;
            bool stop = false;
            auto emit = [&](int32_t token) {
                out.generated_token_ids.push_back(token);
                seen.observe(token);
                selector.add(token);
                ++produced;
                if (token == kImEndToken || token == kEndOfTextToken) {
                    // The raw stream keeps the stop token as its last element; a caller that needs
                    // the legacy stream strips it and reports the raw ids separately.
                    out.stopped_on_eos = true;
                    stop = true;
                } else if (produced >= opts.max_new_tokens) {
                    out.budget_exhausted = true;
                    stop = true;
                }
            };
            int32_t token = selector.pick(0);
            emit(token);
            std::vector<int32_t> inputs;
            while (!stop) {
                impl_->throwIfCancelled("before decode step");
                inputs.assign(1, token);
                if (drafting) {
                    const std::vector<int32_t> draft =
                        Impl::proposeDraft(out.generated_token_ids, opts.draft_tokens);
                    const size_t room = std::min<size_t>(kMaxDecodeRows - 1,
                                                         static_cast<size_t>(opts.max_new_tokens - produced));
                    for (size_t index = 0; index < draft.size() && index < room; ++index) {
                        inputs.push_back(draft[index]);
                        selector.add(draft[index]);
                    }
                }
                const uint32_t rows = static_cast<uint32_t>(inputs.size());
                uint32_t *tokenWords = static_cast<uint32_t *>(impl_->dec.tokens.contents);
                uint32_t *positionWords = static_cast<uint32_t *>(impl_->dec.positions.contents);
                for (uint32_t row = 0; row < rows; ++row) {
                    tokenWords[row] = static_cast<uint32_t>(inputs[row]);
                    const int offset = static_cast<int>(nextRow + row) - entry.prefixTokens;
                    const uint32_t position = static_cast<uint32_t>(entry.prefixNextPosition + offset);
                    positionWords[row * 3] = position;
                    positionWords[row * 3 + 1] = position;
                    positionWords[row * 3 + 2] = position;
                }
                Impl::Phase phase = impl_->begin();
                impl_->encodeDecodeRows(phase, rows, nextRow, selector.publish());
                out.decode_ms += impl_->finish(phase, "decode step");
                ++out.decode_passes;
                for (uint32_t row = 0; row < rows; ++row) {
                    // inputs[row] is a generated token: row 0 always, a draft row only once the
                    // model selected that same token at the row before it.
                    if (opts.capture_obj_states && inputs[row] == kObjToken) {
                        impl_->captureObjectRows(impl_->dec.hidden, {row}, out.obj_states);
                    }
                    const int32_t next = selector.pick(row);
                    emit(next);
                    if (stop) break;
                    if (row + 1 < rows && inputs[row + 1] == next) {
                        ++out.draft_tokens_accepted;
                        continue;
                    }
                    token = next;
                    nextRow += row + 1;
                    break;
                }
            }
            out.decode_wall_ms = millisecondsSince(decodeStart);
            out.n_obj = static_cast<int>(out.obj_states.size() / kLanguageHidden);
            out.total_ms = millisecondsSince(totalStart);
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::presence_one_forward(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens, int min_pixels, int max_pixels, PresenceOutput &out,
    std::string &error) {
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (system_and_vision_start_tokens.empty()) {
                fail("system_and_vision_start tokens are empty");
            }
            if (vision_end_and_task_tokens.empty()) {
                fail("vision_end_and_task tokens are empty");
            }
            out = PresenceOutput();
            const Clock::time_point totalStart = Clock::now();

            std::vector<int32_t> baseTokens;
            Impl::stripLeadingVisionEnd(vision_end_and_task_tokens, baseTokens);
            if (baseTokens.empty()) fail("vision_end_and_task tokens carry no task prompt");
            std::vector<int32_t> tokens = baseTokens;
            tokens.push_back(kRefToken);
            tokens.insert(tokens.end(), label_tokens.begin(), label_tokens.end());
            tokens.push_back(kRefEndToken);
            tokens.push_back(kBoxToken);

            const uint32_t activationRow = static_cast<uint32_t>(baseTokens.size() - 1);
            const uint32_t rows = static_cast<uint32_t>(label_tokens.size() + 4);
            if (static_cast<size_t>(activationRow) + rows != tokens.size()) {
                fail("internal presence prefix alignment");
            }

            WeVisImageCacheEntry &entry = impl_->acquireImage(
                image_bytes, image_len, min_pixels, max_pixels, system_and_vision_start_tokens,
                out.prefix);
            impl_->checkAttentionCapacity(entry, tokens.size());
            impl_->prepareSession(entry.prefixTokens + static_cast<int>(tokens.size()));
            impl_->requireSessionCapacity(entry, tokens.size());
            impl_->loadPrefixFromEntry(entry);

            Impl::LayerScratch scratch =
                impl_->allocateLayerScratch(static_cast<uint32_t>(tokens.size()));
            id<MTLBuffer> normalized =
                impl_->allocate(static_cast<size_t>(rows) * kLanguageHidden * 2);
            id<MTLBuffer> logits =
                impl_->allocate(static_cast<size_t>(rows) * kVocabulary * sizeof(float));

            Impl::Phase phase = impl_->begin();
            Impl::SuffixRun run = impl_->prefillSuffix(phase, scratch, entry, tokens);
            impl_->rmsNorm(phase, kNameLanguageNorm, run.hidden, activationRow, normalized, rows,
                           kLanguageHidden, kRmsEpsilon);
            impl_->lmHead(phase, normalized, logits, rows, 0);
            out.forward_ms = impl_->finish(phase, "presence prefill");

            std::vector<float> host(static_cast<size_t>(rows) * kVocabulary);
            memcpy(host.data(), logits.contents, host.size() * sizeof(float));

            // Three divergences of one forced-label decomposition, each read on the row that
            // predicts that step: row 0 either starts the answer with <ref> or with an explicit
            // absence, row rows-2 either opens a <box>/<point> or an explicit absence, and row
            // rows-1 inside <box> either emits a coordinate or an explicit absence. Every mass
            // below is a share of this teacher-forced prefix, not a calibrated semantic
            // probability: the prompt already asserted <ref>label</ref><box>, so p_present is the
            // model's share for completing that box, not a posterior on the object being in the
            // image, and it is only comparable with p_absent and residual_mass from this same
            // prefix.
            std::vector<double> probabilities;
            softmaxRow(host.data(), kVocabulary, probabilities);
            const double pRef = probabilities[static_cast<size_t>(kRefToken)];
            const double pAbsentFirst = absenceMass(probabilities);
            const double unlabelledFirst = unlabelledRowMass(probabilities, kRefToken, -1, 1, 0);
            softmaxRow(host.data() + static_cast<size_t>(rows - 2) * kVocabulary, kVocabulary,
                       probabilities);
            const double pBox = probabilities[static_cast<size_t>(kBoxToken)]
                + probabilities[static_cast<size_t>(kPointToken)];
            const double pAbsentSecond = absenceMass(probabilities);
            const double unlabelledSecond =
                unlabelledRowMass(probabilities, kBoxToken, kPointToken, 1, 0);
            softmaxRow(host.data() + static_cast<size_t>(rows - 1) * kVocabulary, kVocabulary,
                       probabilities);
            const double unlabelledThird =
                unlabelledRowMass(probabilities, -1, -1, kCoordBaseToken,
                                  kCoordBaseToken + kCoordTokenCount - 1);

            out.x1_probs.assign(static_cast<size_t>(kCoordTokenCount), 0.0f);
            double coordinateMass = 0.0;
            double expectation = 0.0;
            int32_t argmax = 0;
            double argmaxProbability = -1.0;
            for (int32_t bin = 0; bin < kCoordTokenCount; ++bin) {
                const double probability =
                    probabilities[static_cast<size_t>(kCoordBaseToken + bin)];
                // Raw model probabilities, kept unnormalised so coord_mass stays measurable.
                out.x1_probs[static_cast<size_t>(bin)] = static_cast<float>(probability);
                coordinateMass += probability;
                // A coordinate token <k> decodes to k / 1000 (wevisone_vl/engine.py parses
                // tokens that way), so the expectation uses bin / 1000, not (bin + 0.5) / 1000.
                expectation += probability * static_cast<double>(bin) / 1000.0;
                if (probability > argmaxProbability) {
                    argmaxProbability = probability;
                    argmax = bin;
                }
            }
            if (!std::isfinite(coordinateMass) || !(coordinateMass > 0.0)) {
                fail("coordinate distribution carries no positive mass: "
                     + std::to_string(coordinateMass));
            }
            const double pAbsentThird = absenceMass(probabilities);
            out.p_ref = pRef;
            out.p_box = pBox;
            out.p_absent_first = pAbsentFirst;
            out.p_absent_second = pAbsentSecond;
            out.p_absent_third = pAbsentThird;
            out.coord_mass = coordinateMass;
            out.p_present = pRef * pBox * coordinateMass;
            out.p_absent = pAbsentFirst + pRef * pAbsentSecond
                + pRef * pBox * pAbsentThird;
            // Unresolved mass in the same joint as p_present and p_absent: each divergence's
            // unlabelled share, weighted by the probability of reaching that divergence. In exact
            // arithmetic this equals 1 - p_present - p_absent; it is summed from the row masses
            // themselves so no unresolved mass is dropped or renormalised into a label.
            out.residual_mass =
                unlabelledFirst + pRef * unlabelledSecond + pRef * pBox * unlabelledThird;
            const auto inUnitRange = [](double value) {
                return std::isfinite(value) && value >= 0.0
                    && value <= 1.0 + kProbabilitySlack;
            };
            if (!inUnitRange(out.p_present)) {
                fail("present mass is not a probability in [0, 1]: "
                     + std::to_string(out.p_present));
            }
            if (!inUnitRange(out.p_absent)) {
                fail("absence mass is not a probability in [0, 1]: "
                     + std::to_string(out.p_absent));
            }
            if (!inUnitRange(out.residual_mass)) {
                fail("residual mass is not a probability in [0, 1]: "
                     + std::to_string(out.residual_mass));
            }
            // One decomposition, so a mismatch means a labelled alternative was dropped or counted
            // twice above. Summing 152k non-negative doubles bounds the rounding well under 1e-9.
            const double accounted = out.p_present + out.p_absent + out.residual_mass;
            if (!(std::fabs(accounted - 1.0) <= 1e-9)) {
                fail("presence shares do not sum to one: " + std::to_string(accounted));
            }
            out.x1_argmax = argmax;
            // Conditional over the coordinate mass: a weak presence pass still reports where the
            // mass sits, but an empty coordinate distribution is an error rather than a zero.
            out.x1_expected = expectation / coordinateMass;
            if (!std::isfinite(out.x1_expected)) {
                fail("x1 expectation is not finite: " + std::to_string(out.x1_expected));
            }
            out.total_ms = millisecondsSince(totalStart);
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::score_boxes_one_forward(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens, const float reference_box01[4],
    const std::vector<std::vector<float>> &candidate_boxes01, int min_pixels, int max_pixels,
    BoxScoreOutput &out, std::string &error) {
    // One reference-box-conditioned mask, then every candidate ranked inside that same alpha.
    //
    // The old shape of this call ran one VLM forward and one decoder forward per candidate and
    // normalised each candidate against a mask conditioned on its OWN box, which scores a
    // candidate by its agreement with itself. Here the whole candidate set is scored against a
    // single mask that the reference box conditioned, so the numbers are comparable by
    // construction: masses[i] is how much of the reference object falls inside candidate i.
    //
    // Known limits of this score, not hidden by the API: the mass is not divided by candidate
    // area, so a larger candidate box collects more mass when both contain the object (rank
    // candidates only among boxes of comparable extent), and it is alpha mass, not a calibrated
    // probability of a choice.
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (system_and_vision_start_tokens.empty()) {
                fail("system_and_vision_start tokens are empty");
            }
            if (vision_end_and_task_tokens.empty()) {
                fail("vision_end_and_task tokens are empty");
            }
            if (reference_box01 == nullptr) fail("reference_box01 is null");
            if (candidate_boxes01.empty()) fail("candidate_boxes01 is empty");
            out = BoxScoreOutput();
            const Clock::time_point totalStart = Clock::now();

            // The reference box conditions both the teacher-forced prompt and the decoder, so it is
            // validated before either is built.
            float referenceBox[4];
            for (int index = 0; index < 4; ++index) {
                const float value = reference_box01[index];
                if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                    fail("reference_box01 must be finite and inside [0, 1]");
                }
                referenceBox[index] = value;
            }
            if (!(referenceBox[0] < referenceBox[2]) || !(referenceBox[1] < referenceBox[3])) {
                fail("reference_box01 must satisfy x1 < x2 and y1 < y2");
            }

            std::vector<float> candidates;
            candidates.reserve(candidate_boxes01.size() * 4);
            for (const std::vector<float> &box : candidate_boxes01) {
                if (box.size() != 4) fail("every candidate box needs four coordinates");
                for (int index = 0; index < 4; ++index) {
                    if (!std::isfinite(box[index]) || box[index] < 0.0f || box[index] > 1.0f) {
                        fail("candidate coordinates must be finite and inside [0, 1]");
                    }
                }
                if (!(box[0] < box[2]) || !(box[1] < box[3])) {
                    fail("candidate boxes must satisfy x1 < x2 and y1 < y2");
                }
                for (int index = 0; index < 4; ++index) {
                    candidates.push_back(box[static_cast<size_t>(index)]);
                }
            }

            std::vector<int32_t> baseTokens;
            Impl::stripLeadingVisionEnd(vision_end_and_task_tokens, baseTokens);
            if (baseTokens.empty()) fail("vision_end_and_task tokens carry no task prompt");
            std::vector<int32_t> tokens = baseTokens;
            tokens.push_back(kRefToken);
            tokens.insert(tokens.end(), label_tokens.begin(), label_tokens.end());
            tokens.push_back(kRefEndToken);
            tokens.push_back(kBoxToken);
            for (int index = 0; index < 4; ++index) {
                // The released teacher-forced prompt spells a coordinate as its vocabulary token
                // 151669 + bin (trainer/wevis/jev_primitives.py build_teacher_forced_matte_tokens
                // through TokenIdLayout.coord_id), which is also what the presence and candidate
                // likelihood paths here already push. A bare bin id is a different token.
                tokens.push_back(kCoordBaseToken + coordinateBin(referenceBox[index]));
            }
            tokens.push_back(kObjToken);

            WeVisImageCacheEntry &entry = impl_->acquireImage(
                image_bytes, image_len, min_pixels, max_pixels, system_and_vision_start_tokens,
                out.prefix);
            impl_->checkAttentionCapacity(entry, tokens.size());
            impl_->prepareSession(entry.prefixTokens + static_cast<int>(tokens.size()));
            impl_->requireSessionCapacity(entry, tokens.size());
            impl_->loadPrefixFromEntry(entry);

            Impl::LayerScratch scratch =
                impl_->allocateLayerScratch(static_cast<uint32_t>(tokens.size()));
            impl_->throwIfCancelled("before score prefill");
            Impl::Phase phase = impl_->begin();
            Impl::SuffixRun run = impl_->prefillSuffix(phase, scratch, entry, tokens);
            out.vlm_forward_ms = impl_->finish(phase, "score prefill");

            std::vector<float> tSeg(static_cast<size_t>(kLanguageHidden), 0.0f);
            const uint16_t *hidden = static_cast<const uint16_t *>(run.hidden.contents);
            const size_t base = static_cast<size_t>(run.rows - 1) * kLanguageHidden;
            for (int column = 0; column < kLanguageHidden; ++column) {
                tSeg[static_cast<size_t>(column)] =
                    floatFromBf16(hidden[base + static_cast<size_t>(column)]);
            }

            DecoderOutput decoded;
            impl_->runDecoder(entry, tSeg.data(), referenceBox, 1, decoded);
            out.decoder_ms = decoded.forward_ms;
            const int canvasWidth = decoded.width;
            const int canvasHeight = decoded.height;
            const int canvasArea = canvasWidth * canvasHeight;
            if (canvasWidth <= 0 || canvasHeight <= 0
                || decoded.mask_logits.size() < static_cast<size_t>(canvasArea)) {
                fail("mask decoder returned a short canvas mask");
            }

            // sigmoid on the single 1024 x 1024 logit plane: the continuous alpha the decoder was
            // trained to emit, read once and shared by every candidate.
            const float *plane = decoded.mask_logits.data();
            std::vector<float> alpha(static_cast<size_t>(canvasArea));
            for (int index = 0; index < canvasArea; ++index) {
                const double logit = static_cast<double>(plane[index]);
                if (!std::isfinite(logit)) fail("mask logits carry a non-finite value");
                alpha[static_cast<size_t>(index)] =
                    static_cast<float>(1.0 / (1.0 + std::exp(-logit)));
            }

            out.masses.assign(candidate_boxes01.size(), 0.0);
            double total = 0.0;
            int best = 0;
            for (size_t candidate = 0; candidate < candidate_boxes01.size(); ++candidate) {
                impl_->throwIfCancelled("during candidate ranking");
                const float *box = candidates.data() + candidate * 4;
                const int x0 =
                    std::min(canvasWidth, std::max(0, static_cast<int>(std::floor(box[0] * canvasWidth))));
                const int y0 =
                    std::min(canvasHeight, std::max(0, static_cast<int>(std::floor(box[1] * canvasHeight))));
                const int x1 =
                    std::min(canvasWidth, std::max(0, static_cast<int>(std::ceil(box[2] * canvasWidth))));
                const int y1 =
                    std::min(canvasHeight, std::max(0, static_cast<int>(std::ceil(box[3] * canvasHeight))));
                if (x1 <= x0 || y1 <= y0) {
                    fail("candidate " + std::to_string(candidate)
                         + " has an empty pixel footprint on the decoder canvas");
                }
                double mass = 0.0;
                for (int y = y0; y < y1; ++y) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(canvasWidth);
                    for (int x = x0; x < x1; ++x) {
                        mass += static_cast<double>(alpha[row + static_cast<size_t>(x)]);
                    }
                }
                if (!std::isfinite(mass)) {
                    fail("candidate " + std::to_string(candidate) + " mass is not finite");
                }
                out.masses[candidate] = mass;
                total += mass;
                if (candidate == 0 || mass > out.masses[static_cast<size_t>(best)]) {
                    best = static_cast<int>(candidate);
                }
            }
            if (!std::isfinite(total) || !(total > 0.0)) {
                fail("total candidate alpha mass is not positive: it is "
                     + std::to_string(total)
                     + ", and a uniform fallback would invent a ranking");
            }

            out.mass_shares.assign(out.masses.size(), 0.0);
            for (size_t candidate = 0; candidate < out.masses.size(); ++candidate) {
                out.mass_shares[candidate] = out.masses[candidate] / total;
            }
            out.best_index = best;
            out.total_ms = millisecondsSince(totalStart);
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::matte_one_forward(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens, const float box01[4], int min_pixels, int max_pixels,
    MatteOneForwardOutput &out, std::string &error) {
    return matte_forward_with_capture(image_bytes, image_len, system_and_vision_start_tokens,
                                      vision_end_and_task_tokens, label_tokens, box01, min_pixels,
                                      max_pixels, nullptr, out, error);
}

bool wevis::WeVisNativeRuntime::capture_training_one_forward(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens, const float box01[4], int min_pixels, int max_pixels,
    TrainingCaptureOutput &out, std::string &error) {
    // One pass, one set of buffers. The shared body already has the teacher row, the decoder
    // canvas and the alpha in hand, so they are moved into the capture instead of being computed
    // again or upsampled from something else.
    MatteOneForwardOutput matte;
    TrainingCaptureOutput captured;
    if (!matte_forward_with_capture(image_bytes, image_len, system_and_vision_start_tokens,
                                    vision_end_and_task_tokens, label_tokens, box01, min_pixels,
                                    max_pixels, &captured, matte, error)) {
        return false;
    }
    captured.t_seg = std::move(matte.t_seg);
    captured.mask_h = matte.decoder_out.height;
    captured.mask_w = matte.decoder_out.width;
    captured.mask_logits = std::move(matte.decoder_out.mask_logits);
    captured.alpha_u8 = std::move(matte.alpha_u8);
    const size_t maskCount = static_cast<size_t>(captured.mask_h) * captured.mask_w;
    if (captured.mask_logits.size() < maskCount) {
        error = "mask decoder returned " + std::to_string(captured.mask_logits.size())
            + " canvas logits, expected " + std::to_string(maskCount);
        return false;
    }
    captured.mask_logits.resize(maskCount);
    if (captured.patch_h != captured.tap_h || captured.patch_w != captured.tap_w) {
        error = "capture patch grid " + std::to_string(captured.patch_h) + "x"
            + std::to_string(captured.patch_w) + " differs from tap grid "
            + std::to_string(captured.tap_h) + "x" + std::to_string(captured.tap_w);
        return false;
    }
    if (captured.patch_words.size()
        != static_cast<size_t>(captured.patch_h) * static_cast<size_t>(captured.patch_w)
            * static_cast<size_t>(captured.patch_vector)) {
        error = "capture carries " + std::to_string(captured.patch_words.size())
            + " patch words, expected "
            + std::to_string(static_cast<size_t>(captured.patch_h) * captured.patch_w
                             * static_cast<size_t>(captured.patch_vector));
        return false;
    }
    // The alpha plane is the decoder's own output at the cached entry's source size, so the entry
    // is what the dimensions are read from; a prefix stat that disagrees is not authoritative.
    if (captured.alpha_u8.size()
        != static_cast<size_t>(captured.alpha_width) * static_cast<size_t>(captured.alpha_height)) {
        error = "capture alpha holds " + std::to_string(captured.alpha_u8.size())
            + " bytes, expected " + std::to_string(captured.alpha_width) + "x"
            + std::to_string(captured.alpha_height);
        return false;
    }
    captured.vlm_forward_ms = matte.vlm_forward_ms;
    captured.decoder_ms = matte.decoder_ms;
    captured.total_ms = matte.total_ms;
    out = std::move(captured);
    return true;
}

bool wevis::WeVisNativeRuntime::matte_forward_with_capture(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens, const float box01[4], int min_pixels, int max_pixels,
    TrainingCaptureOutput *capture, MatteOneForwardOutput &out, std::string &error) {
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (box01 == nullptr) fail("box01 is null");
            if (system_and_vision_start_tokens.empty()) {
                fail("system_and_vision_start tokens are empty");
            }
            if (vision_end_and_task_tokens.empty()) {
                fail("vision_end_and_task tokens are empty");
            }
            if (capture != nullptr) *capture = TrainingCaptureOutput();
            out = MatteOneForwardOutput();
            const Clock::time_point totalStart = Clock::now();

            // The box is validated before it is turned into coordinate tokens, so a rejected box
            // never leaves a half-built prompt behind.
            float box[4];
            for (int index = 0; index < 4; ++index) {
                const float value = box01[index];
                if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
                    fail("box01 must be finite and inside [0, 1]");
                }
                box[index] = value;
            }
            if (!(box[0] < box[2]) || !(box[1] < box[3])) {
                fail("box01 must satisfy x1 < x2 and y1 < y2");
            }

            std::vector<int32_t> baseTokens;
            Impl::stripLeadingVisionEnd(vision_end_and_task_tokens, baseTokens);
            if (baseTokens.empty()) fail("vision_end_and_task tokens carry no task prompt");
            std::vector<int32_t> tokens = baseTokens;
            tokens.push_back(kRefToken);
            tokens.insert(tokens.end(), label_tokens.begin(), label_tokens.end());
            tokens.push_back(kRefEndToken);
            tokens.push_back(kBoxToken);
            int32_t boxBins[4] = {0, 0, 0, 0};
            for (int index = 0; index < 4; ++index) {
                // Same released spelling as the presence and candidate likelihood paths use, and
                // as trainer/wevis/jev_primitives.py build_teacher_forced_matte_tokens builds:
                // the coordinate vocabulary token 151669 + bin, never a bare bin id.
                boxBins[index] = kCoordBaseToken + coordinateBin(box[index]);
                tokens.push_back(boxBins[index]);
            }
            tokens.push_back(kObjToken);

            WeVisImageCacheEntry &entry = impl_->acquireImage(
                image_bytes, image_len, min_pixels, max_pixels, system_and_vision_start_tokens,
                out.prefix);
            impl_->checkAttentionCapacity(entry, tokens.size());
            impl_->prepareSession(entry.prefixTokens + static_cast<int>(tokens.size()));
            impl_->requireSessionCapacity(entry, tokens.size());
            impl_->loadPrefixFromEntry(entry);

            Impl::LayerScratch scratch =
                impl_->allocateLayerScratch(static_cast<uint32_t>(tokens.size()));
            Impl::Phase phase = impl_->begin();
            Impl::SuffixRun run = impl_->prefillSuffix(phase, scratch, entry, tokens);
            out.vlm_forward_ms = impl_->finish(phase, "matte prefill");

            out.t_seg.assign(static_cast<size_t>(kLanguageHidden), 0.0f);
            const uint16_t *hidden = static_cast<const uint16_t *>(run.hidden.contents);
            const size_t base = static_cast<size_t>(run.rows - 1) * kLanguageHidden;
            for (int column = 0; column < kLanguageHidden; ++column) {
                out.t_seg[static_cast<size_t>(column)] =
                    floatFromBf16(hidden[base + static_cast<size_t>(column)]);
            }
            impl_->runDecoder(entry, out.t_seg.data(), box, 1, out.decoder_out);
            out.decoder_ms = out.decoder_out.forward_ms;
            if (out.decoder_out.mask_logits.size()
                < static_cast<size_t>(out.decoder_out.height) * out.decoder_out.width) {
                fail("mask decoder returned a short canvas mask");
            }
            alphaFromMaskLogits(out.decoder_out.mask_logits.data(), out.decoder_out.width,
                                out.decoder_out.height, entry.sourceWidth, entry.sourceHeight,
                                out.alpha_u8);

            if (capture != nullptr) {
                // Everything below is the cached image entry this pass just consumed plus the
                // identity of the pass, not a second production of the same tensors. The planes
                // are copies because the cache entry stays resident for the next call.
                impl_->throwIfCancelled("before training capture copy");
                capture->prefix = out.prefix;
                capture->model_sha256 = impl_->modelSha256;
                capture->decoder_sha256 = impl_->decoderSha256;
                capture->preprocessing_identity = kPreprocessingIdentity;
                capture->digests_verified = impl_->digestsVerified;
                capture->canvas = kCanvas;
                capture->tap_count = 4;
                capture->tap_channels = kVisionHidden;
                capture->tap_h = entry.gridHeight;
                capture->tap_w = entry.gridWidth;
                capture->patch_h = entry.gridHeight;
                capture->patch_w = entry.gridWidth;
                capture->patch_vector = kPatchVector;
                // The alpha plane is sized by the cache entry that produced it, which is the size
                // alphaFromMaskLogits above was called with. Reading it from the prefix stats
                // instead would label a plane with a stat rather than with its own geometry.
                capture->alpha_width = entry.sourceWidth;
                capture->alpha_height = entry.sourceHeight;
                if (out.alpha_u8.size() != static_cast<size_t>(entry.sourceWidth)
                        * static_cast<size_t>(entry.sourceHeight)) {
                    fail("alpha plane holds " + std::to_string(out.alpha_u8.size())
                         + " bytes, expected " + std::to_string(entry.sourceWidth) + "x"
                         + std::to_string(entry.sourceHeight));
                }
                for (int tap = 0; tap < 4; ++tap) capture->tap_blocks[tap] = kTapBlocks[tap];
                for (int index = 0; index < 4; ++index) capture->query_box_bins[index] = boxBins[index];

                const size_t rgbCount = static_cast<size_t>(3) * kCanvas * kCanvas;
                if (entry.rgbCanvas.size() != rgbCount) {
                    fail("cached 1024 canvas holds " + std::to_string(entry.rgbCanvas.size())
                         + " elements, expected " + std::to_string(rgbCount));
                }
                const size_t tapPlaneCount = static_cast<size_t>(kVisionHidden)
                    * static_cast<size_t>(entry.gridHeight) * static_cast<size_t>(entry.gridWidth);
                const size_t patchCount = static_cast<size_t>(entry.gridHeight)
                    * static_cast<size_t>(entry.gridWidth);
                const size_t patchWordCount = patchCount * static_cast<size_t>(kPatchVector);
                if (patchCount > kMaxCapturePatches) {
                    fail("cached patch grid holds " + std::to_string(patchCount)
                         + " patches, above the native " + std::to_string(kMaxCapturePatches));
                }
                if (entry.patchWords.size() != patchWordCount) {
                    fail("cached patch words hold " + std::to_string(entry.patchWords.size())
                         + " BF16 words, expected " + std::to_string(patchWordCount));
                }
                for (int tap = 0; tap < 4; ++tap) {
                    if (entry.taps[tap].size() != tapPlaneCount) {
                        fail("cached tap for block " + std::to_string(kTapBlocks[tap]) + " holds "
                             + std::to_string(entry.taps[tap].size()) + " elements, expected "
                             + std::to_string(tapPlaneCount));
                    }
                }
                if (out.t_seg.size() != static_cast<size_t>(kLanguageHidden)) {
                    fail("teacher state holds " + std::to_string(out.t_seg.size())
                         + " elements, expected " + std::to_string(kLanguageHidden));
                }
                // Shapes are settled, so nothing below can publish a half-filled plane.
                capture->rgb_canvas = entry.rgbCanvas;
                capture->patch_words = entry.patchWords;
                capture->taps.resize(tapPlaneCount * 4);
                for (int tap = 0; tap < 4; ++tap) {
                    std::memcpy(capture->taps.data() + static_cast<size_t>(tap) * tapPlaneCount,
                                entry.taps[tap].data(), tapPlaneCount * sizeof(float));
                }
                impl_->throwIfCancelled("during training capture copy");
                const size_t maskCount = static_cast<size_t>(out.decoder_out.height)
                    * static_cast<size_t>(out.decoder_out.width);
                requireFinitePlane(capture->rgb_canvas.data(), rgbCount, "rgb canvas",
                                   impl_->cancellation, "during training capture");
                requireFinitePlane(capture->taps.data(), capture->taps.size(), "visual taps",
                                   impl_->cancellation, "during training capture");
                requireFiniteBf16Plane(capture->patch_words.data(), capture->patch_words.size(),
                                       "patch words", impl_->cancellation,
                                       "during training capture");
                requireFinitePlane(out.t_seg.data(), out.t_seg.size(), "teacher state",
                                   impl_->cancellation, "during training capture");
                requireFinitePlane(out.decoder_out.mask_logits.data(), maskCount, "mask logits",
                                   impl_->cancellation, "during training capture");
            }
            out.total_ms = millisecondsSince(totalStart);
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::score_candidate_likelihood_one_forward(
    const uint8_t *image_bytes, size_t image_len,
    const std::vector<int32_t> &system_and_vision_start_tokens,
    const std::vector<int32_t> &vision_end_and_task_tokens,
    const std::vector<int32_t> &label_tokens,
    const std::vector<std::vector<float>> &candidate_boxes01, int min_pixels, int max_pixels,
    CandidateLikelihoodOutput &out, std::string &error) {
    // Exact generative likelihood of each candidate box in ONE forward over one shared prefix.
    //
    // The answer the model actually gives for a box is `<ref>{label}</ref><box>` followed by four
    // coordinate tokens, so a box's joint conditional log probability is the sum of the four token
    // log probabilities along that path. Adding a candidate therefore only appends a path: the
    // prefix, the head and every other candidate's path stay untouched. The whole set is one tree:
    // the head rows form a causal chain and each candidate contributes three scored depths of
    // coordinate tokens, with rows shared whenever two paths agree on both their parent row and
    // their token. One masked attention dispatch per layer replaces the causal one
    // (wevis_decode_attention_partial_bf16 with its tree mask): a row sees the cached prefix plus its own ancestors only, so
    // candidates cannot read each other and the result is what separate forwards would produce,
    // without a repeated prefix prefill.
    //
    // Deliberately not applied: the repetition penalty (raw logits), any temperature, any
    // threshold, and any signal derived from the candidate's own mask. The number reported is the
    // model's own generative probability of that box for this label and image.
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (system_and_vision_start_tokens.empty()) {
                fail("system_and_vision_start tokens are empty");
            }
            if (vision_end_and_task_tokens.empty()) {
                fail("vision_end_and_task tokens are empty");
            }
            if (candidate_boxes01.empty()) fail("candidate_boxes01 is empty");
            if (candidate_boxes01.size() > std::numeric_limits<size_t>::max() / (kScoredDepths * kLatticeLocals)) {
                fail("candidate lattice index dimensions overflow");
            }
            out = CandidateLikelihoodOutput();
            const Clock::time_point totalStart = Clock::now();

            for (size_t candidate = 0; candidate < candidate_boxes01.size(); ++candidate) {
                const std::vector<float> &box = candidate_boxes01[candidate];
                if (box.size() != 4) {
                    fail("candidate " + std::to_string(candidate) + " needs four coordinates");
                }
                for (int index = 0; index < 4; ++index) {
                    if (!std::isfinite(box[static_cast<size_t>(index)])
                        || box[static_cast<size_t>(index)] < 0.0f
                        || box[static_cast<size_t>(index)] > 1.0f) {
                        fail("candidate " + std::to_string(candidate)
                             + " coordinates must be finite and inside [0, 1]");
                    }
                }
                if (!(box[0] < box[2]) || !(box[1] < box[3])) {
                    fail("candidate " + std::to_string(candidate)
                         + " must satisfy x1 < x2 and y1 < y2");
                }
            }

            CandidateLattice lattice = buildCandidateLattice(candidate_boxes01);

            std::vector<int32_t> baseTokens;
            Impl::stripLeadingVisionEnd(vision_end_and_task_tokens, baseTokens);
            if (baseTokens.empty()) fail("vision_end_and_task tokens carry no task prompt");

            // The head is conditioned on the actual task: the suffix is the task prompt and the
            // assistant turn, then `<ref>{label}</ref><box>`. Dropping baseTokens here would score
            // the answer against the image alone, so it is the first thing in the list and every
            // derived quantity below (headRows, the path positions, the projected-row range) comes
            // from this one token list.
            std::vector<int32_t> tokens = baseTokens;
            tokens.push_back(kRefToken);
            tokens.insert(tokens.end(), label_tokens.begin(), label_tokens.end());
            tokens.push_back(kRefEndToken);
            tokens.push_back(kBoxToken);
            const size_t headRows = tokens.size();
            // The tree shares rows among candidates. Check the actual deduplicated
            // size against the owning attention kernel before allocating its mask.
            if (headRows > static_cast<size_t>(kAttentionKeyCapacity)
                || lattice.tokens.size() > static_cast<size_t>(kAttentionKeyCapacity) - headRows) {
                fail("candidate suffix exceeds the 8192-key attention capacity");
            }
            tokens.insert(tokens.end(), lattice.tokens.begin(), lattice.tokens.end());
            const size_t rows = tokens.size();

            int maskWords = 0;
            const std::vector<uint32_t> mask = buildCandidateMask(headRows, lattice, maskWords);
            if (static_cast<size_t>(maskWords) * 32 < rows - headRows) {
                fail("internal candidate lattice mask is too short");
            }

            WeVisImageCacheEntry &entry = impl_->acquireImage(
                image_bytes, image_len, min_pixels, max_pixels, system_and_vision_start_tokens,
                out.prefix);
            impl_->checkAttentionCapacity(entry, rows);
            impl_->prepareSession(entry.prefixTokens + static_cast<int>(rows));
            impl_->requireSessionCapacity(entry, rows);
            impl_->loadPrefixFromEntry(entry);

            Impl::LayerScratch scratch = impl_->allocateLayerScratch(static_cast<uint32_t>(rows));
            id<MTLBuffer> maskBuffer = impl_->allocate(mask.size() * sizeof(uint32_t));
            memcpy(maskBuffer.contents, mask.data(), mask.size() * sizeof(uint32_t));

            impl_->throwIfCancelled("before candidate lattice prefill");
            Impl::Phase phase = impl_->begin();
            Impl::TreeRun run = impl_->prefillTree(phase, scratch, entry, tokens,
                                                   static_cast<uint32_t>(headRows), lattice.depths,
                                                   maskBuffer, static_cast<uint32_t>(maskWords));
            out.forward_ms = impl_->finish(phase, "candidate lattice prefill");

            // Raw logits, read through the shared-storage buffer the lm_head just wrote. Logits row
            // 0 is the last head row (`<box>`, which predicts the first coordinate token) and
            // logits row 1 + t is tree row t.
            const int32_t treeRows = static_cast<int32_t>(lattice.tokens.size());
            const int32_t logitsRows = treeRows + 1;
            if (run.projectedRows != static_cast<uint32_t>(logitsRows)
                || run.partition.length != static_cast<NSUInteger>(logitsRows) * sizeof(float)
                || run.logits.length != static_cast<NSUInteger>(logitsRows) * kVocabulary * sizeof(float)) {
                fail("candidate logits and partition dimensions do not match the lattice");
            }
            const float *logits = static_cast<const float *>(run.logits.contents);
            // The full-vocabulary partition of each projected row was reduced on the GPU
            // (wevis_row_logsumexp_f32) inside the phase that finish() already joined, so the host
            // reads one value per row instead of scanning a vocabulary row twice on the CPU.
            const float *partition = static_cast<const float *>(run.partition.contents);
            impl_->throwIfCancelled("before candidate log probabilities");
            std::vector<double> rowDenominator(static_cast<size_t>(logitsRows), 0.0);
            for (int32_t row = 0; row < logitsRows; ++row) {
                const float reduced = partition[static_cast<size_t>(row)];
                if (!std::isfinite(reduced)) {
                    fail("candidate softmax denominator is not finite at logits row "
                         + std::to_string(row) + ": " + std::to_string(reduced));
                }
                rowDenominator[static_cast<size_t>(row)] = static_cast<double>(reduced);
            }
            // log P(token | context of logitsRow): the full-vocabulary log-softmax entry. Computed
            // once per (row, token) and reused, because the lattice visits the same row for several
            // corners. Each value is one scattered read of the requested (row, token) out of the
            // shared logits buffer, so the host touches exactly the logits it scores and no
            // vocabulary row is copied or walked here.
            std::unordered_map<uint64_t, double> tokenLogProbabilities;
            const auto logProbability = [&](int32_t logitsRow, int32_t token) {
                if (logitsRow < 0 || logitsRow > treeRows) {
                    fail("internal candidate logits row is out of range: "
                         + std::to_string(logitsRow));
                }
                if (token < 0 || token >= kVocabulary) {
                    fail("candidate coordinate token is outside the vocabulary: "
                         + std::to_string(token));
                }
                const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(logitsRow)) << 32)
                    | static_cast<uint64_t>(static_cast<uint32_t>(token));
                const auto found = tokenLogProbabilities.find(key);
                if (found != tokenLogProbabilities.end()) return found->second;
                const double value =
                    static_cast<double>(logits[static_cast<size_t>(logitsRow) * kVocabulary
                                              + static_cast<size_t>(token)])
                    - rowDenominator[static_cast<size_t>(logitsRow)];
                if (!std::isfinite(value)) {
                    fail("candidate coordinate-token log probability is not finite: "
                         + std::to_string(value));
                }
                tokenLogProbabilities.emplace(key, value);
                return value;
            };

            out.joint_log_probabilities.reserve(candidate_boxes01.size());
            out.nearest_bin_log_probabilities.reserve(candidate_boxes01.size());
            out.corner_weights.reserve(candidate_boxes01.size() * kLatticeCorners);
            out.nearest_bin_tokens.reserve(candidate_boxes01.size() * kLatticeDepths);
            out.nearest_bin_token_log_probs.reserve(candidate_boxes01.size() * kLatticeDepths);

            for (size_t candidate = 0; candidate < candidate_boxes01.size(); ++candidate) {
                impl_->throwIfCancelled("during candidate scoring");
                const NeighbourBins &bins = lattice.bins[candidate];

                // Near-bin interpolation over the 16 corners, exactly as
                // score_box_lattice_tree does: log(w_corner) + the four-term path sum, combined
                // with logsumexp. A corner off the lattice has weight 0 and contributes no term.
                std::vector<double> terms;
                terms.reserve(kLatticeCorners);
                double totalWeight = 0.0;
                for (int corner = 0; corner < kLatticeCorners; ++corner) {
                    const double weight = latticeCornerWeight(bins, corner);
                    out.corner_weights.push_back(weight);
                    if (!(weight > 0.0)) continue;
                    totalWeight += weight;
                    double total = std::log(weight);
                    for (int depth = 0; depth < kLatticeDepths; ++depth) {
                        const bool highBit =
                            ((corner >> (kLatticeDepths - 1 - depth)) & 1) != 0;
                        const int32_t token =
                            kCoordBaseToken + (highBit ? bins.high[depth] : bins.low[depth]);
                        int32_t logitsRow = 0;
                        if (depth > 0) {
                            const int local = corner >> (kLatticeDepths - depth);
                            const int32_t node =
                                lattice.node(static_cast<int>(candidate), depth - 1, local);
                            if (node < 0) fail("internal candidate lattice node is missing");
                            logitsRow = 1 + node;
                        }
                        total += logProbability(logitsRow, token);
                    }
                    terms.push_back(total);
                }
                if (terms.empty()) {
                    fail("candidate " + std::to_string(candidate)
                         + " has no corner on the lattice");
                }
                if (!(std::fabs(totalWeight - 1.0) <= kProbabilitySlack)) {
                    fail("candidate " + std::to_string(candidate)
                         + " interpolation weights do not sum to one: "
                         + std::to_string(totalWeight));
                }
                double maximum = -INFINITY;
                for (double term : terms) maximum = std::max(maximum, term);
                double sum = 0.0;
                for (double term : terms) sum += std::exp(term - maximum);
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    fail("candidate " + std::to_string(candidate)
                         + " corner sum is nonfinite or not positive");
                }
                const double joint = maximum + std::log(sum);
                if (!std::isfinite(joint)) {
                    fail("candidate " + std::to_string(candidate)
                         + " joint log probability is not finite: " + std::to_string(joint));
                }
                out.joint_log_probabilities.push_back(joint);

                // The quantized box: a single corner of the same lattice, scored as a plain
                // four-token joint conditional with no interpolation weight. It is reported with
                // its four tokens and its four raw terms so the sum is checkable and no
                // interpolation can be mistaken for it.
                const int nearestCorner = lattice.nearestCorner[candidate];
                if (!(latticeCornerWeight(bins, nearestCorner) > 0.0)) {
                    fail("candidate " + std::to_string(candidate)
                         + " nearest bin is not on the lattice");
                }
                double nearest = 0.0;
                for (int depth = 0; depth < kLatticeDepths; ++depth) {
                    const bool highBit = ((nearestCorner >> (kLatticeDepths - 1 - depth)) & 1) != 0;
                    const int32_t token =
                        kCoordBaseToken + (highBit ? bins.high[depth] : bins.low[depth]);
                    int32_t logitsRow = 0;
                    if (depth > 0) {
                        const int local = nearestCorner >> (kLatticeDepths - depth);
                        const int32_t node =
                            lattice.node(static_cast<int>(candidate), depth - 1, local);
                        if (node < 0) fail("internal candidate lattice node is missing");
                        logitsRow = 1 + node;
                    }
                    const double term = logProbability(logitsRow, token);
                    out.nearest_bin_tokens.push_back(token);
                    out.nearest_bin_token_log_probs.push_back(term);
                    nearest += term;
                }
                if (!std::isfinite(nearest)) {
                    fail("candidate " + std::to_string(candidate)
                         + " quantized log probability is not finite: " + std::to_string(nearest));
                }
                out.nearest_bin_log_probabilities.push_back(nearest);
            }

            // Normalisation over the supplied candidate set only: a softmax of the same joint log
            // probabilities, which preserves their order and adds no threshold.
            double maximum = -INFINITY;
            for (double value : out.joint_log_probabilities) maximum = std::max(maximum, value);
            double sum = 0.0;
            for (double value : out.joint_log_probabilities) sum += std::exp(value - maximum);
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                fail("choice denominator is nonfinite or not positive: " + std::to_string(sum));
            }
            out.choice_log_normalizer = maximum + std::log(sum);
            if (!std::isfinite(out.choice_log_normalizer)) {
                fail("choice log normalizer is not finite");
            }
            out.choice_probabilities.reserve(out.joint_log_probabilities.size());
            double choiceTotal = 0.0;
            int best = 0;
            for (size_t candidate = 0; candidate < out.joint_log_probabilities.size(); ++candidate) {
                const double probability = std::exp(
                    out.joint_log_probabilities[candidate] - out.choice_log_normalizer);
                if (!std::isfinite(probability) || probability < 0.0
                    || probability > 1.0 + kProbabilitySlack) {
                    fail("candidate " + std::to_string(candidate)
                         + " choice probability is outside [0, 1]: " + std::to_string(probability));
                }
                out.choice_probabilities.push_back(probability);
                choiceTotal += probability;
                if (out.joint_log_probabilities[candidate]
                    > out.joint_log_probabilities[static_cast<size_t>(best)]) {
                    best = static_cast<int>(candidate);
                }
            }
            if (!(std::fabs(choiceTotal - 1.0) <= 1e-9)) {
                fail("choice probabilities do not sum to one: " + std::to_string(choiceTotal));
            }
            out.best_index = best;
            out.candidate_count = static_cast<int>(candidate_boxes01.size());
            out.tree_rows = treeRows;
            out.head_rows = static_cast<int>(headRows);
            out.corner_count = kLatticeCorners;
            out.total_ms = millisecondsSince(totalStart);
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}

bool wevis::WeVisNativeRuntime::decode_masks_for_cached_image(
    const std::string &image_sha256, int min_pixels, int max_pixels, int src_width, int src_height,
    const float *t_seg, const float *boxes01, int num_queries, DecoderOutput &decoder_out,
    std::vector<std::vector<uint8_t>> &alphas_u8, std::string &error) {
    @autoreleasepool {
        try {
            if (impl_ == nullptr || !impl_->loaded) fail("runtime is not loaded");
            if (num_queries < 1) fail("num_queries must be positive");
            if (t_seg == nullptr || boxes01 == nullptr) fail("t_seg and boxes01 must not be null");
            WeVisImageCacheEntry &entry =
                impl_->findCachedImage(image_sha256, min_pixels, max_pixels);
            if (src_width != entry.sourceWidth || src_height != entry.sourceHeight) {
                fail("cached image is " + std::to_string(entry.sourceWidth) + "x"
                     + std::to_string(entry.sourceHeight) + ", the request says "
                     + std::to_string(src_width) + "x" + std::to_string(src_height));
            }
            impl_->runDecoder(entry, t_seg, boxes01, num_queries, decoder_out);
            const size_t canvas =
                static_cast<size_t>(decoder_out.height) * static_cast<size_t>(decoder_out.width);
            if (decoder_out.mask_logits.size() < canvas * static_cast<size_t>(num_queries)) {
                fail("mask decoder returned " + std::to_string(decoder_out.mask_logits.size())
                     + " canvas values for " + std::to_string(num_queries) + " queries");
            }
            alphas_u8.assign(static_cast<size_t>(num_queries), std::vector<uint8_t>());
            for (int query = 0; query < num_queries; ++query) {
                alphaFromMaskLogits(decoder_out.mask_logits.data() + canvas * query,
                                    decoder_out.width, decoder_out.height, src_width, src_height,
                                    alphas_u8[static_cast<size_t>(query)]);
            }
            return true;
        } catch (const std::exception &failure) {
            error = failure.what();
            return false;
        }
    }
}
