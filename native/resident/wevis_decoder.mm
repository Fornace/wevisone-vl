// WeVisOne-VL mask decoder: FP32 CPU port of trainer/wevis/mask_decoder.py.
//
// The operator set mirrors the PyTorch reference exactly: convolution, group
// norm, layer norm, erf GELU, pixel shuffle, bilinear resize, adaptive average
// pool, transposed convolution, multi-head self attention and multi-scale
// deformable attention. All matmuls run through Accelerate (cblas_sgemm) and all
// vector math through vDSP/vForce; the weights are mmapped from the released
// safetensors artifact and never copied.
//
// Builds as Objective-C++ (or plain C++): clang++ -std=c++17 -O2 \
//   -framework Accelerate wevis_decoder.mm

#include "wevis_decoder.h"

#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonCrypto.h>

// The classic CBLAS entry points are still the only ones exported without
// ACCELERATE_NEW_LAPACK; their deprecation notices are noise here.
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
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
constexpr int kLatent = 512;   // S/2 canvas and coarse canvas
constexpr int kImage = 1024;   // S/1 canvas
constexpr int kStem = 512;     // RGB stem output
constexpr float kGnEps = 1e-5f;
constexpr float kLnEps = 1e-5f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr size_t kExpectedTensors = 296;
constexpr size_t kExpectedParams = 9511460;
constexpr const char * kExpectedSha256 =
    "91a77cebbf7dd74deaad7185ebe04bb3b9777af5411eee3eaf4b811f8b4d1d70";

template <class... A>
std::string fmt(const char * f, A... a) {
    char buf[224];
    std::snprintf(buf, sizeof(buf), f, a...);
    return std::string(buf);
}

// Cancellation probe for the decode path. Every call site sits on a mathematically safe boundary:
// between two complete operations, or between independent slices of one element-wise pass. No
// probe ever lands inside a running BLAS kernel, so a stopped decode leaves no operand that a
// later stage could consume. The thrown text is the decoder's own error, prefixed exactly once.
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

    const float * get(const std::string & name, const std::vector<int64_t> & shape) const {
        return need(name, shape).data;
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
        // number / true / false / null
        while (p < end && *p != ',' && *p != '}' && *p != ']') ++p;
    }
};

// SHA-256 over `len` bytes. `cancellation`, when non-null, is polled at every chunk boundary
// including before the digest is finalised: a requested flag throws instead of returning a digest
// for bytes the load did not read.
std::string sha256_hex(const void * data, size_t len, const std::atomic<bool> * cancellation) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const unsigned char * p = static_cast<const unsigned char *>(data);
    size_t left = len;
    for (;;) {
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            throw std::runtime_error("cancelled: decoder safetensors sha256");
        }
        if (left == 0) break;
        const CC_LONG chunk = static_cast<CC_LONG>(left > (1u << 24) ? (1u << 24) : left);
        CC_SHA256_Update(&ctx, p, chunk);
        p += chunk;
        left -= chunk;
    }
    CC_SHA256_Final(digest, &ctx);
    static const char * hex = "0123456789abcdef";
    std::string out(CC_SHA256_DIGEST_LENGTH * 2, '0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 0x0F];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Activations, channel-major [C][H][W].
// ---------------------------------------------------------------------------
struct Mat {
    int c = 0;
    int h = 0;
    int w = 0;
    std::vector<float> v;

    void reset(int cc, int hh, int ww) {
        c = cc;
        h = hh;
        w = ww;
        v.assign(static_cast<size_t>(c) * h * w, 0.0f);
    }
    int plane() const { return h * w; }
    size_t n() const { return static_cast<size_t>(c) * h * w; }
    float * ch(int i) { return v.data() + static_cast<size_t>(i) * h * w; }
    const float * ch(int i) const { return v.data() + static_cast<size_t>(i) * h * w; }
    void release() {
        std::vector<float>().swap(v);
        c = h = w = 0;
    }
};


void add_inplace(Mat & a, const Mat & b) {
    if (a.v.size() != b.v.size()) throw std::runtime_error("wevis_decoder: add shape mismatch");
    vDSP_vadd(a.v.data(), 1, b.v.data(), 1, a.v.data(), 1, static_cast<vDSP_Length>(a.v.size()));
}

void add_bias(Mat & m, const float * bias) {
    const vDSP_Length p = static_cast<vDSP_Length>(m.plane());
    for (int c = 0; c < m.c; ++c) {
        float b = bias[c];
        vDSP_vsadd(m.ch(c), 1, &b, m.ch(c), 1, p);
    }
}

// Row-wise bias for token matrices laid out as [rows][1][dim].
void add_bias_rows(Mat & m, const float * bias) {
    const vDSP_Length dim = static_cast<vDSP_Length>(m.plane());
    for (int r = 0; r < m.c; ++r) {
        vDSP_vadd(m.ch(r), 1, bias, 1, m.ch(r), 1, dim);
    }
}

// Element-wise, so a chunk boundary is a safe stop: each element keeps its own identical
// expression and no partial reduction is ever left behind.
void gelu_inplace(float * p, size_t n, const std::atomic<bool> * cancellation, const char * stage) {
    constexpr size_t kChunk = 1u << 21;
    for (size_t i = 0; i < n; i += kChunk) {
        check_cancelled(cancellation, stage);
        const size_t end = std::min(n, i + kChunk);
        for (size_t j = i; j < end; ++j) {
            const float x = p[j];
            p[j] = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        }
    }
}

void gelu(Mat & m, const std::atomic<bool> * cancellation, const char * stage) {
    gelu_inplace(m.v.data(), m.v.size(), cancellation, stage);
}

void sigmoid_into(const Mat & in, Mat & out) {
    out.reset(in.c, in.h, in.w);
    for (size_t i = 0; i < in.v.size(); ++i) {
        out.v[i] = 1.0f / (1.0f + std::exp(-in.v[i]));
    }
}

// C[M,N] = alpha * A[M,K] * B[K,N] + beta * C   (row major)
void gemm_nn(int M, int N, int K, const float * A, int lda, const float * B, int ldb,
             float * C, int ldc, float alpha, float beta) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha, A, lda, B, ldb,
                beta, C, ldc);
}

// C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C   (row major)
void gemm_nt(int M, int N, int K, const float * A, int lda, const float * B, int ldb,
             float * C, int ldc, float alpha = 1.0f, float beta = 0.0f) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, alpha, A, lda, B, ldb,
                beta, C, ldc);
}

int gn_groups(int channels, int requested) {
    int g = std::min(requested, channels);
    while (g > 1 && (channels % g) != 0) --g;
    return g;
}

void group_norm_inplace(Mat & m, const float * w, const float * b, int groups, float eps,
                        const std::atomic<bool> * cancellation, const char * stage) {
    const int gs = m.c / groups;
    const int p = m.plane();
    const double count = static_cast<double>(gs) * p;
    for (int g = 0; g < groups; ++g) {
        // One group is one complete statistics reduction plus one affine pass, so the boundary
        // between groups is where a stop can land without touching a group's own arithmetic.
        check_cancelled(cancellation, stage);
        double sum = 0.0;
        double sumsq = 0.0;
        for (int c = g * gs; c < (g + 1) * gs; ++c) {
            const float * s = m.ch(c);
            for (int i = 0; i < p; ++i) {
                const double x = s[i];
                sum += x;
                sumsq += x * x;
            }
        }
        const double mean = sum / count;
        double var = sumsq / count - mean * mean;
        if (var < 0.0) var = 0.0;
        const float rstd = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
        for (int c = g * gs; c < (g + 1) * gs; ++c) {
            const float scale = rstd * w[c];
            const float offset = b[c] - static_cast<float>(mean) * scale;
            float * s = m.ch(c);
            vDSP_vsmsa(s, 1, &scale, &offset, s, 1, static_cast<vDSP_Length>(p));
        }
    }
}

// LayerNorm over the channel axis of a [C][H][W] map (token-wise normalization).
void layer_norm_channels_inplace(Mat & m, const float * w, const float * b, float eps) {
    const int p = m.plane();
    const int c = m.c;
    for (int i = 0; i < p; ++i) {
        double sum = 0.0;
        double sumsq = 0.0;
        for (int ci = 0; ci < c; ++ci) {
            const double x = m.v[static_cast<size_t>(ci) * p + i];
            sum += x;
            sumsq += x * x;
        }
        const double mean = sum / c;
        double var = sumsq / c - mean * mean;
        if (var < 0.0) var = 0.0;
        const float rstd = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
        for (int ci = 0; ci < c; ++ci) {
            const size_t at = static_cast<size_t>(ci) * p + i;
            m.v[at] = static_cast<float>((static_cast<double>(m.v[at]) - mean) * rstd) * w[ci] + b[ci];
        }
    }
}

// LayerNorm over the trailing axis of a [rows][dim] matrix.
void layer_norm_rows_inplace(float * x, int rows, int dim, const float * w, const float * b,
                             float eps) {
    for (int r = 0; r < rows; ++r) {
        float * row = x + static_cast<size_t>(r) * dim;
        double sum = 0.0;
        double sumsq = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double t = row[i];
            sum += t;
            sumsq += t * t;
        }
        const double mean = sum / dim;
        double var = sumsq / dim - mean * mean;
        if (var < 0.0) var = 0.0;
        const float rstd = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
        for (int i = 0; i < dim; ++i) {
            row[i] = static_cast<float>((static_cast<double>(row[i]) - mean) * rstd) * w[i] + b[i];
        }
    }
}

void conv1x1_into(const Mat & in, const float * w, const float * bias, Mat & out, int cout) {
    out.reset(cout, in.h, in.w);
    gemm_nn(cout, in.plane(), in.c, w, in.c, in.v.data(), in.plane(), out.v.data(), in.plane(),
            1.0f, 0.0f);
    if (bias) add_bias(out, bias);
}

// Concatenated 1x1 convolution: the weight row is [sum(block.c)] wide and the
// blocks contribute in order, matching torch.cat along the channel axis.
void conv1x1_stack(const std::vector<const Mat *> & blocks, int cout, const float * w,
                   int ktotal, const float * bias, Mat & out) {
    const int p = blocks[0]->plane();
    out.reset(cout, blocks[0]->h, blocks[0]->w);
    int k = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        const Mat & b = *blocks[i];
        if (b.plane() != p) throw std::runtime_error("wevis_decoder: stack plane mismatch");
        gemm_nn(cout, p, b.c, w + k, ktotal, b.v.data(), p, out.v.data(), p, 1.0f,
                i == 0 ? 0.0f : 1.0f);
        k += b.c;
    }
    if (k != ktotal) throw std::runtime_error("wevis_decoder: stack channel mismatch");
    if (bias) add_bias(out, bias);
}

void conv3x3_into(const Mat & in, const float * w, const float * bias, int stride, int cout,
                  Mat & out, std::vector<float> & col, const std::atomic<bool> * cancellation,
                  const char * stage) {
    const int IH = in.h;
    const int IW = in.w;
    const int OH = (IH + 2 - 3) / stride + 1;
    const int OW = (IW + 2 - 3) / stride + 1;
    out.reset(cout, OH, OW);
    const int K = 9 * in.c;
    const size_t budget = 6u << 20;
    int rb = static_cast<int>(std::max<size_t>(1, std::min<size_t>(
        static_cast<size_t>(OH), budget / static_cast<size_t>(K * OW))));
    col.resize(static_cast<size_t>(K) * rb * OW);
    const int plane = OH * OW;
    for (int r0 = 0; r0 < OH; r0 += rb) {
        // Each row batch is one im2col fill plus one gemm writing its own output rows, so the
        // stop points sit between complete gemms and never inside one.
        check_cancelled(cancellation, stage);
        const int rows = std::min(rb, OH - r0);
        const int N = rows * OW;
        for (int ci = 0; ci < in.c; ++ci) {
            const float * src = in.ch(ci);
            for (int kh = 0; kh < 3; ++kh) {
                for (int i = 0; i < rows; ++i) {
                    const int ih = (r0 + i) * stride + kh - 1;
                    for (int kw = 0; kw < 3; ++kw) {
                        float * dst = col.data() +
                            (static_cast<size_t>(ci * 9 + kh * 3 + kw) * N + static_cast<size_t>(i) * OW);
                        if (ih < 0 || ih >= IH) {
                            std::memset(dst, 0, sizeof(float) * OW);
                            continue;
                        }
                        const float * s = src + static_cast<size_t>(ih) * IW;
                        if (stride == 1) {
                            if (kw == 1) {
                                std::memcpy(dst, s, sizeof(float) * OW);
                            } else if (kw == 0) {
                                dst[0] = 0.0f;
                                if (OW > 1) std::memcpy(dst + 1, s, sizeof(float) * (OW - 1));
                            } else {
                                std::memcpy(dst, s + 1, sizeof(float) * (OW - 1));
                                dst[OW - 1] = 0.0f;
                            }
                        } else {
                            for (int j = 0; j < OW; ++j) {
                                const int iw = j * stride + kw - 1;
                                dst[j] = (iw >= 0 && iw < IW) ? s[iw] : 0.0f;
                            }
                        }
                    }
                }
            }
        }
        gemm_nn(cout, N, K, w, K, col.data(), N, out.v.data() + static_cast<size_t>(r0) * OW,
                plane, 1.0f, 0.0f);
    }
    if (bias) add_bias(out, bias);
}

void depthwise3x3_into(const Mat & in, const float * w, Mat & out,
                       const std::atomic<bool> * cancellation, const char * stage) {
    const int H = in.h;
    const int W = in.w;
    out.reset(in.c, H, W);
    for (int c = 0; c < in.c; ++c) {
        check_cancelled(cancellation, stage);
        const float * s = in.ch(c);
        float * d = out.ch(c);
        const float * k = w + static_cast<size_t>(c) * 9;
        for (int y = 0; y < H; ++y) {
            float * dr = d + static_cast<size_t>(y) * W;
            for (int x = 0; x < W; ++x) {
                float acc = 0.0f;
                for (int kh = 0; kh < 3; ++kh) {
                    const int yy = y + kh - 1;
                    if (yy < 0 || yy >= H) continue;
                    const float * sr = s + static_cast<size_t>(yy) * W;
                    const float * kr = k + kh * 3;
                    const int xl = x - 1;
                    const int xr = x + 1;
                    if (xl >= 0) acc += sr[xl] * kr[0];
                    acc += sr[x] * kr[1];
                    if (xr < W) acc += sr[xr] * kr[2];
                }
                dr[x] = acc;
            }
        }
    }
}

void pixel_shuffle2x(const Mat & in, Mat & out, const std::atomic<bool> * cancellation,
                     const char * stage) {
    const int C = in.c / 4;
    const int H = in.h;
    const int W = in.w;
    out.reset(C, 2 * H, 2 * W);
    for (int c = 0; c < C; ++c) {
        check_cancelled(cancellation, stage);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const float * s = in.ch(c * 4 + i * 2 + j);
                for (int y = 0; y < H; ++y) {
                    float * d = out.ch(c) + static_cast<size_t>(2 * y + i) * (2 * W);
                    for (int x = 0; x < W; ++x) d[2 * x + j] = s[static_cast<size_t>(y) * W + x];
                }
            }
        }
    }
}

void resize_bilinear(const Mat & in, int oh, int ow, Mat & out,
                     const std::atomic<bool> * cancellation, const char * stage) {
    if (in.h == oh && in.w == ow) {
        out = in;
        return;
    }
    out.reset(in.c, oh, ow);
    const float sh = static_cast<float>(in.h) / static_cast<float>(oh);
    const float sw = static_cast<float>(in.w) / static_cast<float>(ow);
    std::vector<int> ix0(ow), ix1(ow);
    std::vector<float> lx(ow);
    for (int j = 0; j < ow; ++j) {
        float r = sw * (static_cast<float>(j) + 0.5f) - 0.5f;
        if (r < 0.0f) r = 0.0f;
        int i0 = static_cast<int>(r);
        if (i0 >= in.w) i0 = in.w - 1;
        const int i1 = (i0 < in.w - 1) ? i0 + 1 : i0;
        ix0[j] = i0;
        ix1[j] = i1;
        lx[j] = r - static_cast<float>(i0);
    }
    for (int c = 0; c < in.c; ++c) {
        check_cancelled(cancellation, stage);
        const float * s = in.ch(c);
        float * d = out.ch(c);
        for (int i = 0; i < oh; ++i) {
            float r = sh * (static_cast<float>(i) + 0.5f) - 0.5f;
            if (r < 0.0f) r = 0.0f;
            int y0 = static_cast<int>(r);
            if (y0 >= in.h) y0 = in.h - 1;
            const int y1 = (y0 < in.h - 1) ? y0 + 1 : y0;
            const float ly = r - static_cast<float>(y0);
            const float l0 = 1.0f - ly;
            const float * r0p = s + static_cast<size_t>(y0) * in.w;
            const float * r1p = s + static_cast<size_t>(y1) * in.w;
            float * dp = d + static_cast<size_t>(i) * ow;
            for (int j = 0; j < ow; ++j) {
                const float a0 = r0p[ix0[j]];
                const float a1 = r0p[ix1[j]];
                const float b0 = r1p[ix0[j]];
                const float b1 = r1p[ix1[j]];
                const float w0 = 1.0f - lx[j];
                const float top = w0 * a0 + lx[j] * a1;
                const float bot = w0 * b0 + lx[j] * b1;
                dp[j] = l0 * top + ly * bot;
            }
        }
    }
}

void adaptive_avg_pool(const Mat & in, int oh, int ow, Mat & out) {
    out.reset(in.c, oh, ow);
    const int IH = in.h;
    const int IW = in.w;
    for (int c = 0; c < in.c; ++c) {
        const float * s = in.ch(c);
        float * d = out.ch(c);
        for (int i = 0; i < oh; ++i) {
            const int y0 = static_cast<int>((static_cast<int64_t>(i) * IH) / oh);
            const int y1 = static_cast<int>(((static_cast<int64_t>(i) + 1) * IH + oh - 1) / oh);
            for (int j = 0; j < ow; ++j) {
                const int x0 = static_cast<int>((static_cast<int64_t>(j) * IW) / ow);
                const int x1 = static_cast<int>(((static_cast<int64_t>(j) + 1) * IW + ow - 1) / ow);
                double acc = 0.0;
                for (int y = y0; y < y1; ++y) {
                    const float * sr = s + static_cast<size_t>(y) * IW;
                    for (int x = x0; x < x1; ++x) acc += sr[x];
                }
                d[static_cast<size_t>(i) * ow + j] =
                    static_cast<float>(acc / (static_cast<double>(y1 - y0) * (x1 - x0)));
            }
        }
    }
}

// ConvTranspose2d(C, C, kernel_size=4, stride=2, padding=1, bias=False).
void conv_transpose4s2_into(const Mat & in, const float * w, Mat & out, std::vector<float> & ws,
                            std::vector<float> & g, const std::atomic<bool> * cancellation,
                            const char * stage) {
    const int ic = in.c;
    const int oc = in.c;
    const int IH = in.h;
    const int IW = in.w;
    const int OH = 2 * IH;
    const int OW = 2 * IW;
    const int p = IH * IW;
    out.reset(oc, OH, OW);
    ws.resize(static_cast<size_t>(oc) * ic);
    g.resize(static_cast<size_t>(oc) * p);
    for (int kh = 0; kh < 4; ++kh) {
        for (int kw = 0; kw < 4; ++kw) {
            // One (kh, kw) tap is one gemm plus its own scatter, so the taps are separable.
            check_cancelled(cancellation, stage);
            for (int o = 0; o < oc; ++o) {
                for (int i = 0; i < ic; ++i) {
                    ws[static_cast<size_t>(o) * ic + i] =
                        w[((static_cast<size_t>(i) * oc + o) * 4 + kh) * 4 + kw];
                }
            }
            gemm_nn(oc, p, ic, ws.data(), ic, in.v.data(), p, g.data(), p, 1.0f, 0.0f);
            for (int o = 0; o < oc; ++o) {
                const float * gs = g.data() + static_cast<size_t>(o) * p;
                float * d = out.ch(o);
                for (int y = 0; y < IH; ++y) {
                    const int oy = 2 * y + kh - 1;
                    if (oy < 0 || oy >= OH) continue;
                    float * dr = d + static_cast<size_t>(oy) * OW;
                    const float * gr = gs + static_cast<size_t>(y) * IW;
                    for (int x = 0; x < IW; ++x) {
                        const int ox = 2 * x + kw - 1;
                        if (ox >= 0 && ox < OW) dr[ox] += gr[x];
                    }
                }
            }
        }
    }
}

// PositionEmbeddingSine2D from mask_decoder.py.
void sine_position(int h, int w, Mat & pos) {
    pos.reset(kHidden, h, w);
    float dimt[kPosFeats];
    for (int i = 0; i < kPosFeats; ++i) {
        const float e = (2.0f * static_cast<float>(i / 2)) / static_cast<float>(kPosFeats);
        dimt[i] = powf(10000.0f, e);
    }
    std::vector<float> yv(h), xv(w);
    for (int i = 0; i < h; ++i) {
        yv[i] = (static_cast<float>(i) + 0.5f) / static_cast<float>(h) * kTwoPi;
    }
    for (int j = 0; j < w; ++j) {
        xv[j] = (static_cast<float>(j) + 0.5f) / static_cast<float>(w) * kTwoPi;
    }
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            const size_t at = static_cast<size_t>(i) * w + j;
            for (int m = 0; m < kPosFeats / 2; ++m) {
                const int c = 2 * m;
                const float ang_y = yv[i] / dimt[c];
                const float ang_x = xv[j] / dimt[c];
                pos.v[static_cast<size_t>(c) * pos.plane() + at] = sinf(ang_y);
                pos.v[static_cast<size_t>(c + 1) * pos.plane() + at] = cosf(ang_y);
                pos.v[static_cast<size_t>(kPosFeats + c) * pos.plane() + at] = sinf(ang_x);
                pos.v[static_cast<size_t>(kPosFeats + c + 1) * pos.plane() + at] = cosf(ang_x);
            }
        }
    }
}

// BoxFourierEncoder: [x1, y1, w, h] fixed-frequency encoding, 4 * 64 = 256 wide.
void box_fourier(const float * box, float * out256) {
    const float x1 = box[0];
    const float y1 = box[1];
    const float x2 = box[2];
    const float y2 = box[3];
    const float width = std::max(x2 - x1, 1e-6f);
    const float height = std::max(y2 - y1, 1e-6f);
    const float enc_w = 0.2f * std::log(width) + 0.5f;
    const float enc_h = 0.2f * std::log(height) + 0.5f;
    const float values[4] = {x1, y1, enc_w, enc_h};
    for (int k = 0; k < 4; ++k) {
        const float v = values[k];
        for (int i = 0; i < kFourier; ++i) {
            const float freq = powf(2.0f, static_cast<float>(i));
            const float ang = kTwoPi * v * freq;
            out256[k * 2 * kFourier + i] = sinf(ang);
            out256[k * 2 * kFourier + kFourier + i] = cosf(ang);
        }
    }
}

// ---------------------------------------------------------------------------
// Decoder state.
// ---------------------------------------------------------------------------
struct Params {
    int num_queries = 0;
    int grid_h = 0;
    int grid_w = 0;
    const float * image = nullptr;
    const float * taps[kLevels] = {nullptr, nullptr, nullptr, nullptr};
    const float * t_seg = nullptr;
    const float * boxes01 = nullptr;
    // The caller's bound-session flag. Every stage below polls it; null means "not cancellable".
    const std::atomic<bool> * cancellation = nullptr;
};

struct Runner {
    const Table & T;
    const Params & in;

    // Stop point for one complete stage, block or slice. The thrown text names that boundary.
    void cancel(const char * stage) const { check_cancelled(in.cancellation, stage); }

    // Visual encoder ------------------------------------------------------
    void run_visual_encoder(Mat enc[kLevels]) {
        const int gh = in.grid_h;
        const int gw = in.grid_w;
        Mat proj[kLevels];
        Mat pos[kLevels];
        const float * level_embed = T.get("visual_encoder.level_embed", {kLevels, kHidden});
        for (int l = 0; l < kLevels; ++l) {
            cancel("vision encoder input projection");
            Mat src;
            src.reset(kVisionDim, gh, gw);
            const float * tap = in.taps[l];
            for (int c = 0; c < kVisionDim; ++c) {
                std::memcpy(src.ch(c), tap + static_cast<size_t>(c) * gh * gw,
                            sizeof(float) * gh * gw);
            }
            const float * w = T.get(fmt("visual_encoder.input_proj.%d.0.weight", l),
                                    {kHidden, kVisionDim, 1, 1});
            proj[l].reset(kHidden, gh, gw);
            gemm_nn(kHidden, gh * gw, kVisionDim, w, kVisionDim, src.v.data(), gh * gw,
                    proj[l].v.data(), gh * gw, 1.0f, 0.0f);
            group_norm_inplace(proj[l],
                               T.get(fmt("visual_encoder.input_proj.%d.1.weight", l), {kHidden}),
                               T.get(fmt("visual_encoder.input_proj.%d.1.bias", l), {kHidden}),
                               gn_groups(kHidden, kGnGroups), kGnEps, in.cancellation,
                               "vision encoder input projection");
            sine_position(gh, gw, pos[l]);
            for (int c = 0; c < kHidden; ++c) {
                float b = level_embed[static_cast<size_t>(l) * kHidden + c];
                vDSP_vsadd(pos[l].ch(c), 1, &b, pos[l].ch(c), 1, static_cast<vDSP_Length>(gh * gw));
            }
        }
        for (int layer = 0; layer < kEncoderLayers; ++layer) {
            Mat mixed[kLevels];
            for (int l = 0; l < kLevels; ++l) {
                cancel("vision encoder depthwise");
                Mat t;
                t.reset(kHidden, gh, gw);
                vDSP_vadd(proj[l].v.data(), 1, pos[l].v.data(), 1, t.v.data(), 1,
                          static_cast<vDSP_Length>(proj[l].n()));
                Mat dw;
                depthwise3x3_into(t,
                    T.get(fmt("visual_encoder.encoder.layers.%d.depthwise.weight", layer),
                          {kHidden, 1, 3, 3}), dw, in.cancellation, "vision encoder depthwise");
                gelu(dw, in.cancellation, "vision encoder depthwise");
                const float * pw = T.get(fmt("visual_encoder.encoder.layers.%d.pointwise.weight", layer),
                                         {kHidden, kHidden, 1, 1});
                mixed[l].reset(kHidden, gh, gw);
                gemm_nn(kHidden, gh * gw, kHidden, pw, kHidden, dw.v.data(), gh * gw,
                        mixed[l].v.data(), gh * gw, 1.0f, 0.0f);
            }
            for (int l = 0; l < kLevels; ++l) {
                cancel("vision encoder feed forward");
                add_inplace(proj[l], mixed[l]);
                layer_norm_channels_inplace(
                    proj[l],
                    T.get(fmt("visual_encoder.encoder.layers.%d.norm1.weight", layer), {kHidden}),
                    T.get(fmt("visual_encoder.encoder.layers.%d.norm1.bias", layer), {kHidden}),
                    kLnEps);
                Mat h1;
                conv1x1_into(proj[l],
                             T.get(fmt("visual_encoder.encoder.layers.%d.linear1.weight", layer),
                                   {kFfn, kHidden}),
                             T.get(fmt("visual_encoder.encoder.layers.%d.linear1.bias", layer),
                                   {kFfn}),
                             h1, kFfn);
                gelu(h1, in.cancellation, "vision encoder feed forward");
                Mat h2;
                conv1x1_into(h1,
                             T.get(fmt("visual_encoder.encoder.layers.%d.linear2.weight", layer),
                                   {kHidden, kFfn}),
                             T.get(fmt("visual_encoder.encoder.layers.%d.linear2.bias", layer),
                                   {kHidden}),
                             h2, kHidden);
                add_inplace(proj[l], h2);
                layer_norm_channels_inplace(
                    proj[l],
                    T.get(fmt("visual_encoder.encoder.layers.%d.norm2.weight", layer), {kHidden}),
                    T.get(fmt("visual_encoder.encoder.layers.%d.norm2.bias", layer), {kHidden}),
                    kLnEps);
            }
        }
        for (int l = 0; l < kLevels; ++l) {
            enc[l] = std::move(proj[l]);
        }
    }

    // Query builder -------------------------------------------------------
    void run_query_builder(Mat & content, Mat & query_pos) {
        cancel("query builder");
        const int Q = in.num_queries;
        content.reset(Q, 1, kHidden);
        gemm_nt(Q, kHidden, kLlmDim, in.t_seg, kLlmDim,
                T.get("query_builder.content_proj.weight", {kHidden, kLlmDim}),
                kLlmDim, content.v.data(), kHidden);
        add_bias_rows(content, T.get("query_builder.content_proj.bias", {kHidden}));
        layer_norm_rows_inplace(content.v.data(), Q, kHidden,
                               T.get("query_builder.content_norm.weight", {kHidden}),
                               T.get("query_builder.content_norm.bias", {kHidden}), kLnEps);

        Mat boxfeat;
        boxfeat.reset(Q, 1, kFourierDim);
        for (int q = 0; q < Q; ++q) {
            box_fourier(in.boxes01 + static_cast<size_t>(q) * 4,
                        boxfeat.v.data() + static_cast<size_t>(q) * kFourierDim);
        }
        Mat h1;
        h1.reset(Q, 1, kHidden);
        gemm_nt(Q, kHidden, kFourierDim, boxfeat.v.data(), kFourierDim,
                T.get("query_builder.box_position.mlp.0.weight", {kHidden, kFourierDim}),
                kFourierDim, h1.v.data(), kHidden);
        add_bias_rows(h1, T.get("query_builder.box_position.mlp.0.bias", {kHidden}));
        gelu(h1, in.cancellation, "query builder");
        query_pos.reset(Q, 1, kHidden);
        gemm_nt(Q, kHidden, kHidden, h1.v.data(), kHidden,
                T.get("query_builder.box_position.mlp.2.weight", {kHidden, kHidden}),
                kHidden, query_pos.v.data(), kHidden);
        add_bias_rows(query_pos, T.get("query_builder.box_position.mlp.2.bias", {kHidden}));
        layer_norm_rows_inplace(query_pos.v.data(), Q, kHidden,
                                T.get("query_builder.position_norm.weight", {kHidden}),
                                T.get("query_builder.position_norm.bias", {kHidden}), kLnEps);
    }

    // Reference boxes: (cx, cy, w, h) per query, clamped to [0, 1].
    void reference_boxes(std::vector<float> & ref) const {
        const int Q = in.num_queries;
        ref.resize(static_cast<size_t>(Q) * 4);
        for (int q = 0; q < Q; ++q) {
            const float * b = in.boxes01 + static_cast<size_t>(q) * 4;
            float x1 = std::min(std::max(b[0], 0.0f), 1.0f);
            float y1 = std::min(std::max(b[1], 0.0f), 1.0f);
            float x2 = std::min(std::max(b[2], 0.0f), 1.0f);
            float y2 = std::min(std::max(b[3], 0.0f), 1.0f);
            ref[static_cast<size_t>(q) * 4 + 0] = (x1 + x2) * 0.5f;
            ref[static_cast<size_t>(q) * 4 + 1] = (y1 + y2) * 0.5f;
            ref[static_cast<size_t>(q) * 4 + 2] = std::max(x2 - x1, 1e-4f);
            ref[static_cast<size_t>(q) * 4 + 3] = std::max(y2 - y1, 1e-4f);
        }
    }

    // Transformer ---------------------------------------------------------
    void run_transformer(const Mat & memory, Mat & target, const Mat & query_pos) {
        const int Q = in.num_queries;
        const int level_len = in.grid_h * in.grid_w;
        const int L = level_len * kLevels;
        const int lh = in.grid_h;
        const int lw = in.grid_w;
        std::vector<float> ref;
        reference_boxes(ref);

        std::vector<float> weights(static_cast<size_t>(Q) * kHeads * kOutPoints);
        std::vector<float> locations(static_cast<size_t>(Q) * kHeads * kOutPoints * 2);
        std::vector<float> qkv(static_cast<size_t>(Q) * 3 * kHidden);
        std::vector<float> scores(static_cast<size_t>(Q) * Q);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        Mat qk;
        qk.reset(Q, 1, kHidden);
        Mat self_out;
        Mat proj;
        Mat value;
        Mat cross;
        Mat ffn_h;
        for (int layer = 0; layer < kDecoderLayers; ++layer) {
            cancel("transformer self attention");
            // Self attention: query/key from target + query_pos, value from target.
            vDSP_vadd(target.v.data(), 1, query_pos.v.data(), 1, qk.v.data(), 1,
                      static_cast<vDSP_Length>(target.n()));
            const float * inw = T.get(fmt("transformer.layers.%d.self_attn.in_proj_weight", layer),
                                      {3 * kHidden, kHidden});
            const float * inb = T.get(fmt("transformer.layers.%d.self_attn.in_proj_bias", layer),
                                      {3 * kHidden});
            float * qp = qkv.data();
            float * kp = qkv.data() + static_cast<size_t>(Q) * kHidden;
            float * vp = qkv.data() + static_cast<size_t>(Q) * 2 * kHidden;
            gemm_nt(Q, kHidden, kHidden, qk.v.data(), kHidden, inw, kHidden, qp, kHidden);
            gemm_nt(Q, kHidden, kHidden, qk.v.data(), kHidden, inw + kHidden * kHidden, kHidden,
                    kp, kHidden);
            gemm_nt(Q, kHidden, kHidden, target.v.data(), kHidden, inw + 2 * kHidden * kHidden,
                    kHidden, vp, kHidden);
            for (int q = 0; q < Q; ++q) {
                for (int c = 0; c < kHidden; ++c) {
                    const size_t at = static_cast<size_t>(q) * kHidden + c;
                    qp[at] += inb[c];
                    kp[at] += inb[kHidden + c];
                    vp[at] += inb[2 * kHidden + c];
                }
            }
            self_out.reset(Q, 1, kHidden);
            for (int h = 0; h < kHeads; ++h) {
                const int off = h * kHeadDim;
                for (int q = 0; q < Q; ++q) {
                    const float * a = qp + static_cast<size_t>(q) * kHidden + off;
                    float mx = -INFINITY;
                    for (int k = 0; k < Q; ++k) {
                        const float * b = kp + static_cast<size_t>(k) * kHidden + off;
                        float acc = 0.0f;
                        for (int d = 0; d < kHeadDim; ++d) acc += a[d] * b[d];
                        acc *= attn_scale;
                        scores[static_cast<size_t>(q) * Q + k] = acc;
                        if (acc > mx) mx = acc;
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < Q; ++k) {
                        const size_t at = static_cast<size_t>(q) * Q + k;
                        scores[at] = std::exp(scores[at] - mx);
                        sum += scores[at];
                    }
                    const float inv = 1.0f / sum;
                    for (int k = 0; k < Q; ++k) scores[static_cast<size_t>(q) * Q + k] *= inv;
                }
                for (int q = 0; q < Q; ++q) {
                    float * d = self_out.v.data() + static_cast<size_t>(q) * kHidden + off;
                    for (int d0 = 0; d0 < kHeadDim; ++d0) d[d0] = 0.0f;
                    for (int k = 0; k < Q; ++k) {
                        const float a = scores[static_cast<size_t>(q) * Q + k];
                        const float * vk = vp + static_cast<size_t>(k) * kHidden + off;
                        for (int d0 = 0; d0 < kHeadDim; ++d0) d[d0] += a * vk[d0];
                    }
                }
            }
            proj.reset(Q, 1, kHidden);
            gemm_nt(Q, kHidden, kHidden, self_out.v.data(), kHidden,
                    T.get(fmt("transformer.layers.%d.self_attn.out_proj.weight", layer),
                          {kHidden, kHidden}),
                    kHidden, proj.v.data(), kHidden);
            add_bias_rows(proj, T.get(fmt("transformer.layers.%d.self_attn.out_proj.bias", layer),
                                      {kHidden}));
            add_inplace(target, proj);
            layer_norm_rows_inplace(target.v.data(), Q, kHidden,
                                    T.get(fmt("transformer.layers.%d.norm1.weight", layer), {kHidden}),
                                    T.get(fmt("transformer.layers.%d.norm1.bias", layer), {kHidden}),
                                    kLnEps);

            // Multi-scale deformable cross attention over the four ViT levels.
            cancel("transformer cross attention");
            vDSP_vadd(target.v.data(), 1, query_pos.v.data(), 1, qk.v.data(), 1,
                      static_cast<vDSP_Length>(target.n()));
            value.reset(L, 1, kHidden);
            gemm_nt(L, kHidden, kHidden, memory.v.data(), kHidden,
                    T.get(fmt("transformer.layers.%d.cross_attn.value_proj.weight", layer),
                          {kHidden, kHidden}),
                    kHidden, value.v.data(), kHidden);
            {
                const float * vb = T.get(fmt("transformer.layers.%d.cross_attn.value_proj.bias",
                                             layer),
                                         {kHidden});
                for (int t = 0; t < L; ++t) {
                    float * row = value.v.data() + static_cast<size_t>(t) * kHidden;
                    for (int c = 0; c < kHidden; ++c) row[c] += vb[c];
                }
            }
            const int query_dim = kHeads * kLevels * kPoints * 2;
            std::vector<float> offsets(static_cast<size_t>(Q) * query_dim);
            gemm_nt(Q, query_dim, kHidden, qk.v.data(), kHidden,
                    T.get(fmt("transformer.layers.%d.cross_attn.sampling_offsets.weight", layer),
                          {query_dim, kHidden}),
                    kHidden, offsets.data(), query_dim);
            {
                const float * b =
                    T.get(fmt("transformer.layers.%d.cross_attn.sampling_offsets.bias", layer),
                          {query_dim});
                for (int q = 0; q < Q; ++q) {
                    for (int i = 0; i < query_dim; ++i) {
                        offsets[static_cast<size_t>(q) * query_dim + i] += b[i];
                    }
                }
                for (int q = 0; q < Q; ++q) {
                    const float cx = ref[static_cast<size_t>(q) * 4 + 0];
                    const float cy = ref[static_cast<size_t>(q) * 4 + 1];
                    const float bw = ref[static_cast<size_t>(q) * 4 + 2];
                    const float bh = ref[static_cast<size_t>(q) * 4 + 3];
                    for (int h = 0; h < kHeads; ++h) {
                        float * lc = locations.data() +
                            static_cast<size_t>(q) * kHeads * kOutPoints * 2 +
                            static_cast<size_t>(h) * kOutPoints * 2;
                        for (int l = 0; l < kLevels; ++l) {
                            for (int pt = 0; pt < kPoints; ++pt) {
                                const int idx = (h * kLevels + l) * kPoints + pt;
                                const float * off = offsets.data() +
                                    static_cast<size_t>(q) * query_dim + idx * 2;
                                lc[static_cast<size_t>(l * kPoints + pt) * 2 + 0] =
                                    cx + off[0] / static_cast<float>(kPoints) * bw * 0.5f;
                                lc[static_cast<size_t>(l * kPoints + pt) * 2 + 1] =
                                    cy + off[1] / static_cast<float>(kPoints) * bh * 0.5f;
                            }
                        }
                    }
                }
            }
            gemm_nt(Q, kHeads * kOutPoints, kHidden, qk.v.data(), kHidden,
                    T.get(fmt("transformer.layers.%d.cross_attn.attention_weights.weight", layer),
                          {kHeads * kOutPoints, kHidden}),
                    kHidden, weights.data(), kHeads * kOutPoints);
            {
                const float * b =
                    T.get(fmt("transformer.layers.%d.cross_attn.attention_weights.bias", layer),
                          {kHeads * kOutPoints});
                for (int q = 0; q < Q; ++q) {
                    for (int h = 0; h < kHeads; ++h) {
                        float * wv =
                            weights.data() + (static_cast<size_t>(q) * kHeads + h) * kOutPoints;
                        for (int i = 0; i < kOutPoints; ++i) wv[i] += b[h * kOutPoints + i];
                        float mx = -INFINITY;
                        for (int i = 0; i < kOutPoints; ++i) mx = std::max(mx, wv[i]);
                        float sum = 0.0f;
                        for (int i = 0; i < kOutPoints; ++i) {
                            wv[i] = std::exp(wv[i] - mx);
                            sum += wv[i];
                        }
                        const float inv = 1.0f / sum;
                        for (int i = 0; i < kOutPoints; ++i) wv[i] *= inv;
                    }
                }
            }
            cross.reset(Q, 1, kHidden);
            for (int q = 0; q < Q; ++q) {
                for (int h = 0; h < kHeads; ++h) {
                    const float * wv =
                        weights.data() + (static_cast<size_t>(q) * kHeads + h) * kOutPoints;
                    const float * lc =
                        locations.data() + (static_cast<size_t>(q) * kHeads + h) * kOutPoints * 2;
                    float acc[kHeadDim];
                    for (int d = 0; d < kHeadDim; ++d) acc[d] = 0.0f;
                    for (int l = 0; l < kLevels; ++l) {
                        const float * fmap = value.v.data() + static_cast<size_t>(l) * level_len * kHidden;
                        for (int pt = 0; pt < kPoints; ++pt) {
                            const int oi = l * kPoints + pt;
                            const float gx = lc[oi * 2 + 0];
                            const float gy = lc[oi * 2 + 1];
                            const float ix = gx * static_cast<float>(lw) - 0.5f;
                            const float iy = gy * static_cast<float>(lh) - 0.5f;
                            const int x0 = static_cast<int>(std::floor(ix));
                            const int y0 = static_cast<int>(std::floor(iy));
                            const float fx = ix - static_cast<float>(x0);
                            const float fy = iy - static_cast<float>(y0);
                            const float wgt = wv[oi];
                            if (wgt == 0.0f) continue;
                            for (int cy = 0; cy < 2; ++cy) {
                                const int yy = y0 + cy;
                                if (yy < 0 || yy >= lh) continue;
                                const float wy = cy ? fy : 1.0f - fy;
                                for (int cx = 0; cx < 2; ++cx) {
                                    const int xx = x0 + cx;
                                    if (xx < 0 || xx >= lw) continue;
                                    const float wx = cx ? fx : 1.0f - fx;
                                    const float f = wgt * wx * wy;
                                    const float * vv = fmap +
                                        (static_cast<size_t>(yy) * lw + xx) * kHidden + h * kHeadDim;
                                    for (int d = 0; d < kHeadDim; ++d) acc[d] += f * vv[d];
                                }
                            }
                        }
                    }
                    float * dst = cross.v.data() + static_cast<size_t>(q) * kHidden + h * kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) dst[d] = acc[d];
                }
            }
            {
                Mat out_proj;
                out_proj.reset(Q, 1, kHidden);
                gemm_nt(Q, kHidden, kHidden, cross.v.data(), kHidden,
                        T.get(fmt("transformer.layers.%d.cross_attn.output_proj.weight", layer),
                              {kHidden, kHidden}),
                        kHidden, out_proj.v.data(), kHidden);
                add_bias_rows(out_proj,
                              T.get(fmt("transformer.layers.%d.cross_attn.output_proj.bias", layer),
                                    {kHidden}));
                add_inplace(target, out_proj);
            }
            layer_norm_rows_inplace(target.v.data(), Q, kHidden,
                                    T.get(fmt("transformer.layers.%d.norm2.weight", layer), {kHidden}),
                                    T.get(fmt("transformer.layers.%d.norm2.bias", layer), {kHidden}),
                                    kLnEps);

            cancel("transformer feed forward");
            ffn_h.reset(Q, 1, kFfn);
            gemm_nt(Q, kFfn, kHidden, target.v.data(), kHidden,
                    T.get(fmt("transformer.layers.%d.linear1.weight", layer), {kFfn, kHidden}),
                    kHidden, ffn_h.v.data(), kFfn);
            add_bias_rows(ffn_h, T.get(fmt("transformer.layers.%d.linear1.bias", layer), {kFfn}));
            gelu(ffn_h, in.cancellation, "transformer feed forward");
            Mat ffn_o;
            ffn_o.reset(Q, 1, kHidden);
            gemm_nt(Q, kHidden, kFfn, ffn_h.v.data(), kFfn,
                    T.get(fmt("transformer.layers.%d.linear2.weight", layer), {kHidden, kFfn}),
                    kFfn, ffn_o.v.data(), kHidden);
            add_bias_rows(ffn_o, T.get(fmt("transformer.layers.%d.linear2.bias", layer), {kHidden}));
            add_inplace(target, ffn_o);
            layer_norm_rows_inplace(target.v.data(), Q, kHidden,
                                    T.get(fmt("transformer.layers.%d.norm3.weight", layer), {kHidden}),
                                    T.get(fmt("transformer.layers.%d.norm3.bias", layer), {kHidden}),
                                    kLnEps);
        }
    }

    // Pixel fusion --------------------------------------------------------
    void run_pixel_fusion(const Mat enc[kLevels], Mat & pixel_feature) {
        cancel("pixel fusion fpn lateral");
        std::vector<float> col;
        Mat fused;
        conv1x1_into(enc[kLevels - 1],
                     T.get(fmt("pixel_fusion.fpn.lateral.%d.weight", kLevels - 1),
                           {kHidden, kHidden, 1, 1}),
                     nullptr, fused, kHidden);
        for (int l = kLevels - 2; l >= 0; --l) {
            cancel("pixel fusion fpn output");
            const int oi = kLevels - 2 - l;
            Mat t;
            conv1x1_into(enc[l], T.get(fmt("pixel_fusion.fpn.lateral.%d.weight", l),
                                       {kHidden, kHidden, 1, 1}), nullptr, t, kHidden);
            add_inplace(fused, t);
            Mat o;
            conv3x3_into(fused, T.get(fmt("pixel_fusion.fpn.output.%d.0.weight", oi),
                                      {kHidden, kHidden, 3, 3}),
                         nullptr, 1, kHidden, o, col, in.cancellation,
                         "pixel fusion fpn output");
            group_norm_inplace(o, T.get(fmt("pixel_fusion.fpn.output.%d.1.weight", oi), {kHidden}),
                               T.get(fmt("pixel_fusion.fpn.output.%d.1.bias", oi), {kHidden}),
                               gn_groups(kHidden, kGnGroups), kGnEps, in.cancellation,
                               "pixel fusion fpn output");
            gelu(o, in.cancellation, "pixel fusion fpn output");
            fused = std::move(o);
        }

        cancel("pixel fusion upsample 0");
        Mat up;
        conv3x3_into(fused, T.get("pixel_fusion.upsample.0.conv.weight", {4 * kHidden, kHidden, 3, 3}),
                     T.get("pixel_fusion.upsample.0.conv.bias", {4 * kHidden}), 1, 4 * kHidden, up, col,
                     in.cancellation, "pixel fusion upsample 0");
        Mat shuf;
        pixel_shuffle2x(up, shuf, in.cancellation, "pixel fusion upsample 0");
        fused.release();
        gelu(shuf, in.cancellation, "pixel fusion upsample 0");
        up.release();
        cancel("pixel fusion upsample 1");
        conv3x3_into(shuf,
                     T.get("pixel_fusion.upsample.1.conv.weight", {4 * kMaskDim, kHidden, 3, 3}),
                     T.get("pixel_fusion.upsample.1.conv.bias", {4 * kMaskDim}), 1, 4 * kMaskDim,
                     up, col, in.cancellation, "pixel fusion upsample 1");
        pixel_shuffle2x(up, shuf, in.cancellation, "pixel fusion upsample 1");
        gelu(shuf, in.cancellation, "pixel fusion upsample 1");
        up.release();

        cancel("pixel fusion resize");
        const int target_h = kStem / 2;
        const int target_w = kStem / 2;
        Mat resized;
        if (shuf.h != target_h || shuf.w != target_w) {
            const int ph = std::min(shuf.h, target_h);
            const int pw = std::min(shuf.w, target_w);
            Mat pooled;
            if (ph != shuf.h || pw != shuf.w) {
                adaptive_avg_pool(shuf, ph, pw, pooled);
                shuf.release();
                shuf = std::move(pooled);
            }
            if (shuf.h != target_h || shuf.w != target_w) {
                resize_bilinear(shuf, target_h, target_w, resized, in.cancellation,
                                "pixel fusion resize");
            } else {
                resized = shuf;
            }
        } else {
            resized = shuf;
        }
        shuf.release();

        cancel("pixel fusion smooth");
        Mat proj;
        conv1x1_into(resized, T.get("pixel_fusion.fpn_proj.weight", {kMaskDim, kMaskDim, 1, 1}),
                     nullptr, proj, kMaskDim);
        resized.release();
        group_norm_inplace(proj, T.get("pixel_fusion.smooth.0.weight", {kMaskDim}),
                           T.get("pixel_fusion.smooth.0.bias", {kMaskDim}),
                           gn_groups(kMaskDim, kGnGroups), kGnEps, in.cancellation,
                           "pixel fusion smooth");
        gelu(proj, in.cancellation, "pixel fusion smooth");
        Mat smoothed;
        conv3x3_into(proj, T.get("pixel_fusion.smooth.2.weight", {kMaskDim, kMaskDim, 3, 3}),
                     nullptr, 1, kMaskDim, smoothed, col, in.cancellation, "pixel fusion smooth");
        proj.release();

        // ResidualPixelShuffleStage: bilinear 2x base plus learned subpixel residual.
        cancel("pixel fusion residual upsample");
        Mat base;
        resize_bilinear(smoothed, smoothed.h * 2, smoothed.w * 2, base, in.cancellation,
                        "pixel fusion residual upsample");
        Mat residual_conv;
        conv3x3_into(smoothed,
                     T.get("pixel_fusion.s2_upsample.conv.weight", {4 * kMaskDim, kMaskDim, 3, 3}),
                     T.get("pixel_fusion.s2_upsample.conv.bias", {4 * kMaskDim}), 1,
                     4 * kMaskDim, residual_conv, col, in.cancellation,
                     "pixel fusion residual upsample");
        smoothed.release();
        Mat residual;
        pixel_shuffle2x(residual_conv, residual, in.cancellation, "pixel fusion residual upsample");
        residual_conv.release();
        add_inplace(base, residual);
        residual.release();
        pixel_feature = std::move(base);

        // RGB stem followed by its channel projection.
        cancel("pixel fusion rgb stem");
        Mat stem0;
        const float * image = in.image;
        Mat img;
        img.reset(3, kImage, kImage);
        for (int c = 0; c < 3; ++c) {
            std::memcpy(img.ch(c), image + static_cast<size_t>(c) * kImage * kImage,
                        sizeof(float) * kImage * kImage);
        }
        conv3x3_into(img, T.get("pixel_fusion.cnn.net.0.weight", {128, 3, 3, 3}), nullptr, 2, 128,
                     stem0, col, in.cancellation, "pixel fusion rgb stem");
        group_norm_inplace(stem0, T.get("pixel_fusion.cnn.net.1.weight", {128}),
                           T.get("pixel_fusion.cnn.net.1.bias", {128}),
                           gn_groups(128, kGnGroups), kGnEps, in.cancellation,
                           "pixel fusion rgb stem");
        gelu(stem0, in.cancellation, "pixel fusion rgb stem");
        cancel("pixel fusion rgb stem projection");
        Mat stem1;
        conv3x3_into(stem0, T.get("pixel_fusion.cnn.net.3.weight", {kMaskDim, 128, 3, 3}),
                     nullptr, 1, kMaskDim, stem1, col, in.cancellation,
                     "pixel fusion rgb stem projection");
        stem0.release();
        group_norm_inplace(stem1, T.get("pixel_fusion.cnn.net.4.weight", {kMaskDim}),
                           T.get("pixel_fusion.cnn.net.4.bias", {kMaskDim}),
                           gn_groups(kMaskDim, kGnGroups), kGnEps, in.cancellation,
                           "pixel fusion rgb stem projection");
        gelu(stem1, in.cancellation, "pixel fusion rgb stem projection");
        Mat cnn_proj;
        conv1x1_into(stem1, T.get("pixel_fusion.cnn_proj.weight", {kMaskDim, kMaskDim, 1, 1}),
                     nullptr, cnn_proj, kMaskDim);
        stem1.release();
        add_inplace(pixel_feature, cnn_proj);
        img.release();
    }

    // Mask predictor ------------------------------------------------------
    void run_mask_predictor(const Mat & queries, const Mat & pixel_feature, Mat & coarse) {
        cancel("mask predictor");
        const int Q = in.num_queries;
        Mat h1;
        h1.reset(Q, 1, kHidden);
        gemm_nt(Q, kHidden, kHidden, queries.v.data(), kHidden,
                T.get("mask_predictor.kernel.0.weight", {kHidden, kHidden}), kHidden,
                h1.v.data(), kHidden);
        add_bias_rows(h1, T.get("mask_predictor.kernel.0.bias", {kHidden}));
        gelu(h1, in.cancellation, "mask predictor");
        Mat k;
        k.reset(Q, 1, kMaskDim + 1);
        gemm_nt(Q, kMaskDim + 1, kHidden, h1.v.data(), kHidden,
                T.get("mask_predictor.kernel.2.weight", {kMaskDim + 1, kHidden}), kHidden,
                k.v.data(), kMaskDim + 1);
        add_bias_rows(k, T.get("mask_predictor.kernel.2.bias", {kMaskDim + 1}));
        const int plane = pixel_feature.plane();
        coarse.reset(Q, pixel_feature.h, pixel_feature.w);
        for (int q = 0; q < Q; ++q) {
            const float * kq = k.v.data() + static_cast<size_t>(q) * (kMaskDim + 1);
            float * d = coarse.ch(q);
            float bias = kq[kMaskDim];
            for (int i = 0; i < plane; ++i) d[i] = bias;
            for (int c = 0; c < kMaskDim; ++c) {
                float kc = kq[c];
                vDSP_vsma(pixel_feature.ch(c), 1, &kc, d, 1, d, 1, static_cast<vDSP_Length>(plane));
            }
        }
    }

    // Alpha cascade -------------------------------------------------------
    void run_cascade(const Mat & pixel_feature, const Mat & queries, const Mat & coarse,
                     float * s1_out, float * s2_out) {
        cancel("cascade prelude");
        const int Q = in.num_queries;
        const int s2h = coarse.h;
        const int s2w = coarse.w;
        const int s4h = std::max(1, s2h / 2);
        const int s4w = std::max(1, s2w / 2);
        const int cg = gn_groups(kCascade, kGnGroups);
        std::vector<float> col;
        std::vector<float> ws;
        std::vector<float> gbuf;

        auto project = [&](const std::string & prefix, const Mat & src) {
            Mat conv;
            conv3x3_into(src, T.get(prefix + ".0.weight", {kCascade, src.c, 3, 3}), nullptr, 1,
                         kCascade, conv, col, in.cancellation, prefix.c_str());
            group_norm_inplace(conv, T.get(prefix + ".1.weight", {kCascade}),
                               T.get(prefix + ".1.bias", {kCascade}), cg, kGnEps, in.cancellation,
                               prefix.c_str());
            gelu(conv, in.cancellation, prefix.c_str());
            return conv;
        };

        Mat image;
        image.reset(3, kImage, kImage);
        for (int c = 0; c < 3; ++c) {
            std::memcpy(image.ch(c), in.image + static_cast<size_t>(c) * kImage * kImage,
                        sizeof(float) * kImage * kImage);
        }

        cancel("cascade s4 prelude");
        Mat sem2 = project("highres_refine.semantic", pixel_feature);
        Mat sem4, sem1, rgb4, rgb2, rgb1;
        resize_bilinear(sem2, s4h, s4w, sem4, in.cancellation, "cascade s4 prelude");
        {
            Mat shrunk;
            resize_bilinear(image, s4h, s4w, shrunk, in.cancellation, "cascade s4 prelude");
            rgb4 = project("highres_refine.rgb_s4", shrunk);
        }
        {
            Mat shrunk;
            resize_bilinear(image, s2h, s2w, shrunk, in.cancellation, "cascade s2 prelude");
            rgb2 = project("highres_refine.rgb_s2", shrunk);
        }
        resize_bilinear(sem2, kImage, kImage, sem1, in.cancellation, "cascade s1 prelude");
        rgb1 = project("highres_refine.rgb_s1", image);

        const float * q4w = T.get("highres_refine.query_s4.weight", {2 * kCascade, kHidden});
        const float * q4b = T.get("highres_refine.query_s4.bias", {2 * kCascade});
        const float * q2w = T.get("highres_refine.query_s2.weight", {2 * kCascade, kHidden});
        const float * q2b = T.get("highres_refine.query_s2.bias", {2 * kCascade});
        const float * q1w = T.get("highres_refine.query_s1.weight", {2 * kCascade, kHidden});
        const float * q1b = T.get("highres_refine.query_s1.bias", {2 * kCascade});

        Mat delta4, delta2, delta1, logits4, logits2, prev2, prev1, feat2, feat1, up42, up21;
        for (int q = 0; q < Q; ++q) {
            cancel("cascade query");
            const float * query = queries.v.data() + static_cast<size_t>(q) * kHidden;
            const float * coarse_q = coarse.ch(q);

            // S/4
            cancel("cascade s4");
            Mat coarse4;
            {
                Mat c4;
                c4.reset(1, s2h, s2w);
                std::memcpy(c4.v.data(), coarse_q, sizeof(float) * static_cast<size_t>(s2h) * s2w);
                resize_bilinear(c4, s4h, s4w, coarse4, in.cancellation, "cascade s4");
            }
            Mat cs4 = project("highres_refine.coarse_s4", coarse4);
            Mat feat4;
            conv1x1_stack({&sem4, &rgb4, &cs4}, kCascade,
                          T.get("highres_refine.fuse_s4.weight", {kCascade, 3 * kCascade, 1, 1}),
                          3 * kCascade, nullptr, feat4);
            cs4.release();
            apply_condition(feat4, query, q4w, q4b, "cascade s4 condition");
            apply_blocks(feat4, "highres_refine.blocks_s4", cg, col, "cascade s4 blocks");
            delta4.reset(1, s4h, s4w);
            conv1x1_into(feat4, T.get("highres_refine.output_s4.weight", {1, kCascade, 1, 1}),
                         T.get("highres_refine.output_s4.bias", {1}), delta4, 1);
            logits4.reset(1, s4h, s4w);
            vDSP_vadd(coarse4.v.data(), 1, delta4.v.data(), 1, logits4.v.data(), 1,
                      static_cast<vDSP_Length>(coarse4.n()));
            coarse4.release();
            delta4.release();

            // S/2
            cancel("cascade s2");
            resize_bilinear(logits4, s2h, s2w, prev2, in.cancellation, "cascade s2");
            Mat ps2;
            {
                Mat sig;
                sigmoid_into(prev2, sig);
                ps2 = project("highres_refine.previous_s2", sig);
            }
            Mat cs2 = project("highres_refine.coarse_s2", coarse_q_mat(coarse_q, s2h, s2w));
            conv_transpose4s2_into(feat4, T.get("highres_refine.up_s4_to_s2.weight",
                                               {kCascade, kCascade, 4, 4}),
                                   up42, ws, gbuf, in.cancellation, "cascade s2 upsample");
            feat4.release();
            conv1x1_stack({&up42, &sem2, &rgb2, &cs2, &ps2}, kCascade,
                          T.get("highres_refine.fuse_s2.weight", {kCascade, 5 * kCascade, 1, 1}),
                          5 * kCascade, nullptr, feat2);
            up42.release();
            cs2.release();
            ps2.release();
            apply_condition(feat2, query, q2w, q2b, "cascade s2 condition");
            apply_blocks(feat2, "highres_refine.blocks_s2", cg, col, "cascade s2 blocks");
            delta2.reset(1, s2h, s2w);
            conv1x1_into(feat2, T.get("highres_refine.output_s2.weight", {1, kCascade, 1, 1}),
                         T.get("highres_refine.output_s2.bias", {1}), delta2, 1);
            logits2.reset(1, s2h, s2w);
            {
                Mat c2;
                c2.reset(1, s2h, s2w);
                std::memcpy(c2.v.data(), coarse_q, sizeof(float) * static_cast<size_t>(s2h) * s2w);
                vDSP_vadd(c2.v.data(), 1, delta2.v.data(), 1, logits2.v.data(), 1,
                          static_cast<vDSP_Length>(c2.n()));
            }
            delta2.release();
            std::memcpy(s2_out + static_cast<size_t>(q) * s2h * s2w, logits2.v.data(),
                        sizeof(float) * static_cast<size_t>(s2h) * s2w);

            // S/1
            cancel("cascade s1");
            resize_bilinear(logits2, kImage, kImage, prev1, in.cancellation, "cascade s1");
            Mat ps1;
            {
                Mat sig;
                sigmoid_into(prev1, sig);
                ps1 = project("highres_refine.previous_s1", sig);
            }
            conv_transpose4s2_into(feat2, T.get("highres_refine.up_s2_to_s1.weight",
                                               {kCascade, kCascade, 4, 4}),
                                   up21, ws, gbuf, in.cancellation, "cascade s1 upsample");
            feat2.release();
            conv1x1_stack({&up21, &sem1, &rgb1, &ps1}, kCascade,
                          T.get("highres_refine.fuse_s1.weight", {kCascade, 4 * kCascade, 1, 1}),
                          4 * kCascade, nullptr, feat1);
            up21.release();
            ps1.release();
            apply_condition(feat1, query, q1w, q1b, "cascade s1 condition");
            apply_blocks(feat1, "highres_refine.blocks_s1", cg, col, "cascade s1 blocks");
            delta1.reset(1, kImage, kImage);
            conv1x1_into(feat1, T.get("highres_refine.output_s1.weight", {1, kCascade, 1, 1}),
                         T.get("highres_refine.output_s1.bias", {1}), delta1, 1);
            float * dst = s1_out + static_cast<size_t>(q) * kImage * kImage;
            vDSP_vadd(prev1.v.data(), 1, delta1.v.data(), 1, dst, 1,
                      static_cast<vDSP_Length>(static_cast<size_t>(kImage) * kImage));
            feat1.release();
            delta1.release();
            prev1.release();
            prev2.release();
            logits4.release();
            logits2.release();
        }
    }

    static Mat coarse_q_mat(const float * coarse_q, int h, int w) {
        Mat m;
        m.reset(1, h, w);
        std::memcpy(m.v.data(), coarse_q, sizeof(float) * static_cast<size_t>(h) * w);
        return m;
    }

    void apply_condition(Mat & feature, const float * query, const float * w, const float * b,
                         const char * stage) {
        float affine[2 * kCascade];
        cblas_sgemv(CblasRowMajor, CblasNoTrans, 2 * kCascade, kHidden, 1.0f, w, kHidden, query,
                    1, 0.0f, affine, 1);
        for (int i = 0; i < 2 * kCascade; ++i) affine[i] += b[i];
        const int p = feature.plane();
        for (int c = 0; c < kCascade; ++c) {
            // One channel is one complete vDSP write over its own row of the map.
            cancel(stage);
            const float scale = 1.0f + 0.1f * std::tanh(affine[c]);
            const float bias = 0.1f * affine[kCascade + c];
            float * row = feature.ch(c);
            vDSP_vsmsa(row, 1, &scale, &bias, row, 1, static_cast<vDSP_Length>(p));
        }
    }

    void apply_blocks(Mat & feature, const std::string & prefix, int groups,
                      std::vector<float> & col, const char * stage) {
        for (int b = 0; b < kCascadeBlocks; ++b) {
            // One residual block is two complete conv/norm/gelu legs and its own residual add.
            cancel(stage);
            Mat t;
            t.reset(kCascade, feature.h, feature.w);
            std::memcpy(t.v.data(), feature.v.data(), sizeof(float) * feature.n());
            group_norm_inplace(t, T.get(fmt("%s.%d.net.0.weight", prefix.c_str(), b), {kCascade}),
                               T.get(fmt("%s.%d.net.0.bias", prefix.c_str(), b), {kCascade}),
                               groups, kGnEps, in.cancellation, stage);
            gelu(t, in.cancellation, stage);
            Mat c1;
            conv3x3_into(t, T.get(fmt("%s.%d.net.2.weight", prefix.c_str(), b),
                                  {kCascade, kCascade, 3, 3}),
                         nullptr, 1, kCascade, c1, col, in.cancellation, stage);
            t.release();
            group_norm_inplace(c1, T.get(fmt("%s.%d.net.3.weight", prefix.c_str(), b), {kCascade}),
                               T.get(fmt("%s.%d.net.3.bias", prefix.c_str(), b), {kCascade}),
                               groups, kGnEps, in.cancellation, stage);
            gelu(c1, in.cancellation, stage);
            Mat c2;
            conv3x3_into(c1, T.get(fmt("%s.%d.net.5.weight", prefix.c_str(), b),
                                   {kCascade, kCascade, 3, 3}),
                         nullptr, 1, kCascade, c2, col, in.cancellation, stage);
            c1.release();
            add_inplace(feature, c2);
            c2.release();
        }
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------
struct DecoderImpl {
    Table table;
};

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
    weights_sha256_.clear();

    // A cold open maps and hashes the model before this runs; the caller's flag stops the
    // decoder phase here instead of after the artifact is fully read.
    if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
        error = "cancelled: decoder load";
        return false;
    }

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
    const size_t size = static_cast<size_t>(st.st_size);
    void * base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base == MAP_FAILED) {
        error = "wevis_decoder: mmap failed for " + safetensors_path;
        return false;
    }
    if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
        munmap(base, size);
        error = "cancelled: decoder mapping";
        return false;
    }

    DecoderImpl impl;
    bool ok = true;
    try {
        const unsigned char * bytes = static_cast<const unsigned char *>(base);
        uint64_t header_len = 0;
        std::memcpy(&header_len, bytes, sizeof(header_len));
        if (header_len == 0 || header_len > size - 8) {
            throw std::runtime_error("wevis_decoder: bad safetensors header length");
        }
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
                impl.table.index[key] = impl.table.entries.size();
                impl.table.entries.push_back(std::move(e));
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
        for (const TensorEntry & e : impl.table.entries) {
            int64_t numel = 1;
            for (int64_t d : e.shape) numel *= d;
            params += static_cast<size_t>(numel);
        }
        if (impl.table.entries.size() != kExpectedTensors) {
            throw std::runtime_error("wevis_decoder: expected 296 tensors, found " +
                                     std::to_string(impl.table.entries.size()));
        }
        if (params != kExpectedParams) {
            throw std::runtime_error("wevis_decoder: expected 9511460 parameters, found " +
                                     std::to_string(params));
        }
        const std::string digest = sha256_hex(base, size, cancellation);
        if (digest != kExpectedSha256) {
            throw std::runtime_error("wevis_decoder: safetensors sha256 " + digest +
                                     " does not match the released artifact " + kExpectedSha256);
        }
        if (cancellation != nullptr && cancellation->load(std::memory_order_relaxed)) {
            throw std::runtime_error("cancelled: decoder load");
        }
        num_parameters_ = params;
        num_tensors_ = impl.table.entries.size();
        weights_sha256_ = digest;
    } catch (const std::exception & e) {
        error = e.what();
        ok = false;
    }
    if (!ok) {
        munmap(base, size);
        return false;
    }
    table_ = new DecoderImpl(std::move(impl));
    mapped_base_ = base;
    mapped_size_ = size;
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
    try {
        // Stage boundaries. Each one sits between two complete operations, so a stop never leaves
        // an operand that a later stage could read.
        check_cancelled(cancellation, "forward start");
        // A failed or cancelled decode cannot contribute tensor-use evidence
        // to a later call. Seal this audit only after a completed forward.
        if (!impl->table.fully_consumed) {
            for (TensorEntry &entry : impl->table.entries) entry.used = false;
        }
        Params p;
        p.num_queries = num_queries;
        p.grid_h = grid_h;
        p.grid_w = grid_w;
        p.image = image_rgb_1024;
        p.cancellation = cancellation;
        std::vector<std::vector<float>> transposed;
        if (tap_channels_last) {
            transposed.resize(4);
            const size_t plane = static_cast<size_t>(grid_h) * grid_w;
            for (int l = 0; l < 4; ++l) {
                check_cancelled(cancellation, "tap transpose");
                transposed[l].resize(plane * kVisionDim);
                const float * src = visual_taps_4[l];
                for (size_t pi = 0; pi < plane; ++pi) {
                    for (int c = 0; c < kVisionDim; ++c) {
                        transposed[l][static_cast<size_t>(c) * plane + pi] =
                            src[pi * kVisionDim + c];
                    }
                }
                p.taps[l] = transposed[l].data();
            }
        } else {
            for (int l = 0; l < 4; ++l) p.taps[l] = visual_taps_4[l];
        }
        p.t_seg = t_seg;
        p.boxes01 = boxes01;

        out.num_queries = num_queries;
        out.height = kImage;
        out.width = kImage;
        const size_t s1_plane = static_cast<size_t>(kImage) * kImage;
        const size_t s2_plane = static_cast<size_t>(kLatent) * kLatent;
        out.mask_logits.assign(s1_plane * num_queries, 0.0f);
        out.mask_logits_aux.assign(s2_plane * num_queries, 0.0f);
        out.mask_logits_coarse.assign(s2_plane * num_queries, 0.0f);

        Runner run {impl->table, p};

        Mat enc[kLevels];
        check_cancelled(cancellation, "vision encoder");
        run.run_visual_encoder(enc);

        Mat memory;
        memory.reset(kLevels * grid_h * grid_w, 1, kHidden);
        const int level_plane = grid_h * grid_w;
        for (int l = 0; l < kLevels; ++l) {
            check_cancelled(cancellation, "memory transpose");
            const float * src = enc[l].v.data();
            float * dst = memory.v.data() + static_cast<size_t>(l) * level_plane * kHidden;
            for (int c = 0; c < kHidden; ++c) {
                const float * row = src + static_cast<size_t>(c) * level_plane;
                for (int t = 0; t < level_plane; ++t) {
                    dst[static_cast<size_t>(t) * kHidden + c] = row[t];
                }
            }
        }

        Mat content;
        Mat query_pos;
        run.run_query_builder(content, query_pos);
        Mat queries;
        queries.reset(num_queries, 1, kHidden);
        std::memcpy(queries.v.data(), content.v.data(), sizeof(float) * content.n());
        check_cancelled(cancellation, "transformer");
        run.run_transformer(memory, queries, query_pos);

        Mat pixel_feature;
        check_cancelled(cancellation, "pixel fusion");
        run.run_pixel_fusion(enc, pixel_feature);
        for (int l = 0; l < kLevels; ++l) enc[l].release();

        Mat coarse;
        check_cancelled(cancellation, "mask predictor");
        run.run_mask_predictor(queries, pixel_feature, coarse);
        std::memcpy(out.mask_logits_coarse.data(), coarse.v.data(),
                    sizeof(float) * static_cast<size_t>(s2_plane) * num_queries);
        check_cancelled(cancellation, "cascade");
        run.run_cascade(pixel_feature, queries, coarse, out.mask_logits.data(),
                        out.mask_logits_aux.data());
        check_cancelled(cancellation, "output");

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
    } catch (const std::exception & e) {
        // A failed or cancelled decode publishes nothing: the output struct is emptied so a caller
        // cannot mistake a half-written mask for a result.
        out = DecoderOutput();
        error = e.what();
        return false;
    } catch (...) {
        out = DecoderOutput();
        error = "wevis_decoder: unknown failure";
        return false;
    }
    const auto finished = std::chrono::steady_clock::now();
    out.forward_ms =
        std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(finished - started)
            .count();
    return true;
}

} // namespace wevis
