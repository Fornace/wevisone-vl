// Parity harness: feed the CPU-decoder training captures (rgb canvas, pre-merge
// taps, teacher state, box) to the Metal mask decoder and compare the S/1
// logits against the CPU reference logits in the same artifact.
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "wevis_decoder.h"

namespace {

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

uint64_t readU64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

std::map<std::string, Tensor> loadSafetensors(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) throw std::runtime_error("open " + path);
    uint8_t len8[8];
    if (fread(len8, 1, 8, f) != 8) throw std::runtime_error("short header");
    const uint64_t hlen = readU64(len8);
    std::string header(hlen, '\0');
    if (fread(header.data(), 1, hlen, f) != hlen) throw std::runtime_error("short header body");
    // Minimal JSON walk for this producer's known flat layout.
    std::map<std::string, Tensor> out;
    size_t i = 0;
    auto skipWs = [&] { while (i < header.size() && (header[i] == ' ' || header[i] == '\n')) ++i; };
    skipWs();
    if (header[i] != '{') throw std::runtime_error("not an object");
    ++i;
    bool first = true;
    for (;;) {
        skipWs();
        if (header[i] == '}') break;
        if (!first) { ++i; skipWs(); }  // comma
        first = false;
        if (header[i] != '"') throw std::runtime_error("expected key");
        ++i;
        std::string key;
        while (header[i] != '"') key.push_back(header[i++]);
        ++i;
        skipWs();
        ++i;  // colon
        skipWs();
        if (header[i] == '"') {  // metadata value or dtype
            ++i;
            std::string v;
            while (header[i] != '"') v.push_back(header[i++]);
            ++i;
            continue;
        }
        // object value: dtype / shape / data_offsets
        std::string dtype;
        std::vector<int64_t> shape;
        int64_t begin = 0, end = 0;
        if (header[i] != '{') throw std::runtime_error("expected tensor object");
        ++i;
        bool innerFirst = true;
        for (;;) {
            skipWs();
            if (header[i] == '}') { ++i; break; }
            if (!innerFirst) { ++i; skipWs(); }
            innerFirst = false;
            ++i;
            std::string field;
            while (header[i] != '"') field.push_back(header[i++]);
            ++i;
            skipWs();
            ++i;
            skipWs();
            if (field == "dtype") {
                ++i;
                while (header[i] != '"') dtype.push_back(header[i++]);
                ++i;
            } else if (field == "shape") {
                ++i;
                for (;;) {
                    skipWs();
                    if (header[i] == ']') { ++i; break; }
                    if (header[i] == ',') { ++i; continue; }
                    bool neg = false;
                    if (header[i] == '-') { neg = true; ++i; }
                    int64_t v = 0;
                    while (header[i] >= '0' && header[i] <= '9') v = v * 10 + (header[i++] - '0');
                    shape.push_back(neg ? -v : v);
                }
            } else if (field == "data_offsets") {
                ++i;
                skipWs();
                bool neg = false;
                if (header[i] == '-') { neg = true; ++i; }
                while (header[i] >= '0' && header[i] <= '9') begin = begin * 10 + (header[i++] - '0');
                skipWs();
                ++i;  // comma
                skipWs();
                neg = false;
                if (header[i] == '-') { neg = true; ++i; }
                while (header[i] >= '0' && header[i] <= '9') end = end * 10 + (header[i++] - '0');
                skipWs();
                ++i;
            } else {
                // skip scalar
                while (i < header.size() && header[i] != ',' && header[i] != '}') ++i;
            }
        }
        if (dtype == "F32" && !shape.empty()) {
            Tensor t;
            t.shape = shape;
            const uint64_t bytes = uint64_t(end) - uint64_t(begin);
            if (bytes % 4 != 0) throw std::runtime_error("bad f32 tensor");
            t.data.resize(bytes / 4);
            fseek(f, 8 + hlen + begin, SEEK_SET);
            if (fread(t.data.data(), 4, t.data.size(), f) != t.data.size()) {
                throw std::runtime_error("short tensor " + key);
            }
            out.emplace(key, std::move(t));
        }
    }
    fclose(f);
    return out;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: parity CAPTURE_DIR [CAPTURE_DIR...] (--grid HxW overrides)\n");
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        NSString *libPath = [NSString stringWithUTF8String:getenv("WEVIS_METALLIB") ?: "./build/wevis_kernels.metallib"];
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&error];
        if (library == nil) {
            fprintf(stderr, "metallib: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        wevis::WeVisMaskDecoder decoder;
        std::string loadError;
        const char *weights = getenv("WEVIS_DECODER_WEIGHTS");
        if (weights == nullptr) weights = "./mask_decoder.safetensors";
        if (!decoder.load(weights, (__bridge void *)device, (__bridge void *)queue,
                          (__bridge void *)library, nullptr, loadError)) {
            fprintf(stderr, "load: %s\n", loadError.c_str());
            return 1;
        }
        int failures = 0;
        for (int a = 1; a < argc; ++a) {
            const std::string arg = argv[a];
            std::string dir = arg;
            decltype(loadSafetensors("")) tensors;
            bool v2 = false;
            try {
                tensors = loadSafetensors(dir + "/teacher.safetensors");
            } catch (const std::exception &) {
                v2 = true;
            }
            if (v2) {
                // v2 multi-box capture: <stem>.safetensors + <stem>.json, distinct boxes, the
                // CPU decoder's own Q-box output planes as the reference.
                dir = arg;
                tensors = loadSafetensors(dir + ".safetensors");
                if (tensors.empty()) { fprintf(stderr, "%s: no capture\n", arg.c_str()); ++failures; continue; }
            }
            const Tensor &rgb = tensors.at("decoder_rgb");
            const Tensor &taps = tensors.at("premerge_taps");
            const Tensor &tseg = tensors.at("teacher_t_seg");
            const Tensor &reference = tensors.at(v2 ? "teacher_mask_logits" : "teacher_mask_logits");
            const int gh = static_cast<int>(taps.shape[2]);
            const int gw = static_cast<int>(taps.shape[3]);
            float boxes01[4];
            int queries = 1;
            std::vector<float> boxesN, tsegN(tseg.data.begin(), tseg.data.end());
            if (v2) {
                const Tensor &capturedBoxes = tensors.at("teacher_boxes01");
                queries = static_cast<int>(capturedBoxes.shape[0]);
                boxesN = capturedBoxes.data;
                if (tseg.shape[0] != queries) { fprintf(stderr, "%s: t_seg rows != boxes\n", arg.c_str()); ++failures; continue; }
            } else {
            // capture.json holds the source box in pixels; the capture is
            // 1024-canonical so normalized coordinates are box/1024.
            FILE *cj = fopen((dir + "/capture.json").c_str(), "r");
            char buf[8192];
            const size_t got = cj ? fread(buf, 1, sizeof(buf) - 1, cj) : 0;
            if (cj) fclose(cj);
            buf[got] = 0;
            std::string json(buf);
            auto findArray = [&](const char *key) -> std::vector<double> {
                std::vector<double> v;
                const size_t at = json.find(key);
                if (at == std::string::npos) return v;
                size_t i = json.find('[', at);
                while (json[i] != ']') {
                    ++i;
                    const size_t start = i;
                    while (json[i] != ',' && json[i] != ']') ++i;
                    v.push_back(std::strtod(json.substr(start, i - start).c_str(), nullptr));
                }
                return v;
            };
            std::vector<double> box = findArray("source_box_px");
            std::vector<double> dims;
            {
                const size_t at = json.find("\"width\"");
                const size_t at2 = json.find("\"height\"");
                if (at != std::string::npos && at2 != std::string::npos) {
                    dims.push_back(std::strtod(json.c_str() + json.find(':', at) + 1, nullptr));
                    dims.push_back(std::strtod(json.c_str() + json.find(':', at2) + 1, nullptr));
                }
            }
            if (dims.size() != 2) dims = {1024.0f, 1024.0f};
            if (box.size() != 4) { fprintf(stderr, "%s: bad box\n", dir.c_str()); ++failures; continue; }
            // The protocol normalizes boxes by the source dimensions, dividing
            // in double and casting once, exactly as the Swift caller does.
            for (int i = 0; i < 4; ++i) {
                boxes01[i] = static_cast<float>(double(box[i]) / double(dims[i & 1]));
            }
            // Decode the same teacher state and box twice in one request: both
            // query planes must reproduce the CPU reference, proving the
            // query-batched cascade is per-query exact.
            queries = getenv("WEVIS_PARITY_QUERIES") != nullptr
                ? atoi(getenv("WEVIS_PARITY_QUERIES")) : 1;
            for (int q = 0; q < queries; ++q) {
                tsegN.insert(tsegN.end(), tseg.data.begin(), tseg.data.end());
                boxesN.insert(boxesN.end(), boxes01, boxes01 + 4);
            }
            }
            const float *tapPtrs[4] = {
                taps.data.data(), taps.data.data() + 1024ull * gh * gw,
                taps.data.data() + 2 * 1024ull * gh * gw, taps.data.data() + 3 * 1024ull * gh * gw};
            wevis::DecoderOutput out;
            std::string runError;
            const auto t0 = std::chrono::steady_clock::now();
            if (!decoder.forward(rgb.data.data(), tapPtrs, gh, gw, tsegN.data(),
                                 boxesN.data(), queries, false, nullptr, out, runError)) {
                fprintf(stderr, "%s: forward: %s\n", dir.c_str(), runError.c_str());
                ++failures;
                continue;
            }
            const double wallMs = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0).count();
            double maxAbs = 0.0, sumAbs = 0.0;
            long finite = 0;
            uint32_t alphaMax = 0;
            double alphaSum = 0.0;
            for (size_t i = 0; i < reference.data.size(); ++i) {
                const double a = out.mask_logits[i];
                const double b = reference.data[i];
                if (std::isfinite(a)) ++finite;
                const double d = std::fabs(a - b);
                maxAbs = std::max(maxAbs, d);
                sumAbs += d;
                const uint32_t da = uint32_t(std::lround(255.0 / (1.0 + std::exp(-a))));
                const uint32_t db = uint32_t(std::lround(255.0 / (1.0 + std::exp(-b))));
                alphaMax = std::max(alphaMax, da > db ? da - db : db - da);
                alphaSum += std::fabs(double(da) - double(db));
            }
            if (getenv("WEVIS_DUMP_OUT") != nullptr) {
                const std::string stem = dir.substr(dir.find_last_of('/') + 1);
                FILE *f = fopen((std::string(getenv("WEVIS_DUMP_OUT")) + "/" + stem + "-s1.f32").c_str(), "wb");
                if (f) { fwrite(out.mask_logits.data(), 4, out.mask_logits.size(), f); fclose(f); }
                f = fopen((std::string(getenv("WEVIS_DUMP_OUT")) + "/" + stem + "-coarse.f32").c_str(), "wb");
                if (f) { fwrite(out.mask_logits_coarse.data(), 4, out.mask_logits_coarse.size(), f); fclose(f); }
                f = fopen((std::string(getenv("WEVIS_DUMP_OUT")) + "/" + stem + "-aux.f32").c_str(), "wb");
                if (f) { fwrite(out.mask_logits_aux.data(), 4, out.mask_logits_aux.size(), f); fclose(f); }
            }
            const size_t n = reference.data.size();
            printf("%-8s q=%d grid=%dx%d wall=%.1fms gpu=%.1fms logits max|d|=%.6f mean|d|=%.7f "
                   "finite=%ld/%zu alpha_u8 max|d|=%u mean|d|=%.4f\n",
                   dir.substr(dir.find_last_of('/') + 1).c_str(), queries, gh, gw, wallMs,
                   out.forward_gpu_ms, maxAbs, sumAbs / n, finite, n, alphaMax, alphaSum / n);
            if (finite != long(n)) ++failures;
            if (v2) {
                // every box plane against its own reference plane
                const size_t plane = static_cast<size_t>(out.height) * out.width;
                for (int q = 0; q < queries; ++q) {
                    double pm = 0.0; uint32_t pa = 0;
                    for (size_t i = 0; i < plane; ++i) {
                        const double a = out.mask_logits[static_cast<size_t>(q) * plane + i];
                        const double b = reference.data[static_cast<size_t>(q) * plane + i];
                        pm = std::max(pm, std::fabs(a - b));
                        const uint32_t da = uint32_t(std::lround(255.0 / (1.0 + std::exp(-a))));
                        const uint32_t db = uint32_t(std::lround(255.0 / (1.0 + std::exp(-b))));
                        pa = std::max(pa, da > db ? da - db : db - da);
                    }
                    printf("         box %d: logits max|d|=%.6f alpha_u8 max|d|=%u\n", q, pm, pa);
                    if (pm > 1e-3 || pa > 1) ++failures;
                }
            } else if (queries > 1) {
                // every query plane must match the reference equally
                double planeMax = 0.0;
                for (int q = 1; q < queries; ++q) {
                    for (size_t i = 0; i < n; ++i) {
                        planeMax = std::max(planeMax, std::fabs(
                            double(out.mask_logits[static_cast<size_t>(q) * n + i])
                            - double(reference.data[i])));
                    }
                }
                printf("         query planes vs reference: max|d| over planes 1..%d = %.6f\n",
                       queries - 1, planeMax);
                if (planeMax > 1e-3) ++failures;
            }
        }
        return failures == 0 ? 0 : 1;
    }
}
