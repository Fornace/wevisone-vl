// Native WeVisOne-VL text grounding producer.
//
// One shot: image + free-text selector -> one referring box in source-image pixels.
//
// The model is the released WeVisOne-VL checkpoint (Qwen3-VL 2B text tower plus its
// vision tower and deepstack mergers), converted losslessly to GGUF BF16 and executed
// by llama.cpp (text) and mtmd (vision). WeVis semantics that must not drift:
//   * ChatML envelope with system "You are a helpful assistant."
//   * "<media marker><prompt>" user turn, generation prompt appended
//   * referring prompt family from the checkpoint release
//   * greedy decode with repetition penalty 1.05 over the ids seen so far
//   * <ref>..</ref><box><x1><y1><x2><y2></box>, bins 0..1000 of the image the model saw,
//     read back as bin / 1000 * source size (the released parser's rule)
//   * released preprocessing: resize to the patch-aligned target for the pixel budget
//     and do not pad (processor_config.json resample 3, Qwen2VLImageProcessor)
//   * an absent target is a normal answer (result.found false), not a failure
//
// Two metadata sources, and only these:
//   * generation.json (canonical, released): temperature, do_sample, repetition_penalty,
//     min_pixels, max_pixels, and max_new_tokens when the checkpoint sets one. The producer
//     never keeps a private copy of these. processor_config.json image_processor.size is the
//     model's own preprocessing budget and outranks the generation.json pixel numbers.
//   * native.json (producer contract): weights, tokenizer/processor identities, prompt,
//     stop tokens, runtime pin and the runtime closure manifest. Overlapping keys are
//     compared and a difference is a hard error, never a silent reinterpretation.
//
// Contract: native/README.md. Machine JSON on stdout, logs on stderr, nonzero on failure.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/sysctl.h>

namespace {

// ---------------------------------------------------------------------------
// small JSON reader (metadata file only: objects, arrays, strings, numbers)
// ---------------------------------------------------------------------------

struct JValue {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JValue> arr;
    std::map<std::string, JValue> obj;

    const JValue * find(const std::string & key) const {
        if (kind != OBJ) {
            return nullptr;
        }
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool has(const std::string & key) const {
        return find(key) != nullptr;
    }
    std::string str_or(const std::string & key, const std::string & def = "") const {
        const JValue * v = find(key);
        return (v && v->kind == STR) ? v->s : def;
    }
    double num_or(const std::string & key, double def = 0.0) const {
        const JValue * v = find(key);
        return (v && v->kind == NUM) ? v->n : def;
    }
};

class JParser {
public:
    explicit JParser(const std::string & text) : t(text) {}

    bool parse(JValue & out, std::string & err) {
        skip_ws();
        if (!parse_value(out)) {
            err = err_.empty() ? std::string("malformed JSON") : err_;
            return false;
        }
        skip_ws();
        if (i != t.size()) {
            err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    const std::string & t;
    size_t i = 0;
    std::string err_;

    void skip_ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) {
            ++i;
        }
    }
    bool fail(const char * msg) {
        if (err_.empty()) {
            err_ = msg;
        }
        return false;
    }
    bool parse_value(JValue & out) {
        skip_ws();
        if (i >= t.size()) {
            return fail("unexpected end of JSON");
        }
        const char c = t[i];
        if (c == '{') {
            return parse_object(out);
        }
        if (c == '[') {
            return parse_array(out);
        }
        if (c == '"') {
            out.kind = JValue::STR;
            return parse_string(out.s);
        }
        if (c == 't' || c == 'f' || c == 'n') {
            return parse_literal(out);
        }
        return parse_number(out);
    }
    bool parse_object(JValue & out) {
        out.kind = JValue::OBJ;
        ++i;
        skip_ws();
        if (i < t.size() && t[i] == '}') {
            ++i;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (i >= t.size() || t[i] != '"' || !parse_string(key)) {
                return fail("expected object key");
            }
            skip_ws();
            if (i >= t.size() || t[i] != ':') {
                return fail("expected ':'");
            }
            ++i;
            JValue v;
            if (!parse_value(v)) {
                return false;
            }
            out.obj.emplace(std::move(key), std::move(v));
            skip_ws();
            if (i < t.size() && t[i] == ',') {
                ++i;
                continue;
            }
            if (i < t.size() && t[i] == '}') {
                ++i;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }
    bool parse_array(JValue & out) {
        out.kind = JValue::ARR;
        ++i;
        skip_ws();
        if (i < t.size() && t[i] == ']') {
            ++i;
            return true;
        }
        while (true) {
            JValue v;
            if (!parse_value(v)) {
                return false;
            }
            out.arr.push_back(std::move(v));
            skip_ws();
            if (i < t.size() && t[i] == ',') {
                ++i;
                continue;
            }
            if (i < t.size() && t[i] == ']') {
                ++i;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }
    bool parse_string(std::string & out) {
        ++i;
        out.clear();
        while (i < t.size()) {
            const char c = t[i++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= t.size()) {
                return fail("unterminated escape");
            }
            const char e = t[i++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > t.size()) {
                        return fail("truncated \\u escape");
                    }
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = t[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9')      cp |= (unsigned) (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        else return fail("bad hex digit in \\u escape");
                    }
                    if (cp < 0x80) {
                        out.push_back((char) cp);
                    } else if (cp < 0x800) {
                        out.push_back((char) (0xC0 | (cp >> 6)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char) (0xE0 | (cp >> 12)));
                        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    }
                } break;
                default:
                    return fail("unsupported escape");
            }
        }
        return fail("unterminated string");
    }
    bool parse_number(JValue & out) {
        const size_t start = i;
        if (i < t.size() && (t[i] == '-' || t[i] == '+')) {
            ++i;
        }
        bool digits = false;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9') {
            ++i;
            digits = true;
        }
        if (i < t.size() && t[i] == '.') {
            ++i;
            while (i < t.size() && t[i] >= '0' && t[i] <= '9') {
                ++i;
                digits = true;
            }
        }
        if (!digits) {
            return fail("expected JSON value");
        }
        if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
            ++i;
            if (i < t.size() && (t[i] == '-' || t[i] == '+')) {
                ++i;
            }
            while (i < t.size() && t[i] >= '0' && t[i] <= '9') {
                ++i;
            }
        }
        out.kind = JValue::NUM;
        out.n = std::strtod(t.substr(start, i - start).c_str(), nullptr);
        return true;
    }
    bool parse_literal(JValue & out) {
        if (t.compare(i, 4, "true") == 0) {
            i += 4;
            out.kind = JValue::BOOL;
            out.b = true;
            return true;
        }
        if (t.compare(i, 5, "false") == 0) {
            i += 5;
            out.kind = JValue::BOOL;
            out.b = false;
            return true;
        }
        if (t.compare(i, 4, "null") == 0) {
            i += 4;
            out.kind = JValue::NUL;
            return true;
        }
        return fail("invalid literal");
    }
};

// ---------------------------------------------------------------------------
// JSON writer helpers
// ---------------------------------------------------------------------------

void jesc(std::string & out, const std::string & s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
}

std::string jstr(const std::string & s) {
    std::string out;
    jesc(out, s);
    return out;
}

std::string jnum(double v, int prec = 6) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') {
            s.pop_back();
        }
        if (!s.empty() && s.back() == '.') {
            s.pop_back();
        }
    }
    if (s.empty() || s == "-0") {
        s = "0";
    }
    return s;
}

std::string jnum_arr(const std::vector<double> & v, int prec = 6) {
    std::string out = "[";
    for (size_t k = 0; k < v.size(); ++k) {
        if (k) {
            out += ", ";
        }
        out += jnum(v[k], prec);
    }
    out += "]";
    return out;
}

std::string jint_arr(const std::vector<int> & v) {
    std::string out = "[";
    for (size_t k = 0; k < v.size(); ++k) {
        if (k) {
            out += ", ";
        }
        out += std::to_string(v[k]);
    }
    out += "]";
    return out;
}

// ---------------------------------------------------------------------------
// failure plumbing
// ---------------------------------------------------------------------------

struct Failure {
    int code;
    std::string kind;
    std::string message;
};

[[noreturn]] void fail(int code, const std::string & kind, const std::string & message) {
    throw Failure{code, kind, message};
}

// ---------------------------------------------------------------------------
// options and model reference metadata
// ---------------------------------------------------------------------------

struct Options {
    std::string image;
    std::string select;
    std::string model_ref;
    std::string task;
    int max_new_tokens = -1;
    int threads = 0;
    int n_ctx = 0;            // 0 = prompt tokens + decode budget, sized after tokenization
    int n_batch = 2048;
    int n_ubatch = 1024;
    int gpu_layers = -1;      // -1 = backend default from metadata, 0 = CPU only
    bool dry_run = false;
    bool verify_digests = true;
    bool allow_runtime_mismatch = false;
    bool verbose = false;
};

struct ConfigFile {
    std::string path;
    std::string sha256;
};

struct ClosureFile {
    std::string path;
    long long size = -1;
    std::string sha256;
};

struct ClosureManifest {
    std::string path;
    std::string sha256;
    std::string version;
    std::string commit;
    int build = 0;
    std::vector<ClosureFile> files;

    bool declares(const std::string & rel) const {
        for (const ClosureFile & f : files) {
            if (f.path == rel) {
                return true;
            }
        }
        return false;
    }
};

struct ModelRef {
    std::string dir;
    std::string model_id = "tencent/WeVisOne-VL-2B";
    std::string architecture = "qwen3vl";
    std::string dtype = "bfloat16";

    std::string text_gguf;
    std::string mmproj_gguf;
    std::string text_sha256;
    std::string mmproj_sha256;
    long long text_size = -1;
    long long mmproj_size = -1;

    std::string system_prompt = "You are a helpful assistant.";
    std::string default_task = "referring";

    // canonical generation.json
    double temperature = 0.0;
    bool do_sample = false;
    double repetition_penalty = 1.05;
    int min_pixels = 16384;
    int max_pixels = 524288;
    std::string pixel_budget_source = "generation.json";

    // decode budget: generation.json when it sets one, otherwise the released default
    int max_new_tokens = 4096;
    std::string max_new_tokens_source = "released default (engine.py generate_text)";

    // native.json producer contract
    int patch_size = 16;
    int spatial_merge_size = 2;
    std::string seg_token = "<OBJ>";
    int seg_token_id = 152678;
    std::string image_token = "<|image_pad|>";
    int image_token_id = 151655;
    std::vector<int> stop_token_ids = {151645, 151643};

    std::string runtime_library = "llama.cpp";
    std::string runtime_version;
    std::string runtime_commit;
    int runtime_build = 0;
    int gpu_layers = 999;
    std::string closure_manifest_rel;

    ClosureManifest closure;
    ConfigFile generation_src;
    ConfigFile native_src;
    ConfigFile processor_src;
};

std::string getenv_str(const char * name) {
    const char * v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::string expand_home(const std::string & path) {
    if (path.empty() || path[0] != '~') {
        return path;
    }
    const std::string home = getenv_str("HOME");
    if (home.empty()) {
        return path;
    }
    if (path.size() == 1) {
        return home;
    }
    if (path[1] == '/') {
        return home + path.substr(1);
    }
    return path;
}

bool is_dir(const std::string & path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_file(const std::string & path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

long long file_size(const std::string & path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        return -1;
    }
    return (long long) st.st_size;
}

std::string join_path(const std::string & base, const std::string & rel) {
    if (rel.empty()) {
        return base;
    }
    if (rel[0] == '/') {
        return rel;
    }
    if (base.empty()) {
        return rel;
    }
    return base + "/" + rel;
}

bool read_text_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    out = std::move(data);
    return true;
}

std::string sha256_file_hex(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return "";
    }
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) {
            CC_SHA256_Update(&ctx, buf.data(), (CC_LONG) n);
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
    for (unsigned char c : digest) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0xF]);
    }
    return out;
}

std::string sha256_bytes_hex(const std::string & data) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), (CC_LONG) data.size(), digest);
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
    for (unsigned char c : digest) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0xF]);
    }
    return out;
}

std::string real_dir_path(const std::string & path) {
    char buf[PATH_MAX];
    if (::realpath(path.c_str(), buf) == nullptr) {
        return std::string();
    }
    return std::string(buf);
}

bool path_inside(const std::string & path, const std::string & root) {
    return path.size() > root.size() && path.compare(0, root.size(), root) == 0 &&
           path[root.size()] == '/';
}

bool num_matches(const JValue & v, double expected) {
    return v.kind == JValue::NUM && std::fabs(v.n - expected) <= 1e-9 * std::max(1.0, std::fabs(expected));
}

void load_model_ref(const std::string & dir_in, ModelRef & ref) {
    ref.dir = expand_home(dir_in);
    if (ref.dir.empty()) {
        fail(2, "usage", "--model-ref is required (path to the WeVisOne-VL model reference directory)");
    }
    if (!is_dir(ref.dir)) {
        fail(3, "model_ref_missing", "model reference directory not found: " + ref.dir);
    }

    // ---- producer contract: native.json ------------------------------------
    const std::string native_path = ref.dir + "/native.json";
    std::string native_text;
    if (!read_text_file(native_path, native_text)) {
        fail(3, "model_ref_missing",
             "missing native.json in model reference " + ref.dir +
             " (written by the WeVis native grounding conversion step)");
    }
    JValue native;
    {
        std::string err;
        if (!JParser(native_text).parse(native, err)) {
            fail(3, "model_ref_invalid", "native.json is not valid JSON: " + err);
        }
    }
    ref.native_src.path = native_path;
    ref.native_src.sha256 = sha256_bytes_hex(native_text);

    ref.model_id = native.str_or("model_id", ref.model_id);
    ref.architecture = native.str_or("architecture", ref.architecture);
    ref.dtype = native.str_or("dtype", ref.dtype);

    const JValue * weights = native.find("weights");
    if (!weights || weights->kind != JValue::OBJ) {
        fail(3, "model_ref_invalid", "native.json must define a weights object");
    }
    ref.text_gguf = join_path(ref.dir, weights->str_or("text_gguf"));
    ref.mmproj_gguf = join_path(ref.dir, weights->str_or("mmproj_gguf"));
    ref.text_sha256 = weights->str_or("text_sha256");
    ref.mmproj_sha256 = weights->str_or("mmproj_sha256");
    ref.text_size = (long long) weights->num_or("text_size_bytes", -1);
    ref.mmproj_size = (long long) weights->num_or("mmproj_size_bytes", -1);
    if (ref.text_gguf.empty() || ref.mmproj_gguf.empty()) {
        fail(3, "model_ref_invalid", "native.json must name weights.text_gguf and weights.mmproj_gguf");
    }

    if (const JValue * v = native.find("prompt")) {
        ref.system_prompt = v->str_or("system", ref.system_prompt);
        ref.default_task = v->str_or("default_task", ref.default_task);
    }
    if (const JValue * v = native.find("decode")) {
        if (const JValue * stops = v->find("stop_token_ids")) {
            std::vector<int> ids;
            for (const JValue & e : stops->arr) {
                if (e.kind == JValue::NUM) {
                    ids.push_back((int) e.n);
                }
            }
            if (!ids.empty()) {
                ref.stop_token_ids = ids;
            }
        }
    }
    if (const JValue * v = native.find("processor")) {
        ref.patch_size = (int) v->num_or("patch_size", ref.patch_size);
        ref.spatial_merge_size = (int) v->num_or("spatial_merge_size", ref.spatial_merge_size);
    }
    if (const JValue * v = native.find("tokenizer")) {
        ref.seg_token = v->str_or("seg_token", ref.seg_token);
        ref.seg_token_id = (int) v->num_or("seg_token_id", ref.seg_token_id);
        ref.image_token = v->str_or("image_token", ref.image_token);
        ref.image_token_id = (int) v->num_or("image_token_id", ref.image_token_id);
    }
    if (const JValue * v = native.find("runtime")) {
        ref.runtime_library = v->str_or("library", ref.runtime_library);
        ref.runtime_version = v->str_or("version");
        ref.runtime_commit = v->str_or("commit");
        ref.runtime_build = (int) v->num_or("build", 0);
        ref.gpu_layers = (int) v->num_or("gpu_layers", ref.gpu_layers);
        if (const JValue * c = v->find("closure")) {
            ref.closure_manifest_rel = c->str_or("manifest");
        }
    }

    // ---- canonical run settings: generation.json ---------------------------
    const std::string generation_path = ref.dir + "/generation.json";
    std::string generation_text;
    if (!read_text_file(generation_path, generation_text)) {
        fail(3, "model_ref_missing",
             "missing generation.json in model reference " + ref.dir +
             " (canonical sampling and vision budget; this producer does not carry private copies)");
    }
    JValue generation;
    {
        std::string err;
        if (!JParser(generation_text).parse(generation, err)) {
            fail(3, "model_ref_invalid", "generation.json is not valid JSON: " + err);
        }
    }
    ref.generation_src.path = generation_path;
    ref.generation_src.sha256 = sha256_bytes_hex(generation_text);

    auto require_number = [&](const char * key) -> double {
        const JValue * v = generation.find(key);
        if (!v || v->kind != JValue::NUM) {
            fail(3, "config_missing", std::string("generation.json has no numeric \"") + key + "\"");
        }
        return v->n;
    };
    ref.temperature = require_number("temperature");
    ref.repetition_penalty = require_number("repetition_penalty");
    ref.min_pixels = (int) require_number("min_pixels");
    ref.max_pixels = (int) require_number("max_pixels");
    if (const JValue * v = generation.find("max_new_tokens"); v && v->kind == JValue::NUM && v->n > 0) {
        ref.max_new_tokens = (int) v->n;
        ref.max_new_tokens_source = "generation.json";
    }
    const JValue * do_sample = generation.find("do_sample");
    if (!do_sample || do_sample->kind != JValue::BOOL) {
        fail(3, "config_missing", "generation.json has no boolean \"do_sample\"");
    }
    ref.do_sample = do_sample->b;

    const std::string generation_model = generation.str_or("model");
    if (!generation_model.empty() && generation_model != ref.model_id) {
        fail(3, "config_conflict",
             "generation.json describes " + generation_model + " but native.json describes " + ref.model_id);
    }
    if (const JValue * v = generation.find("seg_token_id");
        v && v->kind == JValue::NUM && (int) v->n != ref.seg_token_id) {
        fail(3, "config_conflict",
             "generation.json seg_token_id " + std::to_string((int) v->n) +
                 " differs from native.json tokenizer.seg_token_id " + std::to_string(ref.seg_token_id));
    }
    const std::string generation_seg_token = generation.str_or("seg_token");
    if (!generation_seg_token.empty() && generation_seg_token != ref.seg_token) {
        fail(3, "config_conflict",
             "generation.json seg_token " + generation_seg_token + " differs from native.json tokenizer.seg_token " +
                 ref.seg_token);
    }

    // Old references carried private copies of the canonical fields. They are checked
    // against generation.json, never preferred over it and never reinterpreted.
    const JValue * legacy_generation = native.find("generation");
    const JValue * legacy_vision = native.find("vision");
    auto check_legacy_number = [&](const JValue * block, const char * block_name, const char * key, double canonical) {
        if (!block) {
            return;
        }
        const JValue * v = block->find(key);
        if (!v) {
            return;
        }
        if (!num_matches(*v, canonical)) {
            fail(3, "config_conflict",
                 std::string("native.json ") + block_name + "." + key + " = " + jnum(v->n) +
                     " conflicts with the canonical generation.json value " + jnum(canonical));
        }
    };
    check_legacy_number(legacy_generation, "generation", "temperature", ref.temperature);
    check_legacy_number(legacy_generation, "generation", "repetition_penalty", ref.repetition_penalty);
    check_legacy_number(legacy_vision, "vision", "min_pixels", ref.min_pixels);
    check_legacy_number(legacy_vision, "vision", "max_pixels", ref.max_pixels);
    if (legacy_generation) {
        const JValue * v = legacy_generation->find("do_sample");
        if (v && (v->kind != JValue::BOOL || v->b != ref.do_sample)) {
            fail(3, "config_conflict",
                 "native.json generation.do_sample conflicts with the canonical generation.json do_sample");
        }
        const JValue * t = legacy_generation->find("max_new_tokens");
        if (t && t->kind == JValue::NUM && (int) t->n != ref.max_new_tokens) {
            fail(3, "config_conflict",
                 "native.json generation.max_new_tokens differs from the decode budget " +
                     std::to_string(ref.max_new_tokens) + " taken from " + ref.max_new_tokens_source);
        }
    }
    if (legacy_vision) {
        check_legacy_number(legacy_vision, "vision", "patch_size", ref.patch_size);
        check_legacy_number(legacy_vision, "vision", "spatial_merge_size", ref.spatial_merge_size);
    }

    // ---- processor contract: processor_config.json -------------------------
    const std::string processor_path = ref.dir + "/processor_config.json";
    std::string processor_text;
    if (read_text_file(processor_path, processor_text)) {
        JValue processor;
        std::string err;
        if (!JParser(processor_text).parse(processor, err)) {
            fail(3, "config_conflict", "processor_config.json is not valid JSON: " + err);
        }
        ref.processor_src.path = processor_path;
        ref.processor_src.sha256 = sha256_bytes_hex(processor_text);
        const JValue * image_processor = processor.find("image_processor");
        if (image_processor && image_processor->kind == JValue::OBJ) {
            auto check_processor_int = [&](const char * key, int expected) {
                const JValue * v = image_processor->find(key);
                if (v && v->kind == JValue::NUM && (int) v->n != expected) {
                    fail(3, "config_conflict",
                         std::string("processor_config.json image_processor.") + key + " = " +
                             std::to_string((int) v->n) + " conflicts with native.json processor." + key + " = " +
                             std::to_string(expected));
                }
            };
            check_processor_int("patch_size", ref.patch_size);
            check_processor_int("merge_size", ref.spatial_merge_size);
            // The model's own preprocessor limits. In Qwen2VLImageProcessor `size` holds total
            // pixel counts: shortest_edge is min_pixels and longest_edge is max_pixels. They are
            // the checkpoint's own ceiling, so they outrank the Fornace generation.json budget.
            const JValue * size = image_processor->find("size");
            if (size && size->kind == JValue::OBJ) {
                const int proc_min = (int) size->num_or("shortest_edge", 0);
                const int proc_max = (int) size->num_or("longest_edge", 0);
                if (proc_min > 0 && proc_max >= proc_min) {
                    ref.min_pixels = proc_min;
                    ref.max_pixels = proc_max;
                    ref.pixel_budget_source = "processor_config.json image_processor.size";
                }
            }
        }
    }

    // ---- compatibility ------------------------------------------------------
    if (!std::isfinite(ref.temperature) || ref.temperature < 0.0) {
        fail(3, "config_conflict", "generation.json temperature must be a finite non-negative number");
    }
    if (ref.do_sample) {
        fail(3, "config_unsupported",
             "generation.json enables sampling (do_sample true); this producer implements the released greedy "
             "decode and will not silently reinterpret it");
    }
    if (ref.temperature != 0.0) {
        fail(3, "config_conflict",
             "generation.json disables sampling but sets temperature " + jnum(ref.temperature) +
                 "; the released decode is greedy, so the two settings are incompatible");
    }
    if (!std::isfinite(ref.repetition_penalty) || ref.repetition_penalty <= 0.0) {
        fail(3, "config_conflict", "generation.json repetition_penalty must be a positive number");
    }
    if (ref.min_pixels <= 0 || ref.max_pixels <= 0 || ref.max_pixels < ref.min_pixels) {
        fail(3, "config_conflict",
             "generation.json min_pixels/max_pixels are not an ordered positive budget (" +
                 std::to_string(ref.min_pixels) + " / " + std::to_string(ref.max_pixels) + ")");
    }
    if (ref.patch_size <= 0 || ref.spatial_merge_size <= 0) {
        fail(3, "config_conflict", "native.json processor patch and merge sizes must be positive");
    }
    if (ref.max_new_tokens <= 0) {
        fail(3, "config_conflict", "the decode budget must be positive");
    }
    const long long pixels_per_token =
        (long long) ref.patch_size * ref.spatial_merge_size * ref.patch_size * ref.spatial_merge_size;
    if ((ref.min_pixels % pixels_per_token) != 0 || (ref.max_pixels % pixels_per_token) != 0) {
        fail(3, "config_conflict",
             "generation.json pixel budget is not a whole number of " + std::to_string(pixels_per_token) +
                 "-pixel image tokens (min " + std::to_string(ref.min_pixels) + ", max " +
                 std::to_string(ref.max_pixels) + ")");
    }

    // ---- runtime closure manifest ------------------------------------------
    if (ref.closure_manifest_rel.empty()) {
        fail(3, "runtime_closure",
             "native.json runtime.closure.manifest is missing; the producer runs only from its packaged runtime "
             "closure (native/package_runtime_closure.sh)");
    }
    ref.closure.path = join_path(ref.dir, ref.closure_manifest_rel);
    std::string closure_text;
    if (!read_text_file(ref.closure.path, closure_text)) {
        fail(3, "runtime_closure",
             "runtime closure manifest missing: " + ref.closure.path +
                 " (run native/package_runtime_closure.sh)");
    }
    JValue closure;
    {
        std::string err;
        if (!JParser(closure_text).parse(closure, err)) {
            fail(3, "runtime_closure",
                 "closure manifest " + ref.closure.path + " is not valid JSON: " + err);
        }
    }
    ref.closure.sha256 = sha256_bytes_hex(closure_text);
    if (const JValue * rt = closure.find("runtime")) {
        ref.closure.version = rt->str_or("version");
        ref.closure.commit = rt->str_or("commit");
        ref.closure.build = (int) rt->num_or("build", 0);
    }
    const JValue * closure_files = closure.find("files");
    if (!closure_files || closure_files->kind != JValue::ARR) {
        fail(3, "runtime_closure", "closure manifest must list files: " + ref.closure.path);
    }
    for (const JValue & e : closure_files->arr) {
        if (e.kind != JValue::OBJ) {
            fail(3, "runtime_closure", "closure manifest file entry is not an object: " + ref.closure.path);
        }
        ClosureFile f;
        f.path = e.str_or("path");
        f.size = (long long) e.num_or("size_bytes", -1);
        f.sha256 = e.str_or("sha256");
        if (f.path.empty() || f.sha256.empty()) {
            fail(3, "runtime_closure", "closure manifest file entry is incomplete: " + ref.closure.path);
        }
        ref.closure.files.push_back(f);
    }
    if (ref.closure.files.empty()) {
        fail(3, "runtime_closure", "closure manifest lists no files: " + ref.closure.path);
    }
    if (ref.runtime_version.empty() || ref.closure.version.empty() || ref.closure.version != ref.runtime_version) {
        fail(3, "runtime_closure",
             "closure runtime version " + ref.closure.version + " does not match native.json runtime pin " +
                 ref.runtime_version);
    }
}

struct LoadedBackend {
    std::string name;
    std::string path;
};

// ggml's backend registry logs one line per plugin it loads:
// "load_backend: loaded MTL backend from /path/libggml-metal.so".
std::vector<LoadedBackend> g_loaded_backends;

double ms_since(const std::chrono::steady_clock::time_point & t0);

void capture_backend_load(const char * text) {
    static const std::string marker = "load_backend: loaded ";
    const std::string line(text);
    const size_t at = line.find(marker);
    if (at == std::string::npos) {
        return;
    }
    const size_t name_b = at + marker.size();
    const size_t from = line.find(" backend from ", name_b);
    if (from == std::string::npos) {
        return;
    }
    const size_t path_b = from + std::strlen(" backend from ");
    size_t path_e = path_b;
    while (path_e < line.size() && line[path_e] != '\n' && line[path_e] != '\r') {
        ++path_e;
    }
    if (g_loaded_backends.size() < 32) {
        g_loaded_backends.push_back({line.substr(name_b, from - name_b), line.substr(path_b, path_e - path_b)});
    }
}

void verify_runtime_closure(const ModelRef & ref, double & digest_ms) {
    const std::string root = real_dir_path(ref.dir);
    if (root.empty()) {
        fail(4, "runtime_closure", "cannot resolve the model reference directory " + ref.dir);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const ClosureFile & f : ref.closure.files) {
        const std::string path = join_path(root, f.path);
        const long long size = file_size(path);
        if (size < 0) {
            fail(4, "runtime_closure",
                 "closure file missing: " + path + " (rebuild the reference with native/package_runtime_closure.sh)");
        }
        if (f.size >= 0 && size != f.size) {
            fail(4, "runtime_closure",
                 "closure file " + path + " is " + std::to_string(size) + " bytes, manifest says " +
                     std::to_string(f.size));
        }
        const std::string actual = sha256_file_hex(path);
        if (actual != f.sha256) {
            fail(4, "runtime_closure",
                 "closure file " + path + " has sha256 " + actual + ", manifest says " + f.sha256);
        }
    }
    digest_ms = ms_since(t0);

    auto check_image = [&](const char * label, void * symbol) {
        Dl_info info{};
        if (dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
            fail(4, "runtime_closure", std::string("cannot resolve the loaded ") + label + " image");
        }
        const std::string path = real_dir_path(info.dli_fname);
        if (path.empty() || !path_inside(path, root)) {
            fail(4, "runtime_closure",
                 std::string(label) + " is loaded from " + info.dli_fname +
                     ", outside the packaged closure " + root +
                     " (a shared-library override such as DYLD_LIBRARY_PATH is in effect)");
        }
        if (!ref.closure.declares(path.substr(root.size() + 1))) {
            fail(4, "runtime_closure",
                 std::string(label) + " image " + path + " is not declared in " + ref.closure.path);
        }
    };
    check_image("libllama", reinterpret_cast<void *>(&llama_version));
    check_image("libmtmd", reinterpret_cast<void *>(&mtmd_get_marker));
    check_image("libggml", reinterpret_cast<void *>(&ggml_backend_load_all));
    check_image("libggml-base", reinterpret_cast<void *>(&ggml_backend_reg_name));
}

void verify_loaded_backends(const ModelRef & ref, int gpu_layers) {
    const std::string root = real_dir_path(ref.dir);
    if (root.empty()) {
        fail(4, "runtime_closure", "cannot resolve the model reference directory " + ref.dir);
    }
    if (g_loaded_backends.empty()) {
        fail(4, "runtime_closure",
             "llama.cpp loaded no ggml backend plugin, so the packaged runtime closure cannot be confirmed");
    }
    bool metal = false;
    for (const LoadedBackend & b : g_loaded_backends) {
        const std::string path = real_dir_path(b.path);
        if (path.empty() || !path_inside(path, root)) {
            fail(4, "runtime_closure",
                 "ggml " + b.name + " backend loaded from " + b.path +
                     ", outside the packaged closure " + root);
        }
        if (!ref.closure.declares(path.substr(root.size() + 1))) {
            fail(4, "runtime_closure",
                 "ggml " + b.name + " backend " + path + " is not declared in " + ref.closure.path);
        }
        if (b.name == "MTL" || b.name == "Metal") {
            metal = true;
        }
    }
    if (gpu_layers != 0 && !metal) {
        fail(4, "runtime_backend",
             "gpu_layers is " + std::to_string(gpu_layers) + " but llama.cpp loaded no Metal backend from the closure");
    }
}

// ---------------------------------------------------------------------------
// WeVis prompt family (see native/README.md for provenance)
// ---------------------------------------------------------------------------

std::string strip_copy(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (unsigned char) s[b] <= ' ') {
        ++b;
    }
    while (e > b && (unsigned char) s[e - 1] <= ' ') {
        --e;
    }
    return s.substr(b, e - b);
}

std::vector<std::string> split_lines(const std::string & s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == '\n' || c == '\r') {
            const std::string item = strip_copy(cur);
            if (!item.empty()) {
                out.push_back(item);
            }
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    const std::string item = strip_copy(cur);
    if (!item.empty()) {
        out.push_back(item);
    }
    return out;
}

std::string join(const std::vector<std::string> & items, const std::string & sep) {
    std::string out;
    for (size_t k = 0; k < items.size(); ++k) {
        if (k) {
            out += sep;
        }
        out += items[k];
    }
    return out;
}

std::string phrase_of(const std::string & query) {
    const std::string text = strip_copy(query);
    if (text.empty()) {
        return text;
    }
    const char last = text.back();
    if (last == '.' || last == '?' || last == '!') {
        return text;
    }
    return text + ".";
}

std::string build_task_prompt(const std::string & task, const std::string & select) {
    const std::string labels_joined = join(split_lines(select), ". ");
    if (task == "referring") {
        return "Locate the instances that match the following description: " + phrase_of(select);
    }
    if (task == "detection") {
        return "Locate all the instances that match the following description: " + labels_joined + ".";
    }
    if (task == "ocr_grounding") {
        return "Locate the following text in the image: " + strip_copy(select);
    }
    if (task == "point") {
        return "point to: " + labels_joined;
    }
    if (task == "freeform") {
        return strip_copy(select);
    }
    fail(2, "usage",
         "task '" + task + "' is not a box-producing WeVis task; use referring, detection, "
         "ocr_grounding, point or freeform (matting/segmentation need the alpha decoder)");
}

std::string build_chat_prompt(const std::string & system_prompt,
                              const std::string & marker,
                              const std::string & task_prompt) {
    std::string out;
    out += "<|im_start|>system\n";
    out += system_prompt;
    out += "<|im_end|>\n";
    out += "<|im_start|>user\n";
    out += marker;
    out += task_prompt;
    out += "<|im_end|>\n";
    out += "<|im_start|>assistant\n";
    return out;
}

// ---------------------------------------------------------------------------
// WeVis answer parsing: <ref>label</ref><box><x1><y1><x2><y2>,...</box>
// ---------------------------------------------------------------------------

struct ParsedShape {
    std::string ref;
    std::string kind;      // "box", "point" or "polygon"
    std::vector<int> bins;
    std::vector<double> px;
};

// The released checkpoint states an absent target with a word inside the shape tag, for
// example <ref>a yellow school bus</ref><box>none</box>. That is an explicit negative
// answer, not a malformed box: any other tag body without coordinates stays an error.
struct Absence {
    std::string form;
    std::string ref;
};

std::string lowercase_copy(const std::string & s) {
    std::string out = strip_copy(s);
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return out;
}

bool absent_form_of(const std::string & body, std::string & form) {
    form = lowercase_copy(body);
    return form == "none" || form == "null";
}

std::vector<int> bins_in(const std::string & body) {
    std::vector<int> out;
    size_t i = 0;
    while (i < body.size()) {
        if (body[i] != '<') {
            ++i;
            continue;
        }
        size_t j = i + 1;
        int value = 0;
        int digits = 0;
        while (j < body.size() && body[j] >= '0' && body[j] <= '9' && digits < 5) {
            value = value * 10 + (body[j] - '0');
            ++j;
            ++digits;
        }
        if (digits > 0 && j < body.size() && body[j] == '>') {
            out.push_back(value);
            i = j + 1;
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<std::string> split_commas(const std::string & body) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : body) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

// Coordinates are bins 0..1000 of the normalized image the model saw:
//   pixel = bin / 1000 * source width (or height), as in the released parser
//   (evaluation/utils/parser.py). The model's input is an aspect-preserving resize of the
//   source, so this normalized space is the source's and no offset term is needed.
std::vector<double> bins_to_px(const std::vector<int> & bins, int width, int height) {
    std::vector<double> px;
    for (size_t k = 0; k + 1 < bins.size(); k += 2) {
        px.push_back(bins[k] / 1000.0 * width);
        px.push_back(bins[k + 1] / 1000.0 * height);
    }
    return px;
}

void parse_shapes(const std::string & response_in, int width, int height,
                  std::vector<ParsedShape> & out, std::string & method, Absence & absence) {
    std::string text = response_in;
    const size_t stop_a = text.find("<|im_end|>");
    if (stop_a != std::string::npos) {
        text.resize(stop_a);
    }
    const size_t stop_b = text.find("<|endoftext|>");
    if (stop_b != std::string::npos) {
        text.resize(stop_b);
    }

    auto take = [&](size_t body_b, size_t body_e, const std::string & ref, const std::string & kind) {
        const std::string body = text.substr(body_b, body_e - body_b);
        for (const std::string & segment : split_commas(body)) {
            const std::vector<int> values = bins_in(segment);
            if (values.empty()) {
                std::string form;
                if (absent_form_of(segment, form) && absence.form.empty()) {
                    absence.form = form;
                    absence.ref = ref;
                }
                continue;
            }
            const size_t step = (kind == "point") ? 2 : 4;
            for (size_t k = 0; k + step <= values.size(); k += step) {
                bool in_range = true;
                for (size_t q = 0; q < step; ++q) {
                    if (values[k + q] < 0 || values[k + q] > 1000) {
                        in_range = false;
                    }
                }
                if (!in_range) {
                    continue;
                }
                if (kind == "box" && !(values[k + 2] > values[k + 0] && values[k + 3] > values[k + 1])) {
                    continue;
                }
                ParsedShape shape;
                shape.ref = ref;
                shape.kind = kind;
                shape.bins.assign(values.begin() + (long) k, values.begin() + (long) (k + step));
                shape.px = bins_to_px(shape.bins, width, height);
                out.push_back(std::move(shape));
            }
        }
    };

    // <ref>label</ref> followed by one or more shape tags
    size_t ref_pos = text.find("<ref>");
    while (ref_pos != std::string::npos) {
        const size_t ref_end = text.find("</ref>", ref_pos);
        if (ref_end == std::string::npos) {
            break;
        }
        const std::string ref = strip_copy(text.substr(ref_pos + 5, ref_end - ref_pos - 5));
        const size_t next_ref = text.find("<ref>", ref_end);

        size_t cursor = ref_end + 6;
        while (true) {
            size_t tag_at = std::string::npos;
            std::string kind;
            for (const char * candidate : {"<box>", "<point>", "<polygon>"}) {
                const size_t at = text.find(candidate, cursor);
                if (at != std::string::npos &&
                    (next_ref == std::string::npos || at < next_ref) &&
                    (tag_at == std::string::npos || at < tag_at)) {
                    tag_at = at;
                    kind = std::string(candidate).substr(1, std::strlen(candidate) - 2);
                }
            }
            if (tag_at == std::string::npos) {
                break;
            }
            const std::string close_tag = "</" + kind + ">";
            const size_t body_b = tag_at + kind.size() + 2;
            size_t body_e = text.find(close_tag, body_b);
            if (body_e == std::string::npos || (next_ref != std::string::npos && next_ref < body_e)) {
                body_e = (next_ref == std::string::npos) ? text.size() : next_ref;
            }
            take(body_b, body_e, ref, kind);
            cursor = body_e;
        }
        ref_pos = next_ref;
        method = "ref_shape";
    }
    if (!out.empty()) {
        return;
    }

    // bare tags without <ref>
    for (const char * candidate : {"<box>", "<point>"}) {
        const std::string kind = std::string(candidate).substr(1, std::strlen(candidate) - 2);
        const std::string close_tag = "</" + kind + ">";
        size_t at = text.find(candidate);
        while (at != std::string::npos) {
            const size_t body_b = at + kind.size() + 2;
            size_t body_e = text.find(close_tag, body_b);
            if (body_e == std::string::npos) {
                body_e = text.size();
            }
            take(body_b, body_e, "", kind);
            at = text.find(candidate, body_e);
        }
        if (!out.empty()) {
            method = "bare_" + kind;
            return;
        }
    }
    method = "none";
}

// ---------------------------------------------------------------------------
// image preprocessing
//
// The released processor resizes the source to the patch-aligned target for the pixel
// budget and does not pad it. llama.cpp's dyn_size preprocessor fits the image inside
// that same target but letterboxes the remainder (clip-model.h defaults to PAD_CEIL), so
// the model would see content smaller than its canvas with an offset. The producer
// therefore applies the released resize itself and hands mtmd a bitmap that already has
// the target size; mtmd_image_preprocessor_dyn_size recomputes the same target from those
// dimensions and img_tool::resize copies the buffer unchanged, so no padding is applied
// and no second resample changes the pixels.
// ---------------------------------------------------------------------------

struct TargetSize {
    int width = 0;
    int height = 0;
};

// Python's round() on a float is ties-to-even, which is also the default rounding mode
// std::nearbyint follows. transformers' smart_resize rounds the edges this way, so an
// edge that lands exactly between two alignments must not round away from zero.
int round_ties_even(double v) {
    return (int) std::nearbyint(v);
}

// transformers' smart_resize, as used by the Qwen3-VL image processor: align both edges to
// the patch grid, then fit the pixel budget by scaling both edges by the same factor.
TargetSize smart_resize(int width, int height, int align, int min_pixels, int max_pixels) {
    if (width <= 0 || height <= 0 || align <= 0) {
        return {0, 0};
    }
    const double f = (double) align;
    int w_bar = std::max(align, (int) (round_ties_even(width / f) * f));
    int h_bar = std::max(align, (int) (round_ties_even(height / f) * f));
    const long long area = (long long) h_bar * w_bar;
    if (max_pixels > 0 && area > max_pixels) {
        const double beta = std::sqrt((double) height * (double) width / (double) max_pixels);
        h_bar = std::max(align, (int) (std::floor(height / beta / f) * f));
        w_bar = std::max(align, (int) (std::floor(width / beta / f) * f));
    } else if (min_pixels > 0 && area < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        h_bar = (int) (std::ceil(height * beta / f) * f);
        w_bar = (int) (std::ceil(width * beta / f) * f);
    }
    return {w_bar, h_bar};
}

// Pillow's bicubic kernel (a = -0.5, support 2). The released processor resamples with
// PIL.Image.BICUBIC, so the coefficients and the pixel-centre sampling below match it.
double bicubic_weight(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

// One resampling axis: for every output index, the first contributing input index, how
// many inputs contribute and their normalised weights.
struct ResampleAxis {
    int ksize = 0;
    std::vector<int> first;
    std::vector<int> count;
    std::vector<double> weights;
};

ResampleAxis plan_axis(int in, int out) {
    ResampleAxis plan;
    double filterscale = (double) in / (double) out;
    if (filterscale < 1.0) {
        filterscale = 1.0;
    }
    const double support = 2.0 * filterscale;
    plan.ksize = (int) std::ceil(support) * 2 + 1;
    plan.first.assign((size_t) out, 0);
    plan.count.assign((size_t) out, 0);
    plan.weights.assign((size_t) out * (size_t) plan.ksize, 0.0);
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * filterscale;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        int xmax = (int) (center + support + 0.5);
        if (xmax > in) {
            xmax = in;
        }
        xmax -= xmin;
        double * weights = &plan.weights[(size_t) i * (size_t) plan.ksize];
        double sum = 0.0;
        for (int k = 0; k < xmax; ++k) {
            const double w = bicubic_weight((k + xmin - center + 0.5) * ss);
            weights[k] = w;
            sum += w;
        }
        if (sum != 0.0) {
            for (int k = 0; k < xmax; ++k) {
                weights[k] /= sum;
            }
        }
        plan.first[i] = xmin;
        plan.count[i] = xmax;
    }
    return plan;
}

unsigned char clip_u8(double v) {
    if (v <= 0.0) {
        return 0;
    }
    if (v >= 255.0) {
        return 255;
    }
    return (unsigned char) std::lround(v);
}

// Separable bicubic resize of an interleaved RGB buffer with per-pass clipping, as Pillow
// does. Only the axes that change size are resampled.
void resize_bicubic_rgb(const unsigned char * src, int sw, int sh,
                        unsigned char * dst, int dw, int dh) {
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
        return;
    }
    const size_t row_mid = (size_t) dw * 3;
    const bool horizontal = dw != sw;
    const bool vertical = dh != sh;

    // Horizontal pass, or a straight view of the source when the width is unchanged.
    std::vector<unsigned char> intermediate;
    const unsigned char * mid = src;
    if (horizontal) {
        const ResampleAxis plan = plan_axis(sw, dw);
        intermediate.assign(row_mid * (size_t) sh, 0);
        for (int y = 0; y < sh; ++y) {
            const unsigned char * in_row = src + (size_t) y * (size_t) sw * 3;
            unsigned char * out_row = intermediate.data() + (size_t) y * row_mid;
            for (int x = 0; x < dw; ++x) {
                const double * w = &plan.weights[(size_t) x * (size_t) plan.ksize];
                const int first = plan.first[x];
                double acc[3] = {0.0, 0.0, 0.0};
                for (int k = 0; k < plan.count[x]; ++k) {
                    const unsigned char * p = in_row + (size_t) (first + k) * 3;
                    acc[0] += w[k] * p[0];
                    acc[1] += w[k] * p[1];
                    acc[2] += w[k] * p[2];
                }
                out_row[(size_t) x * 3 + 0] = clip_u8(acc[0]);
                out_row[(size_t) x * 3 + 1] = clip_u8(acc[1]);
                out_row[(size_t) x * 3 + 2] = clip_u8(acc[2]);
            }
        }
        mid = intermediate.data();
    }

    if (!vertical) {
        if (mid != dst) {
            std::memcpy(dst, mid, row_mid * (size_t) sh);
        }
        return;
    }

    const ResampleAxis plan = plan_axis(sh, dh);
    for (int y = 0; y < dh; ++y) {
        const double * w = &plan.weights[(size_t) y * (size_t) plan.ksize];
        const int first = plan.first[y];
        unsigned char * out_row = dst + (size_t) y * row_mid;
        for (int x = 0; x < dw; ++x) {
            double acc[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < plan.count[y]; ++k) {
                const unsigned char * p = mid + (size_t) (first + k) * row_mid + (size_t) x * 3;
                acc[0] += w[k] * p[0];
                acc[1] += w[k] * p[1];
                acc[2] += w[k] * p[2];
            }
            out_row[(size_t) x * 3 + 0] = clip_u8(acc[0]);
            out_row[(size_t) x * 3 + 1] = clip_u8(acc[1]);
            out_row[(size_t) x * 3 + 2] = clip_u8(acc[2]);
        }
    }
}

// Deterministic teardown of the C handles a run owns. Guards are constructed in
// acquisition order and released in reverse, so a failure unwinds the model and its Metal
// residency sets before llama_backend_free() instead of leaving them to the static
// destructors at exit() (which assert on a non-empty residency set).
struct Unwind {
    void (*release)(void *) = nullptr;
    void * handle = nullptr;

    Unwind() = default;
    Unwind(void (*fn)(void *), void * h) : release(fn), handle(h) {}
    Unwind(const Unwind &) = delete;
    Unwind & operator=(const Unwind &) = delete;
    Unwind(Unwind && other) noexcept : release(other.release), handle(other.handle) {
        other.release = nullptr;
        other.handle = nullptr;
    }
    Unwind & operator=(Unwind && other) noexcept {
        if (this != &other) {
            if (release) {
                release(handle);
            }
            release = other.release;
            handle = other.handle;
            other.release = nullptr;
            other.handle = nullptr;
        }
        return *this;
    }
    ~Unwind() {
        if (release) {
            release(handle);
        }
    }
};

// ---------------------------------------------------------------------------
// runtime helpers
// ---------------------------------------------------------------------------

double ms_since(const std::chrono::steady_clock::time_point & t0) {
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int hardware_threads() {
#ifdef __APPLE__
    // Prefer performance cores: oversubscribing efficiency cores slows ggml matmuls.
    int perf = 0;
    size_t len = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0) {
        return perf;
    }
#endif
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? (int) n : 4;
}

bool g_verbose_logs = false;

void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    capture_backend_load(text);
    if (!g_verbose_logs && level == GGML_LOG_LEVEL_DEBUG) {
        return;
    }
    std::fputs(text, stderr);
    std::fflush(stderr);
}

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    // The model reference is never hardcoded as an absolute machine path: flag first,
    // environment second, home-relative convention last.
    opt.model_ref = getenv_str("WEVISONE_VL_MODEL_REF");
    if (opt.model_ref.empty()) {
        opt.model_ref = "~/Models/wevisone-vl-2b-current";
    }

    std::string error_kind;
    std::string error_message;
    int error_code = 0;

    auto emit_error = [&]() {
        std::string e;
        e += "{\n";
        e += "  \"schema\": \"wevisone-ground/v1\",\n";
        e += "  \"ok\": false,\n";
        e += "  \"error\": {\"kind\": " + jstr(error_kind) + ", \"message\": " + jstr(error_message) +
             ", \"exit_code\": " + std::to_string(error_code) + "}\n";
        e += "}\n";
        std::fputs(e.c_str(), stdout);
        std::fflush(stdout);
    };

    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            std::string inline_value;
            bool has_inline = false;
            const size_t eq = arg.find('=');
            if (arg.rfind("--", 0) == 0 && eq != std::string::npos) {
                inline_value = arg.substr(eq + 1);
                arg = arg.substr(0, eq);
                has_inline = true;
            }
            auto value = [&](const char * name) -> std::string {
                if (has_inline) {
                    return inline_value;
                }
                if (i + 1 >= argc) {
                    fail(2, "usage", std::string("missing value for ") + name);
                }
                return std::string(argv[++i]);
            };

            if (arg == "--image") {
                opt.image = expand_home(value("--image"));
            } else if (arg == "--select") {
                opt.select = value("--select");
            } else if (arg == "--model-ref") {
                opt.model_ref = value("--model-ref");
            } else if (arg == "--task") {
                opt.task = value("--task");
            } else if (arg == "--max-new-tokens") {
                opt.max_new_tokens = std::atoi(value("--max-new-tokens").c_str());
            } else if (arg == "--threads") {
                opt.threads = std::atoi(value("--threads").c_str());
            } else if (arg == "--n-ctx") {
                opt.n_ctx = std::atoi(value("--n-ctx").c_str());
            } else if (arg == "--gpu-layers") {
                opt.gpu_layers = std::atoi(value("--gpu-layers").c_str());
            } else if (arg == "--cpu") {
                opt.gpu_layers = 0;
            } else if (arg == "--dry-run") {
                opt.dry_run = true;
            } else if (arg == "--verify-digests") {
                opt.verify_digests = true;
            } else if (arg == "--no-verify-digests") {
                opt.verify_digests = false;
            } else if (arg == "--allow-runtime-mismatch") {
                opt.allow_runtime_mismatch = true;
            } else if (arg == "--verbose") {
                opt.verbose = true;
            } else if (arg == "--help" || arg == "-h") {
                std::printf(
                    "wevisone-ground: native WeVisOne-VL text grounding producer\n"
                    "\n"
                    "usage: wevisone-ground --image SOURCE --select TEXT [--model-ref DIR] [options]\n"
                    "\n"
                    "  --image PATH            source image (png/jpg/bmp)\n"
                    "  --select TEXT           free-text selector for the target\n"
                    "  --model-ref DIR         WeVis model reference (default $WEVISONE_VL_MODEL_REF or\n"
                    "                          ~/Models/wevisone-vl-2b-current)\n"
                    "  --task NAME             referring (default), detection, ocr_grounding, point, freeform\n"
                    "  --max-new-tokens N      override the decode budget\n"
                    "  --n-ctx N               context size (default: prompt tokens + decode budget)\n"
                    "  --threads N             CPU threads (default: all hardware threads)\n"
                    "  --gpu-layers N          layers offloaded to Metal (0 = CPU only)\n"
                    "  --cpu                   shorthand for --gpu-layers 0\n"
                    "  --dry-run               build and print the request without loading weights\n"
                    "  --no-verify-digests     skip the GGUF digest check (the output then says digests were not hashed)\n"
                    "  --allow-runtime-mismatch  run even if llama.cpp version differs from the reference\n"
                    "  --verbose               full llama.cpp logs on stderr\n"
                    "\n"
                    "stdout: one JSON object. stderr: logs.\n"
                    "an absent target is exit 0 with result.found false and a null box.\n"
                    "\n"
                    "exit codes: 0 ok, 2 usage, 3 input/model reference, 4 runtime init,\n"
                    "            5 tokenize/prefill/decode\n");
                return 0;
            } else if (arg == "--version") {
                std::printf("wevisone-ground 1.2.0\n");
                return 0;
            } else {
                fail(2, "usage", "unknown argument: " + arg);
            }
        }

        g_verbose_logs = opt.verbose;

        const auto t_start = std::chrono::steady_clock::now();
        double model_load_ms = 0.0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;

        if (opt.image.empty()) {
            fail(2, "usage", "--image is required");
        }
        if (opt.select.empty()) {
            fail(2, "usage", "--select is required");
        }
        if (!is_file(opt.image)) {
            fail(3, "image_missing", "image not found: " + opt.image);
        }

        ModelRef ref;
        load_model_ref(opt.model_ref, ref);

        const std::string task = opt.task.empty() ? ref.default_task : opt.task;
        const std::string task_prompt = build_task_prompt(task, opt.select);
        const std::string default_marker = "<__media__>";
        const std::string prompt = build_chat_prompt(ref.system_prompt, default_marker, task_prompt);
        const int max_new_tokens = opt.max_new_tokens > 0 ? opt.max_new_tokens : ref.max_new_tokens;
        const int gpu_layers = opt.gpu_layers >= 0 ? opt.gpu_layers : ref.gpu_layers;
        const int threads = opt.threads > 0 ? opt.threads : hardware_threads();
        const int64_t pixels_per_token = (int64_t) ref.patch_size * ref.spatial_merge_size *
                                         ref.patch_size * ref.spatial_merge_size;
        const int min_tokens = (int) (ref.min_pixels / pixels_per_token);
        const int max_tokens = (int) (ref.max_pixels / pixels_per_token);

        if (opt.dry_run) {
            std::string out;
            out += "{\n";
            out += "  \"schema\": \"wevisone-ground/v1\",\n";
            out += "  \"ok\": true,\n";
            out += "  \"dry_run\": true,\n";
            out += "  \"request\": {\"task\": " + jstr(task) + ", \"select\": " + jstr(opt.select) +
                   ", \"image\": {\"path\": " + jstr(opt.image) + "}, \"prompt\": " + jstr(prompt) + "},\n";
            out += "  \"model\": {\"model_id\": " + jstr(ref.model_id) + ", \"model_ref\": " + jstr(ref.dir) +
                   ", \"text_gguf\": " + jstr(ref.text_gguf) + ", \"mmproj_gguf\": " + jstr(ref.mmproj_gguf) + "},\n";
            out += "  \"sampling\": {\"greedy\": " + std::string(ref.temperature <= 0.0 ? "true" : "false") +
                   ", \"source\": \"generation.json\", \"do_sample\": " +
                   std::string(ref.do_sample ? "true" : "false") +
                   ", \"temperature\": " + jnum(ref.temperature) +
                   ", \"repetition_penalty\": " + jnum(ref.repetition_penalty) +
                   ", \"max_new_tokens\": " + std::to_string(max_new_tokens) +
                   ", \"max_new_tokens_source\": " + jstr(ref.max_new_tokens_source) +
                   ", \"stop_token_ids\": " + jint_arr(ref.stop_token_ids) + "},\n";
            out += "  \"vision\": {\"source\": " + jstr(ref.pixel_budget_source) + ", \"min_pixels\": " +
                   std::to_string(ref.min_pixels) +
                   ", \"max_pixels\": " + std::to_string(ref.max_pixels) +
                   ", \"image_min_tokens\": " + std::to_string(min_tokens) +
                   ", \"image_max_tokens\": " + std::to_string(max_tokens) + "}\n";
            out += "}\n";
            std::fputs(out.c_str(), stdout);
            return 0;
        }

        if (!is_file(ref.text_gguf)) {
            fail(3, "weights_missing", "text GGUF not found: " + ref.text_gguf);
        }
        if (!is_file(ref.mmproj_gguf)) {
            fail(3, "weights_missing", "mmproj GGUF not found: " + ref.mmproj_gguf);
        }
        if (ref.text_size > 0 && file_size(ref.text_gguf) != ref.text_size) {
            fail(3, "weights_size_mismatch",
                 "text GGUF size differs from native.json (" + std::to_string(file_size(ref.text_gguf)) +
                 " vs " + std::to_string(ref.text_size) + ")");
        }
        if (ref.mmproj_size > 0 && file_size(ref.mmproj_gguf) != ref.mmproj_size) {
            fail(3, "weights_size_mismatch",
                 "mmproj GGUF size differs from native.json (" + std::to_string(file_size(ref.mmproj_gguf)) +
                 " vs " + std::to_string(ref.mmproj_size) + ")");
        }

        // The GGUF digests are the producer's own weight identity. Hashing is the
        // default; skipping it is explicit and is reported as unhashed, never as verified.
        bool text_digest_hashed = false;
        bool mmproj_digest_hashed = false;
        bool text_digest_ok = false;
        bool mmproj_digest_ok = false;
        std::string text_digest_actual;
        std::string mmproj_digest_actual;
        double weights_digest_ms = 0.0;
        const auto t_weights_digest = std::chrono::steady_clock::now();
        if (opt.verify_digests) {
            if (ref.text_sha256.empty() || ref.mmproj_sha256.empty()) {
                fail(3, "weights_digest_missing",
                     "native.json does not record both GGUF digests, so the weights cannot be reported as "
                     "verified; hash the GGUFs and record them, or pass --no-verify-digests");
            }
            text_digest_actual = sha256_file_hex(ref.text_gguf);
            mmproj_digest_actual = sha256_file_hex(ref.mmproj_gguf);
            text_digest_hashed = !text_digest_actual.empty();
            mmproj_digest_hashed = !mmproj_digest_actual.empty();
            text_digest_ok = text_digest_actual == ref.text_sha256;
            mmproj_digest_ok = mmproj_digest_actual == ref.mmproj_sha256;
            if (!text_digest_ok || !mmproj_digest_ok) {
                fail(3, "weights_digest_mismatch",
                     "GGUF digests differ from native.json (text expected " + ref.text_sha256 + " actual " +
                         text_digest_actual + "; mmproj expected " + ref.mmproj_sha256 + " actual " +
                         mmproj_digest_actual + ")");
            }
        }
        weights_digest_ms = ms_since(t_weights_digest);

        std::fflush(stdout);
        llama_log_set(log_callback, nullptr);
        llama_backend_init();
        Unwind backend_unwind([](void *) { llama_backend_free(); }, nullptr);

        const std::string runtime_version = llama_version() ? llama_version() : "";
        const bool runtime_ok = ref.runtime_version.empty() || runtime_version == ref.runtime_version;
        if (!runtime_ok && !opt.allow_runtime_mismatch) {
            fail(4, "runtime_mismatch",
                 "llama.cpp runtime " + runtime_version + " does not match the reference " +
                 ref.runtime_version + " (pass --allow-runtime-mismatch to run anyway)");
        }

        // ---- packaged runtime closure ------------------------------------
        double closure_digest_ms = 0.0;
        verify_runtime_closure(ref, closure_digest_ms);

        // ---- model + vision tower ---------------------------------------
        auto t_load = std::chrono::steady_clock::now();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = gpu_layers;
        llama_model * model = llama_model_load_from_file(ref.text_gguf.c_str(), mparams);
        if (!model) {
            fail(4, "model_load", "llama_model_load_from_file failed for " + ref.text_gguf);
        }
        Unwind model_unwind([](void * p) { llama_model_free((llama_model *) p); }, model);

        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        verify_loaded_backends(ref, gpu_layers);

        // The reference pins token identities. Read them back from the weights that are
        // actually loaded instead of trusting the metadata.
        auto token_piece = [&](int id, std::string & out) {
            if (id < 0 || id >= n_vocab) {
                return false;
            }
            std::vector<char> buf(256);
            int32_t n = llama_token_to_piece(vocab, (llama_token) id, buf.data(), (int32_t) buf.size(), 0, true);
            if (n < 0) {
                buf.resize((size_t) (-n) + 1);
                n = llama_token_to_piece(vocab, (llama_token) id, buf.data(), (int32_t) buf.size(), 0, true);
            }
            if (n < 0) {
                return false;
            }
            out.assign(buf.data(), (size_t) n);
            return true;
        };
        std::string token_text;
        if (!token_piece(ref.seg_token_id, token_text) || token_text != ref.seg_token) {
            fail(4, "token_identity",
                 "GGUF token " + std::to_string(ref.seg_token_id) + " reads '" + token_text +
                     "' but native.json tokenizer.seg_token is '" + ref.seg_token + "'");
        }
        token_text.clear();
        if (!token_piece(ref.image_token_id, token_text) || token_text != ref.image_token) {
            fail(4, "token_identity",
                 "GGUF token " + std::to_string(ref.image_token_id) + " reads '" + token_text +
                     "' but native.json tokenizer.image_token is '" + ref.image_token + "'");
        }

        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu = gpu_layers != 0;
        mp.print_timings = false;
        mp.n_threads = threads;
        mp.warmup = false;
        mp.image_min_tokens = min_tokens;
        mp.image_max_tokens = max_tokens;
        mtmd_context * mctx = mtmd_init_from_file(ref.mmproj_gguf.c_str(), model, mp);
        if (!mctx) {
            fail(4, "mmproj_load", "mtmd_init_from_file failed for " + ref.mmproj_gguf);
        }
        Unwind mtmd_unwind([](void * p) { mtmd_free((mtmd_context *) p); }, mctx);
        model_load_ms = ms_since(t_load);

        const std::string marker = mtmd_get_marker(mctx) ? std::string(mtmd_get_marker(mctx)) : default_marker;
        const std::string final_prompt =
            (marker == default_marker) ? prompt : build_chat_prompt(ref.system_prompt, marker, task_prompt);

        // ---- image -------------------------------------------------------
        mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
        mtmd_helper_bitmap_wrapper bitmap_wrap =
            mtmd_helper_bitmap_init_from_file(mctx, opt.image.c_str(), false, init_opt);
        if (!bitmap_wrap.bitmap) {
            fail(3, "image_decode", "could not decode image: " + opt.image);
        }
        Unwind source_bitmap_unwind([](void * p) { mtmd_bitmap_free((mtmd_bitmap *) p); }, bitmap_wrap.bitmap);
        const int src_w = (int) mtmd_bitmap_get_nx(bitmap_wrap.bitmap);
        const int src_h = (int) mtmd_bitmap_get_ny(bitmap_wrap.bitmap);
        const char * image_id = mtmd_bitmap_get_id(bitmap_wrap.bitmap);
        const std::string image_sha = image_id ? std::string(image_id) : std::string();

        // Released preprocessing: patch-aligned resize to the pixel budget, no padding.
        const int align_px = ref.patch_size * ref.spatial_merge_size;
        const TargetSize target =
            smart_resize(src_w, src_h, align_px, ref.min_pixels, ref.max_pixels);
        if (target.width <= 0 || target.height <= 0) {
            fail(3, "preprocess", "could not derive a preprocessing target for " + opt.image);
        }
        const bool rescaled = target.width != src_w || target.height != src_h;
        mtmd_bitmap * model_bitmap = bitmap_wrap.bitmap;
        std::vector<unsigned char> resized;
        Unwind scaled_bitmap_unwind;
        if (rescaled) {
            resized.assign((size_t) target.width * (size_t) target.height * 3, 0);
            resize_bicubic_rgb(mtmd_bitmap_get_data(bitmap_wrap.bitmap), src_w, src_h,
                               resized.data(), target.width, target.height);
            model_bitmap = mtmd_bitmap_init((uint32_t) target.width, (uint32_t) target.height,
                                            resized.data());
            if (!model_bitmap) {
                fail(5, "preprocess", "could not allocate the resized bitmap");
            }
            // Keep the image identity of the decoded source, not of the derived buffer.
            mtmd_bitmap_set_id(model_bitmap, image_sha.c_str());
            scaled_bitmap_unwind =
                Unwind([](void * p) { mtmd_bitmap_free((mtmd_bitmap *) p); }, model_bitmap);
        }

        // ---- tokenize ----------------------------------------------------
        mtmd_input_text input_text{final_prompt.c_str(), final_prompt.size(), false, true};
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const mtmd_bitmap * bitmaps[1] = {model_bitmap};
        const int32_t tok_rc = mtmd_tokenize(mctx, chunks.get(), &input_text, bitmaps, 1);
        if (tok_rc != 0) {
            fail(5, "tokenize", "mtmd_tokenize failed (code " + std::to_string(tok_rc) + ")");
        }

        int image_tokens = 0;
        int image_tokens_x = 0;
        int image_tokens_y = 0;
        std::vector<llama_token> prompt_ids;
        for (size_t k = 0; k < mtmd_input_chunks_size(chunks.get()); ++k) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), k);
            switch (mtmd_input_chunk_get_type(chunk)) {
                case MTMD_INPUT_CHUNK_TYPE_TEXT: {
                    size_t n = 0;
                    const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &n);
                    for (size_t q = 0; q < n; ++q) {
                        prompt_ids.push_back(toks[q]);
                    }
                } break;
                case MTMD_INPUT_CHUNK_TYPE_IMAGE: {
                    const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
                    const size_t n = mtmd_image_tokens_get_n_tokens(it);
                    image_tokens += (int) n;
                    // M-RoPE images carry their merged grid in the decoder positions:
                    // x = idx % nx, y = idx / nx.
                    image_tokens_x = (int) n;
                    image_tokens_y = 1;
                    if (n > 1 && mtmd_decode_use_mrope(mctx)) {
                        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n - 1);
                        if (last.y > 0) {
                            image_tokens_y = (int) last.y + 1;
                            image_tokens_x = (int) (n / (size_t) image_tokens_y);
                        }
                    }
                    for (size_t q = 0; q < n; ++q) {
                        prompt_ids.push_back((llama_token) ref.image_token_id);
                    }
                } break;
                default:
                    fail(5, "tokenize", "unexpected non-text/non-image chunk in the prompt");
            }
        }
        // The geometry the model saw must be exactly the resized source: no padding, no
        // second resample. Anything else means the bins cannot be read back onto the source.
        if (mtmd_decode_use_mrope(mctx) && image_tokens > 0) {
            const int expect_x = target.width / align_px;
            const int expect_y = target.height / align_px;
            if (image_tokens_x != expect_x || image_tokens_y != expect_y) {
                fail(5, "preprocess",
                     "runtime saw a " + std::to_string(image_tokens_x) + "x" +
                         std::to_string(image_tokens_y) + " image-token grid for a " +
                         std::to_string(target.width) + "x" + std::to_string(target.height) +
                         " px input (expected " + std::to_string(expect_x) + "x" +
                         std::to_string(expect_y) + ")");
            }
        }
        const size_t n_prompt_tokens = mtmd_helper_get_n_tokens(chunks.get());
        const llama_pos n_prompt_pos = mtmd_helper_get_n_pos(chunks.get());
        // Every prompt token, image tokens included, occupies a KV cell even though M-RoPE
        // gives the image fewer positions, so the context is sized on tokens.
        const int n_ctx_needed = (int) std::max<size_t>(n_prompt_tokens, (size_t) n_prompt_pos) + max_new_tokens + 8;
        const int n_ctx = opt.n_ctx > 0 ? opt.n_ctx : n_ctx_needed;
        if (n_ctx_needed > n_ctx) {
            fail(5, "context", "prompt tokens " + std::to_string((int) n_prompt_tokens) +
                                   " plus the decode budget exceed n_ctx " + std::to_string(n_ctx));
        }
        opt.n_ctx = n_ctx;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = (uint32_t) opt.n_ctx;
        cparams.n_batch = (uint32_t) opt.n_batch;
        cparams.n_ubatch = (uint32_t) opt.n_ubatch;
        cparams.n_seq_max = 1;
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        cparams.no_perf = true;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            fail(4, "context_init", "llama_init_from_model failed");
        }
        Unwind context_unwind([](void * p) { llama_free((llama_context *) p); }, ctx);

        // ---- prefill (vision tower + prompt) -----------------------------
        auto t_prefill = std::chrono::steady_clock::now();
        llama_pos n_past = 0;
        const int32_t eval_rc =
            mtmd_helper_eval_chunks(mctx, ctx, chunks.get(), 0, 0, opt.n_batch, true, &n_past);
        if (eval_rc != 0) {
            fail(5, "prefill", "mtmd_helper_eval_chunks failed (code " + std::to_string(eval_rc) + ")");
        }
        prefill_ms = ms_since(t_prefill);

        // ---- greedy decode with the released repetition penalty ----------
        auto t_decode = std::chrono::steady_clock::now();
        std::vector<unsigned char> seen((size_t) n_vocab, 0);
        for (llama_token tok : prompt_ids) {
            if (tok >= 0 && tok < n_vocab) {
                seen[(size_t) tok] = 1;
            }
        }
        std::vector<float> scores((size_t) n_vocab);
        std::vector<llama_token> generated;
        std::string response;
        bool stopped = false;
        bool budget_exhausted = false;

        const float penalty = (float) ref.repetition_penalty;
        llama_batch batch = llama_batch_init(1, 0, 1);
        Unwind batch_unwind([](void * p) { llama_batch_free(*(llama_batch *) p); }, &batch);
        for (int step = 0; step < max_new_tokens; ++step) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) {
                fail(5, "decode", "no logits available after prefill");
            }
            std::memcpy(scores.data(), logits, sizeof(float) * (size_t) n_vocab);
            if (penalty != 1.0f) {
                for (int t = 0; t < n_vocab; ++t) {
                    if (!seen[(size_t) t]) {
                        continue;
                    }
                    // transformers RepetitionPenaltyLogitsProcessor:
                    // torch.where(score < 0, score * penalty, score / penalty)
                    scores[(size_t) t] = (scores[(size_t) t] < 0.0f) ? scores[(size_t) t] * penalty
                                                                    : scores[(size_t) t] / penalty;
                }
            }
            llama_token best = 0;
            float best_score = scores[0];
            for (int t = 1; t < n_vocab; ++t) {
                if (scores[(size_t) t] > best_score) {
                    best_score = scores[(size_t) t];
                    best = (llama_token) t;
                }
            }
            if (std::find(ref.stop_token_ids.begin(), ref.stop_token_ids.end(), (int) best) !=
                ref.stop_token_ids.end()) {
                stopped = true;
                break;
            }
            char piece[256];
            const int32_t n_piece = llama_token_to_piece(vocab, best, piece, (int32_t) sizeof(piece), 0, true);
            if (n_piece > 0) {
                response.append(piece, (size_t) n_piece);
            }
            generated.push_back(best);
            seen[(size_t) best] = 1;

            if ((int) generated.size() >= max_new_tokens) {
                budget_exhausted = true;
                break;
            }
            batch.n_tokens = 1;
            batch.token[0] = best;
            batch.pos[0] = n_past;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            const int dec_rc = llama_decode(ctx, batch);
            if (dec_rc != 0) {
                fail(5, "decode", "llama_decode failed (code " + std::to_string(dec_rc) + ")");
            }
            n_past += 1;
        }
        decode_ms = ms_since(t_decode);

        // ---- parse -------------------------------------------------------
        // A cut answer is neither a box nor an absence: report it as its own failure so a
        // counting or OCR caller never receives a partial list as if it were complete.
        if (budget_exhausted) {
            std::fprintf(stderr, "[wevisone-ground] truncated: %s\n", response.c_str());
            fail(7, "truncated",
                 "generation reached max_new_tokens " + std::to_string(max_new_tokens) +
                     " without a stop token; the answer is incomplete");
        }

        std::vector<ParsedShape> shapes;
        std::string method;
        Absence absence;
        parse_shapes(response, src_w, src_h, shapes, method, absence);

        std::vector<const ParsedShape *> boxes;
        std::vector<const ParsedShape *> points;
        for (const ParsedShape & s : shapes) {
            if (s.kind == "box") {
                boxes.push_back(&s);
            } else if (s.kind == "point") {
                points.push_back(&s);
            }
        }
        // An explicit absence is a normal answer of the released model, not a producer
        // failure: report it as found=false with no box so a caller does not have to turn
        // a clean negative into an error. The freeform route answers in prose, which is its
        // result. Output with no coordinates, no absence statement and no prose answer is
        // still malformed and stays an error.
        const bool freeform = task == "freeform";
        const std::string answer = strip_copy(response);
        bool found = !(boxes.empty() && points.empty());
        if (freeform && !found && !answer.empty()) {
            found = true;
        }
        if (!found && absence.form.empty()) {
            std::fprintf(stderr, "[wevisone-ground] response: %s\n", response.c_str());
            fail(6, "no_shape", "model answer contains no parsable box or point");
        }
        if (!found) {
            std::fprintf(stderr, "[wevisone-ground] absent: %s\n", response.c_str());
        }

        const double total_ms = ms_since(t_start);

        // ---- emit --------------------------------------------------------
        std::string out;
        out += "{\n";
        out += "  \"schema\": \"wevisone-ground/v1\",\n";
        out += "  \"ok\": true,\n";
        out += "  \"tool\": {\"name\": \"wevisone-ground\", \"version\": \"1.2.0\", \"producer\": \"wevisone-vl/native\"},\n";
        out += "  \"request\": {\n";
        out += "    \"task\": " + jstr(task) + ",\n";
        out += "    \"select\": " + jstr(opt.select) + ",\n";
        out += "    \"image\": {\"path\": " + jstr(opt.image) + ", \"width\": " + std::to_string(src_w) +
               ", \"height\": " + std::to_string(src_h) + ", \"sha256\": " + jstr(image_sha) + "},\n";
        out += "    \"prompt\": " + jstr(final_prompt) + "\n";
        out += "  },\n";

        out += "  \"result\": {\n";
        out += "    \"found\": " + std::string(found ? "true" : "false") + ",\n";
        if (!found) {
            out += "    \"absent\": {\"explicit\": true, \"form\": " + jstr(absence.form) +
                   ", \"ref\": " + jstr(absence.ref) + "},\n";
        }
        if (freeform) {
            out += "    \"text\": " + jstr(answer) + ",\n";
        }
        if (!boxes.empty()) {
            const ParsedShape & b = *boxes.front();
            std::vector<double> px_int = {
                std::round(b.px[0]), std::round(b.px[1]), std::round(b.px[2]), std::round(b.px[3])};
            std::vector<double> norm = {
                b.px[0] / (double) src_w, b.px[1] / (double) src_h,
                b.px[2] / (double) src_w, b.px[3] / (double) src_h};
            out += "    \"box\": {\"space\": \"source_image_pixels\", \"origin\": \"top_left\", \"format\": \"xyxy\",\n";
            out += "      \"xyxy_px\": " + jnum_arr(b.px) + ",\n";
            out += "      \"xyxy_px_int\": " + jnum_arr(px_int, 0) + ",\n";
            out += "      \"xyxy_norm\": " + jnum_arr(norm) + ",\n";
            out += "      \"bins_1000\": " + jint_arr(b.bins) + ",\n";
            out += "      \"ref\": " + jstr(b.ref) + "},\n";
        } else {
            out += "    \"box\": null,\n";
        }
        out += "    \"boxes\": [";
        for (size_t k = 0; k < boxes.size(); ++k) {
            const ParsedShape & b = *boxes[k];
            if (k) {
                out += ", ";
            }
            out += "{\"ref\": " + jstr(b.ref) + ", \"xyxy_px\": " + jnum_arr(b.px) +
                   ", \"bins_1000\": " + jint_arr(b.bins) + "}";
        }
        out += "],\n";
        out += "    \"points\": [";
        for (size_t k = 0; k < points.size(); ++k) {
            const ParsedShape & p = *points[k];
            if (k) {
                out += ", ";
            }
            out += "{\"ref\": " + jstr(p.ref) + ", \"xy_px\": " + jnum_arr(p.px) + "}";
        }
        out += "],\n";
        out += "    \"response\": " + jstr(response) + ",\n";
        out += "    \"parse\": {\"method\": " + jstr(method) + ", \"n_boxes\": " +
               std::to_string(boxes.size()) + ", \"n_points\": " + std::to_string(points.size()) +
               ", \"stopped_on_eos\": " + (stopped ? "true" : "false") +
               ", \"budget_exhausted\": " + (budget_exhausted ? "true" : "false") + "}\n";
        out += "  },\n";

        out += "  \"model\": {\n";
        out += "    \"model_id\": " + jstr(ref.model_id) + ",\n";
        out += "    \"model_ref\": " + jstr(ref.dir) + ",\n";
        out += "    \"architecture\": " + jstr(ref.architecture) + ",\n";
        out += "    \"dtype\": " + jstr(ref.dtype) + ",\n";
        out += "    \"text_gguf\": {\"path\": " + jstr(ref.text_gguf) + ", \"size_bytes\": " +
               std::to_string(file_size(ref.text_gguf)) + ", \"sha256\": " + jstr(ref.text_sha256) + "},\n";
        out += "    \"mmproj_gguf\": {\"path\": " + jstr(ref.mmproj_gguf) + ", \"size_bytes\": " +
               std::to_string(file_size(ref.mmproj_gguf)) + ", \"sha256\": " + jstr(ref.mmproj_sha256) + "},\n";
        out += "    \"digests_verified\": " + std::string((text_digest_ok && mmproj_digest_ok) ? "true" : "false") + ",\n";
        out += "    \"digests\": {\"policy\": " + std::string(opt.verify_digests ? "\"hashed\"" : "\"skipped\"") +
               ",\n";
        out += "      \"text\": {\"expected\": " + jstr(ref.text_sha256) + ", \"actual\": " + jstr(text_digest_actual) +
               ", \"hashed\": " + std::string(text_digest_hashed ? "true" : "false") +
               ", \"matched\": " + std::string(text_digest_ok ? "true" : "false") + "},\n";
        out += "      \"mmproj\": {\"expected\": " + jstr(ref.mmproj_sha256) + ", \"actual\": " + jstr(mmproj_digest_actual) +
               ", \"hashed\": " + std::string(mmproj_digest_hashed ? "true" : "false") +
               ", \"matched\": " + std::string(mmproj_digest_ok ? "true" : "false") + "}},\n";
        out += "    \"params\": " + std::to_string((unsigned long long) llama_model_n_params(model)) + ",\n";
        out += "    \"seg_token_id\": " + std::to_string(ref.seg_token_id) + "\n";
        out += "  },\n";

        out += "  \"config\": {\n";
        out += "    \"generation_json\": {\"path\": " + jstr(ref.generation_src.path) +
               ", \"sha256\": " + jstr(ref.generation_src.sha256) + "},\n";
        out += "    \"native_json\": {\"path\": " + jstr(ref.native_src.path) +
               ", \"sha256\": " + jstr(ref.native_src.sha256) + "},\n";
        if (ref.processor_src.path.empty()) {
            out += "    \"processor_config_json\": null\n";
        } else {
            out += "    \"processor_config_json\": {\"path\": " + jstr(ref.processor_src.path) +
                   ", \"sha256\": " + jstr(ref.processor_src.sha256) + "}\n";
        }
        out += "  },\n";

        out += "  \"runtime\": {\n";
        out += "    \"library\": " + jstr(ref.runtime_library) + ",\n";
        out += "    \"version\": " + jstr(runtime_version) + ",\n";
        out += "    \"pinned_version\": " + jstr(ref.runtime_version) + ",\n";
        out += "    \"commit\": " + jstr(ref.runtime_commit) + ",\n";
        out += "    \"build\": " + std::to_string(ref.runtime_build) + ",\n";
        out += "    \"version_match\": " + std::string(runtime_ok ? "true" : "false") + ",\n";
        out += "    \"gpu_layers\": " + std::to_string(gpu_layers) + ",\n";
        out += "    \"n_threads\": " + std::to_string(threads) + ",\n";
        out += "    \"n_ctx\": " + std::to_string(opt.n_ctx) + ",\n";
        out += "    \"closure\": {\"manifest\": " + jstr(ref.closure.path) +
               ", \"sha256\": " + jstr(ref.closure.sha256) +
               ", \"files_verified\": " + std::to_string(ref.closure.files.size()) +
               ", \"digest_ms\": " + jnum(closure_digest_ms, 1) + ",\n";
        out += "      \"backends\": [";
        for (size_t k = 0; k < g_loaded_backends.size(); ++k) {
            if (k) {
                out += ", ";
            }
            out += "{\"name\": " + jstr(g_loaded_backends[k].name) + ", \"path\": " +
                   jstr(g_loaded_backends[k].path) + "}";
        }
        out += "]},\n";
        out += "    \"vision\": {\"source\": " + jstr(ref.pixel_budget_source) + ", \"min_pixels\": " +
               std::to_string(ref.min_pixels) +
               ", \"max_pixels\": " + std::to_string(ref.max_pixels) +
               ", \"image_min_tokens\": " + std::to_string(min_tokens) +
               ", \"image_max_tokens\": " + std::to_string(max_tokens) +
               ", \"image_tokens\": " + std::to_string(image_tokens) +
               ", \"token_grid\": [" + std::to_string(image_tokens_x) + ", " + std::to_string(image_tokens_y) + "]" +
               ", \"processed_px\": [" +
               std::to_string(image_tokens_x * ref.patch_size * ref.spatial_merge_size) + ", " +
               std::to_string(image_tokens_y * ref.patch_size * ref.spatial_merge_size) + "]" +
               ", \"preprocess\": {\"source_px\": [" + std::to_string(src_w) + ", " +
               std::to_string(src_h) + "], \"target_px\": [" + std::to_string(target.width) + ", " +
               std::to_string(target.height) + "], \"align_px\": " + std::to_string(align_px) +
               ", \"resized\": " + std::string(rescaled ? "true" : "false") +
               ", \"resize\": \"bicubic\", \"padding\": \"none\"}}\n";
        out += "  },\n";

        out += "  \"sampling\": {\"greedy\": " + std::string(ref.temperature <= 0.0 ? "true" : "false") +
               ", \"source\": \"generation.json\", \"do_sample\": " +
               std::string(ref.do_sample ? "true" : "false") +
               ", \"temperature\": " + jnum(ref.temperature) +
               ", \"repetition_penalty\": " + jnum(ref.repetition_penalty) +
               ", \"max_new_tokens\": " + std::to_string(max_new_tokens) +
               ", \"max_new_tokens_source\": " + jstr(ref.max_new_tokens_source) +
               ", \"stop_token_ids\": " + jint_arr(ref.stop_token_ids) + "},\n";
        out += "  \"tokens\": {\"prompt\": " + std::to_string(n_prompt_tokens) +
               ", \"prompt_positions\": " + std::to_string((long long) n_prompt_pos) +
               ", \"generated\": " + std::to_string(generated.size()) + "},\n";
        out += "  \"timing\": {\"total_ms\": " + jnum(total_ms, 1) +
               ", \"model_load_ms\": " + jnum(model_load_ms, 1) +
               ", \"weights_digest_ms\": " + jnum(weights_digest_ms, 1) +
               ", \"prefill_ms\": " + jnum(prefill_ms, 1) +
               ", \"decode_ms\": " + jnum(decode_ms, 1) + "}\n";
        out += "}\n";

        std::fputs(out.c_str(), stdout);
        std::fflush(stdout);
        return 0;
    } catch (const Failure & f) {
        error_kind = f.kind;
        error_message = f.message;
        error_code = f.code;
        std::fprintf(stderr, "[wevisone-ground] %s: %s\n", f.kind.c_str(), f.message.c_str());
        emit_error();
        return f.code;
    }
}
