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
//   * <ref>..</ref><box><x1><y1><x2><y2></box>, bins 0..1000 of the image the model saw
//   * vision budget min_pixels 16384 / max_pixels 524288
//
// Contract: native/README.md. Machine JSON on stdout, logs on stderr, nonzero on failure.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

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
    int n_ctx = 4096;
    int n_batch = 2048;
    int n_ubatch = 1024;
    int gpu_layers = -1;      // -1 = backend default from metadata, 0 = CPU only
    bool dry_run = false;
    bool verify_digests = false;
    bool allow_runtime_mismatch = false;
    bool verbose = false;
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
    double temperature = 0.0;
    double repetition_penalty = 1.05;
    int max_new_tokens = 64;
    int min_pixels = 16384;
    int max_pixels = 524288;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int seg_token_id = 152678;
    int image_token_id = 151655;
    std::vector<int> stop_token_ids = {151645, 151643};

    std::string runtime_library = "llama.cpp";
    std::string runtime_version;
    std::string runtime_commit;
    int runtime_build = 0;
    int gpu_layers = 999;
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

void load_model_ref(const std::string & dir_in, ModelRef & ref) {
    ref.dir = expand_home(dir_in);
    if (ref.dir.empty()) {
        fail(2, "usage", "--model-ref is required (path to the WeVisOne-VL model reference directory)");
    }
    if (!is_dir(ref.dir)) {
        fail(3, "model_ref_missing", "model reference directory not found: " + ref.dir);
    }
    const std::string meta_path = ref.dir + "/native.json";
    std::string text;
    if (!read_text_file(meta_path, text)) {
        fail(3, "model_ref_missing",
             "missing native.json in model reference " + ref.dir +
             " (written by the WeVis native grounding conversion step)");
    }
    JValue root;
    std::string err;
    if (!JParser(text).parse(root, err)) {
        fail(3, "model_ref_invalid", "native.json is not valid JSON: " + err);
    }
    ref.model_id = root.str_or("model_id", ref.model_id);
    ref.architecture = root.str_or("architecture", ref.architecture);
    ref.dtype = root.str_or("dtype", ref.dtype);

    if (const JValue * v = root.find("weights")) {
        ref.text_gguf = join_path(ref.dir, v->str_or("text_gguf"));
        ref.mmproj_gguf = join_path(ref.dir, v->str_or("mmproj_gguf"));
        ref.text_sha256 = v->str_or("text_sha256");
        ref.mmproj_sha256 = v->str_or("mmproj_sha256");
        ref.text_size = (long long) v->num_or("text_size_bytes", -1);
        ref.mmproj_size = (long long) v->num_or("mmproj_size_bytes", -1);
    }
    if (const JValue * v = root.find("prompt")) {
        ref.system_prompt = v->str_or("system", ref.system_prompt);
        ref.default_task = v->str_or("default_task", ref.default_task);
    }
    if (const JValue * v = root.find("generation")) {
        ref.temperature = v->num_or("temperature", ref.temperature);
        ref.repetition_penalty = v->num_or("repetition_penalty", ref.repetition_penalty);
        ref.max_new_tokens = (int) v->num_or("max_new_tokens", ref.max_new_tokens);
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
    if (const JValue * v = root.find("vision")) {
        ref.min_pixels = (int) v->num_or("min_pixels", ref.min_pixels);
        ref.max_pixels = (int) v->num_or("max_pixels", ref.max_pixels);
        ref.patch_size = (int) v->num_or("patch_size", ref.patch_size);
        ref.spatial_merge_size = (int) v->num_or("spatial_merge_size", ref.spatial_merge_size);
    }
    if (const JValue * v = root.find("tokenizer")) {
        ref.seg_token_id = (int) v->num_or("seg_token_id", ref.seg_token_id);
        ref.image_token_id = (int) v->num_or("image_token_id", ref.image_token_id);
    }
    if (const JValue * v = root.find("runtime")) {
        ref.runtime_library = v->str_or("library", ref.runtime_library);
        ref.runtime_version = v->str_or("version");
        ref.runtime_commit = v->str_or("commit");
        ref.runtime_build = (int) v->num_or("build", 0);
        ref.gpu_layers = (int) v->num_or("gpu_layers", ref.gpu_layers);
    }
    if (ref.text_gguf.empty() || ref.mmproj_gguf.empty()) {
        fail(3, "model_ref_invalid", "native.json must name weights.text_gguf and weights.mmproj_gguf");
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

// Coordinates are bins 0..1000 of the image the model saw:
//   pixel = bin / 1000 * width (or height), as in the released parser.
std::vector<double> bins_to_px(const std::vector<int> & bins, int width, int height) {
    std::vector<double> px;
    for (size_t k = 0; k + 1 < bins.size(); k += 2) {
        px.push_back(bins[k] / 1000.0 * width);
        px.push_back(bins[k + 1] / 1000.0 * height);
    }
    return px;
}

void parse_shapes(const std::string & response_in, int width, int height,
                  std::vector<ParsedShape> & out, std::string & method) {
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
                    "  --max-new-tokens N      override the recorded decode budget\n"
                    "  --threads N             CPU threads (default: all hardware threads)\n"
                    "  --gpu-layers N          layers offloaded to Metal (0 = CPU only)\n"
                    "  --cpu                   shorthand for --gpu-layers 0\n"
                    "  --dry-run               build and print the request without loading weights\n"
                    "  --verify-digests        re-hash the GGUF weights before running\n"
                    "  --allow-runtime-mismatch  run even if llama.cpp version differs from the reference\n"
                    "  --verbose               full llama.cpp logs on stderr\n"
                    "\n"
                    "stdout: one JSON object. stderr: logs. exit 0 only when a shape was decoded.\n"
                    "\n"
                    "exit codes: 0 ok, 2 usage, 3 input/model reference, 4 runtime init,\n"
                    "            5 tokenize/prefill/decode, 6 no parsable box\n");
                return 0;
            } else if (arg == "--version") {
                std::printf("wevisone-ground 1.0.0\n");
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
                   ", \"temperature\": " + jnum(ref.temperature) +
                   ", \"repetition_penalty\": " + jnum(ref.repetition_penalty) +
                   ", \"max_new_tokens\": " + std::to_string(max_new_tokens) +
                   ", \"stop_token_ids\": " + jint_arr(ref.stop_token_ids) + "},\n";
            out += "  \"vision\": {\"min_pixels\": " + std::to_string(ref.min_pixels) +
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

        bool text_digest_ok = false;
        bool mmproj_digest_ok = false;
        if (opt.verify_digests) {
            text_digest_ok = !ref.text_sha256.empty() && sha256_file_hex(ref.text_gguf) == ref.text_sha256;
            mmproj_digest_ok = !ref.mmproj_sha256.empty() && sha256_file_hex(ref.mmproj_gguf) == ref.mmproj_sha256;
            if (!text_digest_ok || !mmproj_digest_ok) {
                fail(3, "weights_digest_mismatch",
                     "GGUF digests differ from native.json (text_ok=" + std::to_string(text_digest_ok) +
                     ", mmproj_ok=" + std::to_string(mmproj_digest_ok) + ")");
            }
        }

        std::fflush(stdout);
        llama_log_set(log_callback, nullptr);
        llama_backend_init();

        const std::string runtime_version = llama_version() ? llama_version() : "";
        const bool runtime_ok = ref.runtime_version.empty() || runtime_version == ref.runtime_version;
        if (!runtime_ok && !opt.allow_runtime_mismatch) {
            fail(4, "runtime_mismatch",
                 "llama.cpp runtime " + runtime_version + " does not match the reference " +
                 ref.runtime_version + " (pass --allow-runtime-mismatch to run anyway)");
        }

        // ---- model + vision tower ---------------------------------------
        auto t_load = std::chrono::steady_clock::now();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = gpu_layers;
        llama_model * model = llama_model_load_from_file(ref.text_gguf.c_str(), mparams);
        if (!model) {
            fail(4, "model_load", "llama_model_load_from_file failed for " + ref.text_gguf);
        }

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
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);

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
        const int src_w = (int) mtmd_bitmap_get_nx(bitmap_wrap.bitmap);
        const int src_h = (int) mtmd_bitmap_get_ny(bitmap_wrap.bitmap);
        const char * image_id = mtmd_bitmap_get_id(bitmap_wrap.bitmap);
        const std::string image_sha = image_id ? std::string(image_id) : std::string();

        // ---- tokenize ----------------------------------------------------
        mtmd_input_text input_text{final_prompt.c_str(), final_prompt.size(), false, true};
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const mtmd_bitmap * bitmaps[1] = {bitmap_wrap.bitmap};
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
        const size_t n_prompt_tokens = mtmd_helper_get_n_tokens(chunks.get());
        const llama_pos n_prompt_pos = mtmd_helper_get_n_pos(chunks.get());
        if ((int) n_prompt_pos + max_new_tokens + 8 > opt.n_ctx) {
            fail(5, "context", "prompt positions " + std::to_string((int) n_prompt_pos) +
                                   " plus the decode budget exceed n_ctx " + std::to_string(opt.n_ctx));
        }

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
        for (int step = 0; step < max_new_tokens; ++step) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) {
                llama_batch_free(batch);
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
                llama_batch_free(batch);
                fail(5, "decode", "llama_decode failed (code " + std::to_string(dec_rc) + ")");
            }
            n_past += 1;
        }
        llama_batch_free(batch);
        decode_ms = ms_since(t_decode);

        // ---- parse -------------------------------------------------------
        std::vector<ParsedShape> shapes;
        std::string method;
        parse_shapes(response, src_w, src_h, shapes, method);

        std::vector<const ParsedShape *> boxes;
        std::vector<const ParsedShape *> points;
        for (const ParsedShape & s : shapes) {
            if (s.kind == "box") {
                boxes.push_back(&s);
            } else if (s.kind == "point") {
                points.push_back(&s);
            }
        }
        if (boxes.empty() && points.empty()) {
            std::fprintf(stderr, "[wevisone-ground] response: %s\n", response.c_str());
            fail(6, "no_shape", "model answer contains no parsable box or point");
        }

        const double total_ms = ms_since(t_start);

        // ---- emit --------------------------------------------------------
        std::string out;
        out += "{\n";
        out += "  \"schema\": \"wevisone-ground/v1\",\n";
        out += "  \"ok\": true,\n";
        out += "  \"tool\": {\"name\": \"wevisone-ground\", \"version\": \"1.0.0\", \"producer\": \"wevisone-vl/native\"},\n";
        out += "  \"request\": {\n";
        out += "    \"task\": " + jstr(task) + ",\n";
        out += "    \"select\": " + jstr(opt.select) + ",\n";
        out += "    \"image\": {\"path\": " + jstr(opt.image) + ", \"width\": " + std::to_string(src_w) +
               ", \"height\": " + std::to_string(src_h) + ", \"sha256\": " + jstr(image_sha) + "},\n";
        out += "    \"prompt\": " + jstr(final_prompt) + "\n";
        out += "  },\n";

        out += "  \"result\": {\n";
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
        out += "    \"params\": " + std::to_string((unsigned long long) llama_model_n_params(model)) + ",\n";
        out += "    \"seg_token_id\": " + std::to_string(ref.seg_token_id) + "\n";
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
        out += "    \"vision\": {\"min_pixels\": " + std::to_string(ref.min_pixels) +
               ", \"max_pixels\": " + std::to_string(ref.max_pixels) +
               ", \"image_min_tokens\": " + std::to_string(min_tokens) +
               ", \"image_max_tokens\": " + std::to_string(max_tokens) +
               ", \"image_tokens\": " + std::to_string(image_tokens) +
               ", \"token_grid\": [" + std::to_string(image_tokens_x) + ", " + std::to_string(image_tokens_y) + "]" +
               ", \"processed_px\": [" +
               std::to_string(image_tokens_x * ref.patch_size * ref.spatial_merge_size) + ", " +
               std::to_string(image_tokens_y * ref.patch_size * ref.spatial_merge_size) + "]}\n";
        out += "  },\n";

        out += "  \"sampling\": {\"greedy\": " + std::string(ref.temperature <= 0.0 ? "true" : "false") +
               ", \"temperature\": " + jnum(ref.temperature) +
               ", \"repetition_penalty\": " + jnum(ref.repetition_penalty) +
               ", \"max_new_tokens\": " + std::to_string(max_new_tokens) +
               ", \"stop_token_ids\": " + jint_arr(ref.stop_token_ids) + "},\n";
        out += "  \"tokens\": {\"prompt\": " + std::to_string(n_prompt_tokens) +
               ", \"prompt_positions\": " + std::to_string((long long) n_prompt_pos) +
               ", \"generated\": " + std::to_string(generated.size()) + "},\n";
        out += "  \"timing\": {\"total_ms\": " + jnum(total_ms, 1) +
               ", \"model_load_ms\": " + jnum(model_load_ms, 1) +
               ", \"prefill_ms\": " + jnum(prefill_ms, 1) +
               ", \"decode_ms\": " + jnum(decode_ms, 1) + "}\n";
        out += "}\n";

        std::fputs(out.c_str(), stdout);
        std::fflush(stdout);

        mtmd_bitmap_free(bitmap_wrap.bitmap);
        mtmd_free(mctx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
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
