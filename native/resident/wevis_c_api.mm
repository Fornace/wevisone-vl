#include "wevis_c_api.h"
#include "wevis_vlm.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

// Shapes this ABI publishes for runtime output. Both are assertions on what the
// runtime must return, not tunables: `<OBJ>` capture rows are kLanguageHidden wide
// and the x1 readout publishes one bin per 1/1000 plus the residual bin.
constexpr size_t kObjStateStride = 2048;
constexpr size_t kX1BinCount = 1001;
// Shapes this ABI asserts on the candidate-likelihood output. The runtime publishes 16 lattice
// corners and four coordinate tokens per candidate; a different stride truncates or overruns the
// arrays, so it fails the call instead.
constexpr size_t kCandidateCornerCount = WEVIS_CANDIDATE_CORNER_COUNT;
constexpr size_t kCandidateCoordTokenCount = WEVIS_CANDIDATE_COORD_TOKEN_COUNT;

void copy_error(const char * message, char * error_buf, size_t error_cap) {
    if (error_buf == nullptr || error_cap == 0) return;
    const char * text = message != nullptr ? message : "";
    size_t length = std::strlen(text);
    if (length > error_cap - 1) length = error_cap - 1;
    std::memcpy(error_buf, text, length);
    error_buf[length] = '\0';
}

void copy_error(const std::string & message, char * error_buf, size_t error_cap) {
    copy_error(message.c_str(), error_buf, error_cap);
}

// Runs `body` and converts every escaping C++ exception into a C failure. Nothing
// thrown by the runtime or by this translation unit reaches the caller.
template <typename Body>
bool guarded(const Body & body, char * error_buf, size_t error_cap) {
    try {
        return body();
    } catch (const std::bad_alloc &) {
        copy_error("out of memory", error_buf, error_cap);
    } catch (const std::exception & failure) {
        copy_error(failure.what(), error_buf, error_cap);
    } catch (...) {
        copy_error("non-standard exception crossed the WeVis C boundary", error_buf, error_cap);
    }
    return false;
}

bool checked_count(size_t first, size_t second, size_t & product) {
    product = 0;
    if (first == 0 || second == 0) return true;
    return !__builtin_mul_overflow(first, second, &product);
}

bool checked_bytes(size_t count, size_t element_size, size_t & bytes) {
    bytes = 0;
    if (count == 0) return true;
    return !__builtin_mul_overflow(count, element_size, &bytes);
}

// Owns one malloc'd C output buffer and frees it unless it is released into a
// result. This is what makes a partial output impossible: nothing is published
// until every assertion and allocation has succeeded.
template <typename T>
class OwnedBuffer {
public:
    OwnedBuffer() = default;
    OwnedBuffer(const OwnedBuffer &) = delete;
    OwnedBuffer & operator=(const OwnedBuffer &) = delete;
    ~OwnedBuffer() { std::free(ptr_); }

    bool resize(size_t count) {
        std::free(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
        size_t bytes = 0;
        if (!checked_bytes(count, sizeof(T), bytes)) return false;
        if (bytes > 0) {
            ptr_ = static_cast<T *>(std::malloc(bytes));
            if (ptr_ == nullptr) return false;
        }
        bytes_ = bytes;
        return true;
    }

    T * data() const { return ptr_; }
    size_t bytes() const { return bytes_; }

    T * release() {
        T * released = ptr_;
        ptr_ = nullptr;
        bytes_ = 0;
        return released;
    }

private:
    T * ptr_ = nullptr;
    size_t bytes_ = 0;
};

bool copy_tokens(const int32_t * tokens, size_t count, const char * name,
                 std::vector<int32_t> & out, std::string & error) {
    out.clear();
    if (count == 0) return true;
    if (tokens == nullptr) {
        error = std::string(name) + " is null with a length of " + std::to_string(count);
        return false;
    }
    if (count > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        error = std::string(name) + " length " + std::to_string(count)
            + " exceeds the addressable range";
        return false;
    }
    out.assign(tokens, tokens + count);
    return true;
}

bool validate_image(const uint8_t * image_bytes, size_t image_len, std::string & error) {
    if (image_bytes == nullptr) {
        error = "image_bytes is null";
        return false;
    }
    if (image_len == 0) {
        error = "image_len is zero";
        return false;
    }
    return true;
}

bool validate_pixel_budget(int32_t min_pixels, int32_t max_pixels, std::string & error) {
    if (min_pixels <= 0) {
        error = "min_pixels must be positive, got " + std::to_string(min_pixels);
        return false;
    }
    if (max_pixels < min_pixels) {
        error = "max_pixels " + std::to_string(max_pixels) + " is below min_pixels "
            + std::to_string(min_pixels);
        return false;
    }
    return true;
}

// A non-finite or out-of-range coordinate reaches the kernels as garbage, so it is a
// boundary error everywhere a box is accepted. Strict ordering is enforced only where
// the runtime enforces it as well, or where it defines the measurement itself.
bool validate_box_unit_range(const float * box, const char * name, std::string & error) {
    if (box == nullptr) {
        error = std::string(name) + " is null";
        return false;
    }
    for (int index = 0; index < 4; ++index) {
        if (!std::isfinite(box[index])) {
            error = std::string(name) + " has a non-finite coordinate at index "
                + std::to_string(index);
            return false;
        }
        if (box[index] < 0.0f || box[index] > 1.0f) {
            error = std::string(name) + " coordinate " + std::to_string(index) + " is "
                + std::to_string(box[index]) + ", outside [0, 1]";
            return false;
        }
    }
    return true;
}

bool validate_box_ordered(const float * box, const char * name, std::string & error) {
    if (!validate_box_unit_range(box, name, error)) return false;
    if (!(box[0] < box[2]) || !(box[1] < box[3])) {
        error = std::string(name) + " must satisfy x1 < x2 and y1 < y2";
        return false;
    }
    return true;
}

bool validate_boxes01(const float * boxes, size_t count, const char * name, bool ordered,
                      std::string & error) {
    if (count == 0) return true;
    if (boxes == nullptr) {
        error = std::string(name) + " is null with " + std::to_string(count) + " boxes";
        return false;
    }
    for (size_t index = 0; index < count; ++index) {
        const std::string box_name = std::string(name) + "[" + std::to_string(index) + "]";
        const float * box = boxes + index * 4;
        const bool valid = ordered ? validate_box_ordered(box, box_name.c_str(), error)
                                   : validate_box_unit_range(box, box_name.c_str(), error);
        if (!valid) return false;
    }
    return true;
}

bool to_int32_count(size_t value, const char * name, int32_t & out, std::string & error) {
    if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        error = std::string(name) + " count " + std::to_string(value) + " exceeds int32_t";
        return false;
    }
    out = static_cast<int32_t>(value);
    return true;
}

bool fill_prefix(const wevis::ImagePrefixStats & src, wevis_prefix_stats & dst,
                 std::string & error) {
    std::memset(&dst, 0, sizeof(dst));
    if (src.image_sha256.size() != sizeof(dst.image_sha256) - 1) {
        error = "image_sha256 from the runtime has length "
            + std::to_string(src.image_sha256.size()) + ", expected 64";
        return false;
    }
    if (src.src_width <= 0 || src.src_height <= 0) {
        error = "runtime source dimensions " + std::to_string(src.src_width) + "x"
            + std::to_string(src.src_height) + " are not positive";
        return false;
    }
    if (src.target_width <= 0 || src.target_height <= 0) {
        error = "runtime target dimensions " + std::to_string(src.target_width) + "x"
            + std::to_string(src.target_height) + " are not positive";
        return false;
    }
    if (src.grid_h < 0 || src.grid_w < 0 || src.merged_tokens < 0) {
        error = "runtime vision grid " + std::to_string(src.grid_h) + "x"
            + std::to_string(src.grid_w) + " with " + std::to_string(src.merged_tokens)
            + " merged tokens is not a valid prefix shape";
        return false;
    }
    std::memcpy(dst.image_sha256, src.image_sha256.data(), src.image_sha256.size());
    dst.image_sha256[src.image_sha256.size()] = '\0';
    dst.src_width = src.src_width;
    dst.src_height = src.src_height;
    dst.target_width = src.target_width;
    dst.target_height = src.target_height;
    dst.grid_h = src.grid_h;
    dst.grid_w = src.grid_w;
    dst.merged_tokens = src.merged_tokens;
    dst.min_pixels = src.min_pixels;
    dst.max_pixels = src.max_pixels;
    dst.vision_cache_hit = src.vision_cache_hit;
    dst.prefix_kv_cache_hit = src.prefix_kv_cache_hit;
    dst.decode_image_ms = src.decode_image_ms;
    dst.vision_encode_ms = src.vision_encode_ms;
    dst.prefix_prefill_ms = src.prefix_prefill_ms;
    return true;
}

bool compute_alpha_stats(const uint8_t * alpha, size_t count, float & fg_pct, float & soft_pct) {
    if (alpha == nullptr || count == 0) return false;
    size_t foreground = 0;
    size_t soft = 0;
    for (size_t index = 0; index < count; ++index) {
        const uint8_t value = alpha[index];
        if (value >= 128) ++foreground;
        if (value > 12 && value < 243) ++soft;
    }
    fg_pct = float(double(foreground) * 100.0 / double(count));
    soft_pct = float(double(soft) * 100.0 / double(count));
    return true;
}

} // namespace

struct wevis_cancel_token {
    // Shared with the session that binds it, so a destroyed token cannot leave the
    // runtime polling freed memory.
    std::shared_ptr<std::atomic<bool>> flag;
};

struct wevis_session {
    wevis::WeVisNativeRuntime runtime;
    std::string device_str;
    std::string model_sha_str;
    std::string decoder_sha_str;
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    ~wevis_session() {
        // Detach before the flag owner is released, so the runtime never keeps a
        // pointer into a destroyed atomic.
        runtime.set_cancellation_flag(nullptr);
    }

    wevis_session(const wevis_session &) = delete;
    wevis_session & operator=(const wevis_session &) = delete;
    wevis_session() = default;

    void bind_cancel_flag(const std::shared_ptr<std::atomic<bool>> & flag) {
        runtime.set_cancellation_flag(nullptr);
        cancel_flag = flag;
        runtime.set_cancellation_flag(cancel_flag ? cancel_flag.get() : nullptr);
    }
};

extern "C" {

wevis_cancel_token * wevis_cancel_create(void) {
    try {
        std::shared_ptr<std::atomic<bool>> flag = std::make_shared<std::atomic<bool>>(false);
        wevis_cancel_token * token = new (std::nothrow) wevis_cancel_token();
        if (token == nullptr) return nullptr;
        token->flag = std::move(flag);
        return token;
    } catch (...) {
        return nullptr;
    }
}

void wevis_cancel_request(wevis_cancel_token * token) {
    if (token == nullptr || !token->flag) return;
    token->flag->store(true, std::memory_order_release);
}

bool wevis_cancel_is_requested(const wevis_cancel_token * token) {
    if (token == nullptr || !token->flag) return false;
    return token->flag->load(std::memory_order_acquire);
}

void wevis_cancel_destroy(wevis_cancel_token * token) {
    delete token;
}

bool wevis_session_set_cancel(wevis_session * session, const wevis_cancel_token * token) {
    if (session == nullptr) return false;
    if (token == nullptr) {
        session->bind_cancel_flag(std::shared_ptr<std::atomic<bool>>());
        return true;
    }
    if (!token->flag) return false;
    session->bind_cancel_flag(token->flag);
    return true;
}

bool wevis_session_open(
    const char * model_safetensors_path,
    const char * metallib_path,
    const char * decoder_safetensors_path,
    bool verify_digests,
    const wevis_cancel_token * cancel_token,
    wevis_session ** out_session,
    char * error_buf,
    size_t error_cap
) {
    if (out_session == nullptr) {
        copy_error("out_session is null", error_buf, error_cap);
        return false;
    }
    *out_session = nullptr;
    if (model_safetensors_path == nullptr || model_safetensors_path[0] == '\0') {
        copy_error("model_safetensors_path is null or empty", error_buf, error_cap);
        return false;
    }
    if (metallib_path == nullptr || metallib_path[0] == '\0') {
        copy_error("metallib_path is null or empty", error_buf, error_cap);
        return false;
    }
    if (decoder_safetensors_path == nullptr || decoder_safetensors_path[0] == '\0') {
        copy_error("decoder_safetensors_path is null or empty", error_buf, error_cap);
        return false;
    }
    if (cancel_token != nullptr && !cancel_token->flag) {
        copy_error("cancel_token carries no cancellation flag", error_buf, error_cap);
        return false;
    }
    return guarded([&]() -> bool {
        std::unique_ptr<wevis_session> session(new wevis_session());
        std::string error;
        // Bind before the load: the 4.88 GB model mapping and digest plus the decoder load and
        // digest run inside this call, and this is the only handle another thread can reach
        // while they do. The session holds the shared flag, so it stays alive for the whole
        // load even if the caller destroys the token meanwhile.
        if (cancel_token != nullptr) session->bind_cancel_flag(cancel_token->flag);
        if (!session->runtime.load(model_safetensors_path, metallib_path,
                                   decoder_safetensors_path, verify_digests, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        session->device_str = session->runtime.device_name();
        session->model_sha_str = session->runtime.model_sha256();
        session->decoder_sha_str = session->runtime.decoder_sha256();
        *out_session = session.release();
        return true;
    }, error_buf, error_cap);
}

void wevis_session_close(wevis_session * session) {
    delete session;
}

const char * wevis_session_device(const wevis_session * session) {
    return session ? session->device_str.c_str() : "";
}

const char * wevis_session_model_sha256(const wevis_session * session) {
    return session ? session->model_sha_str.c_str() : "";
}

const char * wevis_session_decoder_sha256(const wevis_session * session) {
    return session ? session->decoder_sha_str.c_str() : "";
}

bool wevis_session_digests_verified(const wevis_session * session) {
    return session ? session->runtime.digests_verified() : false;
}

double wevis_session_load_ms(const wevis_session * session) {
    return session ? session->runtime.load_ms() : 0.0;
}

void wevis_session_clear_cache(wevis_session * session) {
    if (session) session->runtime.clear_cache();
}

bool wevis_session_generate(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    int32_t min_pixels,
    int32_t max_pixels,
    int32_t max_new_tokens,
    float repetition_penalty,
    bool exempt_coord_penalty,
    bool capture_obj_states,
    // Optional expected answer head, verified by the model's own greedy choices. It never changes
    // the emitted ids; it only lets one decode pass confirm several of them. May be null with 0.
    const int32_t * draft_tokens,
    size_t n_draft_tokens,
    wevis_generate_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> draft;
        if (!copy_tokens(draft_tokens, n_draft_tokens, "draft_tokens", draft, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        wevis::GenerateOptions options;
        options.min_pixels = min_pixels;
        options.max_pixels = max_pixels;
        options.max_new_tokens = max_new_tokens;
        options.repetition_penalty = repetition_penalty;
        options.exempt_coord_penalty = exempt_coord_penalty;
        options.capture_obj_states = capture_obj_states;
        options.draft_tokens = std::move(draft);

        wevis::GenerateOutput out;
        if (!session->runtime.generate(image_bytes, image_len, sys_tokens, task_tokens, options,
                                       out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        int32_t n_tokens = 0;
        if (!to_int32_count(out.generated_token_ids.size(), "generated_token_ids", n_tokens, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (out.n_obj < 0) {
            copy_error("runtime reported a negative <OBJ> count " + std::to_string(out.n_obj),
                       error_buf, error_cap);
            return false;
        }
        size_t expected_states = 0;
        if (!checked_count(static_cast<size_t>(out.n_obj), kObjStateStride, expected_states)) {
            copy_error("<OBJ> state count overflows the addressable range", error_buf, error_cap);
            return false;
        }
        if (out.obj_states.size() != expected_states) {
            copy_error("<OBJ> states hold " + std::to_string(out.obj_states.size())
                       + " floats, expected n_obj * 2048 = " + std::to_string(expected_states),
                       error_buf, error_cap);
            return false;
        }

        wevis_generate_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        OwnedBuffer<int32_t> token_buffer;
        if (!token_buffer.resize(out.generated_token_ids.size())) {
            copy_error("cannot allocate " + std::to_string(out.generated_token_ids.size())
                       + " token ids", error_buf, error_cap);
            return false;
        }
        if (token_buffer.bytes() > 0) {
            std::memcpy(token_buffer.data(), out.generated_token_ids.data(), token_buffer.bytes());
        }
        OwnedBuffer<float> state_buffer;
        if (!state_buffer.resize(out.obj_states.size())) {
            copy_error("cannot allocate " + std::to_string(out.obj_states.size())
                       + " <OBJ> state floats", error_buf, error_cap);
            return false;
        }
        if (state_buffer.bytes() > 0) {
            std::memcpy(state_buffer.data(), out.obj_states.data(), state_buffer.bytes());
        }

        result.token_ids = token_buffer.release();
        result.n_tokens = n_tokens;
        result.stopped_on_eos = out.stopped_on_eos;
        result.budget_exhausted = out.budget_exhausted;
        result.n_obj = out.n_obj;
        result.obj_states = state_buffer.release();
        result.suffix_prefill_ms = out.suffix_prefill_ms;
        result.decode_ms = out.decode_ms;
        result.decode_wall_ms = out.decode_wall_ms;
        result.decode_passes = out.decode_passes;
        result.draft_tokens_accepted = out.draft_tokens_accepted;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

void wevis_free_generate_result(wevis_generate_result * result) {
    if (!result) return;
    std::free(result->token_ids);
    std::free(result->obj_states);
    std::memset(result, 0, sizeof(*result));
}

bool wevis_session_decode_masks(
    wevis_session * session,
    const char * image_sha256,
    int32_t min_pixels,
    int32_t max_pixels,
    int32_t src_width,
    int32_t src_height,
    const float * t_seg,
    const float * boxes01,
    int32_t num_queries,
    uint8_t ** out_alphas_u8,
    float * out_fg_pct,
    float * out_soft_pct,
    double * out_decoder_ms,
    char * error_buf,
    size_t error_cap
) {
    if (out_alphas_u8 == nullptr) {
        copy_error("out_alphas_u8 is null", error_buf, error_cap);
        return false;
    }
    *out_alphas_u8 = nullptr;
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        if (image_sha256 == nullptr || image_sha256[0] == '\0') {
            copy_error("image_sha256 is null or empty", error_buf, error_cap);
            return false;
        }
        if (!validate_pixel_budget(min_pixels, max_pixels, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (src_width <= 0 || src_height <= 0) {
            copy_error("src_width and src_height must be positive, got "
                       + std::to_string(src_width) + "x" + std::to_string(src_height),
                       error_buf, error_cap);
            return false;
        }
        if (num_queries <= 0) {
            copy_error("num_queries must be positive, got " + std::to_string(num_queries),
                       error_buf, error_cap);
            return false;
        }
        if (t_seg == nullptr) {
            copy_error("t_seg is null", error_buf, error_cap);
            return false;
        }
        const size_t query_count = static_cast<size_t>(num_queries);
        if (!validate_boxes01(boxes01, query_count, "boxes01", false, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        size_t plane_bytes = 0;
        size_t total_bytes = 0;
        if (!checked_bytes(static_cast<size_t>(src_width), static_cast<size_t>(src_height),
                           plane_bytes)
            || !checked_bytes(plane_bytes, query_count, total_bytes)) {
            copy_error("alpha buffer size overflows: " + std::to_string(src_width) + "x"
                       + std::to_string(src_height) + " for " + std::to_string(num_queries)
                       + " queries", error_buf, error_cap);
            return false;
        }

        wevis::DecoderOutput decoder_out;
        std::vector<std::vector<uint8_t>> alphas;
        if (!session->runtime.decode_masks_for_cached_image(
                image_sha256, min_pixels, max_pixels, src_width, src_height, t_seg, boxes01,
                num_queries, decoder_out, alphas, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (alphas.size() != query_count) {
            copy_error("mask decoder returned " + std::to_string(alphas.size()) + " alphas for "
                       + std::to_string(num_queries) + " queries", error_buf, error_cap);
            return false;
        }
        for (size_t query = 0; query < query_count; ++query) {
            if (alphas[query].size() != plane_bytes) {
                copy_error("alpha " + std::to_string(query) + " holds "
                           + std::to_string(alphas[query].size()) + " bytes, expected "
                           + std::to_string(plane_bytes), error_buf, error_cap);
                return false;
            }
        }

        OwnedBuffer<uint8_t> packed;
        if (!packed.resize(total_bytes)) {
            copy_error("cannot allocate " + std::to_string(total_bytes) + " alpha bytes",
                       error_buf, error_cap);
            return false;
        }
        for (size_t query = 0; query < query_count; ++query) {
            std::memcpy(packed.data() + query * plane_bytes, alphas[query].data(), plane_bytes);
            float foreground = 0.0f;
            float soft = 0.0f;
            if (!compute_alpha_stats(alphas[query].data(), plane_bytes, foreground, soft)) {
                copy_error("alpha " + std::to_string(query) + " is empty", error_buf, error_cap);
                return false;
            }
            if (out_fg_pct) out_fg_pct[query] = foreground;
            if (out_soft_pct) out_soft_pct[query] = soft;
        }
        if (out_decoder_ms) *out_decoder_ms = decoder_out.forward_ms;
        *out_alphas_u8 = packed.release();
        return true;
    }, error_buf, error_cap);
}

void wevis_free_bytes(uint8_t * ptr) {
    std::free(ptr);
}

bool wevis_session_presence(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    const int32_t * label_tokens,
    size_t n_label_tokens,
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_presence_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> label;
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)
            || !copy_tokens(label_tokens, n_label_tokens, "label_tokens", label, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        wevis::PresenceOutput out;
        if (!session->runtime.presence_one_forward(image_bytes, image_len, sys_tokens, task_tokens,
                                                   label, min_pixels, max_pixels, out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (out.x1_probs.size() != kX1BinCount) {
            copy_error("x1 readout returned " + std::to_string(out.x1_probs.size())
                       + " bins, expected " + std::to_string(kX1BinCount), error_buf, error_cap);
            return false;
        }

        wevis_presence_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        result.p_present = out.p_present;
        result.p_absent = out.p_absent;
        result.residual_mass = out.residual_mass;
        result.p_ref = out.p_ref;
        result.p_box = out.p_box;
        result.p_absent_first = out.p_absent_first;
        result.p_absent_second = out.p_absent_second;
        result.p_absent_third = out.p_absent_third;
        result.coord_mass = out.coord_mass;
        result.x1_argmax = out.x1_argmax;
        result.x1_expected = out.x1_expected;
        std::memcpy(result.x1_probs, out.x1_probs.data(), sizeof(result.x1_probs));
        result.forward_ms = out.forward_ms;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

bool wevis_session_score_boxes(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    const int32_t * label_tokens,
    size_t n_label_tokens,
    const float reference_box01[4],
    const float * candidate_boxes01,
    int32_t n_candidates,
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_box_score_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> label;
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)
            || !copy_tokens(label_tokens, n_label_tokens, "label_tokens", label, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (n_candidates <= 0) {
            copy_error("n_candidates must be positive, got " + std::to_string(n_candidates),
                       error_buf, error_cap);
            return false;
        }
        const size_t candidate_count = static_cast<size_t>(n_candidates);
        if (!validate_box_ordered(reference_box01, "reference_box01", error)
            || !validate_boxes01(candidate_boxes01, candidate_count, "candidate_boxes01", true,
                                 error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        float reference_box[4] = {reference_box01[0], reference_box01[1], reference_box01[2],
                                  reference_box01[3]};
        std::vector<std::vector<float>> boxes(candidate_count, std::vector<float>(4));
        for (size_t index = 0; index < candidate_count; ++index) {
            for (size_t axis = 0; axis < 4; ++axis) {
                boxes[index][axis] = candidate_boxes01[index * 4 + axis];
            }
        }

        wevis::BoxScoreOutput out;
        if (!session->runtime.score_boxes_one_forward(
                image_bytes, image_len, sys_tokens, task_tokens, label, reference_box, boxes,
                min_pixels, max_pixels, out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (out.masses.size() != candidate_count || out.mass_shares.size() != candidate_count) {
            copy_error("box score returned " + std::to_string(out.masses.size())
                       + " mask masses, " + std::to_string(out.mass_shares.size())
                       + " mass shares for " + std::to_string(n_candidates) + " candidates",
                       error_buf, error_cap);
            return false;
        }
        if (out.best_index < 0 || static_cast<size_t>(out.best_index) >= candidate_count) {
            copy_error("box score best_index " + std::to_string(out.best_index)
                       + " is outside [0, " + std::to_string(n_candidates) + ")",
                       error_buf, error_cap);
            return false;
        }

        wevis_box_score_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        OwnedBuffer<double> mass_buffer;
        OwnedBuffer<double> share_buffer;
        if (!mass_buffer.resize(candidate_count) || !share_buffer.resize(candidate_count)) {
            copy_error("cannot allocate " + std::to_string(n_candidates) + " box scores",
                       error_buf, error_cap);
            return false;
        }
        std::memcpy(mass_buffer.data(), out.masses.data(), mass_buffer.bytes());
        std::memcpy(share_buffer.data(), out.mass_shares.data(), share_buffer.bytes());
        result.n_candidates = n_candidates;
        result.mask_masses = mass_buffer.release();
        result.mass_shares = share_buffer.release();
        result.best_index = out.best_index;
        result.vlm_forward_ms = out.vlm_forward_ms;
        result.decoder_ms = out.decoder_ms;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

void wevis_free_box_score_result(wevis_box_score_result * result) {
    if (!result) return;
    std::free(result->mask_masses);
    std::free(result->mass_shares);
    std::memset(result, 0, sizeof(*result));
}

bool wevis_session_matte_one_forward(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    const int32_t * label_tokens,
    size_t n_label_tokens,
    const float box01[4],
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_matte_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> label;
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)
            || !copy_tokens(label_tokens, n_label_tokens, "label_tokens", label, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (!validate_box_unit_range(box01, "box01", error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        wevis::MatteOneForwardOutput out;
        if (!session->runtime.matte_one_forward(image_bytes, image_len, sys_tokens, task_tokens,
                                                label, box01, min_pixels, max_pixels, out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (out.prefix.src_width <= 0 || out.prefix.src_height <= 0) {
            copy_error("runtime source dimensions " + std::to_string(out.prefix.src_width) + "x"
                       + std::to_string(out.prefix.src_height) + " are not positive",
                       error_buf, error_cap);
            return false;
        }
        size_t expected_alpha = 0;
        if (!checked_bytes(static_cast<size_t>(out.prefix.src_width),
                           static_cast<size_t>(out.prefix.src_height), expected_alpha)) {
            copy_error("alpha plane size overflows the addressable range", error_buf, error_cap);
            return false;
        }
        if (out.alpha_u8.size() != expected_alpha) {
            copy_error("alpha holds " + std::to_string(out.alpha_u8.size()) + " bytes, expected "
                       + std::to_string(expected_alpha), error_buf, error_cap);
            return false;
        }

        wevis_matte_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        OwnedBuffer<uint8_t> alpha_buffer;
        if (!alpha_buffer.resize(expected_alpha)) {
            copy_error("cannot allocate " + std::to_string(expected_alpha) + " alpha bytes",
                       error_buf, error_cap);
            return false;
        }
        std::memcpy(alpha_buffer.data(), out.alpha_u8.data(), alpha_buffer.bytes());
        if (!compute_alpha_stats(alpha_buffer.data(), alpha_buffer.bytes(),
                                 result.mask_foreground_percent, result.soft_edge_percent)) {
            copy_error("alpha is empty", error_buf, error_cap);
            return false;
        }
        result.width = out.prefix.src_width;
        result.height = out.prefix.src_height;
        result.alpha_u8 = alpha_buffer.release();
        result.vlm_forward_ms = out.vlm_forward_ms;
        result.decoder_ms = out.decoder_ms;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

void wevis_free_matte_result(wevis_matte_result * result) {
    if (!result) return;
    std::free(result->alpha_u8);
    std::memset(result, 0, sizeof(*result));
}

bool wevis_session_capture_training(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    const int32_t * label_tokens,
    size_t n_label_tokens,
    const float box01[4],
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_training_capture_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> label;
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)
            || !copy_tokens(label_tokens, n_label_tokens, "label_tokens", label, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (!validate_box_unit_range(box01, "box01", error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        wevis::TrainingCaptureOutput out;
        if (!session->runtime.capture_training_one_forward(
                image_bytes, image_len, sys_tokens, task_tokens, label, box01, min_pixels,
                max_pixels, out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        // Every plane is asserted against the shape this ABI documents, so a runtime that returns
        // a different canvas, tap layout, teacher row or decoder grid fails the call instead of
        // publishing a mislabelled tensor.
        if (out.canvas != WEVIS_CAPTURE_CANVAS_SIDE) {
            copy_error("capture canvas is " + std::to_string(out.canvas) + ", expected "
                       + std::to_string(WEVIS_CAPTURE_CANVAS_SIDE), error_buf, error_cap);
            return false;
        }
        size_t canvas_pixels = 0;
        size_t rgb_count = 0;
        if (!checked_count(static_cast<size_t>(out.canvas), static_cast<size_t>(out.canvas),
                           canvas_pixels)
            || !checked_count(canvas_pixels, static_cast<size_t>(WEVIS_CAPTURE_RGB_CHANNELS),
                              rgb_count)) {
            copy_error("capture canvas element count overflows", error_buf, error_cap);
            return false;
        }
        if (out.rgb_canvas.size() != rgb_count) {
            copy_error("rgb canvas holds " + std::to_string(out.rgb_canvas.size())
                       + " elements, expected " + std::to_string(rgb_count), error_buf,
                       error_cap);
            return false;
        }
        if (out.tap_count != WEVIS_CAPTURE_TAP_COUNT) {
            copy_error("capture published " + std::to_string(out.tap_count)
                       + " taps, expected " + std::to_string(WEVIS_CAPTURE_TAP_COUNT), error_buf,
                       error_cap);
            return false;
        }
        if (out.tap_channels != WEVIS_CAPTURE_TAP_CHANNELS) {
            copy_error("capture tap channels are " + std::to_string(out.tap_channels)
                       + ", expected " + std::to_string(WEVIS_CAPTURE_TAP_CHANNELS), error_buf,
                       error_cap);
            return false;
        }
        if (out.tap_h <= 0 || out.tap_w <= 0) {
            copy_error("capture tap grid " + std::to_string(out.tap_h) + "x"
                       + std::to_string(out.tap_w) + " is not positive", error_buf, error_cap);
            return false;
        }
        size_t tap_plane = 0;
        size_t tap_grid = 0;
        size_t tap_total = 0;
        if (!checked_count(static_cast<size_t>(out.tap_h), static_cast<size_t>(out.tap_w), tap_grid)
            || !checked_count(static_cast<size_t>(out.tap_channels), tap_grid, tap_plane)
            || !checked_count(tap_plane, static_cast<size_t>(out.tap_count), tap_total)) {
            copy_error("capture tap element count overflows", error_buf, error_cap);
            return false;
        }
        if (out.taps.size() != tap_total) {
            copy_error("tap buffer holds " + std::to_string(out.taps.size())
                       + " elements, expected " + std::to_string(tap_total), error_buf, error_cap);
            return false;
        }
        if (out.t_seg.size() != static_cast<size_t>(WEVIS_CAPTURE_T_SEG_STRIDE)) {
            copy_error("teacher state holds " + std::to_string(out.t_seg.size())
                       + " elements, expected "
                       + std::to_string(WEVIS_CAPTURE_T_SEG_STRIDE), error_buf, error_cap);
            return false;
        }
        if (out.mask_h != out.canvas || out.mask_w != out.canvas) {
            copy_error("mask canvas " + std::to_string(out.mask_h) + "x"
                       + std::to_string(out.mask_w) + " is not positive", error_buf, error_cap);
            return false;
        }
        size_t mask_count = 0;
        if (!checked_count(static_cast<size_t>(out.mask_h), static_cast<size_t>(out.mask_w),
                           mask_count)) {
            copy_error("mask canvas element count overflows", error_buf, error_cap);
            return false;
        }
        if (out.mask_logits.size() != mask_count) {
            copy_error("mask logits hold " + std::to_string(out.mask_logits.size())
                       + " elements, expected " + std::to_string(mask_count), error_buf,
                       error_cap);
            return false;
        }
        if (out.alpha_width <= 0 || out.alpha_height <= 0) {
            copy_error("alpha plane " + std::to_string(out.alpha_width) + "x"
                       + std::to_string(out.alpha_height) + " is not positive", error_buf,
                       error_cap);
            return false;
        }
        if (out.alpha_width != out.prefix.src_width
            || out.alpha_height != out.prefix.src_height) {
            copy_error("alpha plane " + std::to_string(out.alpha_width) + "x"
                       + std::to_string(out.alpha_height) + " disagrees with prepared source "
                       + std::to_string(out.prefix.src_width) + "x"
                       + std::to_string(out.prefix.src_height), error_buf, error_cap);
            return false;
        }
        size_t alpha_count = 0;
        if (!checked_count(static_cast<size_t>(out.alpha_width),
                           static_cast<size_t>(out.alpha_height), alpha_count)) {
            copy_error("alpha element count overflows", error_buf, error_cap);
            return false;
        }
        if (out.alpha_u8.size() != alpha_count) {
            copy_error("alpha holds " + std::to_string(out.alpha_u8.size()) + " bytes, expected "
                       + std::to_string(alpha_count), error_buf, error_cap);
            return false;
        }
        if (!out.digests_verified) {
            copy_error("training capture requires verified model and decoder digests", error_buf, error_cap);
            return false;
        }
        if (out.tap_h * 16 != out.prefix.target_height || out.tap_w * 16 != out.prefix.target_width) {
            copy_error("capture tap axes differ from prepared image geometry", error_buf, error_cap);
            return false;
        }
        if (out.patch_vector != WEVIS_CAPTURE_PATCH_VECTOR) {
            copy_error("capture patch vector is " + std::to_string(out.patch_vector)
                       + ", expected " + std::to_string(WEVIS_CAPTURE_PATCH_VECTOR), error_buf,
                       error_cap);
            return false;
        }
        if (out.patch_h != out.prefix.grid_h || out.patch_w != out.prefix.grid_w) {
            copy_error("capture patch grid " + std::to_string(out.patch_h) + "x"
                       + std::to_string(out.patch_w) + " disagrees with prepared grid "
                       + std::to_string(out.prefix.grid_h) + "x"
                       + std::to_string(out.prefix.grid_w), error_buf, error_cap);
            return false;
        }
        if (out.patch_h != out.tap_h || out.patch_w != out.tap_w) {
            copy_error("capture patch grid differs from its tap grid", error_buf, error_cap);
            return false;
        }
        size_t patch_count = 0;
        size_t patch_word_count = 0;
        if (!checked_count(static_cast<size_t>(out.patch_h), static_cast<size_t>(out.patch_w),
                           patch_count)
            || !checked_count(patch_count, static_cast<size_t>(out.patch_vector),
                              patch_word_count)) {
            copy_error("capture patch element count overflows", error_buf, error_cap);
            return false;
        }
        if (patch_count == 0 || patch_count > WEVIS_CAPTURE_MAX_PATCHES) {
            copy_error("capture patch grid holds " + std::to_string(patch_count)
                       + " patches, outside 1.." + std::to_string(WEVIS_CAPTURE_MAX_PATCHES),
                       error_buf, error_cap);
            return false;
        }
        if (out.patch_words.size() != patch_word_count) {
            copy_error("patch words hold " + std::to_string(out.patch_words.size())
                       + " BF16 words, expected " + std::to_string(patch_word_count), error_buf,
                       error_cap);
            return false;
        }
        const auto isDigest = [](const std::string &s) {
            return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
        };
        if (!isDigest(out.model_sha256) || !isDigest(out.decoder_sha256)) {
            copy_error("capture identity digests are " + std::to_string(out.model_sha256.size())
                       + " and " + std::to_string(out.decoder_sha256.size())
                       + " hex characters, expected 64 each", error_buf, error_cap);
            return false;
        }
        if (out.preprocessing_identity.empty()
            || out.preprocessing_identity.size() >= sizeof(out_result->preprocessing_identity)) {
            copy_error("preprocessing identity of " + std::to_string(out.preprocessing_identity.size())
                       + " bytes does not fit the result field", error_buf, error_cap);
            return false;
        }

        wevis_training_capture_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        OwnedBuffer<float> rgb_buffer;
        OwnedBuffer<float> tap_buffer;
        OwnedBuffer<uint16_t> patch_buffer;
        OwnedBuffer<float> t_seg_buffer;
        OwnedBuffer<float> mask_buffer;
        OwnedBuffer<uint8_t> alpha_buffer;
        if (!rgb_buffer.resize(rgb_count) || !tap_buffer.resize(tap_total)
            || !patch_buffer.resize(patch_word_count)
            || !t_seg_buffer.resize(static_cast<size_t>(WEVIS_CAPTURE_T_SEG_STRIDE))
            || !mask_buffer.resize(mask_count) || !alpha_buffer.resize(alpha_count)) {
            copy_error("cannot allocate " + std::to_string(rgb_count) + " + "
                       + std::to_string(tap_total) + " + " + std::to_string(patch_word_count)
                       + " + " + std::to_string(mask_count) + " + " + std::to_string(alpha_count)
                       + " capture elements", error_buf, error_cap);
            return false;
        }
        const auto copyPlane = [&](void *dest, const void *src, size_t bytes) {
            constexpr size_t chunk = 1u << 20;
            for (size_t offset = 0; offset < bytes; offset += chunk) {
                if (session->cancel_flag && session->cancel_flag->load(std::memory_order_relaxed)) {
                    throw std::runtime_error("cancelled: training capture plane copy");
                }
                std::memcpy(static_cast<uint8_t *>(dest) + offset,
                            static_cast<const uint8_t *>(src) + offset, std::min(chunk, bytes-offset));
            }
        };
        copyPlane(rgb_buffer.data(), out.rgb_canvas.data(), rgb_buffer.bytes());
        copyPlane(tap_buffer.data(), out.taps.data(), tap_buffer.bytes());
        // The patch words are copied as their own buffer: BF16 words, not floats, so they are
        // never converted, rounded or re-packed on the way out.
        copyPlane(patch_buffer.data(), out.patch_words.data(), patch_buffer.bytes());
        copyPlane(t_seg_buffer.data(), out.t_seg.data(), t_seg_buffer.bytes());
        copyPlane(mask_buffer.data(), out.mask_logits.data(), mask_buffer.bytes());
        copyPlane(alpha_buffer.data(), out.alpha_u8.data(), alpha_buffer.bytes());

        std::memcpy(result.model_sha256, out.model_sha256.data(), out.model_sha256.size());
        result.model_sha256[out.model_sha256.size()] = '\0';
        std::memcpy(result.decoder_sha256, out.decoder_sha256.data(), out.decoder_sha256.size());
        result.decoder_sha256[out.decoder_sha256.size()] = '\0';
        std::memcpy(result.preprocessing_identity, out.preprocessing_identity.data(),
                    out.preprocessing_identity.size());
        result.preprocessing_identity[out.preprocessing_identity.size()] = '\0';
        result.digests_verified = out.digests_verified;
        result.canvas = out.canvas;
        result.rgb_canvas_count = static_cast<int32_t>(rgb_count);
        result.rgb_canvas = rgb_buffer.release();
        result.tap_count = out.tap_count;
        result.tap_channels = out.tap_channels;
        result.tap_height = out.tap_h;
        result.tap_width = out.tap_w;
        for (int tap = 0; tap < WEVIS_CAPTURE_TAP_COUNT; ++tap) {
            result.tap_block[tap] = out.tap_blocks[tap];
        }
        result.tap_plane_count = tap_plane;
        result.taps = tap_buffer.release();
        result.patch_h = out.patch_h;
        result.patch_w = out.patch_w;
        result.patch_vector = out.patch_vector;
        result.patch_word_count = patch_word_count;
        result.patch_words = patch_buffer.release();
        result.t_seg_stride = WEVIS_CAPTURE_T_SEG_STRIDE;
        result.t_seg = t_seg_buffer.release();
        result.mask_height = out.mask_h;
        result.mask_width = out.mask_w;
        result.mask_logits = mask_buffer.release();
        result.alpha_width = out.alpha_width;
        result.alpha_height = out.alpha_height;
        result.alpha_u8 = alpha_buffer.release();
        for (int index = 0; index < 4; ++index) result.query_box_bins[index] = out.query_box_bins[index];
        result.vlm_forward_ms = out.vlm_forward_ms;
        result.decoder_ms = out.decoder_ms;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

void wevis_free_training_capture_result(wevis_training_capture_result * result) {
    if (!result) return;
    std::free(result->rgb_canvas);
    std::free(result->taps);
    std::free(result->patch_words);
    std::free(result->t_seg);
    std::free(result->mask_logits);
    std::free(result->alpha_u8);
    std::memset(result, 0, sizeof(*result));
}

bool wevis_session_score_candidate_likelihood(
    wevis_session * session,
    const uint8_t * image_bytes,
    size_t image_len,
    const int32_t * sys_vis_start_tokens,
    size_t n_sys_vis_start,
    const int32_t * vis_end_task_tokens,
    size_t n_vis_end_task,
    const int32_t * label_tokens,
    size_t n_label_tokens,
    const float * candidate_boxes01,
    int32_t n_candidates,
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_candidate_likelihood_result * out_result,
    char * error_buf,
    size_t error_cap
) {
    if (out_result == nullptr) {
        copy_error("out_result is null", error_buf, error_cap);
        return false;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    return guarded([&]() -> bool {
        if (session == nullptr) {
            copy_error("session is null", error_buf, error_cap);
            return false;
        }
        std::string error;
        std::vector<int32_t> sys_tokens;
        std::vector<int32_t> task_tokens;
        std::vector<int32_t> label;
        if (!validate_image(image_bytes, image_len, error)
            || !validate_pixel_budget(min_pixels, max_pixels, error)
            || !copy_tokens(sys_vis_start_tokens, n_sys_vis_start, "sys_vis_start_tokens",
                            sys_tokens, error)
            || !copy_tokens(vis_end_task_tokens, n_vis_end_task, "vis_end_task_tokens",
                            task_tokens, error)
            || !copy_tokens(label_tokens, n_label_tokens, "label_tokens", label, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        if (n_candidates <= 0) {
            copy_error("n_candidates must be positive, got " + std::to_string(n_candidates),
                       error_buf, error_cap);
            return false;
        }
        const size_t candidate_count = static_cast<size_t>(n_candidates);
        size_t token_slots = 0;
        size_t corner_slots = 0;
        if (!checked_count(candidate_count, kCandidateCoordTokenCount, token_slots)) {
            copy_error("n_candidates " + std::to_string(n_candidates)
                       + " coordinate-token count overflows the addressable range",
                       error_buf, error_cap);
            return false;
        }
        if (!checked_count(candidate_count, kCandidateCornerCount, corner_slots)) {
            copy_error("n_candidates " + std::to_string(n_candidates)
                       + " corner count overflows the addressable range",
                       error_buf, error_cap);
            return false;
        }
        // The runtime requires finite coordinates inside [0, 1] with x1 < x2 and y1 < y2, so the
        // boundary rejects them before any frame is decoded or mapped.
        if (!validate_boxes01(candidate_boxes01, candidate_count, "candidate_boxes01", true,
                              error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        std::vector<std::vector<float>> boxes(candidate_count, std::vector<float>(4));
        for (size_t index = 0; index < candidate_count; ++index) {
            for (size_t axis = 0; axis < 4; ++axis) {
                boxes[index][axis] = candidate_boxes01[index * 4 + axis];
            }
        }

        wevis::CandidateLikelihoodOutput out;
        if (!session->runtime.score_candidate_likelihood_one_forward(
                image_bytes, image_len, sys_tokens, task_tokens, label, boxes, min_pixels,
                max_pixels, out, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }

        // Assert the published shapes before anything is allocated: a short vector is a runtime
        // defect, never a value to truncate or pad.
        if (out.joint_log_probabilities.size() != candidate_count
            || out.nearest_bin_log_probabilities.size() != candidate_count
            || out.choice_probabilities.size() != candidate_count) {
            copy_error("candidate likelihood returned "
                       + std::to_string(out.joint_log_probabilities.size()) + " interpolated, "
                       + std::to_string(out.nearest_bin_log_probabilities.size())
                       + " nearest-bin and " + std::to_string(out.choice_probabilities.size())
                       + " choice scores for " + std::to_string(n_candidates) + " candidates",
                       error_buf, error_cap);
            return false;
        }
        if (out.nearest_bin_tokens.size() != token_slots
            || out.nearest_bin_token_log_probs.size() != token_slots) {
            copy_error("candidate likelihood returned "
                       + std::to_string(out.nearest_bin_tokens.size()) + " coordinate tokens and "
                       + std::to_string(out.nearest_bin_token_log_probs.size())
                       + " token log probabilities, expected " + std::to_string(token_slots),
                       error_buf, error_cap);
            return false;
        }
        if (out.corner_count != WEVIS_CANDIDATE_CORNER_COUNT) {
            copy_error("candidate likelihood returned corner_count "
                       + std::to_string(out.corner_count) + ", expected "
                       + std::to_string(WEVIS_CANDIDATE_CORNER_COUNT), error_buf, error_cap);
            return false;
        }
        if (out.corner_weights.size() != corner_slots) {
            copy_error("candidate likelihood returned "
                       + std::to_string(out.corner_weights.size()) + " corner weights, expected "
                       + std::to_string(corner_slots), error_buf, error_cap);
            return false;
        }
        if (out.candidate_count != n_candidates) {
            copy_error("candidate likelihood reports " + std::to_string(out.candidate_count)
                       + " candidates, the request supplied " + std::to_string(n_candidates),
                       error_buf, error_cap);
            return false;
        }
        if (out.best_index < 0 || static_cast<size_t>(out.best_index) >= candidate_count) {
            copy_error("candidate likelihood best_index " + std::to_string(out.best_index)
                       + " is outside [0, " + std::to_string(n_candidates) + ")",
                       error_buf, error_cap);
            return false;
        }
        if (out.tree_rows < 0 || out.head_rows < 0) {
            copy_error("candidate likelihood reports " + std::to_string(out.head_rows)
                       + " head rows and " + std::to_string(out.tree_rows) + " tree rows",
                       error_buf, error_cap);
            return false;
        }
        for (size_t index = 0; index < token_slots; ++index) {
            if (out.nearest_bin_tokens[index] < 0) {
                copy_error("candidate likelihood token id "
                           + std::to_string(out.nearest_bin_tokens[index]) + " at index "
                           + std::to_string(index) + " is negative", error_buf, error_cap);
                return false;
            }
        }

        wevis_candidate_likelihood_result result;
        std::memset(&result, 0, sizeof(result));
        if (!fill_prefix(out.prefix, result.prefix, error)) {
            copy_error(error, error_buf, error_cap);
            return false;
        }
        // Every buffer is allocated before any is published, so a failure past this point
        // releases all six and leaves out_result zeroed.
        OwnedBuffer<double> joint_buffer;
        OwnedBuffer<double> nearest_buffer;
        OwnedBuffer<int32_t> token_buffer;
        OwnedBuffer<double> token_log_prob_buffer;
        OwnedBuffer<double> corner_buffer;
        OwnedBuffer<double> choice_buffer;
        if (!joint_buffer.resize(candidate_count) || !nearest_buffer.resize(candidate_count)
            || !token_buffer.resize(token_slots)
            || !token_log_prob_buffer.resize(token_slots)
            || !corner_buffer.resize(corner_slots) || !choice_buffer.resize(candidate_count)) {
            copy_error("cannot allocate the candidate likelihood arrays for "
                       + std::to_string(n_candidates) + " candidates", error_buf, error_cap);
            return false;
        }
        std::memcpy(joint_buffer.data(), out.joint_log_probabilities.data(),
                    joint_buffer.bytes());
        std::memcpy(nearest_buffer.data(), out.nearest_bin_log_probabilities.data(),
                    nearest_buffer.bytes());
        std::memcpy(token_buffer.data(), out.nearest_bin_tokens.data(), token_buffer.bytes());
        std::memcpy(token_log_prob_buffer.data(), out.nearest_bin_token_log_probs.data(),
                    token_log_prob_buffer.bytes());
        std::memcpy(corner_buffer.data(), out.corner_weights.data(), corner_buffer.bytes());
        std::memcpy(choice_buffer.data(), out.choice_probabilities.data(), choice_buffer.bytes());

        result.n_candidates = n_candidates;
        result.joint_log_probabilities = joint_buffer.release();
        result.nearest_bin_log_probabilities = nearest_buffer.release();
        result.nearest_bin_tokens = token_buffer.release();
        result.nearest_bin_token_log_probs = token_log_prob_buffer.release();
        result.corner_weights = corner_buffer.release();
        result.choice_probabilities = choice_buffer.release();
        result.choice_log_normalizer = out.choice_log_normalizer;
        result.best_index = out.best_index;
        result.tree_rows = out.tree_rows;
        result.head_rows = out.head_rows;
        result.corner_count = out.corner_count;
        result.forward_ms = out.forward_ms;
        result.total_ms = out.total_ms;
        *out_result = result;
        return true;
    }, error_buf, error_cap);
}

void wevis_free_candidate_likelihood_result(wevis_candidate_likelihood_result * result) {
    if (!result) return;
    std::free(result->joint_log_probabilities);
    std::free(result->nearest_bin_log_probabilities);
    std::free(result->nearest_bin_tokens);
    std::free(result->nearest_bin_token_log_probs);
    std::free(result->corner_weights);
    std::free(result->choice_probabilities);
    std::memset(result, 0, sizeof(*result));
}

} // extern "C"
