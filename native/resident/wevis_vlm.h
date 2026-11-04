#pragma once

#include "wevis_decoder.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wevis {

struct ImagePrefixStats {
    std::string image_sha256;
    int src_width = 0;
    int src_height = 0;
    int target_width = 0;
    int target_height = 0;
    int grid_h = 0;
    int grid_w = 0;
    int merged_tokens = 0;
    int min_pixels = 16384;
    int max_pixels = 524288;
    bool vision_cache_hit = false;
    bool prefix_kv_cache_hit = false;
    double decode_image_ms = 0.0;
    double vision_encode_ms = 0.0;
    double prefix_prefill_ms = 0.0;
};

struct GenerateOptions {
    int min_pixels = 16384;
    int max_pixels = 524288;
    int max_new_tokens = 64;
    float repetition_penalty = 1.05f;
    bool exempt_coord_penalty = true;
    bool capture_obj_states = true;
};

struct GenerateOutput {
    ImagePrefixStats prefix;
    // Raw ids exactly as the greedy loop emitted them: when `stopped_on_eos` is true the stop
    // token (<|im_end|> 151645 or <|endoftext|> 151643) is the last element here and is NOT
    // stripped, so a caller can report both the raw and the legacy view.
    std::vector<int32_t> generated_token_ids;
    bool stopped_on_eos = false;
    bool budget_exhausted = false;
    // [n_obj * 2048] FP32 pre-final-RMSNorm states captured after consuming a GENERATED <OBJ>
    // (152678). Prompt-supplied <OBJ> markers are never captured. A generated <OBJ> that ends
    // the sequence (EOS or token budget) is never consumed, so it contributes no state.
    int n_obj = 0;
    std::vector<float> obj_states;
    double suffix_prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
};

// The three masses decompose this teacher-forced label prefix and sum to one.
// They include every single-token none/null spelling bound to the pinned tokenizer.
// They are not calibrated semantic confidences; multi-token absence forms stay unresolved.
struct PresenceOutput {
    ImagePrefixStats prefix;
    double p_present = 0.0;
    double p_absent = 0.0;
    double residual_mass = 0.0;
    double p_ref = 0.0;
    double p_box = 0.0;
    double p_absent_first = 0.0;
    double p_absent_second = 0.0;
    double p_absent_third = 0.0;
    double coord_mass = 0.0;
    int x1_argmax = 0;
    // Conditional expectation of the normalized x1 over the coordinate distribution: the sum of
    // p(bin) * (bin / 1000) divided by coord_mass. The endpoint is bin / 1000, the value
    // engine.py decodes a coordinate token to. A coordinate distribution with no positive mass
    // fails the call: x1 is undefined there, and an invented 0.0 would read as a left edge.
    double x1_expected = 0.0;
    // Raw model probabilities of the 1001 coordinate tokens at the x1 position. They are NOT
    // renormalised, so they sum to coord_mass, not to 1.
    std::vector<float> x1_probs; // [1001]
    double forward_ms = 0.0;
    double total_ms = 0.0;
};

// One reference-box-conditioned mask, then every candidate box scored inside that same alpha.
// These numbers are alpha mass, not model likelihoods: they are not softmax probabilities of any
// token, and they are not normalised by candidate area.
struct BoxScoreOutput {
    ImagePrefixStats prefix;
    // Sum of sigmoid(mask logits) over candidate i's pixel footprint on the 1024 x 1024 decoder
    // canvas. A degenerate footprint or a non-finite value fails the call.
    std::vector<double> masses;
    // masses[i] / sum(masses). Ranks identically to `masses`; zero total fails the call and is
    // never replaced by a uniform distribution.
    std::vector<double> mass_shares;
    int best_index = 0;
    double vlm_forward_ms = 0.0; // the single suffix prefill command buffer, GPU time
    double decoder_ms = 0.0;     // the single FP32 Accelerate CPU decoder, wall time
    double total_ms = 0.0;       // wall clock for the call, host work included
};

struct MatteOneForwardOutput {
    ImagePrefixStats prefix;
    std::vector<float> t_seg; // [2048]
    DecoderOutput decoder_out;
    // Upsampled to [src_height * src_width] uint8 alpha (0..255)
    std::vector<uint8_t> alpha_u8;
    double vlm_forward_ms = 0.0;
    double decoder_ms = 0.0;
    double total_ms = 0.0;
};

class WeVisNativeRuntime {
public:
    WeVisNativeRuntime();
    ~WeVisNativeRuntime();

    WeVisNativeRuntime(const WeVisNativeRuntime &) = delete;
    WeVisNativeRuntime & operator=(const WeVisNativeRuntime &) = delete;

    bool load(
        const std::string & model_safetensors_path,
        const std::string & metallib_path,
        const std::string & decoder_safetensors_path,
        bool verify_digests,
        std::string & error
    );

    bool is_loaded() const;
    std::string device_name() const;
    std::string model_sha256() const;
    std::string decoder_sha256() const;
    bool digests_verified() const;
    double load_ms() const;

    // Step 1: Greedy generation with image-digest ViT tap + prefix KV cache and single-pass <OBJ> capture.
    // - system_and_vision_start_tokens: token IDs of "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>"
    // - vision_end_and_task_tokens: token IDs of "<|vision_end|><task_prompt><|im_end|>\n<|im_start|>assistant\n"
    bool generate(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const GenerateOptions & opts,
        GenerateOutput & out,
        std::string & error
    );

    // Step 2a: one forward, no generation: presence/absence plus the y1/x1 readout over
    // "<ref>{label}</ref><box>"
    bool presence_one_forward(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        int min_pixels,
        int max_pixels,
        PresenceOutput & out,
        std::string & error
    );

    // Step 2b: choice/score over candidate boxes. ONE forward path for the whole candidate set:
    // - reference_box01: normalized [x1, y1, x2, y2] in [0, 1], the box that conditions the mask.
    //   It is teacher-forced as "<box><x1><y1><x2><y2>" so the captured <OBJ> state and the
    //   decoder box both describe the reference object.
    // - candidate_boxes01: normalized [x1, y1, x2, y2] per candidate, ranked by their alpha mass
    //   in that one reference-conditioned mask (see BoxScoreOutput).
    bool score_boxes_one_forward(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        const float reference_box01[4],
        const std::vector<std::vector<float>> & candidate_boxes01,
        int min_pixels,
        int max_pixels,
        BoxScoreOutput & out,
        std::string & error
    );

    // Step 2c: 1-forward zero-generation alpha matting via teacher-forced "<ref>{label}</ref><box><x1><y1><x2><y2><OBJ>"
    bool matte_one_forward(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        const float box01[4],
        int min_pixels,
        int max_pixels,
        MatteOneForwardOutput & out,
        std::string & error
    );

    // Run the loaded 9.5M FP32 WeVisMaskDecoder on cached image taps + captured t_seg from generate()
    bool decode_masks_for_cached_image(
        const std::string & image_sha256,
        int min_pixels,
        int max_pixels,
        int src_width,
        int src_height,
        const float * t_seg,
        const float * boxes01,
        int num_queries,
        DecoderOutput & decoder_out,
        std::vector<std::vector<uint8_t>> & alphas_u8,
        std::string & error
    );

    // Binds the caller's cancellation flag for the calls that follow, or unbinds it with nullptr.
    // The runtime only reads it while it is bound (calls are serialized by the caller), keeps no
    // copy of the flag across calls, and never abandons GPU work: a phase is either discarded
    // before its command buffer is committed, or joined to completion and then checked. A
    // cancelled call fails with an error whose text begins with "cancelled" and leaves no image
    // prefix in the cache.
    void set_cancellation_flag(const std::atomic<bool> * flag);

    void clear_cache();

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace wevis
