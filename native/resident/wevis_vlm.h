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
    // Optional expected answer head (for example the tokens of "<ref>{select}</ref><box>").
    // It is only a draft verified by the model's own greedy choices; it never changes the output.
    std::vector<int32_t> draft_tokens;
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
    double decode_ms = 0.0;      // GPU time of the decode passes
    double decode_wall_ms = 0.0; // host wall time of the whole decode loop
    int decode_passes = 0;
    int draft_tokens_accepted = 0;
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

// Exact generative likelihood of each supplied candidate box, from ONE forward pass over one
// shared prefix. This is a different quantity from BoxScoreOutput: it does not condition on any
// mask and it never compares a candidate with itself. Nothing is generated and no sampling
// penalty is applied: every number below comes from raw, unpenalized model logits.
//
// Score definition, stated exactly. With the teacher-forced head `<ref>{label}</ref><box>` in the
// KV cache, a box is the four coordinate tokens <x1><y1><x2><y2> that follow it, so its joint
// conditional log probability is
//     log P(t1|h) + log P(t2|h,t1) + log P(t3|h,t1,t2) + log P(t4|h,t1,t2,t3),
// where h is the prefix and every term is a full-vocabulary log-softmax of the row that precedes
// that token. Both reported definitions are read from the same single forward:
//   * nearest_bin_log_probabilities[i] is exactly the sum above for the quantized box, whose four
//     bins are the tokens this runtime's other primitives teacher-force for the same coordinates
//     (coordinateBin: round half to even). nearest_bin_tokens / nearest_bin_token_log_probs carry
//     the four tokens and the four raw term-by-term log probabilities it was summed from, so the
//     sum is auditable and no threshold, temperature or squash sits between them.
//   * joint_log_probabilities[i] is the near-bin interpolation of the SAME lattice method
//     (trainer/wevis/jev_primitives.py build_30node_box_lattice_tree + score_box_lattice_tree):
//     each coordinate contributes its floor/high bin pair with weights (1-w, w), and the score is
//     logsumexp over the 16 corners of (log corner weight + the four-term path sum for that
//     corner). A box on exact bins has one corner with weight 1, so the interpolated score then
//     equals the quantized one exactly; corner_weights exposes the weights that were used.
// Both are natural logs and strictly monotone in the model's conditional probability. They are
// NOT comparable across different labels, prefixes or images, and the choice distribution is
// normalized over the supplied candidate set only.
struct CandidateLikelihoodOutput {
    ImagePrefixStats prefix;

    // [n] natural-log joint conditional probability of the four coordinate tokens; the score
    // above. Higher is more likely under the model for this prefix.
    std::vector<double> joint_log_probabilities;
    // [n] the same joint conditional log probability restricted to the single quantized
    // (nearest-bin) box, with no interpolation weight.
    std::vector<double> nearest_bin_log_probabilities;
    // [n * 4] the four coordinate token ids of that quantized box, in x1,y1,x2,y2 order.
    std::vector<int32_t> nearest_bin_tokens;
    // [n * 4] each of those tokens' raw log probability under the row that predicts it:
    // logit - logsumexp(full vocabulary row). These four values sum to
    // nearest_bin_log_probabilities[i].
    std::vector<double> nearest_bin_token_log_probs;
    // [n * 16] the interpolation weight of each lattice corner, in corner order; each
    // candidate's 16 weights sum to 1. A zero weight marks a corner that is not on the lattice
    // and therefore contributes no term.
    std::vector<double> corner_weights;

    // [n] softmax of joint_log_probabilities over the supplied candidates only. This is a
    // normalisation of the same scores, not a calibrated probability of the box being correct.
    std::vector<double> choice_probabilities;
    // The log partition of that normalization.
    double choice_log_normalizer = 0.0;

    // Argmax of joint_log_probabilities; ties keep the lowest index.
    int best_index = 0;
    int candidate_count = 0;
    // Tree rows actually scored in the one forward (candidates sharing a coordinate-token path
    // share a row) and the head rows that precede them.
    int tree_rows = 0;
    int head_rows = 0;
    int corner_count = 16;

    double forward_ms = 0.0; // the single GPU command buffer (head + lattice), GPU time
    double total_ms = 0.0;   // wall clock for the call, host work included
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

// One frozen training capture from the SAME single teacher-forced matte pass over
// "<ref>{label}</ref><box><x1><y1><x2><y2><OBJ>". Every tensor below is a buffer this runtime
// already computed for that pass: the vision planes the mask decoder consumed, the teacher state
// at the consumed <OBJ>, and the decoder's own canvas output. Nothing here is recomputed,
// re-inferred, upsampled or approximated, and no second forward is run to fill it.
//
// Tensors, all FP32 except the alpha bytes, all row-major contiguous:
// - rgb_canvas: [3 * canvas * canvas] CHW in [0, 1], the 1024 canvas the decoder consumed.
// - taps: [tap_count * tap_channels * tap_h * tap_w], tap-major then channel-major then row then
//   column. tap_count is 4, tap_channels is 1024, and tap i is the pre-merge output of
//   tap_blocks[i] at the 16-pixel patch grid of target_width x target_height.
// - patch_words: [patch_h * patch_w * patch_vector] uint16 BF16 words, patch-major then
//   (channel, temporal, 16, 16), patch_vector 1536. These are the entry's own packed patches, the
//   same vector the vision encoder consumed, not a re-pack of the resized pixels: a consumer on
//   another host reproduces the encoder input by copying these words instead of decoding the
//   image with a different JPEG implementation. patch_h and patch_w are the entry's 16-pixel
//   target grid and equal tap_h and tap_w.
// - t_seg: the pre-final-RMSNorm [2048] row at the position that consumed <OBJ>, the exact row
//   the mask decoder's query builder is driven by.
// - mask_logits: [mask_h * mask_w] raw canvas logits, sigmoid not applied. This is the training
//   target; alpha_u8 is the primitive's own byte output for callers who compare against
//   matte_one_forward, and it is never a substitute for the logits.
// - alpha_u8: [alpha_width * alpha_height] at the source image size.
// - query_box_bins: the four coordinate token ids this pass teacher-forced.
//
// The identity fields name the exact bytes and preprocessing chain that produced the tensors, so
// a capture can be rejected when it does not belong to the weights it will train.
struct TrainingCaptureOutput {
    ImagePrefixStats prefix;
    std::string model_sha256;
    std::string decoder_sha256;
    std::string preprocessing_identity;
    bool digests_verified = false;

    int canvas = 0;
    std::vector<float> rgb_canvas;
    int tap_count = 0;
    int tap_channels = 0;
    int tap_h = 0;
    int tap_w = 0;
    int tap_blocks[4] = {0, 0, 0, 0};
    std::vector<float> taps;

    int patch_h = 0;
    int patch_w = 0;
    int patch_vector = 0;
    std::vector<uint16_t> patch_words;

    std::vector<float> t_seg;

    int mask_h = 0;
    int mask_w = 0;
    std::vector<float> mask_logits;

    int alpha_width = 0;
    int alpha_height = 0;
    std::vector<uint8_t> alpha_u8;

    int query_box_bins[4] = {0, 0, 0, 0};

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

    // Step 2e: the same single teacher-forced matte pass, additionally publishing the exact
    // tensors that pass computed. `matte_one_forward` and this method share one body, so the
    // capture is the primitive's own pass rather than a repetition of it: same image cache entry,
    // same prefix, same suffix prefill, same <OBJ> row, same decoder call.
    //
    // Cancellation, box validation, pixel budget validation and the identity checks are the
    // matte path's own. On top of those the capture checks that every published plane has the
    // documented element count and is finite, and it fails the call instead of returning a NaN, a
    // short plane or a plane from another image.
    bool capture_training_one_forward(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        const float box01[4],
        int min_pixels,
        int max_pixels,
        TrainingCaptureOutput & out,
        std::string & error
    );

    // Step 2d: exact generative likelihood of each candidate box, ONE forward pass over the shared
    // `<ref>{label}</ref><box>` prefix.
    // - The prefix is the full suffix `<task_prompt><|im_end|>\n<|im_start|>assistant\n` followed by
    //   `<ref>{label}</ref><box>`, so the score is conditioned on the actual task and assistant
    //   turn, not on the image alone. `vision_end_and_task_tokens` keeps its leading
    //   `<|vision_end|>`, which the cached prefix already holds.
    // - The head and every candidate's coordinate-token ancestry are teacher-forced as one tree:
    //   each row attends to the cached prefix plus only its own ancestors, so candidates cannot
    //   read each other and all of them share one forward.
    // - candidate_boxes01: normalized [x1, y1, x2, y2] per candidate, finite and inside [0, 1],
    //   with x1 < x2 and y1 < y2. They are not conditioned on any reference box and no mask is
    //   involved.
    // - Positions follow path depth, not row index; the cached prefix is the shared context.
    // - Every reported log probability is a raw logit minus the FULL-vocabulary log-softmax
    //   partition of its own row (wevis_row_logsumexp_f32, one reduction per projected row on the
    //   GPU): no top-k, no threshold, no candidate subset. Only the requested (row, token) entries
    //   are read back to the host.
    // See CandidateLikelihoodOutput for the exact score definition.
    bool score_candidate_likelihood_one_forward(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        const std::vector<std::vector<float>> & candidate_boxes01,
        int min_pixels,
        int max_pixels,
        CandidateLikelihoodOutput & out,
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

    // The one body behind matte_one_forward and capture_training_one_forward.
    // `capture`, when non-null, additionally receives the image planes and the identity of the
    // pass; the primitive output is always filled. No path below runs a forward that the other
    // does not.
    bool matte_forward_with_capture(
        const uint8_t * image_bytes,
        size_t image_len,
        const std::vector<int32_t> & system_and_vision_start_tokens,
        const std::vector<int32_t> & vision_end_and_task_tokens,
        const std::vector<int32_t> & label_tokens,
        const float box01[4],
        int min_pixels,
        int max_pixels,
        TrainingCaptureOutput * capture,
        MatteOneForwardOutput & out,
        std::string & error
    );
};

} // namespace wevis
