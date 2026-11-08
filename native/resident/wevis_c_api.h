#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// WeVis resident C ABI.
//
// Error and ownership contract, identical for every entry point below:
// - A `bool` return is the only success signal. On failure the out result is left
//   zeroed, `error_buf` receives a NUL-terminated message when `error_buf` is not
//   null and `error_cap` > 0, and nothing allocated by the failed call stays owned
//   by the caller.
// - Every returned buffer is allocated by the callee and is released with the
//   matching `wevis_free_*` function called on that result. Buffers are never
//   shared between results. A result struct is zero-initialized by the caller and
//   released before it is passed to another call; an entry fills the struct only on
//   success, so a failed call leaves it zeroed and never half-populated.
// - Invalid input is an error, never a silent default: a null pointer with a
//   non-zero length, a null result pointer, a zero value where a length or a
//   dimension is required, a non-finite coordinate and an integer overflow all
//   fail the call with a message.
// - Runtime output is asserted: a vector length or dimension that disagrees with
//   the documented shape fails the call instead of being truncated, padded or
//   ignored.
// - No C++ exception crosses this boundary. Any exception thrown inside the
//   runtime is converted into a failure with a message.

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wevis_session wevis_session;

// Cancellation token: an opaque owner of one atomic flag the bound session polls.
//
// - `wevis_cancel_create` returns null only when memory is unavailable; the caller
//   turns that into its own error.
// - `wevis_cancel_request` stores the flag and is safe to call from any thread,
//   including while the bound session is running an operation.
// - `wevis_cancel_is_requested` reads the flag and is safe from any thread.
// - A flag is never cleared implicitly: a requested token stays requested. Use one
//   token per cancellable operation, or unbind it, to start a fresh operation.
// - Binding is serial with respect to the session: call
//   `wevis_session_set_cancel` only while no operation runs on that session. The token passed
//   to `wevis_session_open` is that session's binding for the load that call performs.
// - The session keeps the flag alive while it is bound, so destroying a bound
//   token does not leave the runtime with a dangling pointer; the binding itself
//   remains installed until it is replaced, cleared, or the session is closed.
typedef struct wevis_cancel_token wevis_cancel_token;

typedef struct {
    char image_sha256[65];
    int32_t src_width;
    int32_t src_height;
    int32_t target_width;
    int32_t target_height;
    int32_t grid_h;
    int32_t grid_w;
    int32_t merged_tokens;
    int32_t min_pixels;
    int32_t max_pixels;
    bool vision_cache_hit;
    bool prefix_kv_cache_hit;
    double decode_image_ms;
    double vision_encode_ms;
    double prefix_prefill_ms;
} wevis_prefix_stats;

typedef struct {
    wevis_prefix_stats prefix;
    int32_t * token_ids; // [n_tokens], release with wevis_free_generate_result
    int32_t n_tokens;
    bool stopped_on_eos;
    bool budget_exhausted;
    int32_t n_obj;
    float * obj_states; // [n_obj * 2048], release with wevis_free_generate_result
    double suffix_prefill_ms;
    double decode_ms;      // GPU time of the decode passes
    double decode_wall_ms; // host wall time of the decode loop
    int32_t decode_passes;
    int32_t draft_tokens_accepted;
    double total_ms;
} wevis_generate_result;

typedef struct {
    wevis_prefix_stats prefix;
    double p_present;
    double p_absent;
    double residual_mass;
    double p_ref;
    double p_box;
    double p_absent_first;
    double p_absent_second;
    double p_absent_third;
    double coord_mass;
    int32_t x1_argmax;
    double x1_expected;
    float x1_probs[1001];
    double forward_ms;
    double total_ms;
} wevis_presence_result;

typedef struct {
    wevis_prefix_stats prefix;
    int32_t n_candidates;
    // Alpha mass per candidate, summed over the candidate footprint on the 1024 x 1024 decoder
    // canvas of the one reference-conditioned mask. These are alpha masses, not model
    // likelihoods. Release both arrays with wevis_free_box_score_result.
    double * mask_masses; // [n_candidates]
    double * mass_shares; // [n_candidates], mask_masses divided by their total
    int32_t best_index;   // index of the largest raw mass
    double vlm_forward_ms;
    double decoder_ms;
    double total_ms;
} wevis_box_score_result;

typedef struct {
    wevis_prefix_stats prefix;
    int32_t width;
    int32_t height;
    uint8_t * alpha_u8; // [width * height], release with wevis_free_matte_result
    float mask_foreground_percent;
    float soft_edge_percent;
    double vlm_forward_ms;
    double decoder_ms;
    double total_ms;
} wevis_matte_result;

// Number of near-bin lattice corners the runtime scores per candidate, and the number of
// coordinate tokens in one candidate box. Both are asserted on the returned vectors, not
// tunables: a runtime that returns a different corner count fails the call.
#define WEVIS_CANDIDATE_CORNER_COUNT 16
#define WEVIS_CANDIDATE_COORD_TOKEN_COUNT 4

// Shapes of one training capture, asserted on the returned struct:
// - the mask decoder always consumes a square 1024 canvas, so rgb_canvas is always
//   3 * 1024 * 1024 floats;
// - each of the four pre-merge taps is 1024 channels over the 16-pixel patch grid of the model's
//   resized target, so tap_height and tap_width travel with the result;
// - the teacher row is the 2048-wide pre-final-RMSNorm state;
// - the mask canvas is the decoder's own full-resolution output.
#define WEVIS_CAPTURE_CANVAS_SIDE 1024
#define WEVIS_CAPTURE_RGB_CHANNELS 3
#define WEVIS_CAPTURE_TAP_COUNT 4
#define WEVIS_CAPTURE_TAP_CHANNELS 1024
#define WEVIS_CAPTURE_T_SEG_STRIDE 2048
// Patches are (channel, temporal, 16, 16) BF16 words, 3 * 2 * 16 * 16 of them per patch.
#define WEVIS_CAPTURE_PATCH_VECTOR 1536
// One 2x2 patch block becomes one key row, and the attention kernels hold at most 8192 keys, so
// no admitted request can present a larger patch grid than this. The capture refuses a grid the
// encoder could not have consumed rather than growing patch_words without a native bound.
#define WEVIS_CAPTURE_MAX_PATCHES 32768

// One frozen training capture from the SAME single teacher-forced matte pass as
// wevis_session_matte_one_forward: same image cache entry, same prefix, same suffix prefill,
// same consumed <OBJ>, same decoder call. No tensor below is re-inferred, re-derived or
// upsampled from another one, and no second forward is run to fill this struct.
//
// Buffers, all released together with wevis_free_training_capture_result:
// - rgb_canvas: [3 * canvas * canvas] FP32 CHW in [0, 1], the 1024 canvas the mask decoder read.
// - taps: [tap_count * tap_channels * tap_height * tap_width] FP32, tap-major then channel-major
//   then row then column; tap i is the pre-merge output of vision block tap_block[i].
// - patch_words: [patch_word_count] uint16 BF16 words, [patch_h * patch_w, patch_vector] then
//   flattened patch-major, patch_vector = 1536 = (channel, temporal, 16, 16). These are the exact
//   words the vision encoder consumed for this image entry, copied from the cached packed vector
//   rather than re-packed or re-decoded, so a consumer on a host whose JPEG decoder differs gets
//   the model's real encoder input instead of a second opinion about it. patch_h and patch_w are
//   the 16-pixel target grid and equal tap_height and tap_width.
// - t_seg: [t_seg_stride] FP32 pre-final-RMSNorm state at the position that consumed <OBJ>.
// - mask_logits: [mask_height * mask_width] FP32 raw canvas logits with sigmoid NOT applied.
//   This is the training target. It is never replaced by the alpha bytes.
// - alpha_u8: [alpha_width * alpha_height] at the source image size, byte-identical to what
//   wevis_session_matte_one_forward returns for the same inputs.
//
// The identity fields name the exact bytes and preprocessing chain that produced the tensors, so
// a capture can be rejected when it does not belong to the weights it will train. The unsuffixed
// model and decoder digests are the same values wevis_session_model_sha256 and
// wevis_session_decoder_sha256 report, recorded here so one result carries its own provenance.
// aux and coarse decoder diagnostics (S/2) are deliberately not published: the training target is
// the full-resolution canvas above.
typedef struct {
    wevis_prefix_stats prefix;
    char model_sha256[65];
    char decoder_sha256[65];
    char preprocessing_identity[256];
    bool digests_verified;

    int32_t canvas;         // WEVIS_CAPTURE_CANVAS_SIDE
    int32_t rgb_canvas_count; // WEVIS_CAPTURE_RGB_CHANNELS * canvas * canvas
    float * rgb_canvas;     // [rgb_canvas_count]

    int32_t tap_count;      // WEVIS_CAPTURE_TAP_COUNT
    int32_t tap_channels;   // WEVIS_CAPTURE_TAP_CHANNELS
    int32_t tap_height;     // resized target height / 16
    int32_t tap_width;      // resized target width / 16
    int32_t tap_block[WEVIS_CAPTURE_TAP_COUNT]; // vision blocks 5, 11, 17, 23
    size_t tap_plane_count; // tap_channels * tap_height * tap_width, one tap
    float * taps;           // [tap_count * tap_plane_count]

    int32_t patch_h;        // resized target height / 16, equal to tap_height
    int32_t patch_w;        // resized target width / 16, equal to tap_width
    int32_t patch_vector;   // WEVIS_CAPTURE_PATCH_VECTOR
    size_t patch_word_count; // patch_h * patch_w * patch_vector
    uint16_t * patch_words; // [patch_word_count], BF16 words the vision encoder consumed

    int32_t t_seg_stride;   // WEVIS_CAPTURE_T_SEG_STRIDE
    float * t_seg;          // [t_seg_stride]

    int32_t mask_height;
    int32_t mask_width;
    float * mask_logits;    // [mask_height * mask_width], raw logits

    int32_t alpha_width;
    int32_t alpha_height;
    uint8_t * alpha_u8;     // [alpha_width * alpha_height]

    // The four coordinate token ids this pass teacher-forced, in x1, y1, x2, y2 order.
    int32_t query_box_bins[4];

    double vlm_forward_ms;  // the single suffix prefill command buffer, GPU time
    double decoder_ms;      // the single FP32 Accelerate CPU decoder, wall time
    double total_ms;        // wall clock for the call, host work included
} wevis_training_capture_result;

// Exact generative likelihood of each supplied candidate box from ONE forward pass over one
// shared `<ref>{label}</ref><box>` prefix. Nothing is generated and no sampling penalty is
// applied: every value is copied from the runtime verbatim.
//
// Score definition, stated exactly (the ABI does not reinterpret it). A box is the four
// coordinate tokens <x1><y1><x2><y2> that follow the teacher-forced head, so its joint
// conditional log probability is
//     log P(t1|h) + log P(t2|h,t1) + log P(t3|h,t1,t2) + log P(t4|h,t1,t2,t3)
// with every term a full-vocabulary log-softmax of the row that predicts that token.
//
// - `joint_log_probabilities[i]` is that sum, interpolated over the near-bin lattice: each
//   coordinate contributes a floor/high bin pair with weights (1-w, w) and the score is a
//   logsumexp over the 16 corners of (log corner weight + the corner's four-term sum).
// - `nearest_bin_log_probabilities[i]` is the same sum for the single quantized (nearest-bin)
//   box, with no interpolation weight. `nearest_bin_tokens` and
//   `nearest_bin_token_log_probs` publish its four tokens and four raw terms, which sum to it.
// - `corner_weights` publishes the 16 interpolation weights actually used per candidate.
// - `choice_probabilities[i]` is the softmax of `joint_log_probabilities` over the supplied
//   candidates only, with `choice_log_normalizer` its log partition. It is a normalization of
//   those scores, not a calibrated probability that a box is correct.
//
// These are natural logs and are not comparable across different labels, prefixes or images.
// This translation unit neither recomputes nor adjusts any of them.
typedef struct {
    wevis_prefix_stats prefix;
    int32_t n_candidates;
    // [n_candidates] interpolated joint conditional log probability; higher is more likely for
    // this prefix. Release every array with wevis_free_candidate_likelihood_result.
    double * joint_log_probabilities;
    // [n_candidates] the same joint log probability restricted to the quantized box.
    double * nearest_bin_log_probabilities;
    // [n_candidates * 4] the four coordinate token ids of that box, in x1,y1,x2,y2 order.
    int32_t * nearest_bin_tokens;
    // [n_candidates * 4] each of those tokens' raw log probability, in the same order; each
    // group of four sums to nearest_bin_log_probabilities[i].
    double * nearest_bin_token_log_probs;
    // [n_candidates * corner_count] interpolation weights in corner order; each candidate's
    // weights sum to one and a zero weight marks a corner off the lattice.
    double * corner_weights;
    // [n_candidates] choice probabilities, normalized over the supplied candidates only.
    double * choice_probabilities;
    double choice_log_normalizer;
    int32_t best_index; // argmax of joint_log_probabilities; ties keep the lowest index
    int32_t tree_rows;  // tree rows actually scored in the single forward
    int32_t head_rows;  // head rows that precede them
    int32_t corner_count; // WEVIS_CANDIDATE_CORNER_COUNT, the stride of corner_weights
    double forward_ms;    // the single GPU command buffer (head + lattice), GPU time
    double total_ms;      // wall clock for the call, host work included
} wevis_candidate_likelihood_result;

wevis_cancel_token * wevis_cancel_create(void);
void wevis_cancel_request(wevis_cancel_token * token);
bool wevis_cancel_is_requested(const wevis_cancel_token * token);
void wevis_cancel_destroy(wevis_cancel_token * token);

// Bind `token` (or clear the binding with a null `token`) to `session`.
// Returns false when `session` is null or the token carries no flag.
bool wevis_session_set_cancel(
    wevis_session * session,
    const wevis_cancel_token * token
);

// Open a session. Every path must be non-null and non-empty.
//
// `cancel_token` may be null. When it is not, its flag is bound to the new session before the
// model is mapped and hashed and before the decoder is mapped and hashed, so another thread can
// abandon a cold load instead of waiting for both digests to finish. The flag is polled at the
// load boundaries and inside both digest loops; a requested flag releases whatever that load
// mapped and fails the call with an error that begins with "cancelled", never with a digest for
// bytes the load did not read. The session keeps the token's flag alive, so destroying the token
// while the load runs leaves no dangling pointer, and the binding stays installed after a
// successful open until `wevis_session_set_cancel` replaces or clears it.
bool wevis_session_open(
    const char * model_safetensors_path,
    const char * metallib_path,
    const char * decoder_safetensors_path,
    bool verify_digests,
    const wevis_cancel_token * cancel_token,
    wevis_session ** out_session,
    char * error_buf,
    size_t error_cap
);

void wevis_session_close(wevis_session * session);
const char * wevis_session_device(const wevis_session * session);
const char * wevis_session_model_sha256(const wevis_session * session);
const char * wevis_session_decoder_sha256(const wevis_session * session);
bool wevis_session_digests_verified(const wevis_session * session);
double wevis_session_load_ms(const wevis_session * session);
void wevis_session_clear_cache(wevis_session * session);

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
);

void wevis_free_generate_result(wevis_generate_result * result);

// Decode masks for a cached image. `t_seg` holds [num_queries * 2048] floats,
// `boxes01` holds [num_queries * 4] normalized boxes. The element counts behind
// `t_seg` and `boxes01` are the caller's contract: the C ABI cannot observe them.
// `out_fg_pct`, `out_soft_pct` and `out_decoder_ms` may be null, in which case that
// output is not written.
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
    uint8_t ** out_alphas_u8, // [num_queries * src_width * src_height]
    float * out_fg_pct,       // [num_queries]
    float * out_soft_pct,     // [num_queries]
    double * out_decoder_ms,
    char * error_buf,
    size_t error_cap
);

void wevis_free_bytes(uint8_t * ptr);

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
);

// Score candidate boxes against one caller reference box. The reference mask is
// built from `reference_box01`; every candidate's mass is measured on that same
// alpha. `reference_box01` and `candidate_boxes01` are normalized [x1, y1, x2, y2]
// in [0, 1] with x1 < x2 and y1 < y2.
//
// The runtime publishes the raw per-candidate mass and its share over the candidates.
// Both rank identically; neither is a model likelihood.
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
    const float * candidate_boxes01, // [n_candidates * 4]
    int32_t n_candidates,
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_box_score_result * out_result,
    char * error_buf,
    size_t error_cap
);

void wevis_free_box_score_result(wevis_box_score_result * result);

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
);

void wevis_free_matte_result(wevis_matte_result * result);

// Capture the exact tensors the matte pass computed, for a training job that writes them out
// itself. Inputs are the matte primitive's inputs: the image bytes, the two token lists, the
// label tokens and the normalized reference box.
//
// Same contract as wevis_session_matte_one_forward, plus these:
// - the image is acquired through the runtime's own image cache, so a repeated call on the same
//   bytes and pixel budget reuses the cached vision planes and the same prefix KV;
// - every published plane is checked for its documented element count and for finiteness, and a
//   short plane, a non-finite value or a foreign plane fails the call instead of being returned;
// - cancellation is the session binding's: a requested flag fails the call with an error that
//   begins with "cancelled" and leaves the result zeroed, including on the multi-megabyte plane
//   scans and copies;
// - the caller owns every buffer and must release the whole result with
//   wevis_free_training_capture_result before reusing the struct.
//
// At a 1024x1024 target, raw FP32 planes total about 84 MB: 12.6 MB RGB canvas,
// 67.1 MB taps, 4.2 MB mask logits, 8 KB teacher state, plus source-sized U8 alpha and the
// 4.7 MB BF16 patch word vector (1936 patches).
// A larger target grid grows the taps and the patch words proportionally, up to the 32768-patch
// grid the 8192-key attention capacity admits (100 MB of patch words). The call
// temporarily holds both the runtime planes and the caller-owned copies.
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
);

void wevis_free_training_capture_result(wevis_training_capture_result * result);

// Score each candidate box by its exact generative likelihood under one shared prefix.
//
// `candidate_boxes01` is [n_candidates * 4] normalized [x1, y1, x2, y2] in [0, 1] with
// x1 < x2 and y1 < y2, plus a positive `n_candidates`. Candidates are not conditioned on any
// reference box and no mask is involved. A null array with a positive count, a non-finite or
// out-of-range coordinate, an unordered box, a non-positive count, or a count whose 4x and 16x
// element totals overflow fail the call with a message.
//
// Cancellation follows the session binding: a requested flag abandons the call with an error
// that begins with "cancelled" and publishes no result. The returned struct owns six arrays and
// must be released with wevis_free_candidate_likelihood_result before reuse.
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
    const float * candidate_boxes01, // [n_candidates * 4]
    int32_t n_candidates,
    int32_t min_pixels,
    int32_t max_pixels,
    wevis_candidate_likelihood_result * out_result,
    char * error_buf,
    size_t error_cap
);

void wevis_free_candidate_likelihood_result(wevis_candidate_likelihood_result * result);

#ifdef __cplusplus
}
#endif
