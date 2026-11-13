#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wevis {

struct DecoderOutput {
    int num_queries = 0;
    int height = 1024;
    int width = 1024;
    // [num_queries * 1024 * 1024] FP32 logits (S/1 full canvas)
    std::vector<float> mask_logits;
    // [num_queries * 512 * 512] FP32 aux logits (S/2)
    std::vector<float> mask_logits_aux;
    // [num_queries * 512 * 512] FP32 coarse logits
    std::vector<float> mask_logits_coarse;
    double forward_ms = 0.0;
    // GPU time of the Metal decode phases (uploads, kernels and readback
    // excluded where the CPU spent them; forward_ms stays the wall clock).
    double forward_gpu_ms = 0.0;
};

class WeVisMaskDecoder {
public:
    WeVisMaskDecoder() = default;
    ~WeVisMaskDecoder();

    WeVisMaskDecoder(const WeVisMaskDecoder &) = delete;
    WeVisMaskDecoder & operator=(const WeVisMaskDecoder &) = delete;

    // Load 296 FP32 tensors (9,511,460 parameters) from mask_decoder.safetensors
    // via mmap and prepare the Metal decode on the caller's device, command
    // queue and kernel library (pass id<MTLDevice>, id<MTLCommandQueue> and
    // id<MTLLibrary> as the three opaque pointers; the header stays Metal-free).
    // The mmap is wrapped in one no-copy shared buffer; tensors whose payload
    // offset is not 16-byte aligned get one staged copy at first use. No
    // dispatch happens here; every decoder pipeline is compiled once up front.
    //
    // `cancellation`, when non-null, is the bound session's load flag: it is
    // polled at the load boundaries. A requested flag unmaps the decoder
    // artifact and returns false with an error that begins with "cancelled"; no
    // tensor table is ever published for an abandoned load. The file's identity
    // is the release manifest written at publish; the load checks its structure
    // (296 tensors, 9,511,460 parameters), never its content digest.
    bool load(
        const std::string & safetensors_path,
        void * metal_device,
        void * metal_queue,
        void * metal_library,
        const std::atomic<bool> * cancellation,
        std::string & error
    );

    bool is_loaded() const { return mapped_base_ != nullptr; }
    size_t num_parameters() const { return num_parameters_; }
    size_t num_tensors() const { return num_tensors_; }

    // Run the 9,511,460-parameter FP32 WeVisOneMaskDecoder on Metal:
    // - image_rgb_1024: [3 * 1024 * 1024] FP32 CHW in [0, 1]
    // - visual_taps_4: 4 pointers to [1024 * grid_h * grid_w] FP32 CHW (or row-major [grid_h * grid_w * 1024] if tap_channels_last=true)
    //   for ViT blocks [5, 11, 17, 23] at pre-merge resolution (grid_h = resized_h / 16, grid_w = resized_w / 16).
    // - grid_h, grid_w: pre-merge spatial grid dimensions
    // - t_seg: [num_queries * 2048] FP32 pre-final-RMSNorm hidden states at <OBJ>
    // - boxes01: [num_queries * 4] FP32 normalized [x1, y1, x2, y2] in [0, 1]
    // - num_queries: number of object instances (Q >= 1), decoded together
    // - tap_channels_last: if true, each visual_taps_4[lvl] is [grid_h, grid_w, 1024] and is transposed to [1024, grid_h, grid_w]
    //
    // The image canvas, taps, teacher states and boxes are uploaded once per
    // call; every decode stage runs as Metal command buffers on the queue the
    // caller supplied at load, several boxes share the visual encoder, pixel
    // fusion and one batched alpha cascade (chunked only by a memory budget).
    //
    // `cancellation` is the bound session's flag (null when the caller has none)
    // and is polled between command buffer phases; a committed phase is always
    // joined, so no GPU work is abandoned. A requested flag stops the decode at
    // the next boundary and returns false with an error that begins with
    // "cancelled: mask decoder <stage>"; `out` is then reset to its default
    // DecoderOutput, so no partial mask vectors are published. Any other failure
    // also clears those vectors and reports its original error text.
    bool forward(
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
        std::string & error
    ) const;

private:
    void * mapped_base_ = nullptr;
    size_t mapped_size_ = 0;
    size_t num_parameters_ = 0;
    size_t num_tensors_ = 0;
    struct TensorView {
        const float * data = nullptr;
        std::vector<int64_t> shape;
        size_t numel = 0;
    };
    void * table_ = nullptr;
};

} // namespace wevis
