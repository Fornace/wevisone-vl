# Fornace WeVisOne-VL (`Fornace/wevisone-vl`)

Accelerated Apple Silicon (Metal MPS & Accelerate AMX) inference runtime and multi-capability editing engine for Tencent **WeVisOne-VL** (`Qwen3-VL-2B/4B` + `9.6M` parameter `Mask2Alpha` continuous alpha decoder, `arXiv:2610.31329`).

## Architecture & Homes

| Role | Location |
| --- | --- |
| Repository | `/Users/ffrappo/works/repos/wevisone-vl` (`matchbox::github/Fornace/wevisone-vl`) |
| Canonical Weights | `/Users/ffrappo/Models/wevisone-vl-2b-current` -> `/Users/ffrappo/Models/wevisone-vl-2b` (`4.88 GB` BF16 + `36.4 MB` `mask_decoder.pt`) |
| Upstream Reference | `/Users/ffrappo/works/reference/WeVisOne-VL` |

### Modules

- **`wevisone_vl/`** — Core VLM + Mask2Alpha model and accelerated kernels:
  - `fast_vlm.py`:
    - **`ImagePrefixCache` & `encode_image_prefix`**: Runs the 24-layer Qwen3-VL Vision Encoder, DeepStack visual mergers, 4 pre-merge ViT feature maps `(5, 11, 17, 23)`, and the 28-layer LLM prefill up to `<|vision_end|>` **once per image**, caching the KV tensors and M-RoPE deltas so subsequent tasks (`ocr`, `ocr_grounding`, `point`, `count_box`, `matting`) only prefill the short text suffix (`~15` tokens).
    - **`fast_greedy_generate`**: Custom greedy decode loop with `LastLayerStepHook` (capturing `output[:, -1:, :]` only when the fed token is `<OBJ>` `152678`, eliminating teacher-forced second forward passes) and pre-allocated GPU `SeenTokenPenalty` (avoiding 152,680-vocab logit clones and per-step host-device copies).
    - **`fast_cnn_rgb`**: Direct `uint8` -> device tensor `/ 255.0` canvas preparation.
  - `msda.py`, `mask_decoder.py`, `fast_mask_decoder.py`:
    - **Zero Host-Device Syncs**: Eliminates all `spatial_shapes.tolist()` and `.item()` GPU-to-CPU synchronizations inside `MultiScaleDeformableAttention`, `SpatialConvEncoderLayer`, and `SameScaleMSDAEncoder`.
    - **Batched Equal-Grid MSDA & Spatial Convs**: Batches all 4 pre-merge ViT levels into `[B * 4, D, H, W]` for `SpatialConvEncoderLayer` and `[B * heads * 4, head_dim, H, W]` for a single `F.grid_sample` launch (`max|d| = 0.0`).
    - **Unexpanded `B=1` `1x1` Cascade Fusion (`_fuse_1x1`)**: Computes `B=1` semantic and RGB `1x1` projections once and broadcast-adds them to `B=Q` query projections without `[Q, 5*C, H, W]` concatenation allocations (`IoU = 1.000000`).
    - **Analytical + Thumbnail GroupNorm `roi_s1` & `fast_s2` Refinement**: Refines `1024x1024` `S/1` only on per-query foreground ROIs using exact analytical area-ratio `GroupNorm` for `previous_s1` (`7.8e-6` MAE) and `1/4`-scale reference `GroupNorm` statistics for `blocks_s1` (**`0.9972` IoU vs full-canvas `full_s1`**).
- **`wevisone_edit/`** — Multi-capability image editing runtime (`runtime.py`, `capabilities.py`, `aligner.py`):
  - Continuous alpha matting, hand/occluder protection `(1 - alpha_hands)`, keypoint neck-to-base axis fusion, matting-derived instance counting, OCR word-box block grouping, and OCR-grounded localized crop-zoom text editing.
  - Windowed vectorized PCA orientation (`mask_orientation_deg`: `4.5 ms -> 0.24 ms`, `15.5x` faster) and bbox-bounded affine/feather compositing (`align_with_wevisone_mattes`: `161.4 ms -> 45.2 ms`, `3.6x` faster, byte-identical output).

## Measured Benchmarks (Apple M5 Max)

| Operation / Mode | Reference (`WeVisOne-VL`) | Accelerated (`Fornace/wevisone-vl`) | Speedup / Fidelity |
| --- | ---: | ---: | --- |
| Model Checkpoint Size & Load | `9.77 GB` FP32 (`11.0 s`) | `4.88 GB` BF16 (`0.26–3.7 s`) | `2.0x` smaller, up to `42x` faster load |
| Single-Pass Matting (`bottle. label. hands.`, MPS) | `5,144.2 ms` (2-pass ViT+LLM) | **`777.9–1,024.5 ms`** (1-pass hook + `fast_s2`) | **`5.0–6.6x` faster**, `99.65%` IoU |
| Full `1024x1024` `S/1` Refinement (`roi_s1` vs `full_s1`) | `1,821.0 ms` (`full_s1` MPS) | **`371.2–881.0 ms`** (`roi_s1` MPS) | **`2.1–4.9x` faster**, **`99.72%` IoU** |
| Same-Image Prefix-Cached `ocr_grounding` (`"2019"`, MPS) | `~1,950.0 ms` (re-runs ViT) | **`250.6 ms`** (KV prefix hit) | **`7.8x` faster**, 100% token match |
| Same-Image Prefix-Cached `point` Keypoints (MPS) | `~2,100.0 ms` (re-runs ViT) | **`360.5 ms`** (KV prefix hit) | **`5.8x` faster**, 100% token match |
| `mask_orientation_deg` (1024x1024 PCA) | `4.50 ms` | **`0.24 ms`** | **`18.7x` faster**, `<0.03 deg` delta |
| `align_with_wevisone_mattes` (1024x1024) | `161.4 ms` | **`45.2 ms`** | **`3.6x` faster**, byte-identical |

## Usage

```bash
# Run the Mask2Alpha decoder benchmark (verifies IoU >= 0.99 across full_s1, roi_s1, fast_s2)
python3 -m wevisone_vl.fast_mask_decoder

# Run the end-to-end capabilities benchmark
python3 benchmarks/bench_capabilities.py
```

## Native text grounding producer (`native/`)

`wevisone-ground` answers one question in native code: image plus free text in, referring box in source-image pixels out. It runs the released WeVisOne-VL-2B weights (text tower, vision tower, deepstack mergers) converted losslessly to GGUF BF16, through the installed llama.cpp runtime (`libllama` plus `libmtmd`, pinned `0.7.0` build 11669 commit `620d2225c`). No Python inference, no stock Qwen substitute, no new kernels.

```bash
wevisone-ground --image SRC --select "the front paper label on the bottle" \
    --model-ref ~/Models/wevisone-vl-2b-current
```

Stdout is one JSON object with `xyxy_px` in source pixels, source dimensions, model identity, digests, runtime identity, sampling record and timings; stderr carries logs; failures exit nonzero with a JSON error object. Weights resolve through `native.json` in the model reference, so the consumer passes a model reference and never a machine path. See `native/README.md` for the pinned WeVis semantics, conversion steps and verification results.
