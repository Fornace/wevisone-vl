# Instructions for wevisone-vl

Accelerated Apple Silicon runtime and multi-capability perception/alignment engine for Tencent WeVisOne-VL (2B/4B Qwen3-VL + 9.6M Mask2Alpha continuous alpha decoder).

## Homes

| Role | Path / Location |
| --- | --- |
| Code Repository | `/Users/ffrappo/works/repos/wevisone-vl` (`matchbox::github/Fornace/wevisone-vl`) |
| Released model (safetensors, tokenizer, decoder .pt) | `/Users/ffrappo/Models/wevisone-vl-2b` |
| Resident release (Imagineer, Eugeny, agents) | `/Users/ffrappo/Models/wevisone-vl-2b-current` -> `wevisone-vl-2b-resident-20261113m` (`MANIFEST.json`), installed by `~/works/repos/fornace-models/install.sh wevisone-vl-2b` |
| Remote release | R2 `fornace-models/wevisone-vl-2b-resident-20261113m/` |
| Shared skill | `skills/wevis/`, linked from `~/.agents/skills/wevis` |
| Resident receipts | `/Users/ffrappo/works/artifacts/wevisone-vl/consolidation-20261108/`, `wevis-switch-20261108/` |
| Upstream Reference (Read-Only) | `/Users/ffrappo/works/reference/WeVisOne-VL` |
| Editing Benchmark Artifacts | `/Users/ffrappo/works/artifacts/imagineer/edit-search-design` |

## Package Structure

- `wevisone_vl/`: Core VLM + Mask2Alpha model definitions and accelerated Apple Silicon inference kernels:
  - `fast_vlm.py`: Custom low-overhead greedy decode loop, in-step `<OBJ>` hidden-state capture, and `ImagePrefixCache` (vision encoder + image token KV-cache reuse across multi-task queries on the same image).
  - `fast_mask_decoder.py`: Zero-sync batched `SameScaleMSDAEncoder` and `multi_scale_deformable_attn`, unexpanded `1x1` feature fusion, `BF16/FP16` execution, and ROI-cropped `S1` (`1024x1024`) / `S2` (`512x512`) alpha refinement.
- `wevisone_edit/`: Multi-capability image-editing integration (`runtime.py`, `capabilities.py`, `aligner.py`):
  - Continuous alpha matting, hand/occluder protection, keypoint tilt estimation, instance counting, OCR word-box grouping, and OCR-grounded localized crop-zoom editing.
- `benchmarks/`: Reproducible speed and accuracy benchmarks across all capabilities.
