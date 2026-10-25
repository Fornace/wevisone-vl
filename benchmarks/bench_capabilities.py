#!/usr/bin/env python3
"""End-to-end latency and fidelity benchmark for Fornace WeVisOne-VL."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wevisone_edit.runtime import WeVisOneRuntime, CANONICAL_MODEL_PATH
from wevisone_edit.capabilities import (
    analyze_source_image,
    analyze_relocated_decision,
    ground_target_text,
    mask_orientation_deg,
)


def compute_iou(a: np.ndarray, b: np.ndarray, threshold: float = 0.5) -> float:
    ma = a > threshold
    mb = b > threshold
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return float(inter) / float(max(union, 1))


def main() -> None:
    src_path = Path("/Users/ffrappo/works/artifacts/imagineer/moss-baseline-20261020/runs/opus-10x-delivery/r15/src/label.png")
    dec_path = Path("/Users/ffrappo/works/artifacts/imagineer/edit-search-design/mixed-results/sommelier-tests/jev-reloc-pose-align-cropzoom/sommelier.png")
    src_img = Image.open(src_path).convert("RGB")
    dec_img = Image.open(dec_path).convert("RGB")

    rt = WeVisOneRuntime(CANONICAL_MODEL_PATH, device="mps", dtype="bfloat16")
    print(json.dumps({"event": "loaded", "load_seconds": round(rt.load_seconds, 4), "device": str(rt.engine.device)}))

    # Warmup
    _ = rt.predict(src_img, task="count_box", query="bottle", decode_matting=False, use_cache=False, max_new_tokens=24)

    # 1. Cold vs cached-prefix multi-task on source image
    rt._mem_cache.clear()
    if hasattr(rt, "_prefix_cache"):
        rt._prefix_cache.clear()

    t0 = time.perf_counter()
    res_mat = rt.predict(src_img, task="matting", query="bottle. label.", decode_matting=True, fast_s2=False, use_cache=False, max_new_tokens=48)
    t_mat_s1 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_mat_s2 = rt.predict(src_img, task="matting", query="bottle. label.", decode_matting=True, fast_s2=True, use_cache=False, max_new_tokens=48)
    t_mat_s2 = (time.perf_counter() - t0) * 1000.0

    iou_s1_s2 = compute_iou(res_mat.masks[0], res_mat_s2.masks[0]) if res_mat.masks and res_mat_s2.masks else 0.0

    t0 = time.perf_counter()
    res_ocr = rt.predict(src_img, task="ocr", query="", decode_matting=False, use_cache=False, max_new_tokens=96)
    t_ocr = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_ground = rt.predict(src_img, task="ocr_grounding", query="2019", decode_matting=False, use_cache=False, max_new_tokens=32)
    t_ground = (time.perf_counter() - t0) * 1000.0

    # 2. Decision image relocation perception (bottle + label + hands + orientation + keypoints)
    t0 = time.perf_counter()
    reloc_no_kp = analyze_relocated_decision(dec_img, runtime=rt, use_keypoints=False, fast_s2=True)
    t_reloc_no_kp = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    reloc_kp = analyze_relocated_decision(dec_img, runtime=rt, use_keypoints=True, fast_s2=True)
    t_reloc_kp = (time.perf_counter() - t0) * 1000.0

    summary = {
        "matting_roi_s1_ms": round(t_mat_s1, 2),
        "matting_fast_s2_ms": round(t_mat_s2, 2),
        "mask_iou_s1_vs_s2": round(iou_s1_s2, 4),
        "ocr_ms": round(t_ocr, 2),
        "ocr_grounding_ms": round(t_ground, 2),
        "reloc_decision_matting_ms": round(t_reloc_no_kp, 2),
        "reloc_decision_with_keypoints_ms": round(t_reloc_kp, 2),
        "fused_tilt_deg": round(reloc_kp.fused_tilt_deg, 2),
        "dst_bottle_box": reloc_kp.bottle_box,
        "dst_label_box": reloc_kp.label_box,
        "occluder_boxes": reloc_kp.occluder_boxes,
        "instance_count": reloc_kp.instance_count,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
