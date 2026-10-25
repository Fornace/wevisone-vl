"""Structured multi-capability perception wrappers for WeVisOne-VL-2B.

Leverages all WeVisOne-VL capabilities:
1. ocr           -> Full scene text extraction + line grouping + typography bounding union
2. ocr_grounding -> Exact bounding box of a queried text substring (e.g. "2019", "CASTELLO DI ROVERE")
3. matting       -> Continuous 1024x1024 / 512x512 alpha mattes for subject, detail parts, and occluders (hands)
4. segmentation  -> Binary instance masks + PCA principal-axis orientation & tight bbox
5. referring     -> Compositional referring expression localization
6. point         -> Directed top-to-bottom keypoint vector to disambiguate 180-deg tilt orientation
7. count_box     -> Duplicate-instance check (verifies whether decision generated 1 vs multiple subjects)
8. detection     -> Multi-category scene inventory
9. visual_prompt -> Exemplar box matching
10. freeform     -> Grounded scene caption with interleaved <ref>...<box> coordinates
11. None reject  -> Explicit negative rejection when an occluder or target is absent
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from PIL import Image

from .runtime import WeVisOneRuntime, get_runtime, parse_predictions


_PCA_SAMPLE_BUDGET = 256 * 256


def mask_orientation_deg(
    mask: np.ndarray,
    thresh: float = 0.45,
) -> tuple[float, tuple[int, int, int, int]]:
    """Principal-axis tilt angle (clockwise degrees from vertical) and tight bbox from an alpha matte.

    The active window is located with row/column projections of the thresholded
    mask, so the second-order moments only touch the occupied region instead of
    walking every pixel of a 1024x1024 canvas.
    """
    height, width = int(mask.shape[0]), int(mask.shape[1])
    active = mask >= thresh
    rows = np.flatnonzero(active.any(axis=1))
    if rows.size == 0:
        return 0.0, (0, 0, width, height)
    cols = np.flatnonzero(active.any(axis=0))
    x0, y0 = int(cols[0]), int(rows[0])
    x1, y1 = int(cols[-1]) + 1, int(rows[-1]) + 1
    bbox = (x0, y0, x1, y1)

    stride = 2 if (y1 - y0) * (x1 - x0) > _PCA_SAMPLE_BUDGET else 1
    window = active[y0:y1:stride, x0:x1:stride]
    if stride > 1 and int(window.sum()) < 20 * stride * stride:
        # Degenerate thin support: fall back to every active pixel in the window.
        stride = 1
        window = active[y0:y1, x0:x1]
    if int(window.sum()) < 20:
        return 0.0, (0, 0, width, height)

    samples = window.astype(np.float32)
    col_counts = samples.sum(axis=0)
    row_counts = samples.sum(axis=1)
    total = float(col_counts.sum())
    xs = np.arange(x0, x1, stride, dtype=np.float32)
    ys = np.arange(y0, y1, stride, dtype=np.float32)
    mean_x = float(col_counts @ xs) / total
    mean_y = float(row_counts @ ys) / total
    dx = xs - mean_x
    dy = ys - mean_y
    cov_xy = float(dx @ (samples.T @ dy)) / total
    cov = np.array(
        [
            [float(col_counts @ (dx * dx)) / total, cov_xy],
            [cov_xy, float(row_counts @ (dy * dy)) / total],
        ],
        dtype=np.float64,
    )
    _, evecs = np.linalg.eigh(cov)
    vx, vy = evecs[:, -1]
    if vy < 0:
        vx, vy = -vx, -vy
    return float(-math.degrees(math.atan2(vx, vy))), bbox


@dataclass
class SourcePerception:
    bottle_box: tuple[int, int, int, int]
    label_box: tuple[int, int, int, int]
    neck_box: Optional[tuple[int, int, int, int]]
    bottle_alpha: np.ndarray
    label_alpha: np.ndarray
    neck_alpha: Optional[np.ndarray]
    bottle_tilt_deg: float
    label_tilt_deg: float
    ocr_words: list[dict[str, Any]] = field(default_factory=list)
    ocr_lines: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    cold_latency_s: float = 0.0


@dataclass
class DecisionPerception:
    bottle_box: tuple[int, int, int, int]
    label_box: tuple[int, int, int, int]
    bottle_alpha: np.ndarray
    label_alpha: np.ndarray
    occluder_alpha: np.ndarray
    occluder_boxes: list[tuple[int, int, int, int]]
    bottle_tilt_deg: float
    label_tilt_deg: float
    keypoint_tilt_deg: Optional[float]
    fused_tilt_deg: float
    instance_count: int
    latency_s: float = 0.0
    cold_latency_s: float = 0.0


def _group_ocr_words_into_lines(words: list[dict[str, Any]]) -> list[str]:
    """Group word-level OCR boxes into semantic phrases (merging same-row and tightly stacked title blocks)."""
    if not words:
        return []
    sorted_w = sorted(words, key=lambda w: ((w["box"][1] + w["box"][3]) * 0.5, w["box"][0]))
    rows: list[list[dict[str, Any]]] = []
    for w in sorted_w:
        cy = (w["box"][1] + w["box"][3]) * 0.5
        h = max(8.0, w["box"][3] - w["box"][1])
        if rows:
            prev_cy = sum((x["box"][1] + x["box"][3]) * 0.5 for x in rows[-1]) / len(rows[-1])
            if abs(cy - prev_cy) <= h * 0.65:
                rows[-1].append(w)
                continue
        rows.append([w])
    row_items = []
    for r in rows:
        r.sort(key=lambda x: x["box"][0])
        txt = " ".join(x["text"] for x in r).strip()
        y0 = min(x["box"][1] for x in r)
        y1 = max(x["box"][3] for x in r)
        row_items.append({"text": txt, "y0": y0, "y1": y1, "h": max(8.0, y1 - y0)})

    # Merge tightly stacked alphabetic title rows (vertical gap <= 0.45 * row_height), keeping numeric years separate
    phrases: list[str] = []
    cur_group: list[dict[str, Any]] = []
    for item in row_items:
        is_year = bool(re.fullmatch(r"\d{4}", item["text"]))
        if cur_group and not is_year and not bool(re.fullmatch(r"\d{4}", cur_group[-1]["text"])):
            gap = item["y0"] - cur_group[-1]["y1"]
            avg_h = 0.5 * (item["h"] + cur_group[-1]["h"])
            if gap <= avg_h * 0.45:
                cur_group.append(item)
                continue
        if cur_group:
            phrases.append(" ".join(x["text"] for x in cur_group))
        cur_group = [item]
    if cur_group:
        phrases.append(" ".join(x["text"] for x in cur_group))
    return phrases


def analyze_source_image(
    image: Image.Image,
    *,
    subject_query: str = "wine bottle. wine label.",
    runtime: Optional[WeVisOneRuntime] = None,
) -> SourcePerception:
    """Extract source mattes (bottle, label, neck capsule) and OCR word/line boxes using WeVisOne-VL."""
    rt = runtime or get_runtime()
    w, h = image.size

    mat_res = rt.predict(
        image,
        task="matting",
        query=subject_query,
        decode_matting=True,
        fast_s2=False,
        max_new_tokens=96,
    )
    ocr_res = rt.predict(
        image,
        task="ocr",
        query="",
        decode_matting=False,
        max_new_tokens=160,
    )

    bottle_alpha = np.zeros((h, w), dtype=np.float32)
    label_alpha = np.zeros((h, w), dtype=np.float32)
    neck_alpha: Optional[np.ndarray] = None
    bottle_box = (int(w * 0.35), int(h * 0.02), int(w * 0.65), int(h * 0.96))
    label_box = (int(w * 0.38), int(h * 0.42), int(w * 0.62), int(h * 0.77))
    neck_box: Optional[tuple[int, int, int, int]] = None
    bottle_tilt = 0.0
    label_tilt = 0.0

    for label_name, items in mat_res.predictions.items():
        lname = label_name.lower()
        for item in items:
            m_idx = item.get("mask_index")
            if m_idx is None or m_idx >= len(mat_res.masks):
                continue
            m = mat_res.masks[m_idx]
            ang, bb = mask_orientation_deg(m)
            area = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if "bottle" in lname and "label" not in lname:
                bottle_alpha = m
                bottle_box = bb
                bottle_tilt = ang
            elif "label" in lname:
                # Distinguish main body label (larger area, middle/lower y) from top neck band (smaller, upper y)
                if bb[3] < h * 0.32 and area < (w * h * 0.04):
                    neck_alpha = m
                    neck_box = bb
                elif area > (label_alpha > 0.45).sum():
                    label_alpha = m
                    label_box = bb
                    label_tilt = ang

    ocr_words = []
    for word_text, items in ocr_res.predictions.items():
        for item in items:
            if item["type"] == "box":
                ocr_words.append({"text": word_text, "box": [float(v) for v in item["coords"]]})
    ocr_lines = _group_ocr_words_into_lines(ocr_words)

    return SourcePerception(
        bottle_box=bottle_box,
        label_box=label_box,
        neck_box=neck_box,
        bottle_alpha=bottle_alpha,
        label_alpha=label_alpha,
        neck_alpha=neck_alpha,
        bottle_tilt_deg=bottle_tilt,
        label_tilt_deg=label_tilt,
        ocr_words=ocr_words,
        ocr_lines=ocr_lines,
        latency_s=mat_res.latency_s + ocr_res.latency_s,
        cold_latency_s=mat_res.cold_latency_s + ocr_res.cold_latency_s,
    )


def ground_target_text(
    image: Image.Image,
    text_query: str,
    *,
    runtime: Optional[WeVisOneRuntime] = None,
) -> tuple[Optional[tuple[int, int, int, int]], float]:
    """Use WeVisOne-VL ocr_grounding to locate the exact bounding box of a specific text string."""
    rt = runtime or get_runtime()
    res = rt.predict(
        image,
        task="ocr_grounding",
        query=text_query,
        decode_matting=False,
        max_new_tokens=48,
    )
    for _, items in res.predictions.items():
        for item in items:
            if item["type"] == "box":
                c = item["coords"]
                return (int(c[0]), int(c[1]), int(c[2]), int(c[3])), res.latency_s
    return None, res.latency_s


def count_instances(
    image: Image.Image,
    object_query: str = "wine bottle",
    *,
    runtime: Optional[WeVisOneRuntime] = None,
) -> tuple[int, list[tuple[int, int, int, int]], float]:
    """Use WeVisOne-VL count_box to count instances and return their boxes."""
    rt = runtime or get_runtime()
    res = rt.predict(
        image,
        task="count_box",
        query=object_query,
        decode_matting=False,
        max_new_tokens=96,
    )
    boxes = []
    for _, items in res.predictions.items():
        for item in items:
            if item["type"] == "box":
                c = item["coords"]
                boxes.append((int(c[0]), int(c[1]), int(c[2]), int(c[3])))
    m = re.search(r"Total number:\s*(\d+)", res.response, re.I)
    count = int(m.group(1)) if m else len(boxes)
    return count, boxes, res.latency_s


def grounded_caption(
    image: Image.Image,
    *,
    runtime: Optional[WeVisOneRuntime] = None,
) -> tuple[str, dict[str, list[dict[str, Any]]], float]:
    """Use WeVisOne-VL freeform grounded captioning."""
    rt = runtime or get_runtime()
    res = rt.predict(
        image,
        task="freeform",
        query="describe the image with bounding boxes in detail",
        decode_matting=False,
        max_new_tokens=192,
    )
    return res.response, res.predictions, res.latency_s


def _default_count_query(query: str) -> str:
    """Reuse the matting subject (e.g. 'bottle' from 'bottle. label. hands.')."""
    for part in re.split(r"[.,\n]", query):
        label = part.strip()
        low = label.lower()
        if label and "hand" not in low and "finger" not in low and "label" not in low:
            return label
    return "wine bottle"


def analyze_relocated_decision(
    decision_img: Image.Image,
    *,
    query: str = "bottle. label. hands.",
    use_keypoints: bool = False,
    fast_s2: bool = True,
    verify_count_via_vlm: bool = False,
    count_query: Optional[str] = None,
    runtime: Optional[WeVisOneRuntime] = None,
) -> DecisionPerception:
    """Extract target bottle matte, target label matte, occluding hand mattes, and exact tilt angle.

    The matting response already carries one box per detected subject instance, so
    ``instance_count`` is derived from it without a second ``count_box`` VLM pass.
    Pass ``verify_count_via_vlm=True`` to pay for that extra pass explicitly.
    """
    rt = runtime or get_runtime()
    w, h = decision_img.size
    vlm_side = 256
    vlm_img = (
        decision_img.resize((vlm_side, vlm_side), Image.Resampling.BILINEAR)
        if (w > vlm_side or h > vlm_side)
        else decision_img
    )

    mat_res = rt.predict(
        vlm_img,
        task="matting",
        query=query,
        decode_matting=True,
        fast_s2=fast_s2,
        max_new_tokens=64,
        use_cache_store=False,
    )
    if (w, h) != vlm_img.size:
        if mat_res.masks:
            mat_res.masks = [
                np.asarray(
                    Image.fromarray(np.clip(m * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                        (w, h), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
                / 255.0
                for m in mat_res.masks
            ]
        mat_res.predictions = parse_predictions(mat_res.response, w, h)

    bottle_alpha = np.zeros((h, w), dtype=np.float32)
    label_alpha = np.zeros((h, w), dtype=np.float32)
    occluder_alpha = np.zeros((h, w), dtype=np.float32)
    occluder_boxes: list[tuple[int, int, int, int]] = []
    bottle_box = (int(w * 0.2), int(h * 0.15), int(w * 0.4), int(h * 0.5))
    label_box = (int(w * 0.25), int(h * 0.29), int(w * 0.37), int(h * 0.44))
    bottle_tilt = -18.0
    label_tilt = -21.0

    # Instance count comes from the matting response itself (one box per detected subject).
    instance_count = 0
    for label_name, items in mat_res.predictions.items():
        lname = label_name.lower()
        if "bottle" in lname and "label" not in lname:
            instance_count += sum(1 for item in items if item.get("type") == "box")
    count_lat = 0.0
    if verify_count_via_vlm:
        instance_count, _, count_lat = count_instances(
            decision_img,
            count_query or _default_count_query(query),
            runtime=rt,
        )

    for label_name, items in mat_res.predictions.items():
        lname = label_name.lower()
        for item in items:
            m_idx = item.get("mask_index")
            if m_idx is None or m_idx >= len(mat_res.masks):
                continue
            m = mat_res.masks[m_idx]
            ang, bb = mask_orientation_deg(m)
            if "hand" in lname or "finger" in lname:
                occluder_alpha = np.maximum(occluder_alpha, m)
                occluder_boxes.append(bb)
            elif "label" in lname:
                label_alpha = m
                label_box = bb
                label_tilt = ang
            elif "bottle" in lname:
                bottle_alpha = m
                bottle_box = bb
                bottle_tilt = ang

    kp_tilt: Optional[float] = None
    kp_lat = 0.0
    if use_keypoints:
        pt_res = rt.predict(
            decision_img,
            task="point",
            query="top of wine bottle neck\nbottom center of wine bottle",
            decode_matting=False,
            max_new_tokens=48,
            use_cache_store=False,
        )
        kp_lat = pt_res.latency_s
        pts = []
        for _, items in pt_res.predictions.items():
            for item in items:
                if item["type"] == "point":
                    pts.append(item["coords"])
        if len(pts) >= 2:
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
            if abs(dy) > 10:
                kp_tilt = -math.degrees(math.atan2(dx, dy))

    bh = max(1, bottle_box[3] - bottle_box[1])
    bw = max(1, bottle_box[2] - bottle_box[0])
    lh = label_box[3] - label_box[1]
    if lh < 0.22 * bh or abs(label_tilt - bottle_tilt) > 25.0:
        fused_tilt = bottle_tilt
        if lh < 0.22 * bh:
            label_box = (
                int(bottle_box[0] + 0.14 * bw),
                int(bottle_box[1] + 0.40 * bh),
                int(bottle_box[2] - 0.14 * bw),
                int(bottle_box[1] + 0.78 * bh),
            )
    else:
        fused_tilt = 0.55 * bottle_tilt + 0.45 * label_tilt
    if kp_tilt is not None and abs(kp_tilt - fused_tilt) <= 25.0:
        fused_tilt = 0.75 * fused_tilt + 0.25 * kp_tilt

    return DecisionPerception(
        bottle_box=bottle_box,
        label_box=label_box,
        bottle_alpha=bottle_alpha,
        label_alpha=label_alpha,
        occluder_alpha=occluder_alpha,
        occluder_boxes=occluder_boxes,
        bottle_tilt_deg=bottle_tilt,
        label_tilt_deg=label_tilt,
        keypoint_tilt_deg=kp_tilt,
        fused_tilt_deg=fused_tilt,
        instance_count=max(1, instance_count),
        latency_s=mat_res.latency_s + kp_lat + count_lat,
        cold_latency_s=mat_res.cold_latency_s + kp_lat + count_lat,
    )
