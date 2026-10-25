"""Occlusion-aware and pose-aligned reference relocation using WeVisOne-VL-2B alpha mattes."""

from __future__ import annotations

from typing import Optional
import numpy as np
from PIL import Image, ImageFilter

from .capabilities import SourcePerception, DecisionPerception

# Covers the largest filter support used below (MaxFilter(9) radius 4 + GaussianBlur(4.0)).
_FILTER_PAD = 24


def _active_window(alpha: np.ndarray, pad: int) -> Optional[tuple[int, int, int, int]]:
    """Padded, frame-clipped window around the non-zero support of ``alpha`` (None when empty)."""
    height, width = alpha.shape[:2]
    active = alpha > 0.0
    rows = np.flatnonzero(active.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(active.any(axis=0))
    return (
        max(0, int(cols[0]) - pad),
        max(0, int(rows[0]) - pad),
        min(width, int(cols[-1]) + 1 + pad),
        min(height, int(rows[-1]) + 1 + pad),
    )


def _filtered_alpha(
    alpha: np.ndarray,
    *,
    fill: float,
    max_filter: int = 0,
    blur: float = 0.0,
    scale: float = 1.0,
    clip_max: Optional[float] = None,
) -> np.ndarray:
    """Max-filter + Gaussian-blur ``alpha`` inside its padded support, ``fill`` elsewhere.

    The pad is larger than the filter support, so values inside the window are the
    same ones a full-frame filter would produce.
    """
    height, width = alpha.shape[:2]
    out = np.full((height, width), fill, dtype=np.float32)
    window = _active_window(alpha, _FILTER_PAD)
    if window is None:
        return out
    x0, y0, x1, y1 = window
    pil = Image.fromarray(np.clip(alpha[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8), mode="L")
    if max_filter:
        pil = pil.filter(ImageFilter.MaxFilter(max_filter))
    if blur > 0:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=blur))
    values = np.asarray(pil, dtype=np.float32) / 255.0 * scale
    if clip_max is not None:
        values = np.clip(values, 0.0, clip_max)
    out[y0:y1, x0:x1] = values
    return out


def _crop_region(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """PIL-compatible crop of a full-frame array: out-of-frame pixels are black, floats clip to uint8."""
    x0, y0, x1, y1 = box
    height, width = arr.shape[:2]
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0), arr.shape[2]), dtype=np.uint8)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(width, x1), min(height, y1)
    if ix1 > ix0 and iy1 > iy0:
        region = arr[iy0:iy1, ix0:ix1]
        if region.dtype != np.uint8:
            region = np.clip(region, 0, 255).astype(np.uint8)
        out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = region
    return out


def _match_local_lighting(
    patch_rgb: np.ndarray,
    target_rgb: np.ndarray,
    strength: float = 0.60,
) -> np.ndarray:
    """Match local luminance and color warmth between source patch and target scene region."""
    src_p75 = np.percentile(patch_rgb.astype(np.float32), 75, axis=(0, 1))
    dst_p75 = np.percentile(target_rgb.astype(np.float32), 75, axis=(0, 1))
    gain = np.clip(dst_p75 / np.maximum(src_p75, 1.0), 0.72, 1.08)
    gain = (1.0 - strength) + strength * gain
    return np.clip(patch_rgb.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def _warp_cutout_patch(
    source_img: Image.Image,
    source_alpha: np.ndarray,
    src_box: tuple[int, int, int, int],
    dst_box: tuple[int, int, int, int],
    tilt_deg: float,
    target_rgb: np.ndarray,
    *,
    lighting_strength: float = 0.58,
    alpha_scale: float = 0.96,
    feather_ratio: float = 0.035,
    aspect_lock: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Crop source region + continuous alpha matte, match lighting, scale, and rotate by tilt_deg.

    Returns the rotated RGB patch, its feathered alpha, and the patch's top-left
    offset on the decision canvas. ``target_rgb`` is the already-cropped decision
    region under ``dst_box`` (same pixels the previous full-frame crop used).
    """
    sx0, sy0, sx1, sy1 = src_box
    dx0, dy0, dx1, dy1 = dst_box
    sw, sh = max(16, sx1 - sx0), max(16, sy1 - sy0)
    dw, dh = max(16, dx1 - dx0), max(16, dy1 - dy0)

    rad = np.deg2rad(abs(tilt_deg))
    cos_a, sin_a = max(0.55, float(np.cos(rad))), float(np.sin(rad))

    # Solve for unrotated (w_u, h_u) from axis-aligned bounding box (dw, dh) of rotated rectangle
    if aspect_lock:
        aspect = sw / float(sh)
        # dh = h_u * cos_a + w_u * sin_a = h_u * (cos_a + aspect * sin_a)
        unrot_h = max(32, int(round(dh / max(0.65, cos_a + aspect * sin_a) * 1.02)))
        unrot_w = max(32, int(round(unrot_h * aspect)))
    else:
        unrot_h = max(32, int(round(dh * 0.92)))
        unrot_w = max(32, int(round(dw * 0.88)))

    patch_pil = source_img.crop((sx0, sy0, sx1, sy1)).resize((unrot_w, unrot_h), Image.Resampling.LANCZOS)
    alpha_crop = Image.fromarray(
        np.clip(source_alpha[sy0:sy1, sx0:sx1] * 255.0, 0, 255).astype(np.uint8),
        mode="L",
    ).resize((unrot_w, unrot_h), Image.Resampling.BILINEAR)

    # Erode border and feather so no studio rim-light or background edge bleeds
    a_arr = np.array(alpha_crop, dtype=np.float32) / 255.0
    pad_ratio_x = 0.045 if aspect_lock else 0.085
    pad_ratio_y = 0.035 if aspect_lock else 0.045
    pad_x = max(3, int(unrot_w * pad_ratio_x))
    pad_y = max(3, int(unrot_h * pad_ratio_y))
    edge_win = np.zeros_like(a_arr)
    edge_win[pad_y : unrot_h - pad_y, pad_x : unrot_w - pad_x] = 1.0
    a_arr = a_arr * edge_win * alpha_scale
    soft_alpha = Image.fromarray(np.clip(a_arr * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=max(2.0, min(unrot_w, unrot_h) * feather_ratio))
    )

    lit_arr = _match_local_lighting(np.array(patch_pil, dtype=np.uint8), target_rgb, strength=lighting_strength)
    rot_patch = Image.fromarray(lit_arr).rotate(-tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
    rot_alpha = soft_alpha.rotate(-tilt_deg, resample=Image.Resampling.BILINEAR, expand=True)

    rcx, rcy = (dx0 + dx1) // 2, (dy0 + dy1) // 2
    px = rcx - rot_patch.width // 2
    py = rcy - rot_patch.height // 2
    return np.array(rot_patch, dtype=np.uint8), np.array(rot_alpha, dtype=np.float32) / 255.0, (px, py)


def _composite_patch(
    out_arr: np.ndarray,
    patch_rgb: np.ndarray,
    patch_alpha: np.ndarray,
    offset: tuple[int, int],
    env: np.ndarray,
    occ: np.ndarray,
    *,
    occ_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Alpha-composite one rotated patch onto the float canvas inside the patch extent only."""
    canvas_h, canvas_w = out_arr.shape[:2]
    px, py = offset
    patch_h, patch_w = patch_alpha.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(canvas_w, px + patch_w), min(canvas_h, py + patch_h)
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x0, y0)
    rgb = patch_rgb[y0 - py:y1 - py, x0 - px:x1 - px].astype(np.float32)
    alpha = patch_alpha[y0 - py:y1 - py, x0 - px:x1 - px]
    eff = (alpha * env[y0:y1, x0:x1] * (1.0 - occ[y0:y1, x0:x1] * occ_scale))[..., None]
    region = out_arr[y0:y1, x0:x1]
    out_arr[y0:y1, x0:x1] = region * (1.0 - eff) + rgb * eff
    return (x0, y0, x1, y1)


def align_with_wevisone_mattes(
    source_img: Image.Image,
    decision_img: Image.Image,
    src_perc: SourcePerception,
    dec_perc: DecisionPerception,
    *,
    transfer_bottle_neck: bool = True,
    occluder_protection: float = 1.0,
) -> tuple[Image.Image, dict[str, object]]:
    """Warp source bottle/neck + label onto decision image using WeVisOne-VL alpha mattes and hand occlusion protection."""
    w, h = decision_img.size
    base_arr = np.array(decision_img.convert("RGB"), dtype=np.uint8)

    # Smooth & slightly dilate occluder (sommelier hands/fingers) alpha matte so fingers never get overwritten
    if dec_perc.occluder_alpha.max() > 0.05 and occluder_protection > 0:
        occ_mask = _filtered_alpha(
            dec_perc.occluder_alpha, fill=0.0, max_filter=5, blur=3.0
        ) * float(occluder_protection)
    else:
        occ_mask = np.zeros((h, w), dtype=np.float32)

    # Target bottle envelope (dilated slightly to allow clean neck/shoulder replacement inside the held bottle)
    if dec_perc.bottle_alpha.max() > 0.05:
        bottle_env = _filtered_alpha(
            dec_perc.bottle_alpha, fill=0.0, max_filter=9, blur=4.0, scale=1.15, clip_max=1.0
        )
    else:
        bottle_env = np.ones((h, w), dtype=np.float32)

    out_arr = base_arr.astype(np.float32)
    layers: list[tuple[int, int, int, int]] = []

    # Layer 1: Optional bottle body + black/gold neck capsule transfer (preserves capsule & shoulder shape)
    bottle_rel_tilt = dec_perc.bottle_tilt_deg - src_perc.bottle_tilt_deg
    if transfer_bottle_neck and src_perc.bottle_alpha.max() > 0.1:
        b_rgb, b_alpha, b_offset = _warp_cutout_patch(
            source_img,
            src_perc.bottle_alpha,
            src_perc.bottle_box,
            dec_perc.bottle_box,
            bottle_rel_tilt,
            _crop_region(base_arr, dec_perc.bottle_box),
            lighting_strength=0.68,
            alpha_scale=0.62,
            feather_ratio=0.045,
            aspect_lock=False,
        )
        layers.append(
            _composite_patch(out_arr, b_rgb, b_alpha, b_offset, bottle_env, occ_mask)
        )

    # Layer 2: High-resolution wine label + gold shield crest + typography transfer
    label_rel_tilt = dec_perc.fused_tilt_deg - src_perc.label_tilt_deg
    l_rgb, l_alpha, l_offset = _warp_cutout_patch(
        source_img,
        src_perc.label_alpha,
        src_perc.label_box,
        dec_perc.label_box,
        label_rel_tilt,
        _crop_region(out_arr, dec_perc.label_box),
        lighting_strength=0.55,
        alpha_scale=0.96,
        feather_ratio=0.035,
        aspect_lock=True,
    )
    layers.append(
        _composite_patch(out_arr, l_rgb, l_alpha, l_offset, bottle_env, occ_mask, occ_scale=0.92)
    )

    out_uint8 = base_arr.copy()
    for x0, y0, x1, y1 in layers:
        if x1 > x0 and y1 > y0:
            out_uint8[y0:y1, x0:x1] = np.clip(out_arr[y0:y1, x0:x1], 0, 255).astype(np.uint8)
    aligned_img = Image.fromarray(out_uint8)

    # Compute square crop-zoom ROI centered on the held bottle & label
    bx0, by0, bx1, by1 = dec_perc.bottle_box
    lx0, ly0, lx1, ly1 = dec_perc.label_box
    cx = int(round(0.4 * ((bx0 + bx1) * 0.5) + 0.6 * ((lx0 + lx1) * 0.5)))
    cy = int(round(0.4 * ((by0 + by1) * 0.5) + 0.6 * ((ly0 + ly1) * 0.5)))
    span = max(bx1 - bx0, by1 - by0, 320)
    side = min(max(352, int(round(span * 1.12 / 32.0)) * 32), min(w, h))
    cx0 = max(0, min(w - side, cx - side // 2))
    cy0 = max(0, min(h - side, cy - side // 2))

    meta = {
        "src_bottle_box": list(src_perc.bottle_box),
        "src_label_box": list(src_perc.label_box),
        "dst_bottle_box": list(dec_perc.bottle_box),
        "dst_label_box": list(dec_perc.label_box),
        "occluder_boxes": [list(b) for b in dec_perc.occluder_boxes],
        "bottle_tilt_deg": round(dec_perc.bottle_tilt_deg, 2),
        "label_tilt_deg": round(dec_perc.label_tilt_deg, 2),
        "fused_tilt_deg": round(dec_perc.fused_tilt_deg, 2),
        "crop_zoom_box": [cx0, cy0, cx0 + side, cy0 + side],
        "instance_count": dec_perc.instance_count,
    }
    return aligned_img, meta


def prepare_text_swap_reference(
    source_img: Image.Image,
    instruction: str,
    src_perc: SourcePerception,
    *,
    runtime: Optional[object] = None,
) -> tuple[Image.Image, Optional[list[int]]]:
    """Use WeVisOne-VL OCR word boxes + ocr_grounding to locate old text 'X' in 'from X to Y' edits."""
    import re
    from .capabilities import ground_target_text

    _Q = "\"'“”‘’"
    pats = [
        rf"\bfrom\s+[{_Q}]?(.+?)[{_Q}]?\s+to\s+[{_Q}]?(.+?)[{_Q}]?\s*(?:[.!]\s*(?:keep\b.*)?)?$",
        rf"[{_Q}]([^{_Q}]+)[{_Q}]\s*(?:to|with|into|by)\s*[{_Q}]([^{_Q}]+)[{_Q}]",
        rf"\b(?:change|replace|turn|rewrite|edit|update|set)\s+(?:the\s+)?(?:word|words|text|number|year|date|vintage|title|name)?\s*[{_Q}]?([^{_Q}.]+?)[{_Q}]?\s+(?:to|with|into)\s+[{_Q}]?(.+?)[{_Q}]?\s*(?:[.!]\s*(?:keep\b.*)?)?$",
    ]
    old_txt = None
    for p in pats:
        m = re.search(p, instruction.strip(), re.I)
        if m:
            cand = re.sub(r"\s+(on|of|in) the (label|bottle|sign|cover|page|image|photo)\b.*$", "", m.group(1).strip(" .,;!"), flags=re.I)
            cand = re.sub(r"^(?:the\s+)?(?:name|title|vintage|year|text|words?)\s+(?:on\s+the\s+\w+\s+)?from\s+", "", cand, flags=re.I).strip()
            if cand:
                old_txt = cand
                break
    if not old_txt:
        return source_img, None
    old_tokens = [t.upper() for t in old_txt.split() if t.strip()]
    if not old_tokens:
        return source_img, None

    w, h = source_img.size
    matched_boxes = []
    for wd in src_perc.ocr_words:
        w_up = wd["text"].strip().upper()
        if w_up in old_tokens or w_up == old_txt.upper():
            b = wd["box"]
            matched_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))

    if not matched_boxes and runtime is not None:
        gbox, _ = ground_target_text(source_img, old_txt, runtime=runtime)
        if gbox is not None:
            matched_boxes.append(gbox)

    if not matched_boxes:
        return source_img, None

    ux0 = max(0, min(b[0] for b in matched_boxes) - 6)
    uy0 = max(0, min(b[1] for b in matched_boxes) - 6)
    ux1 = min(w, max(b[2] for b in matched_boxes) + 6)
    uy1 = min(h, max(b[3] for b in matched_boxes) + 6)

    if len(old_tokens) > 1:
        arr = np.array(source_img.convert("RGB"), dtype=np.uint8)
        bx0, by0 = max(0, ux0 - 12), max(0, uy0 - 12)
        bx1, by1 = min(w, ux1 + 12), min(h, uy1 + 12)
        ring = arr[by0:by1, bx0:bx1].reshape(-1, 3).astype(np.float32)
        paper_rgb = np.percentile(ring, 84, axis=0)
        # Blur and repaint only the padded text window; everything else stays byte-identical.
        rx0, ry0 = max(0, ux0 - _FILTER_PAD), max(0, uy0 - _FILTER_PAD)
        rx1, ry1 = min(w, ux1 + _FILTER_PAD), min(h, uy1 + _FILTER_PAD)
        m_arr = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        m_arr[uy0 - ry0:uy1 - ry0, ux0 - rx0:ux1 - rx0] = 248
        mask_l = Image.fromarray(m_arr, mode="L").filter(ImageFilter.GaussianBlur(radius=3.0))
        alpha = (np.array(mask_l, dtype=np.float32) / 255.0)[..., None]
        region = arr[ry0:ry1, rx0:rx1].astype(np.float32)
        cleaned = np.clip(region * (1.0 - alpha) + paper_rgb[None, None, :] * alpha, 0, 255).astype(np.uint8)
        out = arr.copy()
        out[ry0:ry1, rx0:rx1] = cleaned
        return Image.fromarray(out), [ux0, uy0, ux1, uy1]
    return source_img, [ux0, uy0, ux1, uy1]
