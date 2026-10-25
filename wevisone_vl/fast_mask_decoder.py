"""Fast path for the WeVisOne-VL Mask2Alpha decoder.

The decoder in :mod:`wevisone_vl.mask_decoder` already carries every
optimization this module exposes, so this file is the stable import surface for
them plus a standalone verification/benchmark entry point:

* ``SameScaleMSDAEncoder`` keeps its level geometry on the host and batches the
  four equal-grid ViT levels into one depthwise/pointwise pass;
* ``multi_scale_deformable_attn_pytorch`` samples all quadrants with a single
  batched ``F.grid_sample`` call;
* ``FullCanvasAlphaCascadeHead`` fuses the cascade with sliced 1x1 weights
  instead of expanded batch copies, and refines S/1 per query ROI
  (``roi_s1``) or not at all (``fast_s2``).

``refine_mode`` therefore has three settings with these measured shapes:

============  ==============================================================
``full_s1``   Full-canvas 1024x1024 S/1 cascade.
``roi_s1``    Per-query S/1 ROI (default): identical to ``full_s1`` outside
              the refined ROI, bounded compute inside it.
``fast_s2``   512x512 only; the returned S/1 map is the S/2 estimate.
============  ==============================================================
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from .config import Qwen3VLSegConfig
from .mask_decoder import (
    DINODecoderLayer,
    DINOEncoder,
    DINOMaskDecoder,
    FullCanvasAlphaCascadeHead,
    SameScaleMSDAEncoder,
    SpatialConvEncoderLayer,
    WeVisOneMaskDecoder,
)
from .msda import (
    MultiScaleDeformableAttention,
    host_level_shapes,
    multi_scale_deformable_attn_pytorch,
    resolve_level_shapes,
)

REFINE_MODES: Tuple[str, ...] = FullCanvasAlphaCascadeHead.REFINE_MODES
DEFAULT_REFINE_MODE = "roi_s1"

__all__ = [
    "DEFAULT_REFINE_MODE",
    "DINODecoderLayer",
    "DINOEncoder",
    "DINOMaskDecoder",
    "FullCanvasAlphaCascadeHead",
    "MultiScaleDeformableAttention",
    "REFINE_MODES",
    "SameScaleMSDAEncoder",
    "SpatialConvEncoderLayer",
    "WeVisOneMaskDecoder",
    "benchmark_mask_decoder",
    "default_checkpoint_path",
    "iou_from_logits",
    "load_mask_decoder",
    "multi_scale_deformable_attn_pytorch",
    "resolve_refine_mode",
]


def default_checkpoint_path() -> Path:
    """Canonical released sidecar, overridable with ``WEVISONE_MASK_DECODER``."""
    override = os.environ.get("WEVISONE_MASK_DECODER")
    if override:
        return Path(override).expanduser()
    return Path("~/Models/wevisone-vl-2b-current/mask_decoder.pt").expanduser()


def resolve_refine_mode(refine_mode: Optional[str]) -> str:
    mode = DEFAULT_REFINE_MODE if refine_mode is None else str(refine_mode)
    if mode not in REFINE_MODES:
        raise ValueError(f"unsupported refine_mode={mode!r}, expected one of {REFINE_MODES}")
    return mode


def load_mask_decoder(
    checkpoint_path: Optional[Path | str] = None,
    *,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> WeVisOneMaskDecoder:
    """Build the released decoder from its sidecar with strict weight loading."""
    path = Path(checkpoint_path).expanduser() if checkpoint_path else default_checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError(f"missing mask decoder sidecar: {path}")
    sidecar = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = sidecar.get("state_dict") if isinstance(sidecar, Mapping) else None
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"invalid mask decoder sidecar (no state_dict): {path}")
    cfg = Qwen3VLSegConfig.from_dict(sidecar.get("cfg"))
    levels = len(cfg.vision_feature_layers)
    visual_in_dims = []
    for level in range(levels):
        key = f"visual_encoder.input_proj.{level}.0.weight"
        if key not in state_dict:
            raise ValueError(f"sidecar is missing {key}: {path}")
        visual_in_dims.append(int(state_dict[key].shape[1]))
    llm_key = "query_builder.content_proj.weight"
    if llm_key not in state_dict:
        raise ValueError(f"sidecar is missing {llm_key}: {path}")
    llm_dim = int(state_dict[llm_key].shape[1])
    decoder = WeVisOneMaskDecoder(
        visual_in_dims=visual_in_dims, llm_dim=llm_dim, cfg=cfg
    )
    decoder.load_state_dict(state_dict, strict=True)
    if device is not None:
        decoder = decoder.to(device=device, dtype=dtype)
    return decoder.eval()


def iou_from_logits(
    reference: torch.Tensor, candidate: torch.Tensor, threshold: float = 0.0
) -> float:
    """Binary IoU of two logit maps at ``threshold`` (host-side, one sync)."""
    if tuple(reference.shape) != tuple(candidate.shape):
        raise ValueError(
            f"IoU needs matching shapes, got {tuple(reference.shape)} and {tuple(candidate.shape)}"
        )
    a = (reference.detach() > float(threshold)).to(torch.float32)
    b = (candidate.detach() > float(threshold)).to(torch.float32)
    union = float((a + b - a * b).sum())
    if union == 0.0:
        return 1.0
    return float((a * b).sum()) / union


def _synthetic_inputs(
    visual_in_dims: Sequence[int],
    llm_dim: int,
    image_size: int,
    grid_hw: Tuple[int, int],
    num_queries: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> Dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    image = torch.rand(1, 3, image_size, image_size, generator=generator) * 2.0 - 1.0
    features = [
        torch.rand(1, int(dim), int(grid_hw[0]), int(grid_hw[1]), generator=generator)
        for dim in visual_in_dims
    ]
    t_seg = torch.rand(int(num_queries), int(llm_dim), generator=generator)
    side = int(num_queries) ** 0.5
    boxes = []
    for index in range(int(num_queries)):
        x = (index % max(1, int(side))) / max(1, float(side))
        y = (index // max(1, int(side))) / max(1, float(side))
        step = 1.0 / max(1.0, float(side))
        boxes.append([x + 0.04, y + 0.04, x + step - 0.04, y + step - 0.04])
    boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
    return {
        "image": image.to(device=device, dtype=dtype),
        "visual_features_2d": [f.to(device=device, dtype=dtype) for f in features],
        "t_seg": t_seg.to(device=device, dtype=dtype),
        "boxes01": boxes_tensor.to(device=device, dtype=dtype),
        "grid_hw": (int(grid_hw[0]), int(grid_hw[1])),
    }


def benchmark_mask_decoder(
    checkpoint_path: Optional[Path | str] = None,
    *,
    device: Optional[torch.device | str] = None,
    refine_modes: Sequence[str] = REFINE_MODES,
    image_size: int = 1024,
    grid_hw: Optional[Tuple[int, int]] = None,
    num_queries: int = 4,
    repeats: int = 3,
    warmup: int = 1,
    seed: int = 1234,
    inputs: Optional[Mapping[str, Any]] = None,
    iou_threshold: float = 0.99,
) -> Dict[str, Any]:
    """Time every refinement mode and verify ROI S/1 fidelity.

    ``inputs`` accepts real decoder kwargs (``image``, ``visual_features_2d``,
    ``t_seg``, ``boxes01``, ``grid_hw``) captured from the engine.  Without them
    the run uses deterministic uniform tensors, so the timings measure the real
    kernels on the real checkpoint while the masks themselves are meaningless.
    """
    requested = [resolve_refine_mode(mode) for mode in refine_modes]
    if "full_s1" not in requested or "roi_s1" not in requested:
        raise ValueError("benchmark needs both 'full_s1' and 'roi_s1' to verify fidelity")
    if int(repeats) < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    resolved_device = torch.device(device) if device is not None else torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    decoder = load_mask_decoder(checkpoint_path, device=resolved_device, dtype=torch.float32)
    grid = (int(grid_hw[0]), int(grid_hw[1])) if grid_hw else (
        max(1, int(image_size) // 32),
        max(1, int(image_size) // 32),
    )
    if inputs is None:
        batch = _synthetic_inputs(
            decoder.visual_in_dims,
            decoder.llm_dim,
            image_size,
            grid,
            num_queries,
            resolved_device,
            torch.float32,
            seed,
        )
        input_source = "synthetic-uniform"
    else:
        batch = {
            key: ([t.to(resolved_device, torch.float32) for t in value]
                  if isinstance(value, list) else
                  value.to(resolved_device, torch.float32) if torch.is_tensor(value) else value)
            for key, value in inputs.items()
        }
        input_source = "captured"

    def synchronize() -> None:
        if resolved_device.type == "mps":
            torch.mps.synchronize()
        elif resolved_device.type == "cuda":
            torch.cuda.synchronize()

    timings: Dict[str, float] = {}
    outputs: Dict[str, Dict[str, torch.Tensor]] = {}
    with torch.inference_mode():
        for mode in requested:
            for _ in range(max(0, int(warmup))):
                decoder(**batch, refine_mode=mode)
            synchronize()
            best = float("inf")
            result: Dict[str, torch.Tensor] = {}
            for _ in range(int(repeats)):
                started = time.perf_counter()
                result = decoder(**batch, refine_mode=mode)
                synchronize()
                best = min(best, time.perf_counter() - started)
            timings[mode] = best * 1e3
            outputs[mode] = {key: value.detach().float().cpu() for key, value in result.items()}

    full = outputs["full_s1"]
    roi = outputs["roi_s1"]
    iou_s1 = iou_from_logits(full["mask_logits"], roi["mask_logits"])
    iou_s1_prob = iou_from_logits(full["mask_logits"].sigmoid(), roi["mask_logits"].sigmoid(), 0.5)
    per_query = [
        iou_from_logits(full["mask_logits"][index], roi["mask_logits"][index])
        for index in range(int(full["mask_logits"].shape[0]))
    ]
    report: Dict[str, Any] = {
        "checkpoint": str(Path(checkpoint_path).expanduser() if checkpoint_path else default_checkpoint_path()),
        "device": str(resolved_device),
        "dtype": "float32",
        "input_source": input_source,
        "image_size": int(batch["image"].shape[-1]),
        "grid_hw": [int(v) for v in batch["grid_hw"]],
        "num_queries": int(batch["boxes01"].shape[0]),
        "repeats": int(repeats),
        "timings_ms": {mode: timings[mode] for mode in requested},
        "s1_iou_full_vs_roi": iou_s1,
        "s1_iou_full_vs_roi_probability": iou_s1_prob,
        "s1_iou_per_query": per_query,
        "s1_logit_max_abs_delta": float(
            (full["mask_logits"] - roi["mask_logits"]).abs().max()
        ),
        "s1_s1_gap_inside_roi": "refined region only; outside it roi_s1 equals full_s1 by construction",
        "iou_threshold": float(iou_threshold),
    }
    if "fast_s2" in outputs:
        fast = outputs["fast_s2"]
        report["fast_s2_returns_identical_pair"] = bool(
            torch.equal(fast["mask_logits"], fast["mask_logits_aux"])
        )
        report["fast_s2_s2_matches_full_s1_s2"] = bool(
            torch.equal(fast["mask_logits_aux"], full["mask_logits_aux"])
        )
    if iou_s1 < float(iou_threshold):
        raise RuntimeError(
            f"roi_s1 S/1 IoU {iou_s1:.6f} is below the required {float(iou_threshold):.3f}; "
            f"per-query={[round(value, 6) for value in per_query]}, "
            f"timings_ms={ {mode: round(value, 1) for mode, value in timings.items()} }, "
            f"input_source={input_source}"
        )
    return report


def _main(argv: Sequence[str]) -> int:
    import json

    checkpoint = argv[1] if len(argv) > 1 else None
    report = benchmark_mask_decoder(checkpoint)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - manual benchmark entry point
    import sys

    raise SystemExit(_main(sys.argv))
