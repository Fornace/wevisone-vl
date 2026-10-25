"""DINO multi-scale deformable attention (pure PyTorch implementation).

Sampling runs through ``F.grid_sample``.  Two things keep it sync-free and fast
on Apple Silicon:

* level geometry arrives as ``grid_hw`` (or as host-resident shape metadata), so
  no ``.tolist()``/``.item()`` ever reads a value off the accelerator;
* when every level shares one ``(H, W)`` grid, which is the case for the four
  pre-merge ViT levels of WeVisOne-VL, all levels are sampled by a single
  batched ``grid_sample`` call instead of one call per level.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LevelShapes = List[Tuple[int, int]]


def host_level_shapes(spatial_shapes: torch.Tensor) -> LevelShapes:
    """Per-level ``(H, W)`` read from host-resident shape metadata.

    Producers keep ``spatial_shapes`` on the CPU (see
    ``mask_decoder._spatial_metadata``), so this never synchronises.  An
    accelerator-resident tensor is moved once instead of per level.
    """
    if spatial_shapes.device.type != "cpu":
        spatial_shapes = spatial_shapes.detach().to("cpu")
    if spatial_shapes.ndim != 2 or spatial_shapes.shape[-1] != 2:
        raise ValueError(
            f"spatial_shapes must be [levels, 2], got {tuple(spatial_shapes.shape)}"
        )
    shapes = [(int(height), int(width)) for height, width in spatial_shapes.tolist()]
    if any(height <= 0 or width <= 0 for height, width in shapes):
        raise ValueError(f"spatial shapes must be positive, got {shapes}")
    return shapes


def resolve_level_shapes(
    spatial_shapes: torch.Tensor,
    num_levels: int,
    grid_hw: Optional[Tuple[int, int]] = None,
) -> LevelShapes:
    """Level geometry for ``num_levels`` levels, preferring the shared grid."""
    num_levels = int(num_levels)
    if grid_hw is not None:
        height, width = int(grid_hw[0]), int(grid_hw[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"grid_hw must be positive, got {grid_hw}")
        return [(height, width)] * num_levels
    shapes = host_level_shapes(spatial_shapes)
    if len(shapes) != num_levels:
        raise ValueError(f"expected {num_levels} spatial levels, got {len(shapes)}")
    return shapes


def _sample_same_scale(
    value: torch.Tensor,
    shape: Tuple[int, int],
    sampling_grids: torch.Tensor,
    num_heads: int,
    num_levels: int,
) -> torch.Tensor:
    """Sample every equally sized level with one batched ``grid_sample``."""
    height, width = int(shape[0]), int(shape[1])
    batch, head_dim = int(value.shape[0]), int(value.shape[-1])
    num_queries = int(sampling_grids.shape[1])
    num_points = int(sampling_grids.shape[4])
    tokens = height * width
    if int(value.shape[1]) != num_levels * tokens:
        raise ValueError(
            f"same-scale attention expects {num_levels * tokens} tokens for "
            f"{num_levels} levels of {height}x{width}, got {int(value.shape[1])}"
        )
    planes = value.reshape(batch, num_levels, tokens, num_heads, head_dim)
    planes = planes.permute(0, 3, 1, 2, 4).reshape(
        batch * num_heads * num_levels, tokens, head_dim
    )
    planes = planes.transpose(1, 2).reshape(
        batch * num_heads * num_levels, head_dim, height, width
    )
    grids = sampling_grids.permute(0, 2, 3, 1, 4, 5).reshape(
        batch * num_heads * num_levels, num_queries, num_points, 2
    )
    sampled = F.grid_sample(
        planes.float(),
        grids.float(),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    sampled = sampled.reshape(
        batch, num_heads, num_levels, head_dim, num_queries, num_points
    )
    sampled = sampled.permute(0, 1, 3, 4, 2, 5)
    return sampled.reshape(
        batch * num_heads, head_dim, num_queries, num_levels * num_points
    )


def multi_scale_deformable_attn_pytorch(
    value: torch.Tensor,
    spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    grid_hw: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Device-agnostic implementation built on ``F.grid_sample``."""
    batch, _, num_heads, head_dim = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    shapes = resolve_level_shapes(spatial_shapes, num_levels, grid_hw)
    sampling_grids = sampling_locations.mul(2.0).sub(1.0)
    if all(shape == shapes[0] for shape in shapes):
        sampled = _sample_same_scale(value, shapes[0], sampling_grids, num_heads, num_levels)
    else:
        value_levels = value.split([height * width for height, width in shapes], dim=1)
        sampled_per_level = []
        for level, (height, width) in enumerate(shapes):
            value_l = value_levels[level]
            value_l = value_l.permute(0, 2, 3, 1).reshape(
                batch * num_heads, head_dim, height, width
            )
            grid_l = sampling_grids[:, :, :, level]
            grid_l = grid_l.permute(0, 2, 1, 3, 4).reshape(
                batch * num_heads, num_queries, num_points, 2
            )
            sampled_per_level.append(
                F.grid_sample(
                    value_l.float(),
                    grid_l.float(),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
            )
        sampled = torch.stack(sampled_per_level, dim=-2).flatten(-2)
    weights = attention_weights.permute(0, 2, 1, 3, 4)
    weights = weights.reshape(batch * num_heads, 1, num_queries, num_levels * num_points)
    output = (sampled * weights.float()).sum(-1)
    output = output.reshape(batch, num_heads * head_dim, num_queries).transpose(1, 2)
    return output.to(dtype=value.dtype)


class MultiScaleDeformableAttention(nn.Module):
    """The MSDeformAttn module used by DINO encoder and decoder layers."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_levels: int = 4,
        num_heads: int = 8,
        num_points: int = 4,
    ):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f"embed_dim={embed_dim} not divisible by heads={num_heads}")
        self.embed_dim = int(embed_dim)
        self.num_levels = int(num_levels)
        self.num_heads = int(num_heads)
        self.num_points = int(num_points)
        self.sampling_offsets = nn.Linear(
            embed_dim, num_heads * num_levels * num_points * 2
        )
        self.attention_weights = nn.Linear(
            embed_dim, num_heads * num_levels * num_points
        )
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.sampling_offsets.weight)
        theta = torch.arange(self.num_heads, dtype=torch.float32)
        theta = theta * (2.0 * math.pi / self.num_heads)
        grid = torch.stack([theta.cos(), theta.sin()], dim=-1)
        grid = grid / grid.abs().amax(dim=-1, keepdim=True)
        grid = grid.view(self.num_heads, 1, 1, 2).repeat(
            1, self.num_levels, self.num_points, 1
        )
        for point in range(self.num_points):
            grid[:, :, point] *= point + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        input_flatten: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        input_padding_mask: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        batch, num_queries, _ = query.shape
        batch_value, input_len, _ = input_flatten.shape
        if batch != batch_value:
            raise ValueError(f"query batch {batch} != value batch {batch_value}")
        shapes = resolve_level_shapes(spatial_shapes, self.num_levels, grid_hw)
        expected = sum(height * width for height, width in shapes)
        if expected != input_len:
            raise ValueError(
                f"spatial shapes contain {expected} tokens, got {input_len}"
            )
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)
        value = value.view(
            batch, input_len, self.num_heads, self.embed_dim // self.num_heads
        )
        offsets = self.sampling_offsets(query).view(
            batch,
            num_queries,
            self.num_heads,
            self.num_levels,
            self.num_points,
            2,
        )
        weights = self.attention_weights(query).view(
            batch, num_queries, self.num_heads, self.num_levels * self.num_points
        )
        weights = weights.softmax(-1).view(
            batch, num_queries, self.num_heads, self.num_levels, self.num_points
        )
        if reference_points.shape[-1] == 2:
            normalizer = torch.tensor(
                [[width, height] for height, width in shapes],
                device=query.device,
                dtype=query.dtype,
            )
            locations = (
                reference_points[:, :, None, :, None]
                + offsets / normalizer[None, None, None, :, None]
            )
        elif reference_points.shape[-1] == 4:
            locations = (
                reference_points[:, :, None, :, None, :2]
                + offsets
                / float(self.num_points)
                * reference_points[:, :, None, :, None, 2:]
                * 0.5
            )
        else:
            raise ValueError("reference_points last dimension must be 2 or 4")
        output = multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, locations, weights, grid_hw=grid_hw
        )
        return self.output_proj(output.to(dtype=query.dtype))
