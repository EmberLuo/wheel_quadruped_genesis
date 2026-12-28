"""Utility helpers shared across environment layers."""

from __future__ import annotations

import torch


def gs_rand_float(lower: float, upper: float, shape, device: torch.device) -> torch.Tensor:
    """Generate random floating point values in ``[lower, upper]``."""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


def adjust_scale(
    error: torch.Tensor,
    lower_err: float,
    upper_err: float,
    scale: torch.Tensor,
    scale_step: float,
    min_range: float,
    range_cfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adjust curriculum scaling coefficients based on a tracking error."""
    min_condition = error < lower_err
    max_condition = error > upper_err
    scale[min_condition] += scale_step
    scale[max_condition] -= scale_step
    scale.clamp_(min_range, 1)
    range_min, range_max = range_cfg
    return scale * range_min, scale * range_max


def get_relative_terrain_pos(
    base_pos: torch.Tensor, terrain_height: torch.Tensor, horizontal_scale: float
) -> torch.Tensor:
    """Perform bilinear interpolation on the terrain to compute relative height."""
    if terrain_height is None:
        return base_pos
    base_pos = base_pos.clone()
    x, y = base_pos[:, 0], base_pos[:, 1]
    fx, fy = x / horizontal_scale, y / horizontal_scale
    outside = (fx < 0) | (fy < 0) | (fx > terrain_height.shape[1]-1) | (fy > terrain_height.shape[0]-1)
    x0 = torch.floor(fx).int()
    x1 = torch.min(x0 + 1, torch.full_like(x0, terrain_height.shape[1] - 1))
    y0 = torch.floor(fy).int()
    y1 = torch.min(y0 + 1, torch.full_like(y0, terrain_height.shape[0] - 1))
    x0 = torch.clamp(x0, 0, terrain_height.shape[1] - 1)
    x1 = torch.clamp(x1, 0, terrain_height.shape[1] - 1)
    y0 = torch.clamp(y0, 0, terrain_height.shape[0] - 1)
    y1 = torch.clamp(y1, 0, terrain_height.shape[0] - 1)
    Q11 = terrain_height[y0, x0]
    Q21 = terrain_height[y0, x1]
    Q12 = terrain_height[y1, x0]
    Q22 = terrain_height[y1, x1]
    wx = fx - x0
    wy = fy - y0
    height = (1 - wx) * (1 - wy) * Q11 + wx * (1 - wy) * Q21 + (1 - wx) * wy * Q12 + wx * wy * Q22
    base_pos[:, 2] = base_pos[:, 2] - height.masked_fill(outside, 0)
    return base_pos


__all__ = [
    "gs_rand_float",
    "adjust_scale",
    "get_relative_terrain_pos",
]
