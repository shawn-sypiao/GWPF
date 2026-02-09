# FNP Light 自包含工具：不依赖 models.fnp。
from __future__ import annotations

import torch


def _nan_to_num(
    x: torch.Tensor,
    nan: float = 0.0,
    posinf: float = 0.0,
    neginf: float = 0.0,
) -> torch.Tensor:
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def _nan_to_num_complex(z: torch.Tensor) -> torch.Tensor:
    zr = _nan_to_num(z.real, nan=0.0, posinf=0.0, neginf=0.0)
    zi = _nan_to_num(z.imag, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.complex(zr, zi)


def _safe_softmax(logits: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    x = _nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    e = _nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
    s = e.sum(dim=dim, keepdim=True)
    return e / (s + eps)


def _wind_uv_from_speed_dir_sincos(
    speed: torch.Tensor,
    dir_sin: torch.Tensor,
    dir_cos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    u = -speed * dir_sin
    v = -speed * dir_cos
    return u, v
