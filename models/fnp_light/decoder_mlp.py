# FNP Light 解码器
# DecoderMLP: z (B,L,N,D) -> 时间池化 -> MLP -> (B,6,N)，供其他模型复用。
# DecoderMLPLight: z (B, 2K+2N, D) -> flatten -> MLP((2K+2N)*D -> N*H_out) -> (B, H_out, N)。
from __future__ import annotations

import torch
import torch.nn as nn

from .utils import _nan_to_num


class DecoderMLP(nn.Module):
    """z (B,L,N,D) -> 时间池化 -> MLP -> (B,6,N)，供其他模型复用。"""
    def __init__(self, d_model: int, hidden: int | None = None, pool: str = "last"):
        super().__init__()
        self.d_model = int(d_model)
        self.pool = str(pool)
        h = int(hidden) if hidden is not None else max(64, self.d_model * 2)
        self.mlp = nn.Sequential(
            nn.Linear(self.d_model, h),
            nn.ReLU(),
            nn.Linear(h, 6),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        B, L, N, D = z.shape
        if self.pool == "last":
            h = z[:, -1, :, :]
        else:
            h = z.mean(dim=1)
        out = self.mlp(h)
        return out.permute(0, 2, 1)


class DecoderMLPLight(nn.Module):
    """
    FNP Light 专用：z (B, 2K+2N, D) 整段 flatten 成 (B, (2K+2N)*D)，
    用一个 MLP 映射为 N*H_out，再 reshape 成 (B, N, H_out) -> (B, H_out, N)。
    """
    def __init__(
        self,
        d_model: int,
        K: int,
        N: int,
        H_out: int = 6,
        hidden: int = 64,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.K = int(K)
        self.N = int(N)
        self.H_out = int(H_out)
        in_dim = (2 * K + 2 * N) * d_model
        out_dim = N * H_out
        h = int(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.ReLU(),
            nn.Linear(h, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        B, L, D = z.shape
        if L != self.K + self.N + self.K + self.N:
            raise RuntimeError(f"DecoderMLPLight 期望 z 第二维 2K+2N={self.K + self.N + self.K + self.N}，当前 L={L}")
        x = z.flatten(1)
        out = self.mlp(x)
        return out.view(B, self.N, self.H_out).permute(0, 2, 1)


class Decoder4DMLP(nn.Module):
    """
    4D 解码器：输入 (B, d_t, 2K+2N, D)，逐维映射 D->1、d_t->H_out、2K+2N->N，输出 (B, H_out, N)。
    参数量小于 DecoderMLPLight，需编码器在 use_4d 且 fusion_before_fft 时返回 4D。
    """

    def __init__(
        self,
        d_model: int,
        d_t: int,
        K: int,
        N: int,
        H_out: int = 6,
        d_hidden: int = 128,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_t = int(d_t)
        self.K = int(K)
        self.N = int(N)
        self.H_out = int(H_out)
        L_path = 2 * self.K + 2 * self.N
        hidden = max(1, int(d_hidden))
        self.mlp_d = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.linear_t = nn.Linear(d_t, H_out)
        self.linear_path = nn.Linear(L_path, N)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, d_t, 2K+2N, D)
        z = _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.mlp_d(z)
        x = x.permute(0, 2, 3, 1)
        x = self.linear_t(x)
        x = x.permute(0, 3, 1, 2)
        x = x.permute(0, 1, 3, 2)
        x = self.linear_path(x)
        return x.squeeze(2)
