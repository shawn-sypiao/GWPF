# FNP Light 解码器：z (B,L,N,D) -> LSTM 沿时间 -> (B,6,N)（可选，当前 FNP Light 主用 DecoderMLPLight）
from __future__ import annotations

import torch
import torch.nn as nn

from .utils import _nan_to_num


class DecoderLSTM(nn.Module):
    def __init__(self, d_model: int, hidden: int | None = None, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.d_model = int(d_model)
        h = int(hidden) if hidden is not None else max(64, self.d_model * 2)
        self.lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=h,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(h, 6)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        B, L, N, D = z.shape
        z = z.permute(0, 2, 1, 3).reshape(B * N, L, D)
        _, (h_n, _) = self.lstm(z)
        h = h_n[-1]
        out = self.proj(h).reshape(B, N, 6)
        return out.permute(0, 2, 1)
