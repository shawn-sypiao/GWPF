# FNP Light 两路融合：标量(SCADA+CERRA)、矢量(SCADA+CERRA)。
from __future__ import annotations

import torch
import torch.nn as nn

from .utils import _nan_to_num, _nan_to_num_complex


class FuseThenFFT(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3):
        super().__init__()
        self.d_model = int(d_model)
        self.logit_s = nn.Parameter(torch.tensor(0.0))
        self.logit_v = nn.Parameter(torch.tensor(0.0))
        pad = kernel_size // 2
        self.smooth = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z_scada_s, z_scada_v, z_cerra_s, z_cerra_v):
        B, L, N, D = z_scada_s.shape
        w_s = torch.sigmoid(self.logit_s)
        w_v = torch.sigmoid(self.logit_v)
        z_s = w_s * z_scada_s + (1.0 - w_s) * z_cerra_s
        z_v = w_v * z_scada_v + (1.0 - w_v) * z_cerra_v
        z_s = _nan_to_num(z_s, nan=0.0, posinf=0.0, neginf=0.0)
        z_v = _nan_to_num(z_v, nan=0.0, posinf=0.0, neginf=0.0)
        z_s = z_s.permute(0, 2, 1, 3)
        z_v = z_v.permute(0, 2, 1, 3)
        z_s_f = _nan_to_num_complex(torch.fft.rfft(z_s, dim=2))
        z_v_f = _nan_to_num_complex(torch.fft.rfft(z_v, dim=2))
        z_s = torch.fft.irfft(z_s_f, n=L, dim=2)
        z_v = torch.fft.irfft(z_v_f, n=L, dim=2)
        z_s = z_s.permute(0, 2, 1, 3)
        z_v = z_v.permute(0, 2, 1, 3)
        z = z_s + z_v
        z2 = z.permute(0, 2, 3, 1).reshape(B * N, D, L)
        z2 = self.smooth(z2).reshape(B, N, D, L).permute(0, 3, 1, 2)
        out = self.norm(z + z2)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class FFTThenFuse(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3):
        super().__init__()
        self.d_model = int(d_model)
        self.logit_s = nn.Parameter(torch.tensor(0.0))
        self.logit_v = nn.Parameter(torch.tensor(0.0))
        pad = kernel_size // 2
        self.smooth = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z_scada_s, z_scada_v, z_cerra_s, z_cerra_v):
        B, L, N, D = z_scada_s.shape
        w_s = torch.sigmoid(self.logit_s)
        w_v = torch.sigmoid(self.logit_v)

        def to_freq(z):
            z = z.permute(0, 2, 1, 3)
            return _nan_to_num_complex(torch.fft.rfft(z, dim=2))

        z_scada_s_f = to_freq(z_scada_s)
        z_cerra_s_f = to_freq(z_cerra_s)
        z_scada_v_f = to_freq(z_scada_v)
        z_cerra_v_f = to_freq(z_cerra_v)
        z_s_f = w_s * z_scada_s_f + (1.0 - w_s) * z_cerra_s_f
        z_v_f = w_v * z_scada_v_f + (1.0 - w_v) * z_cerra_v_f
        z_s_f = _nan_to_num_complex(z_s_f)
        z_v_f = _nan_to_num_complex(z_v_f)
        z_s = torch.fft.irfft(z_s_f, n=L, dim=2).permute(0, 2, 1, 3)
        z_v = torch.fft.irfft(z_v_f, n=L, dim=2).permute(0, 2, 1, 3)
        z = z_s + z_v
        z2 = z.permute(0, 2, 3, 1).reshape(B * N, D, L)
        z2 = self.smooth(z2).reshape(B, N, D, L).permute(0, 3, 1, 2)
        out = self.norm(z + z2)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
