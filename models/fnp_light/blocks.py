# FNP Light 自包含基础块：SetConv、NFL、FuncRep、GridEncoder、HorizonPool，不依赖 models.fnp。
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import _nan_to_num, _nan_to_num_complex, _safe_softmax


class SetConv(nn.Module):
    def __init__(self, din, dout, topk: int | None = None, attn_drop: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(din, dout)
        self.log_lt = nn.Parameter(torch.tensor(0.0))
        self.log_ls = nn.Parameter(torch.tensor(0.0))
        self.topk = None if topk is None else int(topk)
        self.drop = nn.Dropout(p=float(attn_drop))

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, P, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        coords = coords.to(x.device)
        coords = _nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

        h = self.proj(x)
        t = coords[:, 0:1]
        xy = coords[:, 1:3]
        dt = t - t.t()
        dxy = xy[:, None, :] - xy[None, :, :]

        lt = torch.exp(self.log_lt) + 1e-6
        ls = torch.exp(self.log_ls) + 1e-6
        dist2 = (dt / lt) ** 2 + (dxy[..., 0] / ls) ** 2 + (dxy[..., 1] / ls) ** 2
        dist2 = _nan_to_num(dist2, nan=0.0, posinf=1e6, neginf=0.0)

        K = torch.exp(-0.5 * dist2)
        K = _nan_to_num(K, nan=0.0, posinf=0.0, neginf=0.0)
        if self.topk is not None and self.topk < P:
            _, topi = torch.topk(K, k=self.topk, dim=-1)
            mask = torch.zeros_like(K)
            mask.scatter_(-1, topi, 1.0)
            K = K * mask

        W = K / (K.sum(dim=-1, keepdim=True) + 1e-6)
        W = self.drop(W)
        W = W / (W.sum(dim=-1, keepdim=True) + 1e-6)
        W = _nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
        out = torch.einsum("pq,bqd->bpd", W, h)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class SetConvSpatial(nn.Module):
    """
    仅在空间 (x, y) 上做 SetConv，不含时间维。用于「空间 SetConv + 时间独立处理」。
    输入: x (B, P, D), coords (P, 2) 每行 (x, y)。
    核: dist2 = (dx/ls)^2 + (dy/ls)^2，不做时间混合。
    """

    def __init__(self, din: int, dout: int, topk: int | None = None, attn_drop: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(din, dout)
        self.log_ls = nn.Parameter(torch.tensor(0.0))
        self.topk = None if topk is None else int(topk)
        self.drop = nn.Dropout(p=float(attn_drop))

    def forward(self, x: torch.Tensor, coords_xy: torch.Tensor) -> torch.Tensor:
        B, P, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        coords_xy = coords_xy.to(x.device)
        coords_xy = _nan_to_num(coords_xy, nan=0.0, posinf=0.0, neginf=0.0)
        if coords_xy.dim() != 2 or coords_xy.size(-1) != 2:
            raise RuntimeError(f"SetConvSpatial expects coords_xy (P, 2), got {tuple(coords_xy.shape)}")
        if coords_xy.size(0) != P:
            raise RuntimeError(f"SetConvSpatial coords_xy size {coords_xy.size(0)} != x P={P}")

        h = self.proj(x)
        xy = coords_xy
        dxy = xy[:, None, :] - xy[None, :, :]

        ls = torch.exp(self.log_ls) + 1e-6
        dist2 = (dxy[..., 0] / ls) ** 2 + (dxy[..., 1] / ls) ** 2
        dist2 = _nan_to_num(dist2, nan=0.0, posinf=1e6, neginf=0.0)

        K = torch.exp(-0.5 * dist2)
        K = _nan_to_num(K, nan=0.0, posinf=0.0, neginf=0.0)
        if self.topk is not None and self.topk < P:
            _, topi = torch.topk(K, k=self.topk, dim=-1)
            mask = torch.zeros_like(K)
            mask.scatter_(-1, topi, 1.0)
            K = K * mask

        W = K / (K.sum(dim=-1, keepdim=True) + 1e-6)
        W = self.drop(W)
        W = W / (W.sum(dim=-1, keepdim=True) + 1e-6)
        W = _nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
        out = torch.einsum("pq,bqd->bpd", W, h)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NeuralFourierLayer(nn.Module):
    """频域 complex_linear + gain（前 K 模），时域 conv 残差，norm(y + y2)。"""

    def __init__(self, d_model: int, modes: int = 8, kernel_size: int = 3, spectral_drop: float = 0.0):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.Wr = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.Wi = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(modes))
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear(self, x_fft: torch.Tensor) -> torch.Tensor:
        xr, xi = x_fft.real, x_fft.imag
        Kf = x_fft.size(2)
        Wr, Wi = self.Wr[:Kf], self.Wi[:Kf]
        yr = torch.einsum("bnkd,kdf->bnkf", xr, Wr) - torch.einsum("bnkd,kdf->bnkf", xi, Wi)
        yi = torch.einsum("bnkd,kdf->bnkf", xr, Wi) + torch.einsum("bnkd,kdf->bnkf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, D = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_fft = torch.fft.rfft(x, dim=2)
        x_fft = _nan_to_num_complex(x_fft)
        Lf = x_fft.shape[2]
        K = min(self.modes, Lf)

        y_fft = x_fft.clone()
        if K > 0:
            mix = self._complex_linear(x_fft[:, :, :K, :])
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, 1, K, 1)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, 1, K, 1), device=x.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft[:, :, :K, :] = x_fft[:, :, :K, :] + gain * mix

        y = torch.fft.irfft(y_fft, n=L, dim=2)
        y = _nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y2 = x.permute(0, 1, 3, 2).reshape(B * N, D, L)
        y2 = self.conv(y2).reshape(B, N, D, L).permute(0, 1, 3, 2)
        y2 = _nan_to_num(y2, nan=0.0, posinf=0.0, neginf=0.0)
        out = self.norm(y + y2)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NeuralFourierLayerHidden(nn.Module):
    """
    FNP Light 用：在 hidden 维（最后一维 D）上做 FFT；过完 FFT 后分两路：一路过 Linear（频域）再 iRFFT，一路过 iRFFT 再 Conv。
    三路相加：Identity(x) + (FFT→Linear→iRFFT) + (FFT→iRFFT→Conv)。
    输入 (B, L, D)，输出 (B, L, D)。
    """

    def __init__(self, d_model: int, modes: int = 8, kernel_size: int = 3, spectral_drop: float = 0.0, residual_scale: float = 1.0):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.residual_scale = float(residual_scale)
        Df = d_model // 2 + 1
        self.Df = Df
        self.Wr = nn.Parameter(torch.randn(Df, Df) * 0.02)
        self.Wi = nn.Parameter(torch.randn(Df, Df) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(Df))
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear(self, x_fft: torch.Tensor, K: int) -> torch.Tensor:
        """x_fft (B, L, K) complex → (B, L, K) complex，用 Wr, Wi (K, K)。"""
        xr, xi = x_fft.real, x_fft.imag
        Wr = self.Wr[:K, :K]
        Wi = self.Wi[:K, :K]
        yr = torch.einsum("blk,kf->blf", xr, Wr) - torch.einsum("blk,kf->blf", xi, Wi)
        yi = torch.einsum("blk,kf->blf", xr, Wi) + torch.einsum("blk,kf->blf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_fft = torch.fft.rfft(x, dim=-1)
        x_fft = _nan_to_num_complex(x_fft)
        Df = x_fft.size(-1)
        K = min(self.modes, Df)

        y_fft = x_fft.clone()
        if K > 0:
            mix = self._complex_linear(x_fft[:, :, :K], K)
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, 1, K)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, 1, K), device=x.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft[:, :, :K] = x_fft[:, :, :K] + gain * mix

        # 过完 FFT 后两路：一路 Linear 再 iRFFT，一路 iRFFT 再 Conv
        y_linear = torch.fft.irfft(y_fft, n=D, dim=-1)
        y_linear = _nan_to_num(y_linear, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = torch.fft.irfft(x_fft, n=D, dim=-1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = self.conv(y_conv.permute(0, 2, 1)).permute(0, 2, 1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        # 三路：Identity + residual_scale * (FFT→Linear→iRFFT + FFT→iRFFT→Conv)，使深层贡献递减、2-3 层最优
        out = self.norm(x + self.residual_scale * (y_linear + y_conv))
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NeuralFourierLayerSeqDim(nn.Module):
    """
    FFT 做在序列维 L（路径/节点顺序）上，而非 hidden 维 D。
    语义：低频 = 沿路径平滑变化，高频 = 沿路径快速振荡，与 FNO/空间谱一致。
    输入 (B, L, D)，rfft(dim=1) → (B, Lf, D)；对前 modes 个频率在 D 维做 complex linear，再 irfft。
    两路：Identity + (FFT→Linear→iRFFT) + (FFT→iRFFT→Conv along L)。
    """

    def __init__(self, d_model: int, modes: int = 8, kernel_size: int = 3, spectral_drop: float = 0.0, residual_scale: float = 1.0):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.residual_scale = float(residual_scale)
        # 每个频率 mode 一个 (D, D) 的复线性：Wr, Wi (modes, D, D)
        self.Wr = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.Wi = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(modes))
        pad = kernel_size // 2
        # conv 沿序列维 L：(B, L, D) -> (B, D, L) -> Conv1d
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear_modes(self, x_fft: torch.Tensor, K: int) -> torch.Tensor:
        """x_fft (B, K, D) complex，对每个 mode k 做 (D,D) 复线性 → (B, K, D)。"""
        xr, xi = x_fft.real, x_fft.imag
        Wr = self.Wr[:K]
        Wi = self.Wi[:K]
        # (B, K, D) @ (K, D, D) -> (B, K, D)
        yr = torch.einsum("bkd,kdf->bkf", xr, Wr) - torch.einsum("bkd,kdf->bkf", xi, Wi)
        yi = torch.einsum("bkd,kdf->bkf", xr, Wi) + torch.einsum("bkd,kdf->bkf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_fft = torch.fft.rfft(x, dim=1)
        x_fft = _nan_to_num_complex(x_fft)
        Lf = x_fft.size(1)
        K = min(self.modes, Lf)

        y_fft = x_fft.clone()
        if K > 0:
            mix = self._complex_linear_modes(x_fft[:, :K, :], K)
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, K, 1)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, K, 1), device=x.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft[:, :K, :] = x_fft[:, :K, :] + gain * mix

        y_linear = torch.fft.irfft(y_fft, n=L, dim=1)
        y_linear = _nan_to_num(y_linear, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = torch.fft.irfft(x_fft, n=L, dim=1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = self.conv(y_conv.permute(0, 2, 1)).permute(0, 2, 1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        out = self.norm(x + self.residual_scale * (y_linear + y_conv))
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class TemporalFreqMixLayer(nn.Module):
    """
    在时间维上做 FFT，在频域混合前 K 个时间频率 mode，再 iRFFT 回时间。
    输入 (B, Lf, L_nodes, D)，输出 (B, L, L_nodes, D)。Lf = L//2+1。
    用于 time_expand_fft：时间不压缩，在时间频率上融合，体现「频域融合有用」。
    """

    def __init__(self, L: int, d_model: int, modes: int = 8, spectral_drop: float = 0.0, residual_scale: float = 1.0):
        super().__init__()
        self.L = int(L)
        self.Lf = L // 2 + 1
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.residual_scale = float(residual_scale)
        K = min(modes, self.Lf)
        self.Wr = nn.Parameter(torch.randn(self.Lf, self.Lf) * 0.02)
        self.Wi = nn.Parameter(torch.randn(self.Lf, self.Lf) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(self.Lf))
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear_freq(self, x_fft: torch.Tensor, K: int) -> torch.Tensor:
        """(B, Lf, L_nodes, D) 沿 dim=1(Lf) 做复线性，只更新前 K 个 mode。"""
        xr, xi = x_fft.real, x_fft.imag
        Wr = self.Wr[:K, :K]
        Wi = self.Wi[:K, :K]
        yr = torch.einsum("bfnd,fg->bgnd", xr[..., :K, :, :], Wr) - torch.einsum("bfnd,fg->bgnd", xi[..., :K, :, :], Wi)
        yi = torch.einsum("bfnd,fg->bgnd", xr[..., :K, :, :], Wi) + torch.einsum("bfnd,fg->bgnd", xi[..., :K, :, :], Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, x_fft: torch.Tensor) -> torch.Tensor:
        """x_fft (B, Lf, L_nodes, D) complex → (B, L, L_nodes, D)."""
        B, Lf, L_nodes, D = x_fft.shape
        x_fft = _nan_to_num_complex(x_fft)
        K = min(self.modes, Lf)
        y_fft = x_fft.clone()
        if K > 0:
            mix = self._complex_linear_freq(x_fft, K)
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, K, 1, 1)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, K, 1, 1), device=x_fft.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft[:, :K] = x_fft[:, :K] + self.residual_scale * (gain * mix)
        y = torch.fft.irfft(y_fft, n=self.L, dim=1)
        y = _nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return self.norm(y)


class NeuralFourierLayer4DTime(nn.Module):
    """
    4D 进入 NFL：输入 (B, L, L_path, D)，在时间维 dim=1 做 FFT，频域混合前 K 个 mode 后 iRFFT，输出 (B, L, L_path, D)。
    """

    def __init__(self, L: int, d_model: int, modes: int = 8, spectral_drop: float = 0.0, residual_scale: float = 1.0):
        super().__init__()
        self.L = int(L)
        self._temporal = TemporalFreqMixLayer(L, d_model, modes=modes, spectral_drop=spectral_drop, residual_scale=residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, L, L_path, D) -> (B, L, L_path, D)."""
        x_fft = _nan_to_num_complex(torch.fft.rfft(x, dim=1))
        return self._temporal(x_fft)


class NeuralFourierLayer4DTimeDomain(nn.Module):
    """
    4D NFL 的时域版本：不做 FFT，保留 linear/conv 结构——用沿时间维与路径维的 1D Conv 替代频域 linear，
    out = norm(x + residual_scale * (conv_linear(x) + conv_conv(x)))。
    用于 nfl_fft_enabled=False 时，仅关闭 FFT，其他不变。
    """
    def __init__(
        self,
        L: int,
        L_path: int,
        d_model: int,
        kernel_size: int = 3,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.L = int(L)
        self.L_path = int(L_path)
        self.d = d_model
        self.residual_scale = float(residual_scale)
        k = max(1, int(kernel_size))
        pad_t = k // 2
        pad_p = k // 2
        # 沿时间 L 的 conv（对应频域 linear 的时域等价）
        self.conv_linear = nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad_t, groups=1)
        # 沿路径 L_path 的 conv
        self.conv_conv = nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad_p, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, L, L_path, D) -> (B, L, L_path, D)."""
        B, L, L_path, D = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # branch1: conv along time dim=1 -> (B, L_path, D, L)
        x_lt = x.permute(0, 2, 3, 1).reshape(B * L_path, D, L)
        y_linear = self.conv_linear(x_lt).reshape(B, L_path, D, L).permute(0, 3, 1, 2)
        # branch2: conv along path dim=2 -> (B, L, D, L_path)
        x_pl = x.permute(0, 1, 3, 2).reshape(B * L, D, L_path)
        y_conv = self.conv_conv(x_pl).reshape(B, L, D, L_path).permute(0, 1, 3, 2)
        out = self.norm(x + self.residual_scale * (y_linear + y_conv))
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NeuralFourierLayer4D(nn.Module):
    """
    4D 输入 (B, L, L_path, D)，在指定维度 fft_dim 上做 FFT，频域混合后 iRFFT。
    fft_dim: 1=时间(L), 2=路径(L_path), 3=特征(D)。通过 permute 复用 TemporalFreqMixLayer。
    """

    def __init__(
        self,
        fft_dim: int,
        length: int,
        d_model: int,
        modes: int = 8,
        spectral_drop: float = 0.0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.fft_dim = int(fft_dim)
        self.length = int(length)
        self._mix = TemporalFreqMixLayer(length, d_model, modes=modes, spectral_drop=spectral_drop, residual_scale=residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, L, L_path, D) -> (B, L, L_path, D)."""
        x_fft = _nan_to_num_complex(torch.fft.rfft(x, dim=self.fft_dim))
        # TemporalFreqMixLayer 要求频域在 dim=1，且 irfft(n=length, dim=1)
        if self.fft_dim == 1:
            return self._mix(x_fft)
        if self.fft_dim == 2:
            # (B, L, Lf_path, D) -> (B, Lf_path, L, D)
            x_fft = x_fft.permute(0, 2, 1, 3)
            y = self._mix(x_fft)
            return y.permute(0, 2, 1, 3)
        # fft_dim == 3: (B, L, L_path, Df) -> (B, Df, L, L_path)
        x_fft = x_fft.permute(0, 3, 1, 2)
        y = self._mix(x_fft)
        return y.permute(0, 2, 3, 1)


class FreqConv1d(nn.Module):
    """
    沿频率维的 1D 卷积：在频域上混合相邻频率 bin，学习低/中/高频之间的交互。
    输入 x_fft (B, L, Df) complex，沿最后一维 Df 做 Conv1d(2, 2, kernel_size)（2 通道为 real/imag），
    输出与输入同形，以残差方式加回。
    """
    def __init__(self, Df: int, kernel_size: int = 3):
        super().__init__()
        self.Df = Df
        self.kernel_size = max(1, int(kernel_size))
        pad = self.kernel_size // 2
        self.conv_freq = nn.Conv1d(2, 2, kernel_size=self.kernel_size, padding=pad)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_fft: torch.Tensor) -> torch.Tensor:
        """x_fft (B, L, Df) complex -> (B, L, Df) complex."""
        B, L, Df = x_fft.shape
        ri = torch.stack([x_fft.real, x_fft.imag], dim=-1)
        ri = ri.reshape(B * L, Df, 2).permute(0, 2, 1)
        out = self.conv_freq(ri)
        out = out.permute(0, 2, 1).reshape(B, L, Df, 2)
        delta = _nan_to_num_complex(torch.complex(out[..., 0], out[..., 1]))
        s = torch.sigmoid(self.scale)
        return x_fft + s * delta


class FreqConv4D(nn.Module):
    """
    4D after_fft 沿时间频率维 Lf 的 1D 卷积：(B, Lf, L_path, D) complex，
    沿 dim=1(Lf) 做 Conv1d(2, 2, kernel_size)，残差加回，使频域低/中/高频交互，与 3D freq_conv 一致。
    """
    def __init__(self, Lf: int, kernel_size: int = 3):
        super().__init__()
        self.Lf = Lf
        self.kernel_size = max(1, int(kernel_size))
        pad = self.kernel_size // 2
        self.conv_freq = nn.Conv1d(2, 2, kernel_size=self.kernel_size, padding=pad)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_fft: torch.Tensor) -> torch.Tensor:
        """x_fft (B, Lf, L_path, D) complex -> (B, Lf, L_path, D) complex."""
        B, Lf, L_path, D = x_fft.shape
        ri = torch.stack([x_fft.real, x_fft.imag], dim=-1)
        ri = ri.permute(0, 2, 3, 1, 4).reshape(B * L_path * D, Lf, 2).permute(0, 2, 1)
        out = self.conv_freq(ri)
        out = out.permute(0, 2, 1).reshape(B, L_path, D, Lf, 2).permute(0, 3, 1, 2, 4)
        delta = _nan_to_num_complex(torch.complex(out[..., 0], out[..., 1]))
        s = torch.sigmoid(self.scale)
        return x_fft + s * delta


class AfterFFTFusion4D(nn.Module):
    """
    4D after_fft 频域融合：对 concat 后的 (B, Lf, L_path, D) complex 做可选融合，仅当 fusion_method != "concat" 时使用。
    路径顺序: [cerra, scada, derived_cerra, derived_scada]，长度 [K, N, K, N]，L_path = 2*K+2*N。
    方法: concat(恒等), per_source_freq_gain, path_mix, per_freq_fusion_weights, low_high_freq_split。
    """
    METHOD_CONCAT = "concat"
    METHOD_PER_SOURCE_FREQ_GAIN = "per_source_freq_gain"
    METHOD_PATH_MIX = "path_mix"
    METHOD_PER_FREQ_FUSION_WEIGHTS = "per_freq_fusion_weights"
    METHOD_LOW_HIGH_FREQ_SPLIT = "low_high_freq_split"

    def __init__(
        self,
        method: str,
        Lf: int,
        L_path: int,
        D: int,
        n_cerra: int,
        n_scada: int,
        n_derived_cerra: int,
        n_derived_scada: int,
        modes: int = 8,
        path_mix_kernel: int = 3,
    ):
        super().__init__()
        self.method = str(method).strip().lower()
        self.Lf = Lf
        self.L_path = L_path
        self.D = D
        self.n_cerra = n_cerra
        self.n_scada = n_scada
        self.n_derived_cerra = n_derived_cerra
        self.n_derived_scada = n_derived_scada
        self.modes = modes
        K = min(modes, Lf)

        if self.method == self.METHOD_CONCAT:
            pass
        elif self.method == self.METHOD_PER_SOURCE_FREQ_GAIN:
            self.log_gain_cerra = nn.Parameter(torch.zeros(Lf))
            self.log_gain_scada = nn.Parameter(torch.zeros(Lf))
            self.log_gain_derived_cerra = nn.Parameter(torch.zeros(Lf))
            self.log_gain_derived_scada = nn.Parameter(torch.zeros(Lf))
        elif self.method == self.METHOD_PATH_MIX:
            k = max(1, int(path_mix_kernel))
            pad = k // 2
            self.path_conv_real = nn.Conv1d(D, D, kernel_size=k, padding=pad, groups=1)
            self.path_conv_imag = nn.Conv1d(D, D, kernel_size=k, padding=pad, groups=1)
            self.path_mix_scale = nn.Parameter(torch.tensor(0.5))
        elif self.method == self.METHOD_PER_FREQ_FUSION_WEIGHTS:
            self.log_weights = nn.Parameter(torch.zeros(Lf, 4))
        elif self.method == self.METHOD_LOW_HIGH_FREQ_SPLIT:
            self.log_gain_cerra = nn.Parameter(torch.zeros(K))
            self.log_gain_scada = nn.Parameter(torch.zeros(K))
            self.log_gain_derived_cerra = nn.Parameter(torch.zeros(K))
            self.log_gain_derived_scada = nn.Parameter(torch.zeros(K))
        else:
            raise ValueError(f"AfterFFTFusion4D unknown method: {method}")

    def forward(self, x_fft: torch.Tensor) -> torch.Tensor:
        """x_fft (B, Lf, L_path, D) complex -> (B, Lf, L_path, D) complex."""
        if self.method == self.METHOD_CONCAT:
            return x_fft
        x_fft = _nan_to_num_complex(x_fft)
        B, Lf, L_path, D = x_fft.shape
        n0, n1, n2 = self.n_cerra, self.n_cerra + self.n_scada, self.n_cerra + self.n_scada + self.n_derived_cerra
        s0 = x_fft[:, :, 0:n0, :]
        s1 = x_fft[:, :, n0:n1, :]
        s2 = x_fft[:, :, n1:n2, :]
        s3 = x_fft[:, :, n2:, :]

        if self.method == self.METHOD_PER_SOURCE_FREQ_GAIN:
            Kf = min(self.Lf, Lf)
            g0 = torch.exp(torch.clamp(self.log_gain_cerra[:Kf], -3.0, 3.0)).view(1, Kf, 1, 1)
            g1 = torch.exp(torch.clamp(self.log_gain_scada[:Kf], -3.0, 3.0)).view(1, Kf, 1, 1)
            g2 = torch.exp(torch.clamp(self.log_gain_derived_cerra[:Kf], -3.0, 3.0)).view(1, Kf, 1, 1)
            g3 = torch.exp(torch.clamp(self.log_gain_derived_scada[:Kf], -3.0, 3.0)).view(1, Kf, 1, 1)
            if Kf < Lf:
                ones = x_fft.new_ones(1, Lf - Kf, 1, 1)
                g0 = torch.cat([g0, ones], dim=1)
                g1 = torch.cat([g1, ones], dim=1)
                g2 = torch.cat([g2, ones], dim=1)
                g3 = torch.cat([g3, ones], dim=1)
            s0, s1, s2, s3 = s0 * g0, s1 * g1, s2 * g2, s3 * g3
            return _nan_to_num_complex(torch.cat([s0, s1, s2, s3], dim=2))

        if self.method == self.METHOD_PER_FREQ_FUSION_WEIGHTS:
            Kf = min(self.Lf, Lf)
            w = torch.softmax(self.log_weights[:Kf], dim=-1)
            if Kf < Lf:
                w_high = x_fft.new_ones(Lf - Kf, 4) / 4
                w = torch.cat([w, w_high.to(w.device)], dim=0)
            w = w.view(1, Lf, 1, 4)
            s0 = s0 * w[:, :, :, 0:1]
            s1 = s1 * w[:, :, :, 1:2]
            s2 = s2 * w[:, :, :, 2:3]
            s3 = s3 * w[:, :, :, 3:4]
            return _nan_to_num_complex(torch.cat([s0, s1, s2, s3], dim=2))

        if self.method == self.METHOD_LOW_HIGH_FREQ_SPLIT:
            K = min(self.modes, Lf)
            if K > 0:
                g0 = torch.exp(torch.clamp(self.log_gain_cerra[:K], -3.0, 3.0)).view(1, K, 1, 1)
                g1 = torch.exp(torch.clamp(self.log_gain_scada[:K], -3.0, 3.0)).view(1, K, 1, 1)
                g2 = torch.exp(torch.clamp(self.log_gain_derived_cerra[:K], -3.0, 3.0)).view(1, K, 1, 1)
                g3 = torch.exp(torch.clamp(self.log_gain_derived_scada[:K], -3.0, 3.0)).view(1, K, 1, 1)
                s0_low, s1_low, s2_low, s3_low = s0[:, :K] * g0, s1[:, :K] * g1, s2[:, :K] * g2, s3[:, :K] * g3
                s0 = torch.cat([s0_low, s0[:, K:]], dim=1)
                s1 = torch.cat([s1_low, s1[:, K:]], dim=1)
                s2 = torch.cat([s2_low, s2[:, K:]], dim=1)
                s3 = torch.cat([s3_low, s3[:, K:]], dim=1)
            return _nan_to_num_complex(torch.cat([s0, s1, s2, s3], dim=2))

        if self.method == self.METHOD_PATH_MIX:
            scale = torch.sigmoid(self.path_mix_scale)
            xr = x_fft.real.permute(0, 1, 3, 2).reshape(B * Lf, D, L_path)
            xi = x_fft.imag.permute(0, 1, 3, 2).reshape(B * Lf, D, L_path)
            dr = self.path_conv_real(xr).reshape(B, Lf, D, L_path).permute(0, 1, 3, 2)
            di = self.path_conv_imag(xi).reshape(B, Lf, D, L_path).permute(0, 1, 3, 2)
            return x_fft + scale * _nan_to_num_complex(torch.complex(dr, di))

        return x_fft


class NFL4DAfterFFTPrep(nn.Module):
    """
    在 NFL 内部完成「先 FFT、再融合」：输入时域 (B, L, L_path, D)，按路径拆成四路，
    各路在时间维 FFT → 可选 refine → 频域 concat → after_fusion_4d → freq_conv_4d，
    输出 (fused_fft, identity_time)。identity_time 在过 linear/conv 之前截取，供残差用。
    用于 4D after_fft：FFT 与融合都放在 NFL 里，在 linear 和 conv 之前做。
    """
    def __init__(
        self,
        L: int,
        L_path: int,
        n_cerra: int,
        n_scada: int,
        n_derived_cerra: int,
        n_derived_scada: int,
        after_fusion_4d: nn.Module | None = None,
        freq_conv_4d: nn.Module | None = None,
        refine_cerra_4d: nn.Module | None = None,
        refine_scada_4d: nn.Module | None = None,
        refine_derived_cerra_4d: nn.Module | None = None,
        refine_derived_scada_4d: nn.Module | None = None,
    ):
        super().__init__()
        self.L = int(L)
        self.Lf = L // 2 + 1
        self.L_path = int(L_path)
        self.n_cerra = int(n_cerra)
        self.n_scada = int(n_scada)
        self.n_derived_cerra = int(n_derived_cerra)
        self.n_derived_scada = int(n_derived_scada)
        self.after_fusion_4d = after_fusion_4d
        self.freq_conv_4d = freq_conv_4d
        self.refine_cerra_4d = refine_cerra_4d
        self.refine_scada_4d = refine_scada_4d
        self.refine_derived_cerra_4d = refine_derived_cerra_4d
        self.refine_derived_scada_4d = refine_derived_scada_4d

    def forward(self, x_time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x_time: (B, L, L_path, D) 时域，路径顺序 [cerra, scada, derived_cerra, derived_scada]。
        返回 (fused_fft, identity_time)，fused_fft (B, Lf, L_path, D) complex，identity_time (B, L, L_path, D)。
        """
        B, L_in, L_path, D = x_time.shape
        n0, n1, n2 = self.n_cerra, self.n_cerra + self.n_scada, self.n_cerra + self.n_scada + self.n_derived_cerra
        s0 = x_time[:, :, 0:n0, :]
        s1 = x_time[:, :, n0:n1, :]
        s2 = x_time[:, :, n1:n2, :]
        s3 = x_time[:, :, n2:, :]
        f0 = _nan_to_num_complex(torch.fft.rfft(s0, dim=1))
        f1 = _nan_to_num_complex(torch.fft.rfft(s1, dim=1))
        f2 = _nan_to_num_complex(torch.fft.rfft(s2, dim=1))
        f3 = _nan_to_num_complex(torch.fft.rfft(s3, dim=1))
        if self.refine_cerra_4d is not None:
            f0 = self.refine_cerra_4d(f0)
        if self.refine_scada_4d is not None:
            f1 = self.refine_scada_4d(f1)
        if self.refine_derived_cerra_4d is not None:
            f2 = self.refine_derived_cerra_4d(f2)
        if self.refine_derived_scada_4d is not None:
            f3 = self.refine_derived_scada_4d(f3)
        fused_fft = torch.cat([f0, f1, f2, f3], dim=2)
        if self.after_fusion_4d is not None:
            fused_fft = self.after_fusion_4d(fused_fft)
        if self.freq_conv_4d is not None:
            fused_fft = self.freq_conv_4d(fused_fft)
        identity_time = _nan_to_num(torch.fft.irfft(fused_fft, n=self.L, dim=1), nan=0.0, posinf=0.0, neginf=0.0)
        return fused_fft, identity_time


class RefinePerSource4D(nn.Module):
    """
    4D after_fft 每路 FFT 后、concat 前的轻量复线性精炼：仅对前 K 个频率，out = in + gain * (W @ in)。
    单路输入 (B, Lf, nodes, D) complex，输出同形。用于 per_source_refine_then_fuse。
    """
    def __init__(self, Lf: int, D: int, modes: int = 8):
        super().__init__()
        self.Lf = Lf
        self.D = D
        self.K = min(modes, Lf)
        K = self.K
        if K > 0:
            self.Wr = nn.Parameter(torch.randn(K, D, D) * 0.02)
            self.Wi = nn.Parameter(torch.randn(K, D, D) * 0.02)
            self.log_gain = nn.Parameter(torch.zeros(K))
        else:
            self.register_parameter("Wr", None)
            self.register_parameter("Wi", None)
            self.register_parameter("log_gain", None)

    def forward(self, x_fft: torch.Tensor) -> torch.Tensor:
        """x_fft (B, Lf, nodes, D) complex -> (B, Lf, nodes, D) complex."""
        if self.K is None or self.K <= 0:
            return x_fft
        x_fft = _nan_to_num_complex(x_fft)
        B, Lf, nodes, D = x_fft.shape
        K = min(self.K, Lf)
        xr, xi = x_fft[:, :K].real, x_fft[:, :K].imag
        Wr, Wi = self.Wr[:K], self.Wi[:K]
        yr = torch.einsum("bfnd,fde->bfne", xr, Wr) - torch.einsum("bfnd,fde->bfne", xi, Wi)
        yi = torch.einsum("bfnd,fde->bfne", xr, Wi) + torch.einsum("bfnd,fde->bfne", xi, Wr)
        mix = _nan_to_num_complex(torch.complex(yr, yi))
        gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, K, 1, 1)
        out = x_fft.clone()
        out[:, :K] = x_fft[:, :K] + gain * mix
        return _nan_to_num_complex(out)


class NeuralFourierLayerHiddenFuseAfterFFT(nn.Module):
    """
    Fuse-after-FFT：先对每路 FFT 再 concat 得 x_fft；过完 FFT 后分两路：一路 Linear（频域）再 iRFFT，一路 iRFFT 再 Conv。
    三路相加：Identity(四路 concat) + (FFT→Linear→iRFFT) + (FFT→iRFFT→Conv)。
    可选 path_mix：在频域沿路径维做 1D Conv，显式融合 CERRA/SCADA/派生 多路，拉大与 before_fft 的差距。
    可选 freq_conv_kernel：沿频率维做 1D Conv，学习频域特征（低/中/高频交互）。
    输入：segments = [h_cerra, h_scada, h_derived_cerra, h_derived_scada]，形状 (B,K,D),(B,N,D),(B,K,D),(B,N,D)。
    """
    def __init__(
        self,
        d_model: int,
        modes: int = 8,
        kernel_size: int = 3,
        spectral_drop: float = 0.0,
        residual_scale: float = 1.0,
        path_mix_kernel: int = 3,
        freq_conv_kernel: int = 0,
    ):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.residual_scale = float(residual_scale)
        Df = d_model // 2 + 1
        self.Df = Df
        self.Wr = nn.Parameter(torch.randn(Df, Df) * 0.02)
        self.Wi = nn.Parameter(torch.randn(Df, Df) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(Df))
        # 每源每频率 gain：cerra / scada / derived_cerra / derived_scada 可学习权重，发挥 after_fft 按源融合优势、路3 可单独加强
        self.log_gain_cerra = nn.Parameter(torch.zeros(Df))
        self.log_gain_scada = nn.Parameter(torch.zeros(Df))
        self.log_gain_derived_cerra = nn.Parameter(torch.zeros(Df))
        self.log_gain_derived_scada = nn.Parameter(torch.zeros(Df))
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)
        # 频域沿路径维（2K+2N）做混合，仅 after_fft 有，使多路融合更充分、提升更明显
        self.path_mix_kernel = max(0, int(path_mix_kernel))
        if self.path_mix_kernel > 0:
            pad_pm = self.path_mix_kernel // 2
            self.path_conv_real = nn.Conv1d(Df, Df, kernel_size=self.path_mix_kernel, padding=pad_pm, groups=1)
            self.path_conv_imag = nn.Conv1d(Df, Df, kernel_size=self.path_mix_kernel, padding=pad_pm, groups=1)
            self.path_mix_scale = nn.Parameter(torch.tensor(0.5))
        else:
            self.path_conv_real = None
            self.path_conv_imag = None
            self.path_mix_scale = None
        # 沿频率维的 1D 卷积，学习/处理频域特征（低中高频交互）
        self.freq_conv_kernel = max(0, int(freq_conv_kernel))
        if self.freq_conv_kernel > 0:
            self.freq_conv = FreqConv1d(Df, kernel_size=self.freq_conv_kernel)
        else:
            self.freq_conv = None

    def _complex_linear(self, x_fft: torch.Tensor, K: int) -> torch.Tensor:
        """x_fft (B, L, K) complex → (B, L, K) complex."""
        xr, xi = x_fft.real, x_fft.imag
        Wr = self.Wr[:K, :K]
        Wi = self.Wi[:K, :K]
        yr = torch.einsum("blk,kf->blf", xr, Wr) - torch.einsum("blk,kf->blf", xi, Wi)
        yi = torch.einsum("blk,kf->blf", xr, Wi) + torch.einsum("blk,kf->blf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, segments: list) -> torch.Tensor:
        """
        segments: [h_cerra (B,K,D), h_scada (B,N,D), h_derived_cerra (B,K,D), h_derived_scada (B,N,D)]
        """
        segs = [_nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0) for s in segments]
        identity = torch.cat(segs, dim=1)
        B, L, D = identity.shape
        Df = D // 2 + 1

        fft_list = [_nan_to_num_complex(torch.fft.rfft(s, dim=-1)) for s in segs]
        x_fft = torch.cat(fft_list, dim=1)
        # 每源每频率 gain：按源加权后再混合，after_fft 独有、路3 可学习加强
        n0, n1, n2, n3 = segs[0].size(1), segs[1].size(1), segs[2].size(1), segs[3].size(1)
        Kf = min(self.modes, x_fft.size(-1))
        if Kf > 0:
            g0 = torch.exp(torch.clamp(self.log_gain_cerra[:Kf], -3.0, 3.0)).view(1, 1, Kf)
            g1 = torch.exp(torch.clamp(self.log_gain_scada[:Kf], -3.0, 3.0)).view(1, 1, Kf)
            g2 = torch.exp(torch.clamp(self.log_gain_derived_cerra[:Kf], -3.0, 3.0)).view(1, 1, Kf)
            g3 = torch.exp(torch.clamp(self.log_gain_derived_scada[:Kf], -3.0, 3.0)).view(1, 1, Kf)
            s0 = x_fft[:, 0:n0, :Kf] * g0
            s1 = x_fft[:, n0:n0 + n1, :Kf] * g1
            s2 = x_fft[:, n0 + n1:n0 + n1 + n2, :Kf] * g2
            s3 = x_fft[:, n0 + n1 + n2:, :Kf] * g3
            x_fft_low = torch.cat([s0, s1, s2, s3], dim=1)
            x_fft_high = x_fft[:, :, Kf:]
            x_fft = torch.cat([x_fft_low, x_fft_high], dim=-1)
        # 频域沿路径维混合，使 after_fft 多路融合更充分
        if self.path_conv_real is not None and self.path_conv_imag is not None:
            scale = torch.sigmoid(self.path_mix_scale)
            xr = self.path_conv_real(x_fft.real.permute(0, 2, 1)).permute(0, 2, 1)
            xi = self.path_conv_imag(x_fft.imag.permute(0, 2, 1)).permute(0, 2, 1)
            x_fft = x_fft + scale * _nan_to_num_complex(torch.complex(xr, xi))
        # 沿频率维学习/处理频域特征（低中高频交互）
        if self.freq_conv is not None:
            x_fft = self.freq_conv(x_fft)
        K = min(self.modes, x_fft.size(-1))

        if K > 0:
            mix = self._complex_linear(x_fft[:, :, :K], K)
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, 1, K)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, 1, K), device=identity.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft_low = x_fft[:, :, :K] + gain * mix
            y_fft_high = x_fft[:, :, K:]
            y_fft = torch.cat([y_fft_low, y_fft_high], dim=-1)
        else:
            y_fft = x_fft

        # 过完 FFT 后两路：一路 Linear 再 iRFFT，一路 iRFFT 再 Conv
        y_linear = torch.fft.irfft(y_fft, n=D, dim=-1)
        y_linear = _nan_to_num(y_linear, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = torch.fft.irfft(x_fft, n=D, dim=-1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        y_conv = self.conv(y_conv.permute(0, 2, 1)).permute(0, 2, 1)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)
        # Identity + residual_scale * (FFT 分支)，使深层贡献递减、2-3 层最优
        out = self.norm(identity + self.residual_scale * (y_linear + y_conv))
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NFLFreqFuse(nn.Module):
    """两路 (B,N,L,D) 各自 FFT → 共享 complex_linear + gain 更新前 K 个频率 → 频域相加 → irfft → conv → norm。"""

    def __init__(self, d_model: int, modes: int = 8, kernel_size: int = 3, spectral_drop: float = 0.0):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)
        self.Wr = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.Wi = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(modes))
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear(self, x_fft: torch.Tensor) -> torch.Tensor:
        xr, xi = x_fft.real, x_fft.imag
        Kf = x_fft.size(2)
        Wr, Wi = self.Wr[:Kf], self.Wi[:Kf]
        yr = torch.einsum("bnkd,kdf->bnkf", xr, Wr) - torch.einsum("bnkd,kdf->bnkf", xi, Wi)
        yi = torch.einsum("bnkd,kdf->bnkf", xr, Wi) + torch.einsum("bnkd,kdf->bnkf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        readout_mlp: nn.Module | None = None,
    ) -> torch.Tensor:
        B, N, L, D = x1.shape
        x1 = _nan_to_num(x1, nan=0.0, posinf=0.0, neginf=0.0)
        x2 = _nan_to_num(x2, nan=0.0, posinf=0.0, neginf=0.0)
        f1 = torch.fft.rfft(x1, dim=2)
        f1 = _nan_to_num_complex(f1)
        if readout_mlp is not None and x2.dim() == 5:
            # after_fft: x2 (B,N,L,K,D)，只做一次 FFT，在频域做 K 聚合再融合
            B2, N2, L2, K, D2 = x2.shape
            f2 = _nan_to_num_complex(torch.fft.rfft(x2, dim=2))
            f2_flat = f2.reshape(B2, N2, f2.size(2), -1)
            f2_real = readout_mlp(f2_flat.real)
            f2_imag = readout_mlp(f2_flat.imag)
            f2 = torch.complex(f2_real, f2_imag)
            f2 = _nan_to_num_complex(f2)
        else:
            f2 = _nan_to_num_complex(torch.fft.rfft(x2, dim=2))
        Lf = f1.shape[2]
        K = min(self.modes, Lf)
        y_fft = f1.clone()
        if K > 0:
            m1 = self._complex_linear(f1[:, :, :K, :])
            m2 = self._complex_linear(f2[:, :, :K, :])
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, 1, K, 1)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, 1, K, 1), device=x1.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft[:, :, :K, :] = (f1[:, :, :K, :] + gain * m1) + (f2[:, :, :K, :] + gain * m2)
        if Lf > K:
            y_fft[:, :, K:, :] = f1[:, :, K:, :] + f2[:, :, K:, :]
        y = torch.fft.irfft(y_fft, n=L, dim=2)
        y = _nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y2 = y.permute(0, 1, 3, 2).reshape(B * N, D, L)
        y2 = self.conv(y2).reshape(B, N, D, L).permute(0, 1, 3, 2)
        y2 = _nan_to_num(y2, nan=0.0, posinf=0.0, neginf=0.0)
        out = self.norm(y + y2)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class BiDAMFreq(nn.Module):
    """
    双路频域动态门控融合（Bi-branch Dynamic Alignment Merge in Frequency）。
    类似 FNP 的 TriDAMFreq，但只有两路：SCADA 与 CERRA。
    两路 FFT 后根据频域幅度算门控权重，加权融合再 iFFT，与当前 freq_domain 的「直接相加」区分开。
    """

    def __init__(
        self,
        d_model: int,
        gate_hidden: int | None = None,
        branch_drop_p: float = 0.0,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.d_model = int(d_model)
        h = int(gate_hidden) if gate_hidden is not None else max(32, self.d_model // 4)
        # gate 输入: [mag_scada, mag_cerra, mag_mean] -> 3 维
        self.gate = nn.Sequential(
            nn.Linear(3, h),
            nn.ReLU(),
            nn.Linear(h, 2),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.logit_temp = nn.Parameter(torch.tensor(0.5413248546))
        self.branch_drop_p = float(branch_drop_p)
        pad = kernel_size // 2
        self.smooth = nn.Conv1d(self.d_model, self.d_model, kernel_size=kernel_size, padding=pad)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        readout_mlp: nn.Module | None = None,
    ) -> torch.Tensor:
        B, N, L, D = x1.shape
        x1 = _nan_to_num(x1, nan=0.0, posinf=0.0, neginf=0.0)
        x2 = _nan_to_num(x2, nan=0.0, posinf=0.0, neginf=0.0)
        f1 = _nan_to_num_complex(torch.fft.rfft(x1, dim=2))
        if readout_mlp is not None and x2.dim() == 5:
            B2, N2, L2, K, D2 = x2.shape
            f2 = _nan_to_num_complex(torch.fft.rfft(x2, dim=2))
            f2_flat = f2.reshape(B2, N2, f2.size(2), -1)
            f2_real = readout_mlp(f2_flat.real)
            f2_imag = readout_mlp(f2_flat.imag)
            f2 = torch.complex(f2_real, f2_imag)
            f2 = _nan_to_num_complex(f2)
        else:
            f2 = _nan_to_num_complex(torch.fft.rfft(x2, dim=2))
        Lf = f1.shape[2]

        mag_s = torch.log1p(f1.abs().mean(dim=-1)).clamp(0.0, 20.0)
        mag_c = torch.log1p(f2.abs().mean(dim=-1)).clamp(0.0, 20.0)
        mag_m = (mag_s + mag_c) * 0.5
        gate_in = torch.stack([mag_s, mag_c, mag_m], dim=-1)
        gate_in = _nan_to_num(gate_in, nan=0.0, posinf=0.0, neginf=0.0)

        logits = self.gate(gate_in)
        logits = _nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        temp = F.softplus(self.logit_temp) + 1e-6
        w = _safe_softmax(logits / temp, dim=-1)

        if self.training and self.branch_drop_p > 0.0:
            p = self.branch_drop_p
            trigger = (torch.rand((B, N), device=x1.device) < p)
            if trigger.any():
                which = torch.randint(low=0, high=2, size=(B, N), device=x1.device)
                mask = torch.ones((B, N, 1, 2), device=x1.device, dtype=w.dtype)
                mask.scatter_(-1, which.view(B, N, 1, 1), 0.0)
                mask = torch.where(trigger.view(B, N, 1, 1), mask, torch.ones_like(mask))
                w = w * mask
                w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)

        w0, w1 = w[..., 0:1], w[..., 1:2]
        sel_f = w0 * f1 + w1 * f2
        mean_f = (f1 + f2) * 0.5
        a = torch.sigmoid(self.alpha)
        y_f = (1.0 - a) * mean_f + a * sel_f
        y_f = _nan_to_num_complex(y_f)

        y = torch.fft.irfft(y_f, n=L, dim=2)
        y = _nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y2 = y.permute(0, 1, 3, 2).reshape(B * N, D, L)
        y2 = self.smooth(y2).reshape(B, N, D, L).permute(0, 1, 3, 2)
        y2 = _nan_to_num(y2, nan=0.0, posinf=0.0, neginf=0.0)
        out = self.norm(y + y2)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class FuncRepVFR(nn.Module):
    def __init__(
        self,
        in_dim: int,
        d_model: int,
        modes: int = 8,
        setconv_topk: int | None = None,
        setconv_drop: float = 0.0,
        spectral_drop: float = 0.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.setconv = SetConv(d_model, d_model, topk=setconv_topk, attn_drop=setconv_drop)
        self.nfl = NeuralFourierLayer(d_model, modes=modes, spectral_drop=spectral_drop)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.in_proj(x)
        h = h.reshape(B, L * N, -1)
        h = self.setconv(h, coords)
        h = h.reshape(B, L, N, -1).permute(0, 2, 1, 3)
        h = self.nfl(h)
        h = h.permute(0, 2, 1, 3)
        return _nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)


class FuncRepSetConvOnly(nn.Module):
    """仅 in_proj + SetConv，不做 NFL。用于「NFL 前融合」。"""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        setconv_topk: int | None = None,
        setconv_drop: float = 0.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.setconv = SetConv(d_model, d_model, topk=setconv_topk, attn_drop=setconv_drop)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.in_proj(x)
        h = h.reshape(B, L * N, -1)
        h = self.setconv(h, coords)
        h = h.reshape(B, L, N, -1)
        return _nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)


class FuncRepSpatialSetConvOnly(nn.Module):
    """
    仅 in_proj + 空间 SetConv（每时间步独立在 (x,y) 上做），不做时间混合。
    输入: x (B, L, N, in_dim), coords (L*N, 3) 或 (H*N, 3)，仅用其中一帧的 (x,y) 得到 (N, 2)。
    输出: (B, L, N, d_model)。时间维由调用方后续用 NFL/Conv 等处理。
    与 FuncRepSetConvOnly 同接口，便于替换为「空间 SetConv + 时间独立」。
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        setconv_topk: int | None = None,
        setconv_drop: float = 0.0,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.setconv = SetConvSpatial(d_model, d_model, topk=setconv_topk, attn_drop=setconv_drop)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.in_proj(x)
        # coords: (L*N, 3)、(H*N, 3) 或 (N, 2)/(N, 3)，得到空间坐标 (N, 2)
        P, C = coords.shape
        if P == N:
            coords_xy = coords[:, -2:].contiguous() if C >= 2 else coords
        elif P == L * N:
            coords_xy = coords.view(L, N, C)[0, :, -2:].contiguous()
        else:
            n_times = P // N
            coords_xy = coords.view(n_times, N, C)[0, :, -2:].contiguous()
        if coords_xy.size(0) != N:
            raise RuntimeError(f"FuncRepSpatialSetConvOnly coords_xy size {coords_xy.size(0)} != N={N}")
        h_flat = h.reshape(B * L, N, -1)
        out_flat = self.setconv(h_flat, coords_xy)
        out = out_flat.reshape(B, L, N, -1)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class FuncRepInProjOnly(nn.Module):
    """仅 in_proj，不做 SetConv。与 FuncRepSetConvOnly 同接口 forward(x, coords) -> (B,L,N,D)。"""

    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.in_proj(x)
        return _nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)


class CerraKAggregate(nn.Module):
    """
    CERRA 的 K 个格点聚合：用 pos (dx,dy,dist) 做 BgPointSetConv，再用 readout_mlp 将 (B,T,N,K,D) 读成 (B,T,N,D)。
    - forward(x, pos): 时域 K 聚合（before_fft 用），(B,T,N,K,4) + pos -> (B,T,N,D)
    - after_fft 时：仅用 feat_proj + k_setconv 得到 (B,H,N,K,D)，readout_mlp 在 nfl_fuse 里于频域调用，FFT 只做一次
    """

    def __init__(self, d_model: int, K: int, feat_per_point: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.K = int(K)
        self.feat_proj = nn.Linear(feat_per_point, d_model)
        self.k_setconv = BgPointSetConv(d_model=d_model)
        # 读头：SetConv 输出 (B,T,N,K,D)，flatten 成 (B,T,N,K*D)，MLP -> (B,T,N,D)，不再用 mean
        self.readout_mlp = nn.Sequential(
            nn.Linear(K * d_model, d_model * 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model * 2, d_model),
        )

    def _broadcast_pos(self, pos: torch.Tensor, B: int, T: int, N: int, K: int, device: torch.device) -> torch.Tensor:
        if pos.ndim == 3:
            pos = pos.unsqueeze(0).unsqueeze(0)
        elif pos.ndim == 4:
            pos = pos.unsqueeze(1)
        pos = pos.to(device)
        if pos.size(0) == 1 and B > 1:
            pos = pos.expand(B, -1, -1, -1, -1)
        if pos.size(1) == 1 and T > 1:
            pos = pos.expand(-1, T, -1, -1, -1)
        return pos

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """时域：x (B,T,N,K,4), pos (N,K,3) -> (B,T,N,D)"""
        B, T, N, K, _ = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        pos5 = self._broadcast_pos(pos, B, T, N, K, x.device)
        pos5 = _nan_to_num(pos5, nan=0.0, posinf=0.0, neginf=0.0)
        p = self.feat_proj(x)
        p = self.k_setconv(p, pos5)
        p_flat = p.reshape(B, T, N, -1)
        out = self.readout_mlp(p_flat)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def forward_freq(self, x_freq: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """频域：x_freq (B,modes,N,K,D), pos (N,K,3) -> (B,modes,N,D)"""
        B, T, N, K, D = x_freq.shape
        x_freq = _nan_to_num(x_freq, nan=0.0, posinf=0.0, neginf=0.0)
        pos5 = self._broadcast_pos(pos, B, T, N, K, x_freq.device)
        pos5 = _nan_to_num(pos5, nan=0.0, posinf=0.0, neginf=0.0)
        p = self.k_setconv(x_freq, pos5)
        p_flat = p.reshape(B, T, N, -1)
        out = self.readout_mlp(p_flat)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class BgPointSetConv(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.log_ls_xy = nn.Parameter(torch.tensor(0.0))
        self.log_ls_d = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        p: torch.Tensor,
        pos: torch.Tensor,
        v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if p.ndim != 5 or pos.ndim != 5:
            raise RuntimeError(
                f"BgPointSetConv expects p/pos (B,*,N,K,*), got p={tuple(p.shape)}, pos={tuple(pos.shape)}"
            )
        B, T, N, K, D = p.shape
        if D != self.d_model:
            raise RuntimeError(f"d_model mismatch: p.D={D}, expected {self.d_model}")
        if pos.shape[-1] != 3:
            raise RuntimeError(f"pos last dim must be 3 (dx,dy,dist), got {pos.shape[-1]}")

        p = _nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
        pos = _nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
        dp = pos.unsqueeze(-2) - pos.unsqueeze(-3)
        ddx, ddy, dds = dp[..., 0], dp[..., 1], dp[..., 2]
        ls_xy = torch.exp(self.log_ls_xy) + 1e-6
        ls_d = torch.exp(self.log_ls_d) + 1e-6
        dist2 = (ddx / ls_xy) ** 2 + (ddy / ls_xy) ** 2 + (dds / ls_d) ** 2
        dist2 = _nan_to_num(dist2, nan=0.0, posinf=1e6, neginf=0.0)
        Kmat = torch.exp(-0.5 * dist2)
        Kmat = _nan_to_num(Kmat, nan=0.0, posinf=0.0, neginf=0.0)
        if v is not None:
            v = _nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            Kmat = Kmat * v.unsqueeze(-2)
        W = Kmat / (Kmat.sum(dim=-1, keepdim=True) + 1e-6)
        W = _nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
        mixed = torch.einsum("btnkj,btnjd->btnkd", W, p)
        out = self.norm(p + mixed)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class GridEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        K: int = 16,
        feat_per_point: int = 4,
        use_setconv: bool = True,
        point_drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.K = int(K)
        self.feat_per_point = int(feat_per_point)
        self.use_setconv = bool(use_setconv)
        self.d_model = int(d_model)
        self.feat_proj = nn.Linear(self.feat_per_point, self.d_model)
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        if self.use_setconv:
            self.k_setconv = BgPointSetConv(d_model=self.d_model)
        self.attn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.dist_scale = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(self.d_model)
        self.point_drop = nn.Dropout(p=float(point_drop))
        self.attn_drop = nn.Dropout(p=float(attn_drop))

    def _broadcast_pos(
        self,
        pos: torch.Tensor,
        B: int,
        T: int,
        N: int,
        K: int,
        device: torch.device,
    ) -> torch.Tensor:
        if pos.ndim == 3:
            pos = pos.unsqueeze(0).unsqueeze(0)
        elif pos.ndim == 4:
            pos = pos.unsqueeze(1)
        elif pos.ndim != 5:
            raise RuntimeError(f"pos must be (N,K,3)/(B,N,K,3)/(B,T,N,K,3), got {tuple(pos.shape)}")
        pos = pos.to(device)
        if pos.size(0) == 1 and B > 1:
            pos = pos.expand(B, -1, -1, -1, -1)
        if pos.size(1) == 1 and T > 1:
            pos = pos.expand(-1, T, -1, -1, -1)
        if pos.size(2) != N or pos.size(3) != K:
            raise RuntimeError(
                f"pos shape mismatch: {tuple(pos.shape)} vs (B,T,N,K,3)=({B},{T},{N},{K},3)"
            )
        return pos

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.ndim == 4:
            B, T, N, Fdim = x.shape
            if Fdim != self.K * self.feat_per_point:
                raise RuntimeError(
                    f"x last dim must be K*feat_per_point={self.K * self.feat_per_point}, got {Fdim}"
                )
            dyn = x.view(B, T, N, self.K, self.feat_per_point)
        elif x.ndim == 5:
            B, T, N, K, fp = x.shape
            if K != self.K or fp != self.feat_per_point:
                raise RuntimeError(
                    f"x must be (B,T,N,K,{self.feat_per_point}) with K={self.K}, got {tuple(x.shape)}"
                )
            dyn = x
        else:
            raise RuntimeError(f"x must be (B,T,N,K*fp) or (B,T,N,K,fp), got {tuple(x.shape)}")

        pos5 = self._broadcast_pos(pos, B=B, T=T, N=N, K=self.K, device=x.device)
        pos5 = _nan_to_num(pos5, nan=0.0, posinf=0.0, neginf=0.0)
        p = self.feat_proj(dyn)
        p = p + self.pos_mlp(pos5)
        p = self.point_drop(p)
        p = _nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)

        if valid is not None:
            if valid.ndim == 4:
                v = valid.view(B, T, N, self.K, self.feat_per_point)
            else:
                v = valid
            v = _nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            v_point = (v.mean(dim=-1) > 0.5).float()
        else:
            v_point = torch.ones((B, T, N, self.K), device=x.device, dtype=p.dtype)

        all_invalid = (v_point.sum(dim=-1, keepdim=True) < 0.5)
        if all_invalid.any():
            v_point = v_point.clone()
            mask0 = all_invalid.squeeze(-1)
            v_point[..., 0] = torch.where(mask0, torch.ones_like(v_point[..., 0]), v_point[..., 0])

        if self.use_setconv:
            p = self.k_setconv(p, pos5, v=v_point)

        a = self.attn(p).squeeze(-1)
        a = _nan_to_num(a, nan=-1e9, posinf=1e9, neginf=-1e9)
        ds = pos5[..., 2]
        ds = _nan_to_num(ds, nan=0.0, posinf=0.0, neginf=0.0)
        scale = F.softplus(self.dist_scale)
        a = a - scale * ds
        a = a.masked_fill(v_point < 0.5, -1e9)
        w = _safe_softmax(a, dim=-1).unsqueeze(-1)
        w = self.attn_drop(w)
        w = w / (w.sum(dim=-2, keepdim=True) + 1e-6)
        w = _nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        z = (w * p).sum(dim=3)
        z = self.norm(z)
        return _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


class HorizonPool(nn.Module):
    def __init__(self, e_dim: int, d_model: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(e_dim, e_dim),
            nn.ReLU(),
            nn.Linear(e_dim, 1),
        )
        self.proj = nn.Linear(e_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        if e.ndim != 4:
            raise RuntimeError(f"e must be (B,H,N,E), got {tuple(e.shape)}")
        e = _nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
        a = self.score(e).squeeze(-1)
        a = _nan_to_num(a, nan=-1e9, posinf=1e9, neginf=-1e9)
        w = _safe_softmax(a, dim=1).unsqueeze(-1)
        c = (w * e).sum(dim=1)
        z = self.proj(c)
        z = self.norm(z)
        return _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
