# FNP Light 双流编码器：TwoStreamEncoder（标量/矢量 concat）；ScadaCerraTwoStreamEncoder（三路 SCADA/CERRA/派生 → concat → NFL）。
# coords 需为 (H*N, 3)。
from __future__ import annotations

import math
import torch
import torch.nn as nn

from .utils import _nan_to_num, _nan_to_num_complex, _wind_uv_from_speed_dir_sincos
from .blocks import (
    AfterFFTFusion4D,
    FreqConv4D,
    FuncRepInProjOnly,
    FuncRepSetConvOnly,
    FuncRepSpatialSetConvOnly,
    FuncRepVFR,
    NeuralFourierLayer,
    NeuralFourierLayer4D,
    NeuralFourierLayer4DTime,
    NeuralFourierLayer4DTimeDomain,
    NeuralFourierLayerHidden,
    NeuralFourierLayerHiddenFuseAfterFFT,
    NFL4DAfterFFTPrep,
    RefinePerSource4D,
    TemporalFreqMixLayer,
    NFLFreqFuse,
    BiDAMFreq,
)


class NeuralFourierLayerLite(nn.Module):
    """FNP Light 用：FFT 后两路（频域 linear + 频域 conv），再加 identity 分支不做 FFT，三路相加后 norm。与 FNP 的 NeuralFourierLayer 区分。"""
    def __init__(self, d_model, modes=8, kernel_size=3, spectral_drop: float = 0.0):
        super().__init__()
        self.d = d_model
        self.modes = modes
        self.spectral_drop = float(spectral_drop)

        self.Wr = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.Wi = nn.Parameter(torch.randn(modes, d_model, d_model) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(modes))

        pad = kernel_size // 2
        self.conv_freq = nn.Conv1d(2 * d_model, 2 * d_model, kernel_size=kernel_size, padding=pad, groups=1)
        self.norm = nn.LayerNorm(d_model)

    def _complex_linear(self, x_fft):
        xr, xi = x_fft.real, x_fft.imag
        Kf = x_fft.size(2)
        Wr, Wi = self.Wr[:Kf], self.Wi[:Kf]
        yr = torch.einsum("bnkd,kdf->bnkf", xr, Wr) - torch.einsum("bnkd,kdf->bnkf", xi, Wi)
        yi = torch.einsum("bnkd,kdf->bnkf", xr, Wi) + torch.einsum("bnkd,kdf->bnkf", xi, Wr)
        return _nan_to_num_complex(torch.complex(yr, yi))

    def forward(self, x):
        B, N, L, D = x.shape
        x = _nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        x_fft = torch.fft.rfft(x, dim=2)
        x_fft = _nan_to_num_complex(x_fft)
        Lf = x_fft.shape[2]
        K = min(self.modes, Lf)

        # 分支1：频域 linear
        y_fft_linear = x_fft.clone()
        if K > 0:
            mix = self._complex_linear(x_fft[:, :, :K, :])
            gain = torch.exp(torch.clamp(self.log_gain[:K], -3.0, 3.0)).view(1, 1, K, 1)
            if self.training and self.spectral_drop > 0.0:
                keep = 1.0 - self.spectral_drop
                m = (torch.rand((1, 1, K, 1), device=x.device) < keep).float() / max(keep, 1e-6)
                gain = gain * m
            y_fft_linear[:, :, :K, :] = x_fft[:, :, :K, :] + gain * mix
        y_linear = torch.fft.irfft(y_fft_linear, n=L, dim=2)
        y_linear = _nan_to_num(y_linear, nan=0.0, posinf=0.0, neginf=0.0)

        # 分支2：频域 conv（沿 Lf，real/imag 拼成 2*D）
        xr, xi = x_fft.real, x_fft.imag
        x_cat = torch.cat([xr, xi], dim=-1).permute(0, 1, 3, 2).reshape(B * N, 2 * D, Lf)
        y_cat = self.conv_freq(x_cat).reshape(B, N, 2 * D, Lf).permute(0, 1, 3, 2)
        yr_c, yi_c = y_cat.chunk(2, dim=-1)
        y_fft_conv = _nan_to_num_complex(torch.complex(yr_c, yi_c))
        y_conv = torch.fft.irfft(y_fft_conv, n=L, dim=2)
        y_conv = _nan_to_num(y_conv, nan=0.0, posinf=0.0, neginf=0.0)

        # 分支3：identity
        y_id = x

        out = self.norm(y_linear + y_conv + y_id)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class TwoStreamEncoder(nn.Module):
    """
    输入: x_obs (B,L,N,7), coords (H*N,3), pos, fc0 (B,H,N,K,4)。
    fc0 最后一维为 FNP Light 数据格式: (speed, direction, u, v)，即 [..., 0]=speed, [..., 1]=direction, [..., 2:4]=u,v。
    SCADA: (B,L,N,3) / (B,L,N,6) 经 Linear(L,H) 映射为 (B,H,N,3) / (B,H,N,6)。
    CERRA: fc_speed (B,H,N,K,1) -> flatten K -> (B,H,N,K)；fc_vec (B,H,N,K,2) -> (B,H,N,2K)。
    标量流: concat(...) -> (B,H,N,3+K) -> 编码 -> z_s 或 h_s。
    矢量流: concat(...) -> (B,H,N,6+2K) -> 编码 -> z_v 或 h_v。
    fusion_before_nfl=False（默认）: 两路各过完整 FuncRepVFR（SetConv+NFL），输出 z_s,z_v。
    fusion_before_nfl=True: 两路各过 FuncRepSetConvOnly（仅 SetConv），h=h_s+h_v 后过共享 NFL，输出 (z,0) 等价于 z。
    输出: z_s (B,H,N,D), z_v (B,H,N,D)。调用方需传入 coords 形状 (H*N, 3)。
    """

    def __init__(
        self,
        d_model: int,
        L: int,
        H: int,
        K: int,
        fusion_before_nfl: bool = False,
        setconv_topk: int | None = None,
        setconv_drop: float = 0.0,
        spectral_drop: float = 0.0,
        nfl_modes: int = 8,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.L = int(L)
        self.H = int(H)
        self.K = int(K)
        self.fusion_before_nfl = bool(fusion_before_nfl)
        self.l_to_h = nn.Linear(L, H)
        if self.fusion_before_nfl:
            self.scalar_enc = FuncRepSetConvOnly(
                3 + K,
                self.d_model,
                setconv_topk=setconv_topk,
                setconv_drop=setconv_drop,
            )
            self.vector_enc = FuncRepSetConvOnly(
                6 + 2 * K,
                self.d_model,
                setconv_topk=setconv_topk,
                setconv_drop=setconv_drop,
            )
            self.nfl = NeuralFourierLayer(
                self.d_model,
                modes=nfl_modes,
                spectral_drop=spectral_drop,
            )
        else:
            self.scalar_enc = FuncRepVFR(
                3 + K,
                self.d_model,
                modes=nfl_modes,
                setconv_topk=setconv_topk,
                setconv_drop=setconv_drop,
                spectral_drop=spectral_drop,
            )
            self.vector_enc = FuncRepVFR(
                6 + 2 * K,
                self.d_model,
                modes=nfl_modes,
                setconv_topk=setconv_topk,
                setconv_drop=setconv_drop,
                spectral_drop=spectral_drop,
            )
            self.nfl = None

    def _scada_l_to_h(self, x: torch.Tensor) -> torch.Tensor:
        """(B,L,N,C) -> (B,H,N,C)：在时间维 L 上用 Linear(L,H) 映射到 H。"""
        B, L_in, N, C = x.shape
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(B * N * C, L_in)
        x = self.l_to_h(x)
        x = x.view(B, N, C, self.H).permute(0, 3, 1, 2)
        return x

    def forward(
        self,
        x_obs: torch.Tensor,
        x_an: torch.Tensor | None,
        coords: torch.Tensor,
        pos: torch.Tensor,
        fc0: torch.Tensor,
        x_an_valid: torch.Tensor | None = None,
        fc0v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_obs = _nan_to_num(x_obs, nan=0.0, posinf=0.0, neginf=0.0)
        fc0 = _nan_to_num(fc0, nan=0.0, posinf=0.0, neginf=0.0)

        B, L_in, N, _ = x_obs.shape
        _, H_in, N2, K_in, _ = fc0.shape
        if N2 != N or K_in != self.K:
            raise RuntimeError(f"shape mismatch: x_obs N={N}, fc0 N={N2} K={K_in}, encoder K={self.K}")
        if L_in != self.L or H_in != self.H:
            raise RuntimeError(f"time dim mismatch: x_obs L={L_in}, fc0 H={H_in}, encoder L={self.L} H={self.H}")

        # ---------- SCADA 标量 (B,L,N,3) -> (B,H,N,3) ----------
        x_obs_scalar = x_obs[..., 0:3]
        scada_scalar_h = self._scada_l_to_h(x_obs_scalar)

        # ---------- SCADA 矢量 (B,L,N,6) -> (B,H,N,6) ----------
        W3 = x_obs[..., 2]
        dir_sin, dir_cos = x_obs[..., 3], x_obs[..., 4]
        nac_sin, nac_cos = x_obs[..., 5], x_obs[..., 6]
        u_sc, v_sc = _wind_uv_from_speed_dir_sincos(W3, dir_sin, dir_cos)
        cos_mis = dir_cos * nac_cos + dir_sin * nac_sin
        sin_mis = dir_sin * nac_cos - dir_cos * nac_sin
        cos_mis = _nan_to_num(cos_mis, nan=0.0, posinf=0.0, neginf=0.0)
        sin_mis = _nan_to_num(sin_mis, nan=0.0, posinf=0.0, neginf=0.0)
        x_obs_vec = torch.stack([u_sc, v_sc, nac_sin, nac_cos, cos_mis, sin_mis], dim=-1)
        scada_vec_h = self._scada_l_to_h(x_obs_vec)

        # ---------- CERRA（FNP Light 格式: fc0 最后一维 (speed, direction, u, v)）----------
        fc_speed = fc0[..., 0:1]
        fc_vec = fc0[..., 2:4]
        cerra_speed = fc_speed.squeeze(-1)
        cerra_vec = fc_vec.reshape(B, self.H, N, self.K * 2)

        # ---------- 两路 concat -> (B,H,N,3+K), (B,H,N,6+2K) ----------
        combined_scalar = torch.cat([scada_scalar_h, cerra_speed], dim=-1)
        combined_vector = torch.cat([scada_vec_h, cerra_vec], dim=-1)

        if self.fusion_before_nfl:
            h_s = self.scalar_enc(combined_scalar, coords)
            h_v = self.vector_enc(combined_vector, coords)
            h = _nan_to_num(h_s + h_v, nan=0.0, posinf=0.0, neginf=0.0)
            h = h.permute(0, 2, 1, 3)
            z = self.nfl(h)
            z = z.permute(0, 2, 1, 3)
            z = _nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            return z, torch.zeros_like(z)
        else:
            z_s = self.scalar_enc(combined_scalar, coords)
            z_v = self.vector_enc(combined_vector, coords)
            z_s = _nan_to_num(z_s, nan=0.0, posinf=0.0, neginf=0.0)
            z_v = _nan_to_num(z_v, nan=0.0, posinf=0.0, neginf=0.0)
            return z_s, z_v


class ScadaCerraTwoStreamEncoder(nn.Module):
    """
    FNP Light 编码器：3 路特征 → 融合（见 fusion_before_fft）→ 输出整段 (B, 2K+2N, D) 给 decoder。
    约定：不在 NFL 外做 FFT；所有 FFT 均在 NFL 内部（4D：NFL4DAfterFFTPrep / NeuralFourierLayer4D；3D：NeuralFourierLayerHidden*）。
    - 路1 SCADA 仅风速+方向：从 x_obs 取 (W3, dir_sin, dir_cos) 共 3 维，时间压成 1 → Linear(3,D) → (B, N, D)。
    - 路2 CERRA 仅风速+方向：从 fc0 取 speed + sin(direction)/cos(direction) 共 3 维，时间压成 1 → Linear(3,D) → (B, K, D)。
    - 路3 派生（对风角等）：feat_scada_derived (B,L,N,F_s)、feat_cerra_derived (B,H+1,K,F_c)，时间压 1 再 MLP → (B,N,D)、(B,K,D)。
    - fusion_before_fft=True：先 concat [路2,路1,路3_cerra,路3_scada] → (B, 2K+2N, D)，再过 NFL（FFT 在 NFL 内）。
    - fusion_before_fft=False：在 NFL 内先分路 FFT 再 concat。
    """

    SCADA_RAW_DIM = 4   # 功率 P3 + 风速 W3 + dir_sin, dir_cos
    CERRA_RAW_DIM = 3   # 仅 speed + sin(dir), cos(dir)

    def __init__(
        self,
        d_model: int,
        L: int,
        H: int,
        K: int,
        N: int,
        F_cerra_derived: int = 0,
        F_scada_derived: int = 0,
        d_hidden_derived: int | None = None,
        fusion_before_fft: bool = True,
        cerra_scalar_mode: str = "mag_sincos",
        scada_physics_mode: str = "full",
        spectral_drop: float = 0.0,
        nfl_modes: int = 8,
        nfl_modes_first: int | None = None,
        nfl_layers: int = 1,
        nfl_depth_scale: bool = True,
        nfl_after_fft_path_mix: int = 3,
        nfl_after_fft_freq_conv: int = 0,
        after_fft_fusion_method: str = "concat",
        after_fft_identity_scale_init: float = -1.0,
        nfl_fft_enabled: bool = True,
        use_4d: bool = True,
        nfl_4d_fft_dim: str = "time",
        d_time: int | None = None,
        d_feature: int | None = None,
        ablate_cerra: bool = False,
        ablate_scada: bool = False,
        ablate_derived: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.L = int(L)
        self.H = int(H)
        self.K = int(K)
        self.N = int(N)
        self.L_path = 2 * self.K + 2 * self.N
        self.F_cerra_derived = max(0, int(F_cerra_derived))
        self.F_scada_derived = max(0, int(F_scada_derived))
        self.d_hidden_derived = int(d_hidden_derived) if d_hidden_derived is not None else self.d_model
        self.fusion_before_fft = bool(fusion_before_fft)
        self.nfl_layers = max(0, int(nfl_layers))
        self.nfl_depth_scale = bool(nfl_depth_scale)
        self.use_4d = bool(use_4d)
        _4d_fft = str(nfl_4d_fft_dim).strip().lower() if nfl_4d_fft_dim else "time"
        if _4d_fft not in ("time", "path", "hidden"):
            _4d_fft = "time"
        self.nfl_4d_fft_dim = _4d_fft
        self.after_fft_fusion_method = str(after_fft_fusion_method).strip().lower() if after_fft_fusion_method else "concat"
        self.nfl_fft_enabled = bool(nfl_fft_enabled)
        self.ablate_cerra = bool(ablate_cerra)
        self.ablate_scada = bool(ablate_scada)
        self.ablate_derived = bool(ablate_derived)

        # 时间/特征维通用投影：时间 L 或 H → D_tem，特征 F → D_fea，输出 D = D_tem * D_fea（未指定则沿用原逻辑：时间压成 1，特征 → d_model）
        self._d_time = max(1, int(d_time)) if d_time is not None else None
        self._d_feature = max(1, int(d_feature)) if d_feature is not None else None
        if self._d_time is not None and self._d_feature is not None:
            self.d_model = self._d_time * self._d_feature
        self._use_dtem_dfea = self._d_time is not None and self._d_feature is not None

        if self._use_dtem_dfea:
            D_tem, D_fea = self._d_time, self._d_feature
            self.time_mlp_scada = nn.Linear(self.L, D_tem)
            self.time_mlp_cerra = nn.Linear(self.H, D_tem)
            self.proj_scada_raw = nn.Linear(self.SCADA_RAW_DIM, D_fea)
            self.proj_cerra_raw = nn.Linear(self.CERRA_RAW_DIM, D_fea)
        else:
            self.time_mlp_scada = nn.Linear(self.L, 1)
            self.time_mlp_cerra = nn.Linear(self.H, 1)
            self.proj_scada_raw = nn.Linear(self.SCADA_RAW_DIM, self.d_model)
            self.proj_cerra_raw = nn.Linear(self.CERRA_RAW_DIM, self.d_model)

        self._has_derived = self.F_cerra_derived > 0 or self.F_scada_derived > 0
        if self._use_dtem_dfea:
            D_tem, D_fea = self._d_time, self._d_feature
            if self.F_cerra_derived > 0:
                self.time_mlp_cerra_derived = nn.Linear(self.H, D_tem)
                self.mlp_cerra_derived = nn.Linear(self.F_cerra_derived, D_fea)
            else:
                self.register_parameter("time_mlp_cerra_derived", None)
                self.register_parameter("mlp_cerra_derived", None)
            if self.F_scada_derived > 0:
                self.time_mlp_scada_derived = nn.Linear(self.L, D_tem)
                self.mlp_scada_derived = nn.Linear(self.F_scada_derived, D_fea)
            else:
                self.register_parameter("time_mlp_scada_derived", None)
                self.register_parameter("mlp_scada_derived", None)
            self.register_parameter("proj_derived", None)
        else:
            if self.F_cerra_derived > 0:
                self.time_mlp_cerra_derived = nn.Linear(self.H, 1)
                self.mlp_cerra_derived = nn.Linear(self.F_cerra_derived, self.d_hidden_derived)
            else:
                self.register_parameter("time_mlp_cerra_derived", None)
                self.register_parameter("mlp_cerra_derived", None)
            if self.F_scada_derived > 0:
                self.time_mlp_scada_derived = nn.Linear(self.L, 1)
                self.mlp_scada_derived = nn.Linear(self.F_scada_derived, self.d_hidden_derived)
            else:
                self.register_parameter("time_mlp_scada_derived", None)
                self.register_parameter("mlp_scada_derived", None)
            if self._has_derived and self.d_hidden_derived != self.d_model:
                self.proj_derived = nn.Linear(self.d_hidden_derived, self.d_model)
            else:
                self.register_parameter("proj_derived", None)
        # 路3 可学习缩放：4D after_fft 时初值 0.1 使物理路略占优
        if self._has_derived:
            init_scale = 0.1 if (self.use_4d and not self.fusion_before_fft) else 0.0
            self.log_scale_derived = nn.Parameter(torch.tensor(init_scale))
        else:
            self.register_parameter("log_scale_derived", None)

        # use_4d：4D 输入，FFT 在时间维。fusion_before_fft=True=先 concat 再 FFT(before)，False=先 FFT 再 concat(after)，与 3D 命名一致
        if self.use_4d:
            self.proj_scada_4d = nn.Linear(self.SCADA_RAW_DIM, self.d_model)
            self.proj_cerra_4d = nn.Linear(self.CERRA_RAW_DIM, self.d_model)
            if self._has_derived:
                if self.F_cerra_derived > 0:
                    self.mlp_cerra_derived_4d = nn.Linear(self.F_cerra_derived, self.d_model)
                else:
                    self.register_parameter("mlp_cerra_derived_4d", None)
                if self.F_scada_derived > 0:
                    self.mlp_scada_derived_4d = nn.Linear(self.F_scada_derived, self.d_model)
                else:
                    self.register_parameter("mlp_scada_derived_4d", None)
            else:
                self.register_parameter("mlp_cerra_derived_4d", None)
                self.register_parameter("mlp_scada_derived_4d", None)
            modes_first_4d = (nfl_modes_first if nfl_modes_first is not None else nfl_modes)
            fft_dim, fft_length = {"time": (1, self.L), "path": (2, self.L_path), "hidden": (3, self.d_model)}[self.nfl_4d_fft_dim]
            if self.nfl_layers == 0:
                self.nfl_first_4d = None
                self.nfl_rest_4d = nn.ModuleList()
                self.nfl_norm_only_4d = nn.LayerNorm(self.d_model)
                self.nfl_no_fft_norm_4d = None
            elif not self.nfl_fft_enabled:
                self.nfl_first_4d = None
                self.nfl_rest_4d = nn.ModuleList()
                self.nfl_norm_only_4d = None
                self.nfl_no_fft_norm_4d = None
                # 关闭 FFT 时保留 linear/conv 结构，用时域 1D Conv 替代
                self.nfl_first_4d_time = NeuralFourierLayer4DTimeDomain(
                    self.L, self.L_path, self.d_model, kernel_size=3, residual_scale=1.0,
                )
                self.nfl_rest_4d_time = nn.ModuleList()
                for i in range(self.nfl_layers - 1):
                    rs = 1.0 / math.sqrt(i + 2) if nfl_depth_scale else 1.0
                    self.nfl_rest_4d_time.append(NeuralFourierLayer4DTimeDomain(
                        self.L, self.L_path, self.d_model, kernel_size=3, residual_scale=rs,
                    ))
            else:
                self.nfl_first_4d = NeuralFourierLayer4D(
                    fft_dim, fft_length, self.d_model, modes=modes_first_4d,
                    spectral_drop=spectral_drop, residual_scale=1.0,
                )
                self.nfl_rest_4d = nn.ModuleList()
                for i in range(self.nfl_layers - 1):
                    rs = 1.0 / math.sqrt(i + 2) if nfl_depth_scale else 1.0
                    self.nfl_rest_4d.append(NeuralFourierLayer4D(
                        fft_dim, fft_length, self.d_model, modes=nfl_modes,
                        spectral_drop=spectral_drop, residual_scale=rs,
                    ))
                self.nfl_norm_only_4d = None
                self.nfl_no_fft_norm_4d = None
                self.nfl_first_4d_time = None
                self.nfl_rest_4d_time = nn.ModuleList()
            # 4D after_fft：先每路 FFT 再频域 concat，需要 proj_*_te 与 temporal_freq_layers
            self.proj_scada_te = nn.Linear(self.SCADA_RAW_DIM, self.d_model)
            self.proj_cerra_te = nn.Linear(self.CERRA_RAW_DIM, self.d_model)
            if self._has_derived:
                self.mlp_cerra_derived_te = nn.Linear(self.F_cerra_derived, self.d_model)
                self.mlp_scada_derived_te = nn.Linear(self.F_scada_derived, self.d_model)
            else:
                self.register_parameter("mlp_cerra_derived_te", None)
                self.register_parameter("mlp_scada_derived_te", None)
            modes_te = modes_first_4d if self.nfl_layers == 0 else (nfl_modes_first if nfl_modes_first is not None else nfl_modes)
            self.temporal_freq_layers = nn.ModuleList()
            nfl_fft_layers = self.nfl_layers if self.nfl_fft_enabled else 0
            for i in range(nfl_fft_layers):
                rs = 1.0 / math.sqrt(i + 1) if (nfl_depth_scale and i > 0) else 1.0
                self.temporal_freq_layers.append(TemporalFreqMixLayer(
                    self.L, self.d_model, modes=modes_te,
                    spectral_drop=spectral_drop, residual_scale=rs,
                ))
            self.te_norm_only = nn.LayerNorm(self.d_model) if self.nfl_layers == 0 else None
            if self.nfl_layers >= 1 and not self.nfl_fft_enabled:
                self.nfl_no_fft_norm_4d_te = None
                self.temporal_time_layers = nn.ModuleList()
                for i in range(self.nfl_layers):
                    rs = 1.0 / math.sqrt(i + 1) if (nfl_depth_scale and i > 0) else 1.0
                    self.temporal_time_layers.append(NeuralFourierLayer4DTimeDomain(
                        self.L, self.L_path, self.d_model, kernel_size=3, residual_scale=rs,
                    ))
            else:
                self.nfl_no_fft_norm_4d_te = None
                self.temporal_time_layers = nn.ModuleList()
            # 4D after_fft 频域融合：仅当 fusion_method != concat 时建模块；per_source_refine_then_fuse 用 4 个 RefinePerSource4D 在 concat 前精炼
            Lf_4d = self.L // 2 + 1
            if self.after_fft_fusion_method == "per_source_refine_then_fuse":
                self.refine_cerra_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_scada_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_derived_cerra_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_derived_scada_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.after_fusion_4d = None
            elif self.after_fft_fusion_method == "per_source_refine_then_fuse_path_mix":
                self.refine_cerra_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_scada_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_derived_cerra_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.refine_derived_scada_4d = RefinePerSource4D(Lf_4d, self.d_model, modes=modes_te)
                self.after_fusion_4d = AfterFFTFusion4D(
                    "path_mix",
                    Lf_4d,
                    self.L_path,
                    self.d_model,
                    n_cerra=self.K,
                    n_scada=self.N,
                    n_derived_cerra=self.K,
                    n_derived_scada=self.N,
                    modes=modes_te,
                    path_mix_kernel=max(0, int(nfl_after_fft_path_mix)),
                )
            elif self.after_fft_fusion_method != "concat":
                self.refine_cerra_4d = None
                self.refine_scada_4d = None
                self.refine_derived_cerra_4d = None
                self.refine_derived_scada_4d = None
                self.after_fusion_4d = AfterFFTFusion4D(
                    self.after_fft_fusion_method,
                    Lf_4d,
                    self.L_path,
                    self.d_model,
                    n_cerra=self.K,
                    n_scada=self.N,
                    n_derived_cerra=self.K,
                    n_derived_scada=self.N,
                    modes=modes_te,
                    path_mix_kernel=max(0, int(nfl_after_fft_path_mix)),
                )
            else:
                self.refine_cerra_4d = None
                self.refine_scada_4d = None
                self.refine_derived_cerra_4d = None
                self.refine_derived_scada_4d = None
                self.after_fusion_4d = None
            # 4D after_fft 专用：沿 Lf 的 freq_conv、时域 identity 残差；FFT+融合移入 NFL 内（after_fft_prep_4d）
            if not self.fusion_before_fft:
                if max(0, int(nfl_after_fft_freq_conv)) > 0:
                    self.freq_conv_4d = FreqConv4D(Lf_4d, max(0, int(nfl_after_fft_freq_conv)))
                else:
                    self.freq_conv_4d = None
                if self.nfl_layers >= 1 and self.nfl_fft_enabled:
                    self.log_identity_scale_4d_after_fft = nn.Parameter(torch.tensor(float(after_fft_identity_scale_init)))
                    # FFT 与 after_fusion 做在 NFL 内部：先 FFT 再融合，再过 linear/conv。prep 输出 (fused_fft, identity_time)
                    self.after_fft_prep_4d = NFL4DAfterFFTPrep(
                        self.L,
                        self.L_path,
                        n_cerra=self.K,
                        n_scada=self.N,
                        n_derived_cerra=self.K,
                        n_derived_scada=self.N,
                        after_fusion_4d=self.after_fusion_4d,
                        freq_conv_4d=self.freq_conv_4d,
                        refine_cerra_4d=getattr(self, "refine_cerra_4d", None),
                        refine_scada_4d=getattr(self, "refine_scada_4d", None),
                        refine_derived_cerra_4d=getattr(self, "refine_derived_cerra_4d", None),
                        refine_derived_scada_4d=getattr(self, "refine_derived_scada_4d", None),
                    )
                else:
                    self.register_parameter("log_identity_scale_4d_after_fft", None)
                    self.after_fft_prep_4d = None
            else:
                self.freq_conv_4d = None
                self.register_parameter("log_identity_scale_4d_after_fft", None)
                self.after_fft_prep_4d = None
                self.nfl_no_fft_norm_4d_te = None
        else:
            self.proj_scada_4d = None
            self.proj_cerra_4d = None
            self.mlp_cerra_derived_4d = None
            self.mlp_scada_derived_4d = None
            self.nfl_first_4d = None
            self.nfl_rest_4d = nn.ModuleList()
            self.nfl_norm_only_4d = None
            self.nfl_no_fft_norm_4d = None
            self.nfl_first_4d_time = None
            self.nfl_rest_4d_time = nn.ModuleList()
            self.temporal_time_layers = nn.ModuleList()
            self.proj_scada_te = None
            self.proj_cerra_te = None
            self.mlp_cerra_derived_te = None
            self.mlp_scada_derived_te = None
            self.temporal_freq_layers = nn.ModuleList()
            self.te_norm_only = None
            self.refine_cerra_4d = None
            self.refine_scada_4d = None
            self.refine_derived_cerra_4d = None
            self.refine_derived_scada_4d = None
            self.after_fusion_4d = None
            self.freq_conv_4d = None
            self.register_parameter("log_identity_scale_4d_after_fft", None)
            self.after_fft_prep_4d = None
            self.nfl_no_fft_norm_4d_te = None

        # nfl_layers=0：不过 NFL，concat 后只做 LayerNorm，直接给 decoder（纯 MLP 基线）
        # nfl_layers>=1：第一层做融合，后续层堆叠；nfl_fft_enabled=False 时 NFL 内不做 FFT，仅 LayerNorm
        modes_first = (nfl_modes_first if nfl_modes_first is not None else nfl_modes)
        if self.nfl_layers == 0:
            self.nfl_first = None
            self.nfl_rest = nn.ModuleList()
            self.nfl_after_fft = None
            self.nfl_norm_only = nn.LayerNorm(self.d_model)
            self.nfl_no_fft_norm = None
        elif not self.nfl_fft_enabled:
            self.nfl_first = None
            self.nfl_rest = nn.ModuleList()
            self.nfl_after_fft = None
            self.nfl_norm_only = None
            self.nfl_no_fft_norm = nn.LayerNorm(self.d_model)
        elif self.fusion_before_fft:
            self.nfl_first = NeuralFourierLayerHidden(
                self.d_model,
                modes=modes_first,
                spectral_drop=spectral_drop,
                residual_scale=1.0,
            )
            self.nfl_after_fft = None
            self.nfl_norm_only = None
            self.nfl_no_fft_norm = None
            rest_layers = []
            for i in range(self.nfl_layers - 1):
                sd = min(spectral_drop + (i + 1) * 0.05, 0.25) if nfl_depth_scale else spectral_drop
                if nfl_depth_scale:
                    is_last_rest = i == self.nfl_layers - 2
                    rs = 1.0 / math.sqrt(i + 3) if (self.nfl_layers >= 3 and is_last_rest) else 1.0 / math.sqrt(i + 2)
                else:
                    rs = 1.0
                rest_layers.append(NeuralFourierLayerHidden(
                    self.d_model, modes=nfl_modes, spectral_drop=sd, residual_scale=rs
                ))
            self.nfl_rest = nn.ModuleList(rest_layers)
        else:
            path_mix = max(0, int(nfl_after_fft_path_mix))
            freq_conv = max(0, int(nfl_after_fft_freq_conv))
            self.nfl_no_fft_norm = None
            self.nfl_first = NeuralFourierLayerHiddenFuseAfterFFT(
                self.d_model,
                modes=modes_first,
                spectral_drop=spectral_drop,
                residual_scale=1.0,
                path_mix_kernel=path_mix,
                freq_conv_kernel=freq_conv,
            )
            self.nfl_norm_only = None
            rest_layers = []
            for i in range(self.nfl_layers - 1):
                sd = min(spectral_drop + (i + 1) * 0.05, 0.25) if nfl_depth_scale else spectral_drop
                if nfl_depth_scale:
                    is_last_rest = i == self.nfl_layers - 2
                    rs = 1.0 / math.sqrt(i + 3) if (self.nfl_layers >= 3 and is_last_rest) else 1.0 / math.sqrt(i + 2)
                else:
                    rs = 1.0
                rest_layers.append(NeuralFourierLayerHiddenFuseAfterFFT(
                    self.d_model, modes=nfl_modes, spectral_drop=sd, residual_scale=rs,
                    path_mix_kernel=path_mix, freq_conv_kernel=freq_conv,
                ))
            self.nfl_rest = nn.ModuleList(rest_layers)

    def _time_compress(self, x: torch.Tensor, time_mlp: nn.Linear, dim_time: int = 1) -> torch.Tensor:
        """(B, T, nodes, F) → (B, nodes, F, T) → Linear(T,1) → (B, 1, nodes, F)。"""
        x = x.permute(0, 2, 3, dim_time)
        x = time_mlp(x)
        return x.permute(0, 3, 1, 2)

    def _time_feature_compress(
        self, x: torch.Tensor, time_mlp: nn.Linear, fea_mlp: nn.Linear, dim_time: int = 1
    ) -> torch.Tensor:
        """(B, T, nodes, F) → 时间 T→D_tem、特征 F→D_fea → (B, nodes, D_tem*D_fea)。"""
        x = x.permute(0, 2, 3, dim_time)
        x = time_mlp(x)
        x = x.permute(0, 1, 3, 2)
        x = fea_mlp(x)
        return x.reshape(x.size(0), x.size(1), -1)

    def _pad_time_to_L(self, x: torch.Tensor, dim_time: int = 1) -> torch.Tensor:
        """(B, H, nodes, D) 在时间维 pad 到 L（H<=L），末尾补零。"""
        if x.size(dim_time) >= self.L:
            return x[:, : self.L]
        pad_len = self.L - x.size(dim_time)
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad_len), value=0.0)

    def _forward_4d_after_fft(
        self,
        x_obs: torch.Tensor,
        fc0: torch.Tensor,
        feat_cerra_derived: torch.Tensor | None,
        feat_scada_derived: torch.Tensor | None,
    ) -> torch.Tensor:
        """4D after_fft：时域四路 concat；nfl=0 取最后一帧+norm；nfl>=1 在 NFL 内做 FFT+融合( prep )再过 linear/conv (temporal_freq_layers)，identity 残差后 mean(dim=1)。"""
        B, L_in, N, _ = x_obs.shape
        # 使用 time_expand 专用投影（始终输出 d_model，与 D_tem/D_fea 兼容）
        feat_s = torch.cat([x_obs[..., 0:1], x_obs[..., 2:5]], dim=-1)
        h_s = self.proj_scada_te(feat_s)
        speed = fc0[..., 0:1]
        dir_deg = fc0[..., 1:2]
        dir_rad = torch.deg2rad(_nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
        feat_c = torch.cat([speed, torch.sin(dir_rad), torch.cos(dir_rad)], dim=-1)
        h_c = self.proj_cerra_te(feat_c)
        h_c = self._pad_time_to_L(h_c, 1)
        if self._has_derived:
            if self.F_cerra_derived > 0:
                f_c = feat_cerra_derived if feat_cerra_derived is not None else x_obs.new_zeros(B, self.H, self.K, self.F_cerra_derived)
                f_c = _nan_to_num(f_c, nan=0.0, posinf=0.0, neginf=0.0)
                h_dc = self.mlp_cerra_derived_te(f_c)
                h_dc = self._pad_time_to_L(h_dc, 1)
            else:
                h_dc = x_obs.new_zeros(B, self.L, self.K, self.d_model)
            if self.F_scada_derived > 0:
                f_s = feat_scada_derived if feat_scada_derived is not None else x_obs.new_zeros(B, L_in, N, self.F_scada_derived)
                f_s = _nan_to_num(f_s, nan=0.0, posinf=0.0, neginf=0.0)
                h_ds = self.mlp_scada_derived_te(f_s)
            else:
                h_ds = x_obs.new_zeros(B, self.L, N, self.d_model)
            if self.log_scale_derived is not None:
                scale = torch.exp(torch.clamp(self.log_scale_derived, -0.5, 1.0))
                h_dc = h_dc * scale
                h_ds = h_ds * scale
        else:
            h_dc = x_obs.new_zeros(B, self.L, self.K, self.d_model)
            h_ds = x_obs.new_zeros(B, self.L, N, self.d_model)
        if self.ablate_cerra:
            h_c = torch.zeros_like(h_c)
            h_dc = torch.zeros_like(h_dc)
        if self.ablate_scada:
            h_s = torch.zeros_like(h_s)
            h_ds = torch.zeros_like(h_ds)
        if self.ablate_derived:
            h_dc = torch.zeros_like(h_dc)
            h_ds = torch.zeros_like(h_ds)
        # 不在 NFL 外做 FFT：encoder 只做时域 concat；FFT 在 NFL 内（after_fft_prep_4d）。nfl=0 无 NFL 故无 FFT，取最后一帧
        fused_time = torch.cat([h_c, h_s, h_dc, h_ds], dim=2)
        if self.nfl_layers == 0:
            return _nan_to_num(self.te_norm_only(fused_time[:, -1, :, :]), nan=0.0, posinf=0.0, neginf=0.0)
        if not self.nfl_fft_enabled:
            for layer in self.temporal_time_layers:
                fused_time = layer(fused_time)
            return _nan_to_num(fused_time.mean(dim=1), nan=0.0, posinf=0.0, neginf=0.0)
        # nfl>=1 且 nfl_fft_enabled：NFL 内先 FFT+融合（prep），再过 linear/conv（temporal_freq_layers）
        fused_fft, identity_time = self.after_fft_prep_4d(fused_time)
        identity_time = _nan_to_num(identity_time, nan=0.0, posinf=0.0, neginf=0.0)
        x = self.temporal_freq_layers[0](fused_fft)
        for i in range(1, len(self.temporal_freq_layers)):
            # NFL 层间：上一层层出时域，下一层吃频域，此处 rfft 仍属 NFL 栈内
            x_fft = _nan_to_num_complex(torch.fft.rfft(x, dim=1))
            x = self.temporal_freq_layers[i](x_fft)
        scale = torch.sigmoid(self.log_identity_scale_4d_after_fft)
        x = x + scale * identity_time
        out = x.mean(dim=1)
        return _nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _forward_4d_before_fft(
        self,
        x_obs: torch.Tensor,
        fc0: torch.Tensor,
        feat_cerra_derived: torch.Tensor | None,
        feat_scada_derived: torch.Tensor | None,
        return_4d: bool = False,
    ) -> torch.Tensor:
        """4D before_fft：先在时域按路径 concat 成 (B, L, 2K+2N, D)，再在时间维 FFT → NFL → 取时间 last（或 return_4d 时返回整段 4D）。"""
        B, L_in, N, _ = x_obs.shape
        feat_s = torch.cat([x_obs[..., 0:1], x_obs[..., 2:5]], dim=-1)
        h_scada = self.proj_scada_4d(feat_s)
        speed = fc0[..., 0:1]
        dir_deg = fc0[..., 1:2]
        dir_rad = torch.deg2rad(_nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
        feat_c = torch.cat([speed, torch.sin(dir_rad), torch.cos(dir_rad)], dim=-1)
        h_cerra = self.proj_cerra_4d(feat_c)
        h_cerra = self._pad_time_to_L(h_cerra, 1)
        if self._has_derived:
            if self.F_cerra_derived > 0:
                f_c = feat_cerra_derived if feat_cerra_derived is not None else x_obs.new_zeros(B, self.H, self.K, self.F_cerra_derived)
                f_c = _nan_to_num(f_c, nan=0.0, posinf=0.0, neginf=0.0)
                h_dc = self.mlp_cerra_derived_4d(f_c)
                h_dc = self._pad_time_to_L(h_dc, 1)
            else:
                h_dc = x_obs.new_zeros(B, self.L, self.K, self.d_model)
            if self.F_scada_derived > 0:
                f_s = feat_scada_derived if feat_scada_derived is not None else x_obs.new_zeros(B, L_in, N, self.F_scada_derived)
                f_s = _nan_to_num(f_s, nan=0.0, posinf=0.0, neginf=0.0)
                h_ds = self.mlp_scada_derived_4d(f_s)
            else:
                h_ds = x_obs.new_zeros(B, self.L, N, self.d_model)
            if self.log_scale_derived is not None:
                scale = torch.exp(torch.clamp(self.log_scale_derived, -0.5, 1.0))
                h_dc = h_dc * scale
                h_ds = h_ds * scale
        else:
            h_dc = x_obs.new_zeros(B, self.L, self.K, self.d_model)
            h_ds = x_obs.new_zeros(B, self.L, N, self.d_model)
        if self.ablate_cerra:
            h_cerra = torch.zeros_like(h_cerra)
            h_dc = torch.zeros_like(h_dc)
        if self.ablate_scada:
            h_scada = torch.zeros_like(h_scada)
            h_ds = torch.zeros_like(h_ds)
        if self.ablate_derived:
            h_dc = torch.zeros_like(h_dc)
            h_ds = torch.zeros_like(h_ds)
        fused = torch.cat([h_cerra, h_scada, h_dc, h_ds], dim=2)
        if self.nfl_layers == 0:
            if return_4d:
                fused = self.nfl_norm_only_4d(fused)
            else:
                fused = self.nfl_norm_only_4d(fused[:, -1, :, :])
        elif not self.nfl_fft_enabled:
            fused = self.nfl_first_4d_time(fused)
            for layer in self.nfl_rest_4d_time:
                fused = layer(fused)
            if not return_4d:
                fused = fused[:, -1, :, :]
        else:
            fused = self.nfl_first_4d(fused)
            for layer in self.nfl_rest_4d:
                fused = layer(fused)
            if not return_4d:
                fused = fused[:, -1, :, :]
        return _nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        x_obs: torch.Tensor,
        x_an: torch.Tensor | None,
        coords: torch.Tensor,
        pos: torch.Tensor,
        fc0: torch.Tensor,
        feat_cerra_derived: torch.Tensor | None = None,
        feat_scada_derived: torch.Tensor | None = None,
        x_an_valid: torch.Tensor | None = None,
        fc0v: torch.Tensor | None = None,
        return_4d: bool = False,
    ) -> torch.Tensor:
        x_obs = _nan_to_num(x_obs, nan=0.0, posinf=0.0, neginf=0.0)
        fc0 = _nan_to_num(fc0, nan=0.0, posinf=0.0, neginf=0.0)
        B, L_in, N, _ = x_obs.shape
        if fc0.dim() != 4:
            raise RuntimeError(f"FNP Light 仅支持 fc0 4 维 (B,H+1,K,4)，当前 ndim={fc0.dim()}")
        _, H_in, K_in, _ = fc0.shape
        if K_in != self.K or H_in != self.H:
            raise RuntimeError(f"fc0 (shared) H={H_in} K={K_in}, encoder H={self.H} K={self.K}")
        if L_in != self.L:
            raise RuntimeError(f"x_obs 时间维 L_in={L_in} 与 encoder L={self.L} 不一致")

        if self.use_4d:
            if self.fusion_before_fft:
                return self._forward_4d_before_fft(x_obs, fc0, feat_cerra_derived, feat_scada_derived, return_4d=return_4d)
            return self._forward_4d_after_fft(x_obs, fc0, feat_cerra_derived, feat_scada_derived)

        if self._use_dtem_dfea:
            # 通用 (D_tem, D_fea)：时间 T→D_tem、特征 F→D_fea，输出 (B, nodes, D_tem*D_fea)
            feat_scada = torch.cat([x_obs[..., 0:1], x_obs[..., 2:5]], dim=-1)
            h_scada = self._time_feature_compress(feat_scada, self.time_mlp_scada, self.proj_scada_raw, dim_time=1)
            speed = fc0[..., 0:1]
            dir_deg = fc0[..., 1:2]
            dir_rad = torch.deg2rad(_nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
            feat_cerra = torch.cat([speed, torch.sin(dir_rad), torch.cos(dir_rad)], dim=-1)
            h_cerra = self._time_feature_compress(feat_cerra, self.time_mlp_cerra, self.proj_cerra_raw, dim_time=1)
            if self._has_derived:
                if self.F_cerra_derived > 0:
                    f_cerra = feat_cerra_derived if feat_cerra_derived is not None else x_obs.new_zeros(B, self.H, self.K, self.F_cerra_derived)
                    f_cerra = _nan_to_num(f_cerra, nan=0.0, posinf=0.0, neginf=0.0)
                    h_derived_cerra = self._time_feature_compress(f_cerra, self.time_mlp_cerra_derived, self.mlp_cerra_derived, dim_time=1)
                else:
                    h_derived_cerra = x_obs.new_zeros(B, self.K, self.d_model)
                if self.F_scada_derived > 0:
                    f_scada = feat_scada_derived if feat_scada_derived is not None else x_obs.new_zeros(B, L_in, N, self.F_scada_derived)
                    f_scada = _nan_to_num(f_scada, nan=0.0, posinf=0.0, neginf=0.0)
                    h_derived_scada = self._time_feature_compress(f_scada, self.time_mlp_scada_derived, self.mlp_scada_derived, dim_time=1)
                else:
                    h_derived_scada = x_obs.new_zeros(B, N, self.d_model)
                if self.log_scale_derived is not None:
                    scale = torch.exp(torch.clamp(self.log_scale_derived, -0.5, 1.0))
                    h_derived_cerra = h_derived_cerra * scale
                    h_derived_scada = h_derived_scada * scale
            else:
                h_derived_cerra = x_obs.new_zeros(B, self.K, self.d_model)
                h_derived_scada = x_obs.new_zeros(B, N, self.d_model)
        else:
            # 原逻辑：时间压成 1，特征 → d_model
            feat_scada = torch.cat([x_obs[..., 0:1], x_obs[..., 2:5]], dim=-1)
            feat_scada = self._time_compress(feat_scada, self.time_mlp_scada, dim_time=1)
            h_scada = self.proj_scada_raw(feat_scada).squeeze(1)
            speed = fc0[..., 0:1]
            dir_deg = fc0[..., 1:2]
            dir_rad = torch.deg2rad(_nan_to_num(dir_deg, nan=0.0, posinf=0.0, neginf=0.0))
            sin_dir = torch.sin(dir_rad)
            cos_dir = torch.cos(dir_rad)
            feat_cerra = torch.cat([speed, sin_dir, cos_dir], dim=-1)
            feat_cerra = self._time_compress(feat_cerra, self.time_mlp_cerra, dim_time=1)
            h_cerra = self.proj_cerra_raw(feat_cerra).squeeze(1)
            if self._has_derived:
                if self.F_cerra_derived > 0:
                    f_cerra = feat_cerra_derived
                    if f_cerra is None:
                        f_cerra = x_obs.new_zeros(B, self.H, self.K, self.F_cerra_derived)
                    else:
                        f_cerra = _nan_to_num(f_cerra, nan=0.0, posinf=0.0, neginf=0.0)
                    if f_cerra.shape[1] != self.H or f_cerra.shape[2] != self.K or f_cerra.shape[-1] != self.F_cerra_derived:
                        raise RuntimeError(
                            f"feat_cerra_derived 应为 (B, H+1={self.H}, K={self.K}, F_cerra={self.F_cerra_derived})，当前 {tuple(f_cerra.shape)}"
                        )
                    f_cerra = self._time_compress(f_cerra, self.time_mlp_cerra_derived, dim_time=1)
                    h_derived_cerra = self.mlp_cerra_derived(f_cerra).squeeze(1)
                else:
                    h_derived_cerra = x_obs.new_zeros(B, self.K, self.d_hidden_derived)
                if self.F_scada_derived > 0:
                    f_scada = feat_scada_derived
                    if f_scada is None:
                        f_scada = x_obs.new_zeros(B, L_in, N, self.F_scada_derived)
                    else:
                        f_scada = _nan_to_num(f_scada, nan=0.0, posinf=0.0, neginf=0.0)
                    if f_scada.shape[1] != self.L or f_scada.shape[2] != N or f_scada.shape[-1] != self.F_scada_derived:
                        raise RuntimeError(
                            f"feat_scada_derived 应为 (B, L={self.L}, N, F_scada={self.F_scada_derived})，当前 {tuple(f_scada.shape)}"
                        )
                    f_scada = self._time_compress(f_scada, self.time_mlp_scada_derived, dim_time=1)
                    h_derived_scada = self.mlp_scada_derived(f_scada).squeeze(1)
                else:
                    h_derived_scada = x_obs.new_zeros(B, N, self.d_hidden_derived)
                if self.proj_derived is not None:
                    h_derived_cerra = self.proj_derived(h_derived_cerra)
                    h_derived_scada = self.proj_derived(h_derived_scada)
                if self.log_scale_derived is not None:
                    scale_derived = torch.exp(torch.clamp(self.log_scale_derived, -0.5, 1.0))
                    h_derived_cerra = h_derived_cerra * scale_derived
                    h_derived_scada = h_derived_scada * scale_derived
            else:
                h_derived_cerra = x_obs.new_zeros(B, self.K, self.d_model)
                h_derived_scada = x_obs.new_zeros(B, N, self.d_model)

        # 消融：去掉 NWP(CERRA)、SCADA 或第三路派生时，将对应分支置零，保持序列长度 2K+2N 不变
        if self.ablate_cerra:
            h_cerra = torch.zeros_like(h_cerra)
            h_derived_cerra = torch.zeros_like(h_derived_cerra)
        if self.ablate_scada:
            h_scada = torch.zeros_like(h_scada)
            h_derived_scada = torch.zeros_like(h_derived_scada)
        if self.ablate_derived:
            h_derived_cerra = torch.zeros_like(h_derived_cerra)
            h_derived_scada = torch.zeros_like(h_derived_scada)

        # nfl_layers=0：仅 concat + LayerNorm；nfl_layers>=1：第一层 NFL（含融合）+ 后续层；nfl_fft_enabled=False 时仅 LayerNorm
        fused = torch.cat([h_cerra, h_scada, h_derived_cerra, h_derived_scada], dim=1)
        if self.nfl_layers == 0:
            fused = self.nfl_norm_only(fused)
        elif not self.nfl_fft_enabled:
            fused = self.nfl_no_fft_norm(fused)
        elif self.fusion_before_fft:
            fused = self.nfl_first(fused)
            for layer in self.nfl_rest:
                fused = layer(fused)
        else:
            fused = self.nfl_first([h_cerra, h_scada, h_derived_cerra, h_derived_scada])
            for layer in self.nfl_rest:
                n_node = fused.size(1)
                n_scada = (n_node - 2 * self.K) // 2
                segs = [
                    fused[:, 0 : self.K],
                    fused[:, self.K : self.K + n_scada],
                    fused[:, self.K + n_scada : 2 * self.K + n_scada],
                    fused[:, 2 * self.K + n_scada :],
                ]
                fused = layer(segs)
        return _nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0)
