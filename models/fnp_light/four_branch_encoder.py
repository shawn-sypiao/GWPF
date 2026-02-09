# FNP Light 四分支编码器：SCADA 标量/矢量、CERRA 标量/矢量。
# 可选不使用历史天气（use_cerra_analysis=False）：仅用 CERRA 预报 fc0，不用 x_an。
from __future__ import annotations

import torch
import torch.nn as nn

from .utils import _nan_to_num, _wind_uv_from_speed_dir_sincos
from .blocks import FuncRepVFR, GridEncoder, HorizonPool


class FourBranchEncoder(nn.Module):
    """
    输入: x_obs (B,L,N,7), coords (L*N,3), pos, fc0 (B,H,N,K,4), 可选 x_an_valid, fc0v.
    当 use_cerra_analysis=False 时不使用 x_an（历史天气），CERRA 仅来自预报 fc0。
    输出: z_scada_s, z_scada_v, z_cerra_s, z_cerra_v，均为 (B,L,N,D)。
    """

    def __init__(
        self,
        d_model: int,
        K: int = 16,
        use_cerra_analysis: bool = False,
        setconv_topk: int | None = None,
        setconv_drop: float = 0.0,
        spectral_drop: float = 0.0,
        nfl_modes: int = 8,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.K = int(K)
        self.use_cerra_analysis = bool(use_cerra_analysis)

        self.obs_scalar_enc = FuncRepVFR(
            3, self.d_model,
            modes=nfl_modes,
            setconv_topk=setconv_topk,
            setconv_drop=setconv_drop,
            spectral_drop=spectral_drop,
        )
        self.obs_vec_enc = FuncRepVFR(
            6, self.d_model,
            modes=nfl_modes,
            setconv_topk=setconv_topk,
            setconv_drop=setconv_drop,
            spectral_drop=spectral_drop,
        )

        if self.use_cerra_analysis:
            self.bg_scalar_enc = GridEncoder(self.d_model, K=self.K, feat_per_point=1)
            self.bg_vec_enc = GridEncoder(self.d_model, K=self.K, feat_per_point=2)

        self.fc_scalar_enc = GridEncoder(self.d_model, K=self.K, feat_per_point=1)
        self.fc_vec_enc = GridEncoder(self.d_model, K=self.K, feat_per_point=2)
        self.fc_scalar_pool = HorizonPool(self.d_model, self.d_model)
        self.fc_vec_pool = HorizonPool(self.d_model, self.d_model)

    def _broadcast_pos(self, pos: torch.Tensor, B: int, T: int, N: int, K: int, device):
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
            raise RuntimeError(f"pos shape mismatch: {tuple(pos.shape)} vs (B,T,N,K,3)=({B},{T},{N},{K},3)")
        return pos

    def forward(
        self,
        x_obs: torch.Tensor,
        x_an: torch.Tensor | None,
        coords: torch.Tensor,
        pos: torch.Tensor,
        fc0: torch.Tensor,
        x_an_valid: torch.Tensor | None = None,
        fc0v: torch.Tensor | None = None,
    ):
        x_obs = _nan_to_num(x_obs, nan=0.0, posinf=0.0, neginf=0.0)
        fc0 = _nan_to_num(fc0, nan=0.0, posinf=0.0, neginf=0.0)
        if fc0v is not None:
            fc0v = _nan_to_num(fc0v, nan=0.0, posinf=0.0, neginf=0.0)

        B, L, N, _ = x_obs.shape
        _, H, N2, K, _ = fc0.shape
        if N2 != N or K != self.K:
            raise RuntimeError(f"fc0 shape mismatch: N={N}, K={self.K}, got {tuple(fc0.shape)}")

        # ========== 第一步：SCADA 与 CERRA 拆分为标量 / 矢量（只做切片与派生，不编码）==========
        # ---------- SCADA 标量：x_obs 前 3 维 ----------
        x_obs_scalar = x_obs[..., 0:3]   # (B,L,N,3) [P3, dP3, W3]

        # ---------- SCADA 矢量：由 x_obs 派生 [u,v,nac_sin,nac_cos,cos_mis,sin_mis] ----------
        W3 = x_obs[..., 2]
        dir_sin, dir_cos = x_obs[..., 3], x_obs[..., 4]
        nac_sin, nac_cos = x_obs[..., 5], x_obs[..., 6]
        u_sc, v_sc = _wind_uv_from_speed_dir_sincos(W3, dir_sin, dir_cos)
        cos_mis = dir_cos * nac_cos + dir_sin * nac_sin
        sin_mis = dir_sin * nac_cos - dir_cos * nac_sin
        cos_mis = _nan_to_num(cos_mis, nan=0.0, posinf=0.0, neginf=0.0)
        sin_mis = _nan_to_num(sin_mis, nan=0.0, posinf=0.0, neginf=0.0)
        x_obs_vec = torch.stack([u_sc, v_sc, nac_sin, nac_cos, cos_mis, sin_mis], dim=-1)  # (B,L,N,6)

        # ---------- CERRA 标量/矢量（FNP Light 格式: fc0 最后一维 (speed, direction, u, v)）----------
        fc_speed = fc0[..., 0:1]   # (B,H,N,K,1) 标量
        fc_vec = fc0[..., 2:4]      # (B,H,N,K,2) 矢量 u,v
        # ---------- 以下为编码（第二步），此处仅保留拆分后的变量供使用 ----------

        z_scada_s = self.obs_scalar_enc(x_obs_scalar, coords)  # (B,L,N,D)
        z_scada_v = self.obs_vec_enc(x_obs_vec, coords)        # (B,L,N,D)

        # ---------- CERRA 预报编码；分析拆分在 use_cerra_analysis 分支内 ----------
        fc_speed_v = fc0v[..., 0:1] if fc0v is not None else None
        fc_uv_v = fc0v[..., 2:4] if fc0v is not None else None
        pos_fc = self._broadcast_pos(pos, B=B, T=H, N=N, K=self.K, device=x_obs.device)

        e_fc_s = self.fc_scalar_enc(fc_speed, pos_fc, valid=fc_speed_v)  # (B,H,N,D)
        e_fc_v = self.fc_vec_enc(fc_vec, pos_fc, valid=fc_uv_v)          # (B,H,N,D)
        z_fc_s0 = self.fc_scalar_pool(e_fc_s)  # (B,N,D)
        z_fc_v0 = self.fc_vec_pool(e_fc_v)     # (B,N,D)
        z_cerra_s_fc = z_fc_s0.unsqueeze(1).expand(B, L, N, self.d_model)
        z_cerra_v_fc = z_fc_v0.unsqueeze(1).expand(B, L, N, self.d_model)

        if self.use_cerra_analysis and x_an is not None:
            x_an = _nan_to_num(x_an, nan=0.0, posinf=0.0, neginf=0.0)
            if x_an_valid is not None:
                x_an_valid = _nan_to_num(x_an_valid, nan=0.0, posinf=0.0, neginf=0.0)
            dyn_an = x_an.view(B, L, N, self.K, 4)
            dyn_an_v = x_an_valid.view(B, L, N, self.K, 4) if x_an_valid is not None else None
            # CERRA 分析 标量/矢量 拆分（与 fc 同一约定：0=标量，2:4=矢量）
            an_speed = dyn_an[..., 0:1]   # (B,L,N,K,1)
            an_vec = dyn_an[..., 2:4]     # (B,L,N,K,2)
            an_speed_v = dyn_an_v[..., 0:1] if dyn_an_v is not None else None
            an_uv_v = dyn_an_v[..., 2:4] if dyn_an_v is not None else None
            pos_an = self._broadcast_pos(pos, B=B, T=L, N=N, K=self.K, device=x_obs.device)
            z_cerra_s_an = self.bg_scalar_enc(an_speed, pos_an, valid=an_speed_v)
            z_cerra_v_an = self.bg_vec_enc(an_vec, pos_an, valid=an_uv_v)
            z_cerra_s = (z_cerra_s_an + z_cerra_s_fc) * 0.5
            z_cerra_v = (z_cerra_v_an + z_cerra_v_fc) * 0.5
        else:
            z_cerra_s = z_cerra_s_fc
            z_cerra_v = z_cerra_v_fc

        z_cerra_s = _nan_to_num(z_cerra_s, nan=0.0, posinf=0.0, neginf=0.0)
        z_cerra_v = _nan_to_num(z_cerra_v, nan=0.0, posinf=0.0, neginf=0.0)
        return z_scada_s, z_scada_v, z_cerra_s, z_cerra_v
