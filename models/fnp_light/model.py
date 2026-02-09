# FNP Light：用于 fnp_light 数据；三路特征 + NFL(hidden 维) + 简单 MLP 解码。
from __future__ import annotations

import torch
import torch.nn as nn

from .two_stream_encoder import ScadaCerraTwoStreamEncoder
from .decoder_mlp import DecoderMLPLight, Decoder4DMLP
from .decoder_lstm import DecoderLSTM


class FNPLight(nn.Module):
    """
    FNP Light：三路（SCADA 原始、CERRA 原始、派生）→ concat(2K+2N) → NFL → DecoderMLPLight。
    用于 data/dataset{N}/fnp_light 数据。
    """

    def __init__(
        self,
        d_model: int = 64,
        L: int = 9,
        H: int = 6,
        K: int = 16,
        N: int = 16,
        F_cerra_derived: int = 7,
        F_scada_derived: int = 9,
        d_hidden_derived: int | None = None,
        decoder_type: str = "mlp",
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
        decoder_hidden: int = 64,
        use_4d_decoder: bool = False,
        decoder_4d_hidden: int = 128,
        decoder_pool: str = "last",
        decoder_lstm_layers: int = 1,
        decoder_lstm_dropout: float = 0.0,
        cerra_include_t0: bool = False,
        H_out: int = 6,
        ablate_cerra: bool = False,
        ablate_scada: bool = False,
        ablate_derived: bool = False,
    ):
        super().__init__()
        self._d_model = (d_time * d_feature) if (d_time is not None and d_feature is not None) else d_model
        self.d_model = self._d_model
        self.decoder_type = decoder_type
        self.use_4d_decoder = bool(use_4d_decoder)
        self.H = H
        self.K = K
        self.N = N
        H_enc = (H + 1) if cerra_include_t0 else H

        if self.use_4d_decoder and (not use_4d or not fusion_before_fft):
            raise ValueError("use_4d_decoder=True 需同时满足 use_4d=True 且 fusion_before_fft=True")

        self.encoder = ScadaCerraTwoStreamEncoder(
            d_model=self._d_model,
            L=L,
            H=H_enc,
            K=K,
            N=N,
            F_cerra_derived=max(0, int(F_cerra_derived)),
            F_scada_derived=max(0, int(F_scada_derived)),
            d_hidden_derived=d_hidden_derived,
            fusion_before_fft=fusion_before_fft,
            cerra_scalar_mode=cerra_scalar_mode,
            scada_physics_mode=scada_physics_mode,
            spectral_drop=spectral_drop,
            nfl_modes=nfl_modes,
            nfl_modes_first=nfl_modes_first,
            nfl_layers=nfl_layers,
            nfl_depth_scale=nfl_depth_scale,
            nfl_after_fft_path_mix=nfl_after_fft_path_mix,
            nfl_after_fft_freq_conv=nfl_after_fft_freq_conv,
            after_fft_fusion_method=after_fft_fusion_method,
            after_fft_identity_scale_init=after_fft_identity_scale_init,
            nfl_fft_enabled=nfl_fft_enabled,
            use_4d=use_4d,
            nfl_4d_fft_dim=nfl_4d_fft_dim,
            d_time=d_time,
            d_feature=d_feature,
            ablate_cerra=ablate_cerra,
            ablate_scada=ablate_scada,
            ablate_derived=ablate_derived,
        )
        if self.use_4d_decoder:
            self.decoder = Decoder4DMLP(
                self._d_model,
                d_t=L,
                K=K,
                N=N,
                H_out=H_out,
                d_hidden=decoder_4d_hidden,
            )
        else:
            self.decoder = DecoderMLPLight(
                self._d_model, K=K, N=N, H_out=H_out, hidden=decoder_hidden,
            )

    def forward(
        self,
        x_obs: torch.Tensor,
        x_an: torch.Tensor,
        coords: torch.Tensor,
        pos: torch.Tensor,
        fc0: torch.Tensor,
        feat_cerra_derived: torch.Tensor | None = None,
        feat_scada_derived: torch.Tensor | None = None,
        x_an_valid: torch.Tensor | None = None,
        fc0v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.encoder(
            x_obs, None, coords, pos, fc0,
            feat_cerra_derived=feat_cerra_derived,
            feat_scada_derived=feat_scada_derived,
            x_an_valid=x_an_valid,
            fc0v=fc0v,
            return_4d=self.use_4d_decoder,
        )
        return self.decoder(z)
