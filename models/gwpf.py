"""GWPF after-FFT model with 9×64 features, two NFLs and a rank-8 decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F


HISTORY = 9
HORIZON = 6
WIDTH = 64
RANK = 8


def _finite(value):
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _finite_complex(value):
    return torch.complex(_finite(value.real), _finite(value.imag))


class _PathMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.path_conv_real = nn.Conv1d(WIDTH, WIDTH, kernel_size=5, padding=2)
        self.path_conv_imag = nn.Conv1d(WIDTH, WIDTH, kernel_size=5, padding=2)
        self.path_mix_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, spectrum):
        spectrum = _finite_complex(spectrum)
        batch, modes, paths, width = spectrum.shape

        def mix(component, conv):
            source = component.permute(0, 1, 3, 2).reshape(batch * modes, width, paths)
            return conv(source).reshape(batch, modes, width, paths).permute(0, 1, 3, 2)

        real = mix(spectrum.real, self.path_conv_real)
        imag = mix(spectrum.imag, self.path_conv_imag)
        return spectrum + self.path_mix_scale.sigmoid() * _finite_complex(torch.complex(real, imag))


class _AfterFFT(nn.Module):
    def __init__(self):
        super().__init__()
        self._inner = _PathMix()

    def forward(self, sources):
        spectra = [_finite_complex(torch.fft.rfft(source, dim=1)) for source in sources]
        fused = self._inner(torch.cat(spectra, dim=2))
        return _finite(torch.fft.irfft(fused, n=HISTORY, dim=1))


class _FFTPrep(nn.Module):
    def __init__(self, fusion):
        super().__init__()
        # Both paths to this shared module are present in the original checkpoint.
        self.after_fusion_4d = fusion

    def forward(self, sources):
        return self.after_fusion_4d(sources)


class _NeuralFourierLayer(nn.Module):
    def __init__(self, residual_scale):
        super().__init__()
        modes = HISTORY // 2 + 1
        self.residual_scale = residual_scale
        self.Wr = nn.Parameter(torch.randn(modes, modes) * 0.02)
        self.Wi = nn.Parameter(torch.randn(modes, modes) * 0.02)
        self.log_gain = nn.Parameter(torch.zeros(modes))
        self.conv = nn.Conv1d(WIDTH, WIDTH, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, state):
        batch, steps, paths, width = state.shape
        state = _finite(state)
        spectrum = _finite_complex(torch.fft.rfft(state, dim=1))
        real, imag = spectrum.real, spectrum.imag
        projected_real = torch.einsum("bfnd,fg->bgnd", real, self.Wr) - torch.einsum("bfnd,fg->bgnd", imag, self.Wi)
        projected_imag = torch.einsum("bfnd,fg->bgnd", real, self.Wi) + torch.einsum("bfnd,fg->bgnd", imag, self.Wr)
        gain = self.log_gain.clamp(-3.0, 3.0).exp().view(1, -1, 1, 1)
        projected = spectrum + gain * _finite_complex(torch.complex(projected_real, projected_imag))
        spectral = _finite(torch.fft.irfft(projected, n=steps, dim=1))

        temporal = _finite(torch.fft.irfft(spectrum, n=steps, dim=1))
        temporal = temporal.permute(0, 2, 3, 1).reshape(batch * paths, width, steps)
        temporal = self.conv(temporal).reshape(batch, paths, width, steps).permute(0, 3, 1, 2)
        return _finite(self.norm(state + self.residual_scale * (spectral + _finite(temporal))))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale_derived = nn.Parameter(torch.tensor(0.1))
        self.proj_scada_te = nn.Linear(4, WIDTH)
        self.proj_cerra_te = nn.Linear(3, WIDTH)
        self.mlp_cerra_derived_te = nn.Linear(4, WIDTH)
        self.mlp_scada_derived_te = nn.Linear(5, WIDTH)
        self.after_fusion_4d = _AfterFFT()
        self.temporal_freq_layers = nn.ModuleList(
            _NeuralFourierLayer(1.0 / math.sqrt(depth)) for depth in (1, 2)
        )
        self.log_identity_scale_4d_after_fft = nn.Parameter(torch.tensor(-1.0))
        self.after_fft_prep_4d = _FFTPrep(self.after_fusion_4d)

    def forward(self, scada, weather):
        scada_raw = self.proj_scada_te(scada[..., :4])
        weather_raw = self.proj_cerra_te(weather[..., :3])
        scada_derived = self.mlp_scada_derived_te(_finite(scada[..., 4:9]))
        weather_derived = self.mlp_cerra_derived_te(_finite(weather[..., 3:7]))
        scale = self.log_scale_derived.clamp(-0.5, 1.0).exp()
        padding = (0, 0, 0, 0, 0, HISTORY - HORIZON)
        sources = (
            F.pad(weather_raw, padding),
            scada_raw,
            F.pad(weather_derived, padding) * scale,
            scada_derived * scale,
        )
        identity = self.after_fft_prep_4d(sources)
        state = identity
        for layer in self.temporal_freq_layers:
            state = layer(state)
        return _finite(state + self.log_identity_scale_4d_after_fft.sigmoid() * identity)


class _LightDecoder(nn.Module):
    def __init__(self, turbines, cells):
        super().__init__()
        self.mlp_d = nn.Sequential(nn.Linear(WIDTH, 128), nn.ReLU(inplace=True), nn.Linear(128, RANK))
        self.mlp_t = nn.Sequential(nn.Linear(HISTORY, 32), nn.ReLU(inplace=True), nn.Linear(32, HORIZON))
        self.linear_path = nn.Linear(2 * (cells + turbines), turbines)
        self.readout = nn.Sequential(nn.Linear(RANK, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, state):
        reduced = self.mlp_d(_finite(state)).permute(0, 2, 3, 1)
        batch, paths, rank, history = reduced.shape
        steps = self.mlp_t(reduced.reshape(-1, history)).reshape(batch, paths, rank, HORIZON)
        turbines = self.linear_path(steps.permute(0, 3, 2, 1))
        return self.readout(turbines.transpose(2, 3)).squeeze(-1)


class _ForecastNetwork(nn.Module):
    def __init__(self, turbines, cells):
        super().__init__()
        self.encoder = _Encoder()
        self.decoder_dropout = nn.Dropout(0.15)
        # The archived training script initialized a default decoder before the
        # rank-8 replacement. Match its CPU RNG sequence for seeded retraining.
        for inputs, outputs in ((WIDTH, 128), (128, 1), (HISTORY, 32), (32, HORIZON),
                                (2 * (cells + turbines), turbines)):
            nn.Linear(inputs, outputs)
        self.decoder = _LightDecoder(turbines, cells)

    def forward(self, scada, weather):
        return self.decoder(self.decoder_dropout(self.encoder(scada, weather)))


class GWPF(nn.Module):
    """Forecast six hourly power targets per turbine.

    The aligned inputs have shapes (batch, 9, turbines, >=9) and
    (batch, 6, CERRA cells, >=7). See the aligned data schema for channel order.
    """

    def __init__(self, turbines, cells):
        super().__init__()
        self.net = _ForecastNetwork(turbines, cells)

    def forward(self, scada, weather):
        return self.net(scada, weather)
