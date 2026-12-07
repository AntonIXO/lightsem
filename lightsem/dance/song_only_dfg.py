"""Adapt DFG-PatchTST's decomposition and fusion to aligned song conditioning."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DFGPrepool(nn.Module):
    """Encode ordered 30 Hz patches and return a residual at the body knot rate."""

    stride = 12
    patch = 15
    scales = (15, 31, 61)

    def __init__(self, audio_dim: int, motion_width: int, width: int = 64):
        super().__init__()
        self.scale_logits = nn.Parameter(torch.zeros(len(self.scales)))
        self.blend_logit = nn.Parameter(torch.zeros(()))
        self.patch_embed = nn.ModuleList(
            nn.Conv1d(audio_dim, width, self.patch, stride=self.stride) for _ in range(2)
        )
        self.position = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.attention = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=width * 2, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.patch_to_knots = nn.ModuleList(nn.Linear(width, width * 4) for _ in range(2))
        self.detail = nn.Linear(audio_dim * 3, width)
        self.gate = nn.Linear(width * 3, width * 3)
        self.refine = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.output = nn.Linear(width, motion_width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def moving_average(value, size):
        radius = size // 2
        prefix = F.pad(F.pad(value, (radius, radius), mode='replicate').cumsum(-1), (1, 0))
        return (prefix[..., size:] - prefix[..., :-size]) / size

    def decompose(self, audio):
        value = audio.transpose(1, 2).float().contiguous()
        temporal = sum(weight * self.moving_average(value, size)
                       for weight, size in zip(self.scale_logits.softmax(0), self.scales))
        # Reflected boundary in Fourier space, so the end of a song does not
        # become an artificial neighboring sample of its beginning.
        extension = torch.cat((value, value.flip(-1)), dim=-1)
        spectrum = torch.fft.rfft(extension)
        cutoff = max(1, round(spectrum.shape[-1] * .06))
        spectrum = F.pad(spectrum[..., :cutoff], (0, spectrum.shape[-1] - cutoff))
        spectral = torch.fft.irfft(spectrum, n=extension.size(-1))[..., :value.size(-1)]
        trend = torch.lerp(spectral, temporal, self.blend_logit.sigmoid())
        residual = value - trend
        seasonal = self.moving_average(residual, 3)
        return trend, seasonal, residual - seasonal

    def forward(self, audio):
        trend, seasonal, detail = self.decompose(audio)
        batch, frames, features = audio.shape
        padded = (-frames) % self.stride
        streams = torch.cat([
            embed(F.pad(component, (1, 2 + padded), mode='replicate'))
            for embed, component in zip(self.patch_embed, (trend, seasonal))
        ])
        tokens = self.attention((streams + self.position(streams)).transpose(1, 2))
        knots = (frames + 2) // 3
        width = tokens.size(-1)
        long = [head(stream).reshape(batch, -1, width)[:, :knots]
                for head, stream in zip(self.patch_to_knots, tokens.split(batch))]
        detail = F.pad(detail, (0, (-frames) % 3), mode='replicate')
        fast = self.detail(detail.transpose(1, 2).reshape(batch, knots, 3 * features))
        components = torch.stack((*long, fast), dim=-2)
        gates = self.gate(components.flatten(-2)).unflatten(-1, (3, width)).softmax(-2)
        fused = (components * gates).sum(-2)
        return self.output(fused + self.refine(fused))
