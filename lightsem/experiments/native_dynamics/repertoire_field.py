"""Audio-gated angular coordination model, applied inside the native flow."""
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AcousticRepertoire(nn.Module):
    """Frozen FineDance music classifier, evaluated on one complete recording."""

    def __init__(self):
        super().__init__()
        for name, shape in (
            ("muq_mean", (1024,)), ("muq_std", (1024,)),
            ("feature_mean", (2048,)), ("feature_std", (2048,)),
            ("center", (2048,)), ("basis", (2048, 16)), ("centroids", (4, 16)),
        ):
            self.register_buffer(name, torch.zeros(shape))
        self.muq_std.fill_(1)
        self.feature_std.fill_(1)

    @torch.no_grad()
    def load_readout(self, arrays: Mapping[str, np.ndarray], muq_mean, muq_std):
        if list(arrays["classes"]) != ["Classic", "Folk", "Mix", "Street"]:
            raise ValueError("Unexpected acoustic repertoire taxonomy")
        for key, value in (
            ("muq_mean", muq_mean[:1024]), ("muq_std", muq_std[:1024]),
            ("feature_mean", arrays["audio_mean"]), ("feature_std", arrays["audio_std"]),
            ("center", arrays["audio_center"]), ("basis", arrays["audio_basis"]),
            ("centroids", arrays["audio_centroids"]),
        ):
            dest = getattr(self, key)
            src = torch.as_tensor(value, device=dest.device, dtype=dest.dtype)
            if src.shape != dest.shape or not torch.isfinite(src).all():
                raise ValueError(f"Invalid frozen repertoire input: {key}")
            dest.copy_(src)

    def forward(self, normalized_muq):
        if normalized_muq.ndim != 3 or normalized_muq.shape[-1] != 1024:
            raise ValueError("Expected full-recording normalized MuQ9")
        raw = normalized_muq.float() * self.muq_std + self.muq_mean
        return self.from_muq(raw)

    def from_muq(self, raw):
        """The original 25 Hz MuQ frames used to fit the acoustic readout."""
        raw = torch.as_tensor(raw, device=self.basis.device, dtype=self.basis.dtype)
        if raw.ndim != 3 or raw.size(-1) != 1024 or not raw.size(1) or not torch.isfinite(raw).all():
            raise ValueError("Invalid frozen MuQ9 recording for repertoire inference")
        stats = torch.cat((raw.mean(1), raw.std(1, unbiased=False)), dim=-1)
        scaled = ((stats - self.feature_mean) / self.feature_std).clamp(-5, 5)
        emb = F.normalize((scaled - self.center) @ self.basis, dim=-1)
        return ((emb @ self.centroids.T) / .25).softmax(-1)


def average_frames(x, width):
    channels_first = x.transpose(1, 2)
    edge = width // 2
    padded = torch.cat((channels_first[..., :1].expand(-1, -1, edge), channels_first,
                        channels_first[..., -1:].expand(-1, -1, edge)), dim=-1)
    return F.avg_pool1d(padded, width, stride=1).transpose(1, 2)


def rotation_difference(a, b):
    """Bounded, signed sine-of-angle displacement from the two local axes."""
    cross = torch.linalg.cross(a, b, dim=-1).sum(-2)
    length = .5 * (a.square() + b.square()).sum((-1, -2))
    return cross / length.clamp_min(.05)[..., None]


def lag_pair(seq, lag):
    idx = torch.arange(seq.size(1), device=seq.device)
    return seq[:, (idx - lag).clamp_min(0)], seq[:, (idx + lag).clamp_max(seq.size(1)-1)]


class RepertoireField(nn.Module):
    """Learn how a changing local orientation propagates between native joints.

    The angular correction vanishes on a stationary joint sequence. It can
    couple different limbs without inventing its own temporal source.
    """

    classes = 4
    joints = 21
    channels = joints * 3
    state_width = channels * 3
    hidden = 24
    halo = 15

    def __init__(self, audio_width, plan_width):
        super().__init__()
        self.style_posterior = AcousticRepertoire()
        self.local = nn.Linear(92 + audio_width + plan_width, self.hidden)
        self.state = nn.Linear(self.state_width, self.hidden, bias=False)
        self.coordination = nn.Parameter(torch.zeros(self.classes, 2, self.state_width, self.channels))
        self.accent = nn.Parameter(torch.zeros(self.classes, self.hidden, self.channels))

    def prepare(self, base, music, plan, *, style):
        if style is None:
            raise ValueError("The trained field requires the original 25 Hz full-track MuQ repertoire posterior")
        if style.shape != (base.shape[0], self.classes):
            raise ValueError("Expected one repertoire posterior per recording")
        if not torch.isfinite(style).all() or torch.any(style < 0) or not torch.allclose(
                style.sum(-1), torch.ones_like(style[:, 0]), atol=1e-5, rtol=0):
            raise ValueError("Repertoire weights must be valid class probabilities")
        # Music is pooled before generation; all output frames stay native.
        local = average_frames(self.local(torch.cat((base, music, plan), -1)).tanh(), 15)
        return torch.cat((style[:, None].expand(-1, base.shape[1], -1), local), -1)

    def forward(self, control, time, state, mean, std):
        style = control[:, 0, :self.classes]
        local = control[..., self.classes:]
        raw = state[..., 9:135] * std[9:135] + mean[9:135]
        columns = raw.unflatten(-1, (self.joints, 2, 3))
        mid = average_frames(raw, 7).unflatten(-1, (self.joints, 2, 3))
        slow = average_frames(raw, 31).unflatten(-1, (self.joints, 2, 3))
        differences = [rotation_difference(slow, mid)]
        for lag in (3, 10):
            left, right = lag_pair(mid, lag)
            differences.append(rotation_difference(left, right))
        change = torch.cat([d.flatten(-2) for d in differences], dim=-1)
        interpolation = torch.stack((1-time, time), -1)
        mix = torch.einsum("bk,bp,kpio->bio", style, interpolation, self.coordination)
        accent = torch.einsum("bk,kio->bio", style, self.accent)
        omega = change.bmm(mix) + (self.state(change).tanh() * local).bmm(accent)
        tangent = torch.linalg.cross(omega.unflatten(-1, (self.joints, 3)).unsqueeze(-2), columns, dim=-1)
        return F.pad(tangent.flatten(-3) / std[9:135], (9, 4))
