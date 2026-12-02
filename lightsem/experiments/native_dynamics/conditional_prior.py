"""A conditional Gaussian starting distribution learned from paired native poses."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalArticulationPrior(nn.Module):
    """Predict native local-rotation offsets and angular effort before integration."""

    binsize = 15
    joints = slice(1, 20)
    rotation_channels = slice(9, 123)
    input_width = (92 + 32 + 37) * 3
    target_width = 19 * 7

    def __init__(self, conserve_moments=False):
        super().__init__()
        self.conserve_moments = conserve_moments
        if conserve_moments:
            self.register_buffer("reliability", torch.ones(self.target_width))
        self.register_buffer("muq_projection", torch.zeros(1024, 32))
        self.register_buffer("center", torch.zeros(self.input_width))
        self.register_buffer("spread", torch.ones(self.input_width))
        self.register_buffer("weight", torch.zeros(self.input_width, self.target_width))
        self.register_buffer("lower", torch.zeros(self.target_width))
        self.register_buffer("upper", torch.zeros(self.target_width))

    @classmethod
    def pool(cls, sequence):
        """Half-second summaries on the native clock, including the final partial bin."""
        pad = (-sequence.shape[1]) % cls.binsize
        if pad:
            sequence = torch.cat((sequence, sequence[:, -1:].expand(-1, pad, -1)), dim=1)
        return sequence.reshape(sequence.size(0), -1, cls.binsize, sequence.size(-1)).mean(2)

    def design(self, pooled):
        local = torch.cat((pooled[..., :92], pooled[..., 92:1116] @ self.muq_projection,
                           pooled[..., 1116:1153]), -1)
        def context(width):
            padded = F.pad(local.transpose(1, 2), (width // 2, width // 2), mode="replicate")
            return F.avg_pool1d(padded, width, stride=1).transpose(1, 2)
        # Retain absolute acoustic context and within-recording changes on two timescales.
        return torch.cat((local, context(3) - local.mean(1, keepdim=True), context(9)), -1)

    def predict_bins(self, pooled):
        x = (self.design(pooled) - self.center) / self.spread
        return (x.clamp(-5, 5) @ self.weight).clamp(self.lower, self.upper)

    def forward(self, conditioning, noise):
        bins = self.predict_bins(self.pool(conditioning[..., :1153]))
        # Continuous conditioning at the native input. No generated body enters here.
        position = (torch.arange(noise.size(1), device=noise.device) - 7) / self.binsize
        left = position.floor().long()
        u = (position - left).view(1, -1, 1)
        weights = ((1-u)**3, 3*u**3-6*u*u+4, -3*u**3+3*u*u+3*u+1, u**3)
        stats = sum(bins[:, (left + j - 1).clamp(0, bins.size(1)-1)] * w
                    for j, w in enumerate(weights)) / 6
        if self.conserve_moments:
            stats = stats * self.reliability
        offset = stats[..., :114]
        scale = stats[..., 114:].exp().repeat_interleave(6, dim=-1)
        if self.conserve_moments:
            # For epsilon ~ N(0,I), E_t[var(epsilon_t|audio)+mean_t^2]
            # is the marginal second moment, independent of this particular draw.
            offset = offset - offset.mean(dim=1, keepdim=True)
            rms = (offset.square() + scale.square()).mean(dim=1, keepdim=True).sqrt()
            scale, offset = scale / rms, offset / rms
        articular = noise[..., self.rotation_channels] * scale + offset
        return torch.cat((noise[..., :9], articular, noise[..., 123:]), -1)
