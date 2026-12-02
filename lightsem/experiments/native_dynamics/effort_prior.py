"""Learn the native sampler's response to a single predicted section-effort measure."""
import torch
from torch import nn
from torch.nn import functional as F

from .section_effort import SectionEffortPredictor


class SectionEffortPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = SectionEffortPredictor()
        # Actual TRAIN native rollouts identify these three scalar log-SD responses.
        # The response leaves root/contacts and all unstated sampling coordinates intact.
        self.register_buffer("weights", torch.zeros(3))
        upper = torch.zeros(139); lower = torch.zeros(139)
        for j in (3,6,9,12,13,14,16,17,18,19):
            upper[3+j*6:3+(j+1)*6]=1.
        for j in (1,2,4,5,7,8):
            lower[3+j*6:3+(j+1)*6]=1.
        self.register_buffer("upper",upper)
        self.register_buffer("lower",lower)
        grid=torch.arange(-12,13,dtype=torch.float64)
        stationary=(-.5*(grid/3).square()).exp()
        stationary /= stationary.norm()
        kernel=stationary/stationary.sum()
        combined=F.conv1d(stationary.view(1,1,-1),kernel.view(1,1,-1),padding=24)[0,0]
        self.slow_multiplier=float(torch.dot(F.pad(stationary,(12,12)),combined)/combined.square().sum())
        self.register_buffer("kernel",kernel.float())

    def forward(self, noise, section_effort):
        if section_effort is None or section_effort.shape!=noise.shape[:2]:
            raise ValueError("An own-song, frozen V10 section-effort value is required for every native frame")
        if not torch.isfinite(section_effort).all():
            raise ValueError("Nonfinite section effort")
        n=noise.size(1)
        z=section_effort.clamp(-2,2)[...,None]
        seq=noise.transpose(1,2).reshape(-1,1,n)
        slow=F.conv1d(F.pad(seq,(12,12),mode="replicate"),self.kernel[None,None])
        slow=slow.reshape(noise.size(0),noise.size(2),n).transpose(1,2)*self.slow_multiplier
        fast=noise-slow
        # Fixed spectral bands. The predictor supplies amplitude only; its scalar
        # never changes the indexing, integration clock or temporal kernel.
        gains=torch.expm1(z*self.weights)
        return noise + slow * (gains[...,:1]*self.upper + gains[...,2:]*self.lower) + fast*gains[...,1:2]*self.upper
