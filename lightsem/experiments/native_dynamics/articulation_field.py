"""Conditional velocity correction in the native 139-dimensional flow.

The frozen field still carries noise, root travel, contact and high-frequency
motion. The correction sees only music and solver time. Its temporal context
is computed before chunking; no filter touches a generated trajectory.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ArticulationField(nn.Module):
    def __init__(self, projected_width, plan_width):
        super().__init__()
        width = 32
        self.music = nn.Linear(92 + projected_width + plan_width, width)
        self.context = nn.Linear(width * 3, width)
        self.out = nn.Linear(width, 126 * 2, bias=False)
        nn.init.zeros_(self.out.weight)

    def prepare(self, base, projected_music, plan):
        embedding = self.music(torch.cat((base, projected_music, plan), -1)).tanh()
        signal = embedding.transpose(1, 2)
        def mean(frames):
            edge = frames // 2
            padded = torch.cat((signal[..., :1].expand(-1, -1, edge), signal,
                                signal[..., -1:].expand(-1, -1, edge)), -1)
            return F.avg_pool1d(padded, frames, stride=1).transpose(1, 2)
        short, medium, long = mean(9), mean(31), mean(91)
        return self.context(torch.cat((short, short - medium, medium - long), -1)).tanh()

    def forward(self, embedding, diffusion_time):
        early, late = self.out(embedding).chunk(2, -1)
        weight = diffusion_time[:, None, None]
        # vx/vz/height plus pelvis rotation lead; the four contacts trail.
        return F.pad(torch.lerp(early, late, weight), (9, 4))
