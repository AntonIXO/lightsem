"""Discriminative audio/dance compatibility on fixed-clock observed motion windows."""
import torch
from torch import nn
from torch.nn import functional as F


class _TemporalEncoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.input = nn.Linear(inputs,48)
        self.layers = nn.ModuleList(nn.Sequential(
            nn.Conv1d(48,48,5,padding=2*d,dilation=d), nn.GELU(),
            nn.Conv1d(48,48,1)) for d in (1,3))
        self.norm = nn.LayerNorm(48)
        self.project = nn.Sequential(nn.Linear(48,48),nn.GELU(),nn.Linear(48,32))

    def forward(self,x):
        h=self.input(x).transpose(1,2)
        for layer in self.layers:
            h=h+.5*layer(h)
        h=self.norm(h.transpose(1,2))
        return h,self.project(h)


class DanceCompatibility(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio=_TemporalEncoder(144)
        self.motion=_TemporalEncoder(20)

    @staticmethod
    def matrix(a,m):
        pa=F.normalize(a.mean(1),dim=-1)
        pm=F.normalize(m.mean(1),dim=-1)
        local=torch.einsum("atc,btc->ab",F.normalize(a,dim=-1),F.normalize(m,dim=-1))/a.size(1)
        return .5*(pa@pm.T + local)

    @staticmethod
    def pair(a,m):
        return .5*(F.cosine_similarity(a.mean(1),m.mean(1),dim=-1)
                   + F.cosine_similarity(a,m,dim=-1).mean(1))

    def forward(self,audio,motion):
        return self.matrix(self.audio(audio)[1],self.motion(motion)[1])
