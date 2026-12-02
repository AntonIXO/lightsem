"""Learn a music-conditioned tangent to each pair of 6D rotation columns."""
import torch
from torch import nn
from torch.nn import functional as F


class AngularField(nn.Module):
    """The cubic controls live in the native solver; they never process body output."""

    def __init__(self, projected_width, plan_width):
        super().__init__()
        width = 40
        self.music = nn.Linear(92 + projected_width + plan_width, width)
        self.context = nn.Linear(3 * width, width)
        self.out = nn.Linear(width, 21 * 3 * 2, bias=False)
        nn.init.zeros_(self.out.weight)

    @staticmethod
    def average(x, frames):
        edge = frames // 2
        x = x.transpose(1, 2)
        padded = torch.cat((x[..., :1].expand(-1,-1,edge),x,x[..., -1:].expand(-1,-1,edge)),-1)
        return F.avg_pool1d(padded,frames,stride=1).transpose(1,2)

    def prepare(self, base, projected_music, plan):
        x = self.music(torch.cat((base, projected_music, plan), -1)).tanh()
        n = x.shape[1]
        signal = self.average(x, 9)
        # An exact 4 Hz grid, sampled from the 30 Hz conditioning clock.
        at = torch.arange((2*(n-1)+14)//15+1,device=x.device,dtype=x.dtype)*7.5
        at = at.clamp(max=n-1)
        i = at.long()
        knots = torch.lerp(signal[:,i],signal[:,(i+1).clamp(max=n-1)],(at-i)[None,:,None])
        medium, long = self.average(knots,5), self.average(knots,13)
        knots = self.context(torch.cat((knots,knots-medium,medium-long),-1)).tanh()
        position = torch.arange(n,device=x.device,dtype=x.dtype)/7.5
        index = position.long()
        p = position-index
        weights = ((1-p)**3,3*p**3-6*p*p+4,-3*p**3+3*p*p+3*p+1,p**3)
        return sum(knots[:,(index+k).clamp(0,knots.shape[1]-1)]*w[None,:,None]/6
                   for k,w in zip((-1,0,1,2),weights))

    def forward(self, embedding, time, state, mean, std):
        early, late = self.out(embedding).chunk(2,-1)
        omega = torch.lerp(early,late,time[:,None,None]).unflatten(-1,(21,3))
        columns = (state[...,9:135] * std[9:135] + mean[9:135]).unflatten(-1,(21,2,3))
        # Physically rotate the two local axes together. The derivative is
        # orthogonal to each axis and leaves their mutual angle unchanged.
        tangent = torch.linalg.cross(omega.unsqueeze(-2), columns, dim=-1).flatten(-3)
        return F.pad(tangent / std[9:135], (9,4))
