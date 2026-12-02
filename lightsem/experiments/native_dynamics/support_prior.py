"""Native innovation trust parameters fitted against actual paired TRAIN rollouts."""
import torch
from torch.nn import functional as F

from .slow_covariance import SlowCovariancePrior, spline_at_native
from .upper_band_prior import UpperBandPrior


class SupportConditionalPrior(UpperBandPrior):

    def __init__(self,sigma,pooling):
        super().__init__(sigma,pooling,"upper_fast_within")
        self.register_buffer("support_weight",torch.zeros(self.input_width,2))
        self.register_buffer("support_intercept",torch.zeros(2))
        for name in ("slow_upper_weight","fast_upper_weight","slow_leg_weight"):
            self.register_buffer(name,torch.tensor(0.))
        left=torch.zeros(19,6);right=torch.zeros(19,6)
        for joint in (1,4,7):
            left[joint-1]=1.
        for joint in (2,5,8):
            right[joint-1]=1.
        self.register_buffer("left_mask",left.flatten())
        self.register_buffer("right_mask",right.flatten())

    def support(self,conditioning):
        pooled=self.pool(conditioning[...,:1153])
        design=((self.design(pooled)-self.center)/self.spread).clamp(-5,5)
        bins=(design@self.support_weight+self.support_intercept).clamp(0,1)
        return spline_at_native(bins,conditioning.size(1))

    def forward(self,conditioning,noise):
        art=noise[...,self.rotation_channels]
        slow=SlowCovariancePrior.forward(self,conditioning,noise)[...,self.rotation_channels]-art
        frames=art.size(1)
        pad=len(self.slow_kernel)//2
        seq=art.transpose(1,2).reshape(-1,1,frames)
        low=F.conv1d(F.pad(seq,(pad,pad),mode="replicate"),self.slow_kernel[None,None])
        low=low.reshape(art.size(0),art.size(2),frames).transpose(1,2)/self.slow_std
        fast=(art-self.slow_loading*low)*(self.fast_scale(conditioning)-1)
        p=self.support(conditioning)
        free_leg=(1-p[...,:1])*self.left_mask+(1-p[...,1:])*self.right_mask
        revised=art+slow*(self.slow_upper_weight*self.upper_mask + self.slow_leg_weight*free_leg)
        revised=revised+fast*(self.fast_upper_weight*self.upper_mask)
        return torch.cat((noise[...,:9],revised,noise[...,123:]),-1)
