"""Covariance and upper-limb effort conditioned at two rates at the flow input."""
import torch
from torch.nn import functional as F

from .slow_covariance import SlowCovariancePrior


class UpperBandPrior(SlowCovariancePrior):
    # These native joints have descendants above the pelvis and no foot descendants.
    # Wrist rotations are terminal in the 22-joint FK and do not move a visible joint.
    free_joints = (3,6,9,12,13,14,16,17,18,19)

    def __init__(self,sigma,pooling,mode):
        super().__init__(sigma,pooling)
        if mode not in ("upper_slow","upper_fast_within","upper_fast_both"):
            raise ValueError("Unknown support-preserving native prior")
        self.upper_mode=mode
        keep=torch.zeros(19,6)
        for j in self.free_joints:
            keep[j-1]=1.
        self.register_buffer("upper_mask",keep.reshape(114))
        if mode!="upper_slow":
            self.register_buffer("fast_center",torch.zeros(self.input_width))
            self.register_buffer("fast_spread",torch.ones(self.input_width))
            self.register_buffer("fast_weight",torch.zeros(self.input_width,19))
            self.register_buffer("fast_low",torch.zeros(19))
            self.register_buffer("fast_high",torch.zeros(19))
            self.register_buffer("fast_within_slope",torch.zeros(19))
            self.register_buffer("fast_between_slope",torch.zeros(19))

    def fast_scale(self,conditioning):
        audio=conditioning[...,:1153]
        n=audio.size(1);pad=(-n)%5
        if pad:
            audio=torch.cat((audio,audio[:,-1:].expand(-1,pad,-1)),1)
        pooled=audio.reshape(audio.size(0),-1,5,audio.size(-1)).mean(2)
        design=((self.design(pooled)-self.fast_center)/self.fast_spread).clamp(-5,5)
        log_rate=(design@self.fast_weight).clamp(self.fast_low,self.fast_high)
        # Interpolate audio conditioning, never an emitted pose, at native 30 Hz.
        pos=(torch.arange(n,device=audio.device)-2)/5
        k=pos.floor().long();u=(pos-k).view(1,-1,1)
        w=((1-u)**3,3*u**3-6*u*u+4,-3*u**3+3*u*u+3*u+1,u**3)
        log_rate=sum(log_rate[:,(k+j-1).clamp(0,log_rate.size(1)-1)]*q for j,q in enumerate(w))/6
        mean=log_rate.mean(1,keepdim=True)
        scale=((log_rate-mean)*self.fast_within_slope).exp()
        scale=scale/scale.square().mean(1,keepdim=True).sqrt()
        if self.upper_mode=="upper_fast_both":
            scale=scale*(mean*self.fast_between_slope).exp()
        return scale.repeat_interleave(6,-1)

    def forward(self,conditioning,noise):
        art=noise[...,self.rotation_channels]
        proposed=super().forward(conditioning,noise)[...,self.rotation_channels]
        if self.upper_mode!="upper_slow":
            # Conditional variance of the fast residual, independently fitted from
            # the high-band angular velocity of real dancers, with zero mean.
            frames=art.size(1);pad=len(self.slow_kernel)//2
            sequence=art.transpose(1,2).reshape(-1,1,frames)
            low=F.conv1d(F.pad(sequence,(pad,pad),mode="replicate"),self.slow_kernel[None,None])
            low=low.reshape(art.size(0),art.size(2),frames).transpose(1,2)/self.slow_std
            fast=art-self.slow_loading*low
            proposed=proposed+(self.fast_scale(conditioning)-1)*fast
        prior=art+(proposed-art)*self.upper_mask
        return torch.cat((noise[...,:9],prior,noise[...,123:]),-1)
