"""Train-fitted cross-joint covariance of the slow stochastic native input."""
import torch
from torch import nn
from torch.nn import functional as F

from .conditional_prior import ConditionalArticulationPrior


def spline_at_native(values, frames):
    """Evaluate half-second input summaries on the native clock."""
    pos = (torch.arange(frames, device=values.device) - 7) / 15
    index = pos.floor().long()
    u = (pos - index).reshape((1, -1) + (1,) * (values.ndim - 2))
    weights = ((1-u)**3, 3*u**3-6*u*u+4, -3*u**3+3*u*u+3*u+1, u**3)
    return sum(values[:,(index+k-1).clamp(0,values.size(1)-1)]*w for k,w in enumerate(weights))/6


class SlowCovariancePrior(ConditionalArticulationPrior):
    """Condition slow native innovations on pose covariance observed in FineDance."""

    def __init__(self, sigma, pooling):
        super().__init__(conserve_moments=True)
        if sigma not in (3, 6) or pooling not in (0.5, 1.):
            raise ValueError("Unregistered conditional covariance calibration setting")
        self.pooling = pooling
        self.register_buffer("gesture_basis", torch.zeros(114,24))
        self.register_buffer("covariance_center", torch.zeros(300))
        self.register_buffer("covariance_weight", torch.zeros(self.input_width,300))
        v = torch.arange(-4*sigma,4*sigma+1,dtype=torch.float64)
        kernel = (-0.5*(v/sigma)**2).exp()
        kernel /= kernel.sum()
        self.register_buffer("slow_kernel", kernel.float())
        # Orthogonal linear decomposition of the *original* stationary input
        # noise into slow and fast components with analytical pointwise moments.
        v = torch.arange(-12,13,dtype=torch.float64)
        native = (-.5*(v/3)**2).exp()
        native /= native.norm()
        combined = F.conv1d(native.view(1,1,-1),kernel.view(1,1,-1),padding=len(kernel)-1)[0,0]
        self.slow_std = float(combined.norm())
        cross = torch.dot(F.pad(native,(len(kernel)//2,)*2),combined)
        self.slow_loading = float(cross / self.slow_std)

    def forward(self, conditioning, noise):
        frames = noise.shape[1]
        pooled = self.pool(conditioning[...,:1153])
        design = ((self.design(pooled) - self.center)/self.spread).clamp(-5,5)
        raw = self.covariance_center + design @ self.covariance_weight
        i,j = torch.triu_indices(24,24,device=raw.device)
        matrix = raw.new_zeros(*raw.shape[:2],24,24)
        matrix[...,i,j] = raw
        matrix[...,j,i] = raw
        eye = torch.eye(24,device=noise.device,dtype=noise.dtype)
        eig, vec = torch.linalg.eigh((matrix + eye).double())
        # The estimated 2nd moments can be indefinite under ridge regression.
        # Keep their symmetric square root in the predeclared stress range.
        transform = (vec * eig.clamp(1e-4,4).sqrt().unsqueeze(-2)) @ vec.transpose(-1,-2)
        transform = self.pooling * spline_at_native(transform.float() - eye, frames)

        art = noise[...,self.rotation_channels]
        pad = len(self.slow_kernel)//2
        series = art.transpose(1,2).reshape(-1,1,frames)
        slow = F.conv1d(F.pad(series,(pad,pad),mode="replicate"),self.slow_kernel[None,None])
        unit_slow = slow.reshape(art.shape[0],art.shape[2],frames).transpose(1,2)/self.slow_std
        basis = self.gesture_basis
        modes = unit_slow @ basis
        coupled = unit_slow + ((modes.unsqueeze(-2) @ transform).squeeze(-2) @ basis.T)
        # Normalize the conditional spatial operator row norms so that its learned
        # cross-joint correlations do not add a second, uncalibrated effort gain.
        gram_delta = 2*transform + transform @ transform
        row_variance = 1 + ((basis @ gram_delta) * basis).sum(-1)
        coupled = coupled / row_variance.clamp_min(1e-6).sqrt()

        stats = spline_at_native(self.predict_bins(pooled),frames) * self.reliability * self.pooling
        offset = stats[...,:114] - stats[...,:114].mean(1,keepdim=True)
        scale = stats[...,114:].exp().repeat_interleave(6,dim=-1)
        denom = (offset.square() + scale.square()).mean(1,keepdim=True).sqrt()
        fitted = (offset + scale * coupled) / denom
        # The fast stationary input, all roots and contacts enter the original
        # flow unchanged. This operation has no generated pose as an argument.
        art = art + self.slow_loading * (fitted-unit_slow)
        return torch.cat((noise[...,:9],art,noise[...,123:]),-1)
