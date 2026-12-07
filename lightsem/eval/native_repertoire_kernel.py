"""Differentiable human movement windows and bounded characteristic kernels."""
import torch
from torch.nn import functional as F

JOINTS = (20, 21, 18, 19, 4, 5, 7, 8)
FAMILY_WIDTHS = (24, 24, 28, 8)
BINS = 6


def anatomical_velocity(world):
    """Pelvis-relative signed native velocity in lateral, vertical and forward axes."""
    if world.shape[-2:] != (22, 3):
        raise ValueError("Expected (...,T,22,3) native joints")
    side = world[..., 2, :] - world[..., 1, :]
    side = side * side.new_tensor([1., 0., 1.])
    side = F.normalize(side[..., 1:, :] + side[..., :-1, :], dim=-1)
    up = torch.zeros_like(side)
    up[..., 1] = 1.
    axes = torch.stack((side, up, torch.linalg.cross(side, up)), dim=-2)
    rel = world[..., list(JOINTS), :] - world[..., :1, :]
    vel = torch.einsum("...tjc,...tac->...tja", 30 * torch.diff(rel, dim=-3), axes)
    torso = (world[..., 12, :] - world[..., 0, :]).norm(dim=-1).median(dim=-1).values.clamp_min(1e-6)
    return vel / torso[..., None, None, None]


def window_features(vel):
    """Return (...,6,84) ordered descriptors; time dimension must divide by 6."""
    if vel.shape[-2:] != (8, 3) or vel.shape[-3] % BINS:
        raise ValueError("Expected (...,6*n,8,3) complete native velocity windows")
    v = vel - vel.mean(dim=-3, keepdim=True)
    v = v / v.square().mean(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-12).sqrt()
    v = v.unflatten(-3, (BINS, v.shape[-3] // BINS))
    means = v.mean(dim=-3)
    energy = v.square().mean(dim=-3)
    gram = torch.einsum("...tjx,...tkx->...jk", v, v)
    norms = torch.diagonal(gram, dim1=-2, dim2=-1).clamp_min(1e-10).sqrt()
    i, j = torch.triu_indices(8, 8, offset=1, device=v.device)
    cos = gram[..., i, j] / (norms[..., i] * norms[..., j])
    return torch.cat((means.flatten(-2), energy.flatten(-2), cos,
                      energy.mean(dim=-1).clamp_min(1e-12).sqrt()), dim=-1)


def normalized_flat(features, mean, sd):
    """Apply frozen training statistics and give equal weight to each feature family."""
    x = 5 * torch.tanh((features-mean)/sd.clamp_min(.05)/5)
    return torch.cat([v/(BINS*v.shape[-1])**.5 for v in x.split(FAMILY_WIDTHS, dim=-1)], dim=-1).flatten(-2)


def gaussian_mixture(x, y, sigma):
    """The small negative argument clamp corrects the roundoff of squared distances."""
    d2 = (x.square().sum(-1)[..., :, None]+y.square().sum(-1)[...,None,:]-2*x@y.mT).clamp_min(0)
    return sum(torch.exp(-d2/(2*(factor*sigma)**2)) for factor in (.5, 1., 2.))/3
