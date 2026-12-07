"""Training loss for the native 30 Hz physical gates. Inputs stay untouched."""
from __future__ import annotations

from types import MappingProxyType
import torch
from torch.nn import functional as F

from lightsem.experiments.dynamic_dance.diagnostics import FEET, GATE_PARAMETERS
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_repair.reporting import LIMITS as REPAIR_LIMITS

# p95 and single-joint peak limits in dance.raw_safety; additional original
# V17 support drop / vertical jerk and upper activity checks remain separate.
UPPER = MappingProxyType({
    **{f'{space}_{measure}_{order}': bound for space in ('world', 'relative')
       for measure, bound in (('speed', 1.5), ('acceleration', 2.), ('jerk', 2.))
       for order in ('p95', 'peak')},
    'relative_frame_jerk': REPAIR_LIMITS['raw_relative_jerk_p95_m_s3'],
    'articulation_hf': REPAIR_LIMITS['high_frequency_residual_RMS_m'],
    'root_hf': REPAIR_LIMITS['root_vertical_fast_residual_RMS_m'],
    'root_vertical_jerk': 2., 'support_slide': 1.2, 'activity': 1.25,
})
LOWER = MappingProxyType({'activity': .8, 'slow_spread': .8})
SUPPORT_DROP = .05
FPS = 30.


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _percentile(x, q):
    return torch.quantile(x.flatten(1), q, dim=1)


def _gaussian(x, sigma):
    # Reproduce assessment.raw_metrics gaussian_filter1d(mode='nearest').
    # Used solely to *measure* HF residuals and slow spread.
    b, t = x.shape[:2]
    radius = int(4 * sigma + .5)
    grid = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    w = torch.softmax(-.5 * (grid / sigma).square(), dim=0)[None, None]
    series = x.reshape(b, t, -1).transpose(1, 2).reshape(-1, 1, t)
    filtered = F.conv1d(F.pad(series, (radius, radius), mode='replicate'), w)
    return filtered.reshape(b, -1, t).transpose(1, 2).reshape_as(x)


def _masked_p95(values, mask):
    vals = values.flatten(1)
    mask = mask.flatten(1)
    # Empty-support rows have an explicit validity bit; placeholders never
    # enter a measured p95. Fixed-size gather also works on CUDA.
    order = torch.where(mask, vals, vals.detach().amax(1, keepdim=True) + 1).sort(dim=1).values
    n = mask.sum(1)
    idx = (n - 1).clamp_min(0).to(vals) * .95
    lo = idx.floor().long()[:, None]
    hi = idx.ceil().long()[:, None]
    val = torch.lerp(order.gather(1, lo)[:, 0], order.gather(1, hi)[:, 0], idx.frac())
    return torch.where(n > 0, val, 0.), n > 0


def _measure(world, floor, activity_direction=None):
    metrics = {}
    rel = world - world[:, :, :1]
    for space, positions in (('world', world), ('relative', rel)):
        diff = positions
        for order, measure in enumerate(('speed', 'acceleration', 'jerk'), start=1):
            diff = torch.diff(diff, dim=1) * FPS
            magnitude = _norm(diff)
            metrics[f'{space}_{measure}_peak'] = magnitude.amax(dim=(1, 2))
            frame_or_joint = magnitude.mean(-1) if order == 1 else magnitude
            metrics[f'{space}_{measure}_p95'] = _percentile(frame_or_joint, .95)
            if space == 'relative' and order == 1:
                if activity_direction is not None:
                    # At exactly zero the norm admits any unit-vector subgradient.
                    # The matched active C direction gives a real recovery gradient.
                    directed = (diff * activity_direction).sum(-1)
                    magnitude = torch.where(magnitude == 0, directed, magnitude)
                metrics['activity'] = magnitude.mean((1, 2))
            if space == 'relative' and order == 3:
                frame_rms = torch.linalg.vector_norm(diff.flatten(2), dim=2) / (world.shape[2] ** .5)
                metrics['relative_frame_jerk'] = _percentile(frame_rms, .95)

    root_y = world[:, :, 0, 1:2]
    for name, x in (('articulation_hf', rel), ('root_hf', root_y)):
        hf = (x - _gaussian(x, 1.5)).flatten(1)
        metrics[name] = torch.linalg.vector_norm(hf, dim=1) / hf.shape[1] ** .5
    metrics['root_vertical_jerk'] = _percentile(torch.diff(root_y, n=3, dim=1).abs() * FPS ** 3, .95)
    slow_speed = _norm(torch.diff(_gaussian(rel, 3.), dim=1) * FPS).mean(-1)
    metrics['slow_spread'] = _percentile(slow_speed, .9) - _percentile(slow_speed, .1)

    feet = world[:, :, FEET, :]
    v = torch.diff(feet, dim=1) * FPS
    v = torch.cat([v, v[:, -1:]], dim=1)
    h_excess = feet[..., 1] - floor[:, None, None] - GATE_PARAMETERS['support_height_threshold_m']
    v_excess = v[..., 1].abs() - GATE_PARAMETERS['support_vertical_speed_threshold_m_s']
    mask = (h_excess <= 0) & (v_excess <= 0)
    metrics['support_fraction'] = mask.to(world).mean((1, 2))
    metrics['support_slide'], available = _masked_p95(_norm(v[..., [0, 2]]), mask)
    return metrics, mask, available, h_excess, v_excess


def native_raw_guard(candidate_native, reference_native):
    """Compute a dimensionless geometry loss on corresponding unpadded native clips.

    Returns a scalar loss and per-example measurements. No grader or training
    forward may treat this crop loss as full-song raw admission.
    """
    if (candidate_native.ndim != 3 or candidate_native.shape != reference_native.shape
            or candidate_native.shape[-1] != 139 or candidate_native.shape[1] < 4):
        raise ValueError('Paired unpadded native clips must be [batch, T>=4, 139]')
    with torch.autocast(device_type=candidate_native.device.type, enabled=False):
        with torch.no_grad():
            reference = joints_from_features(reference_native.detach().float())
            rel = reference - reference[:, :, :1]
            directions = F.normalize(torch.diff(rel, dim=1), dim=-1, eps=1e-12)
            floor = _percentile(reference[:, :, FEET, 1], .02)
            base, base_support, base_available, _, _ = _measure(reference, floor)
        candidate = joints_from_features(candidate_native.float())
        measured, support, available, h_exc, v_exc = _measure(candidate, floor, directions)
        ratios = {k: measured[k] / base[k].clamp_min(1e-12) for k in set(UPPER) | set(LOWER)}
        terms = []
        for key, limit in UPPER.items():
            excess = F.relu(ratios[key] / limit - 1.)
            if key == 'support_slide':
                excess = torch.where(available & base_available, excess, 0.)
            terms.append(excess)
        for key, limit in LOWER.items():
            # A stationary reference provides no positive activity floor.
            terms.append(torch.where(base[key] > 1e-12, F.relu(1. - ratios[key] / limit), 0.))
        drop = base['support_fraction'] - measured['support_fraction']
        # The true support threshold is discrete. If support is lost, use the
        # matched plausible contact locations to backpropagate distance/velocity
        # violations. Do not count a missing p95 as a zero physical observation.
        needs_support = (drop > SUPPORT_DROP) | (~available & base_available)
        escape = (F.relu(h_exc) / GATE_PARAMETERS['support_height_threshold_m']
                  + F.relu(v_exc) / GATE_PARAMETERS['support_vertical_speed_threshold_m_s'])
        recovery = (escape * base_support).sum((1, 2)) / base_support.sum((1, 2)).clamp_min(1)
        terms.append(F.relu(drop / SUPPORT_DROP - 1.) + torch.where(needs_support, recovery, 0.))
        violations = torch.stack(terms, dim=1)
        loss = F.smooth_l1_loss(violations, torch.zeros_like(violations))
        metrics = {**{k: v.detach() for k, v in ratios.items()}, 'support_drop': drop.detach(),
                   'slide_measured': (available & base_available), 'max_violation': violations.detach().amax(1)}
        return loss, metrics
