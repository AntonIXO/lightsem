"""An audio-conditioned cubic-spline orientation field inside the native Euler solve."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lightsem.experiments.motion_study.geometry import joints_from_features
from .local_audio_fusion import masked_energy_quantile
from .model import NativeDynamicsModel, plan_at_frames


SOURCE_SCHEMA = 'prefusion_physical24'
CHECKPOINT_SCHEMA = 'lightsem.native_effort_change.v20'
KNOT_FRAMES = 15
# Hips/knees, torso, neck, collarbones, shoulders and elbows. Ankles,
# feet, root translation/orientation and contact channels have no direct output.
JOINTS = (1, 2, 4, 5, 3, 6, 9, 12, 13, 14, 16, 17, 18, 19)


def effort_source_bins(plan, music_schema=SOURCE_SCHEMA):
    if music_schema != SOURCE_SCHEMA:
        raise ValueError(f'Unknown effort source {music_schema!r}')
    x = plan['packed']
    if x.ndim != 3 or x.shape[-1] != 48:
        raise ValueError('Expected six pre-stereo native planner regions')
    return x.unflatten(-1, (6, 8))[..., :4].flatten(-2)


def center_music(x, valid=None):
    """Center the original complete recording. Constant controls subtract exactly."""
    if x.ndim != 3 or x.shape[1] == 0:
        raise ValueError('Expected a nonempty B×K×D music control')
    if valid is None:
        valid = torch.ones_like(x[..., 0], dtype=torch.bool)
    if valid.dtype != torch.bool or valid.shape != x.shape[:2] or not valid[:, 0].all():
        raise ValueError('Expected one nonempty mask per recording')
    if (valid[:, 1:] & ~valid[:, :-1]).any() or not torch.isfinite(x[valid]).all():
        raise ValueError('Invalid full recording control clock or values')
    offset = torch.where(valid[..., None], x - x[:, :1], 0.)
    mean = offset.sum(1, keepdim=True) / valid.sum(1, keepdim=True)[..., None]
    return torch.where(valid[..., None], offset - mean, 0.)


def crop_music(centered_bins, frame_indices):
    """Gather a native 15-frame-aligned interval after whole-song centering."""
    if frame_indices.ndim != 2 or centered_bins.shape[0] != frame_indices.shape[0]:
        raise ValueError('Malformed native frame clock')
    first = frame_indices[:, 0]
    if torch.any(first < 0) or torch.any(first % KNOT_FRAMES):
        raise ValueError('The native crop must start on an original planner bin')
    if not torch.equal(frame_indices, first[:, None] + torch.arange(frame_indices.shape[1], device=first.device)):
        raise ValueError('Expected contiguous original native times')
    count = (frame_indices.shape[1] + KNOT_FRAMES - 1) // KNOT_FRAMES
    bins = first[:, None] // KNOT_FRAMES + torch.arange(count, device=first.device)
    if bins.max() >= centered_bins.shape[1]:
        raise ValueError('Effort source does not cover requested native interval')
    return centered_bins.gather(1, bins[..., None].expand(-1, -1, centered_bins.shape[-1]))


def knot_means(value):
    """Means over actual native intervals, with no endpoint padding contribution."""
    b, n = value.shape[:2]
    flat = value.reshape(b, n, -1)
    # Differencing from a representative makes temporally constant states
    # exactly constant, including the shorter terminal interval.
    anchor = flat[:, :1]
    pad = (-n) % KNOT_FRAMES
    centered = F.pad(flat - anchor, (0, 0, 0, pad))
    total = centered.reshape(b, -1, KNOT_FRAMES, flat.shape[-1]).sum(dim=2)
    lengths = (n - torch.arange(total.shape[1], device=value.device) * KNOT_FRAMES).clamp(max=KNOT_FRAMES)
    means = anchor + total / lengths[None, :, None]
    return means.reshape(b, -1, *value.shape[2:])


def spline_at(knots, positions):
    """Evaluate the uniform cardinal cubic B-spline, with repeated edge knots."""
    i = positions.floor().long()
    f = positions - i
    w = torch.stack(((1 - f)**3, 3*f**3 - 6*f**2 + 4,
                     -3*f**3 + 3*f**2 + 3*f + 1, f**3), dim=-1) / 6.
    ids = (i[:, None] + torch.arange(-1, 3, device=i.device)).clamp(0, knots.shape[1] - 1)
    packed = knots.flatten(2)
    value = (packed[:, ids] * w[None, ..., None]).sum(dim=2)
    return value.reshape(knots.shape[0], len(positions), *knots.shape[2:])


@torch.no_grad()
def available_leg_knots(raw):
    """Fractional swing opportunity from the actual current state, per leg.

    A contact estimate or near-floor slowly rising/falling ankle/toe is enough
    to mark that frame supported. This is a conservative gate, not a contact
    label, and never modifies the source body or predicted contacts.
    """
    feet = joints_from_features(raw)[..., (7, 8, 10, 11), 1]
    if feet.shape[1] < 2:
        dy = torch.zeros_like(feet)
    else:
        dy = (feet[:, 1:] - feet[:, :-1]).abs() * 30.
        dy = torch.maximum(torch.cat((dy[:, :1], dy), 1), torch.cat((dy, dy[:, -1:]), 1))
    height = feet.new_tensor([.12, .12, .055, .055])
    grounded = ((feet <= height) & (dy <= .20)) | (raw[..., 135:] >= .5)
    supported = grounded[..., :2] | grounded[..., 2:]
    return knot_means((~supported).to(raw.dtype)).square()


class EffortChangeField(nn.Module):
    """Learn signed knot-level coordination changes gated by real audio and state."""

    def __init__(self, music_dim=24):
        super().__init__()
        if music_dim != 24:
            raise ValueError('Expected six 4-channel regions from the native planner')
        self.music_dim = music_dim
        self.register_buffer('music_scale', torch.ones(music_dim))
        self.music = nn.Linear(music_dim, 48, bias=False)
        self.motion = nn.Linear(len(JOINTS)*6, 48, bias=False)
        self.rotation = nn.Linear(48, 2*len(JOINTS)*3, bias=False)
        nn.init.zeros_(self.rotation.weight)
        coords = [3 + 6*j + c for j in JOINTS for c in range(6)]
        self.register_buffer('coords', torch.tensor(coords, dtype=torch.long), persistent=False)
        self.register_buffer('bound', torch.tensor([.175]*4 + [.35]*(len(JOINTS)-4)), persistent=False)

    @torch.no_grad()
    def set_music_scale(self, scale):
        scale = torch.as_tensor(scale, device=self.music_scale.device, dtype=self.music_scale.dtype).reshape(-1)
        if scale.shape != self.music_scale.shape or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Expected positive TRAIN scales for all 24 music channels')
        self.music_scale.copy_(scale)

    def prepare(self, centered_bins):
        if centered_bins.ndim != 3 or centered_bins.shape[-1] != self.music_dim:
            raise ValueError('Expected centered B×K×24 real-audio knots')
        return torch.tanh(self.music(centered_bins / self.music_scale))

    def physical_knots(self, prepared, t, state, mean, std):
        raw = state.float() * std + mean
        axes = knot_means(raw.index_select(-1, self.coords)).unflatten(-1, (len(JOINTS), 2, 3))
        if prepared.shape[:2] != axes.shape[:2]:
            raise ValueError('Native state and 2Hz source have different observation clocks')
        # The centered local angular derivative and curvature use only
        # half-second state means. No 30Hz angular carrier enters the tangent.
        before = torch.cat((axes[:, :1], axes[:, :-1]), 1)
        after = torch.cat((axes[:, 1:], axes[:, -1:]), 1)
        scale = axes.square().sum((-2, -1)).clamp_min(.05)[..., None]
        d1 = torch.linalg.cross(axes, .5*((after-axes)+(axes-before)), dim=-1).sum(-2) / scale
        d2 = torch.linalg.cross(axes, .5*((after-axes)+(before-axes)), dim=-1).sum(-2) / scale
        signed = torch.cat((d1, d2), -1).flatten(-2)
        signed = signed / (signed.square().mean(-1, keepdim=True) + .03**2).sqrt()
        joint_music = torch.tanh(self.motion(signed)) * prepared
        early, late = self.rotation(joint_music).chunk(2, dim=-1)
        omega = torch.lerp(early, late, t.reshape(-1,1,1)).unflatten(-1, (len(JOINTS), 3))
        omega = omega / (1 + omega.square().sum(-1, keepdim=True)).sqrt()
        leg = available_leg_knots(raw)
        gate = torch.cat((leg, leg, torch.ones_like(omega[..., 4:, 0])), dim=-1)
        omega = omega * (self.bound * gate)[..., None]
        columns = axes / torch.linalg.vector_norm(axes, dim=-1, keepdim=True).clamp_min(1.)
        return torch.linalg.cross(omega[..., None, :], columns, dim=-1).flatten(-3)

    def forward(self, prepared, t, state, mean, std):
        physical = self.physical_knots(prepared, t, state, mean, std)
        u = (torch.arange(state.shape[1], dtype=state.dtype, device=state.device) - 7.) / KNOT_FRAMES
        update = spline_at(physical, u) / std.index_select(-1, self.coords)
        return torch.zeros_like(state).index_copy(-1, self.coords, update)


def _energy_reference(model, cond, valid=None):
    if not model.config.audio_energy_relative:
        return None
    if valid is None:
        valid = torch.ones_like(cond[..., 0], dtype=torch.bool)
    return masked_energy_quantile(cond[..., 92+1040], valid, model.config.audio_energy_quantile)


def rollout_condition(model, field, cond, noise, centered_bins, *, repertoire_control,
                      gradient_steps=4, energy_reference=None):
    """The V13 native 32-step training operator, plus the whole-state spline."""
    prepared = field.prepare(centered_bins)
    if energy_reference is None:
        energy_reference = _energy_reference(model, cond)

    def field_fn(base, biases, state, t, **context):
        old = model.flow.prepared_vector_field(base, biases, state, t, **context)
        return old + field(prepared, t, state, model.flow.mean, model.flow.std)

    native, _ = model.rollout(cond, noise, field=field_fn, gradient_steps=gradient_steps,
                              energy_reference=energy_reference, repertoire_control=repertoire_control)
    return native


@torch.inference_mode()
def generate_with_effort(model, field, inputs, kwargs, noise, *, repertoire_control,
                         source_bins=None, source_valid=None, core_frames=960,
                         energy_reference=None, plan_override=None, local_context_override=None,
                         effort_control=None):
    """Ordinary V13 chunked generation with one whole-grid spline per Euler step."""
    fine, coarse, valid, frame_indices = inputs
    cond, plan = model.condition(*inputs, **kwargs)
    if plan_override is not None:
        if model.config.arm != 'joint':
            raise ValueError('An intervened planner needs the joint native model')
        values = plan_at_frames(plan_override, valid, frame_indices)
        cond = torch.cat((fine, values, kwargs['stereo_context']), -1)
    if source_bins is None:
        source_bins = effort_source_bins(plan)
        source_valid = valid
    elif source_valid is None:
        if source_bins.shape[:2] != valid.shape:
            raise ValueError('Explicit full-track control needs its original valid mask')
        source_valid = valid
    if not torch.is_tensor(source_bins):
        raise TypeError('Expected Torch effort control on the model device')
    centered = crop_music(center_music(source_bins, source_valid), frame_indices)
    prepared = field.prepare(centered)
    flow = model.flow
    base, biases = flow.prepare_conditioning(cond, repertoire_control=repertoire_control)
    state = model._gate_noise(cond, noise, effort_control)
    if energy_reference is None:
        energy_reference = _energy_reference(model, cond)
    audio_ctx = flow.prepare_audio_context(cond, energy_reference=energy_reference)
    if local_context_override is not None:
        if flow.local_audio is None:
            raise ValueError('Local intervention requested for generator without local branch')
        audio_ctx = local_context_override
    if not isinstance(core_frames, int) or core_frames <= 0 or model.config.steps != 32:
        raise ValueError('Expected positive chunk size and frozen native 32-step solver')
    frames = state.shape[1]
    for i in range(model.config.steps):
        t = state.new_full((len(state),), i / model.config.steps)
        parts = []
        for start in range(0, frames, core_frames):
            end = min(start+core_frames, frames)
            left, right = max(0, start-flow.halo), min(frames, end+flow.halo)
            extra = {} if audio_ctx is None else {'audio_context':tuple(
                v[:,left:right] if torch.is_tensor(v) else None for v in audio_ctx)}
            if model.config.temporal_energy_gate:
                extra['temporal_energy'] = cond[:,left:right,92+1040]
            v = flow.prepared_vector_field(base[:,left:right], biases[:,:,:,left:right],
                                          state[:,left:right], t, **extra)
            parts.append(v[:,start-left:end-left])
        velocity = torch.cat(parts, 1) + field(prepared, t, state, flow.mean, flow.std)
        state = state + velocity / model.config.steps
    native = flow.codec.decode(state.float() * flow.std + flow.mean)
    return native, {**plan, 'effort_change_bins':centered}


class EffortChangeModel(NativeDynamicsModel):
    """Explicit research extension, constructed only with a SHA-bound V20 head."""
    @torch.inference_mode()
    def generate(self, fine_audio, coarse_audio, coarse_valid, frame_indices, noise, *,
                 plan_override=None, core_frames=960, stereo_context=None, coarse_stereo=None,
                 local_context_override=None, energy_reference=None, effort_control=None,
                 repertoire_control=None):
        return generate_with_effort(self, self.effort_change_field,
                    (fine_audio,coarse_audio,coarse_valid,frame_indices),
                    dict(stereo_context=stereo_context,coarse_stereo=coarse_stereo), noise,
                    repertoire_control=repertoire_control, core_frames=core_frames,
                    plan_override=plan_override, local_context_override=local_context_override,
                    energy_reference=energy_reference, effort_control=effort_control)


def attach_effort_head(model, config, parent_sha, device):
    """Validate the sparse head before enabling the compound research candidate."""
    from lightsem.dance.baseline import checked_asset, sha
    spec = config['effort_change_checkpoint']
    path = checked_asset(spec)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (config.get('status') != 'research_candidate' or model.flow.repertoire_field is None
            or state.get('schema') != CHECKPOINT_SCHEMA or state.get('parent_sha256') != parent_sha
            or state.get('training_seed') != config['training_seed'] or state.get('source_schema') != SOURCE_SCHEMA
            or state.get('implementation_sha256') != sha(Path(__file__))):
        raise ValueError('Effort field does not match its V13 parent, implementation, or source schema')
    head = EffortChangeField(24)
    head.load_state_dict(state['field_state'], strict=True)
    if not all(torch.isfinite(v).all() for v in head.state_dict().values()) or (head.music_scale <= 0).any():
        raise ValueError('Invalid V20 weights or TRAIN normalization scale')
    model.effort_change_field = head.to(device).eval().requires_grad_(False)
    return {'path':str(path),'sha256':spec['sha256'],'source_schema':SOURCE_SCHEMA,
            'implementation_sha256':state['implementation_sha256'],'arm':state.get('arm'),
            'steps':state.get('steps'),'training_seed':state['training_seed']}
