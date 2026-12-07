"""Deterministic full-song motion at the native 30 Hz clock."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import DanceResult
from lightsem.experiments.motion_study.geometry import (
    joints_from_features, matrix_to_rotation_6d, rotation_6d_to_matrix,
)


INPUT_DIM = 92 + 1061 + 128
RATE_DIVISOR = 3


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation,
                                  padding_mode='replicate', groups=width)
        self.mix = nn.Linear(width, width * 2)
        self.out = nn.Linear(width, width)

    def forward(self, sequence):
        local = self.temporal(self.norm(sequence).transpose(1, 2)).transpose(1, 2)
        return sequence + self.out(F.glu(self.mix(local), dim=-1))


def evaluate_spline(knots, frames):
    """Evaluate the model's cubic spline decoder directly on the native clock."""
    # The middle of a three-frame acoustic bin lies at native frame 1.
    t = (torch.arange(frames, device=knots.device, dtype=torch.float32) - 1) / RATE_DIVISOR
    i = t.floor().long()
    u = t - i
    indices = (i[:, None] + torch.arange(-1, 3, device=knots.device)).clamp(0, knots.shape[1]-1)
    weights = torch.stack(((1-u).pow(3), 4-6*u.square()+3*u.pow(3),
                           1+3*u+3*u.square()-3*u.pow(3), u.pow(3)), dim=-1) / 6
    return (knots[:, indices] * weights[None, :, :, None]).sum(dim=2)


class SongOnlyMotion(nn.Module):
    """Predict cubic control points from local and whole-song audio, in one pass."""
    def __init__(self, width=160, *, dfg=False):
        super().__init__()
        self.input = nn.Linear(INPUT_DIM, width)
        self.global_context = nn.Sequential(nn.Linear(2*INPUT_DIM, width), nn.SiLU(),
                                            nn.Linear(width, width))
        self.blocks = nn.Sequential(*(TemporalBlock(width, dilation)
                                      for dilation in (1, 2, 4, 8, 16, 8, 4, 2, 1)))
        self.output = nn.Linear(width, 139)
        self.register_buffer('audio_mean', torch.zeros(INPUT_DIM))
        self.register_buffer('audio_scale', torch.ones(INPUT_DIM))
        self.register_buffer('motion_center', torch.zeros(139))
        self.register_buffer('motion_scale', torch.ones(139))
        nn.init.normal_(self.output.weight, std=.008)
        nn.init.zeros_(self.output.bias)
        self.dfg = None
        if dfg:
            from .song_only_dfg import DFGPrepool

            self.dfg = DFGPrepool(INPUT_DIM, width)

    def forward(self, local, whole_song=None, *, return_latent=False):
        if local.ndim != 3 or local.shape[-1] != INPUT_DIM or local.shape[1] == 0:
            raise ValueError('Expected native 30 Hz Base92, MuQ/context and stereo features')
        frames = local.shape[1]
        local = (local - self.audio_mean) / self.audio_scale
        if whole_song is None:
            whole_song = torch.cat((local.mean(dim=1), local.std(dim=1, unbiased=False)), dim=-1)
        patch_context = self.dfg(local) if self.dfg is not None else None
        pad = (-frames) % RATE_DIVISOR
        if pad:
            local = torch.cat((local, local[:, -1:].expand(-1, pad, -1)), dim=1)
        pooled = local.reshape(len(local), -1, RATE_DIVISOR, INPUT_DIM).mean(dim=2)
        context = F.silu(self.input(pooled)) + self.global_context(whole_song)[:, None]
        if patch_context is not None:
            context = context + patch_context
        latent = self.blocks(context)
        decoded = evaluate_spline(self.output(latent).float(), frames)
        pose = decoded[..., :135] * self.motion_scale[:135] + self.motion_center[:135]
        rot = rotation_6d_to_matrix(pose[..., 3:].reshape(*pose.shape[:2], 22, 6))
        native = torch.cat((pose[..., :3], matrix_to_rotation_6d(rot).flatten(-2),
                            (decoded[..., 135:] + self.motion_center[135:]).sigmoid()), dim=-1)
        return (native, latent.float()) if return_latent else native


def load_song_only(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] not in ('lightsem.song_only.v1', 'lightsem.song_only_dfg.v1'):
        raise ValueError('Unexpected song-only checkpoint format')
    model = SongOnlyMotion(width=state['width'], dfg=state['format'] == 'lightsem.song_only_dfg.v1')
    model.load_state_dict(state['model'], strict=True)
    return model.eval().to(device), state['training']


def song_only_body(music, base, stereo, config, device, checkpoint, *, quarantine_nonfinite):
    from .baseline import checked_asset, sha

    path = checked_asset(config['checkpoint'], checkpoint)
    model, training = load_song_only(path, device=device)
    frames = len(base)
    time = np.arange(frames) / 30
    extra, _ = model_features(music, time)
    if stereo is None or stereo.shape != (frames, 128):
        raise ValueError('Song-only motion requires the waveform-derived 128-D stereo context')
    audio = torch.from_numpy(np.concatenate((base, extra, stereo), axis=1)).to(device)
    with torch.inference_mode():
        native, latent = model(audio[None], return_latent=True)
        world = joints_from_features(native)[0].cpu().numpy()
    values = native[0].cpu().numpy()
    if not quarantine_nonfinite and not (np.isfinite(world).all() and np.isfinite(values).all()):
        raise ValueError('Nonfinite song-only motion')
    identity = {'path': str(path), 'sha256': sha(path), 'training': training}
    metadata = {'baseline_id': config['id'], 'checkpoint': identity,
                'deterministic_audio_only': True, 'draw_seed': None, 'noise_sha256': None,
                'fps': 30., 'motion_origin': 'Learned deterministic song-only generator',
                'newly_generated_motion': True, 'retiming': False, 'motif_recomposition': False,
                'd4max_enabled': False, 'd6_enabled': False, 'muq': music.metadata['muq']}
    body = DanceResult(time=time, world=world, native=values, contacts=values[:, -4:], metadata=metadata)
    diagnostics = {'time': (np.arange(latent.shape[1])*RATE_DIVISOR+1)/30,
                   'conditioning': latent[0].cpu().numpy(), 'planner_context_bins': latent.shape[1],
                   'stereo_attention_window_frames': None}
    return body, extra, diagnostics, identity
