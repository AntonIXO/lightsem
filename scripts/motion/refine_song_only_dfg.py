"""Fit DFG motion against a tighter raw jerk target and real wrist excursion."""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import load_song_only
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.motion.refine_song_only import physical_loss
from scripts.motion.train_song_only import local_context_signal, loss_terms, read, write
from scripts.motion.train_song_only_dfg import trajectory_terms
from scripts.motion.train_song_only_gestures import geometry, kinetic_terms, load_training
from scripts.motion.train_song_only_peaks import peak_loss


def jerk_and_wrist(candidate, incumbent, actor):
    p = joints_from_features(candidate.float())
    with torch.no_grad():
        q = joints_from_features(incumbent.float())
        _, target = geometry(actor.float())
    penalty = p.new_zeros(())
    for own, old in ((p, q), (p - p[:, :, :1], q - q[:, :, :1])):
        a = own.diff(n=3, dim=1).norm(dim=-1).flatten(1)
        b = old.diff(n=3, dim=1).norm(dim=-1).flatten(1)
        count = max(1, round(a.size(1) * .06))
        tail = a.topk(count).values.mean(1) / b.topk(count).values.mean(1).clamp_min(1e-4)
        peak = a.amax(1) / b.amax(1).clamp_min(1e-4)
        penalty = penalty + (.75 * F.relu(tail - .81).square()
                             + .25 * F.relu(peak - .90).square()).mean() / 2
    _, local = geometry(candidate.float())
    wrist = local[..., -2:, :]
    wrist_target = target[..., -2:, :]
    predicted = (wrist[:, 30:] - wrist[:, :-30]).norm(dim=-1)
    desired = (wrist_target[:, 30:] - wrist_target[:, :-30]).norm(dim=-1)
    target_median = torch.quantile(desired, .5, dim=1)
    predicted_median = torch.quantile(predicted, .5, dim=1)
    reach = F.smooth_l1_loss(predicted_median / .2, target_median / .2)
    return penalty, reach


def fit(stage, out):
    lock = read(stage / 'LOCK.json')
    for item in lock['pins'].values():
        if sha(item['path']) != item['sha256']:
            raise ValueError(f'Pinned input changed: {item["path"]}')
    options = read(lock['pins']['protocol']['path'])['train']
    torch.set_num_threads(3)
    torch.manual_seed(options['seed'])
    rng = np.random.default_rng(options['seed'])
    parent = lock['pins']['previous_weights']
    teacher, history = load_song_only(parent['path'], device='cuda')
    teacher.requires_grad_(False)
    model, _ = load_song_only(parent['path'], device='cuda')
    model.train()
    records = load_training(lock)
    mean, scale = model.audio_mean.cpu().numpy(), model.audio_scale.cpu().numpy()
    contexts = np.stack([local_context_signal(row[0], mean, scale) for row in records])
    out.mkdir(exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'], weight_decay=.002)
    steps = options['steps']
    order = np.concatenate([rng.permutation(len(records)) for _ in range((steps*6)//len(records)+1)])
    starts = time.monotonic()
    seen = set()
    schedule = hashlib.sha256()
    for i in range(steps):
        batch, size = (1, None) if i % 20 == 0 else (3, 960) if i % 12 == 0 else (6, 360)
        ids = order[i*6:i*6+batch]
        seen.update(map(int, ids))
        length = len(records[ids[0]][0]) if size is None else min(
            size, *(len(records[j][0]) // 12 * 12 for j in ids))
        windows = []
        for j in ids:
            offset = 0 if size is None else 12 * rng.integers((len(records[j][0]) - length) // 12 + 1)
            schedule.update(f'{i}:{j}:{offset}:{length}\n'.encode())
            windows.append(tuple(item[offset:offset+length] for item in records[j]))
        audio, target, reference = (torch.from_numpy(np.stack(items)).cuda() for items in zip(*windows))
        context = torch.from_numpy(contexts[ids]).cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            native_prior = teacher(audio, context)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(audio, context)
        supervised, _, _ = loss_terms(prediction, target, model.motion_center, model.motion_scale)
        physical, _, _ = physical_loss(prediction, reference)
        rotation, displacement, continuation = kinetic_terms(prediction, target)
        signed, amplitude, tails = trajectory_terms(prediction, target, reference)
        jerk, wrist = jerk_and_wrist(prediction, native_prior, target)
        root = F.smooth_l1_loss(prediction[..., :3] / .20, native_prior[..., :3] / .20)
        loss = (.80 * supervised + 5 * physical + 1.6 * rotation + 1.4 * displacement
                + .65 * continuation + 1.5 * signed + 6 * amplitude + 2.5 * tails
                + 4 * peak_loss(prediction, reference) + 10 * jerk + 2.5 * wrist + .8 * root)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite loss at update {i + 1}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        optimizer.step()
        for group in optimizer.param_groups:
            group['lr'] = options['lr'] * (.2 + .8 * (1 - (i + 1) / steps))
        if i % 60 == 0 or i + 1 == steps:
            print(i + 1, *(round(float(v.detach()), 5) for v in (loss, jerk, wrist)),
                  round(time.monotonic() - starts, 1), flush=True)
    training = dict(seed=options['seed'], updates=history['updates'] + steps,
                    continuation_updates=steps, arm='dfg_jerk_wrist', n_compositions=len(seen),
                    lock_sha256=sha(stage/'LOCK.json'), protocol_sha256=lock['pins']['protocol']['sha256'],
                    schedule_sha256=schedule.hexdigest(), engineering_only=False,
                    parent_checkpoint_sha256=parent['sha256'], elapsed_s=time.monotonic() - starts)
    weights = out / 'weights.pt'
    with weights.open('xb') as f:
        torch.save(dict(format='lightsem.song_only_dfg.v1', width=model.input.out_features,
                        training=training, model=model.cpu().state_dict()), f)
    write(out / 'FIT.json', {**training, 'weights_sha256': sha(weights)})
    config = read(lock['pins']['parent_render']['path'])
    config.update(id='song-only-dfg-raw-jerk', title='Song-only DFG · gesture & raw jerk',
                  checkpoint={'path': str(weights.resolve()), 'sha256': sha(weights)})
    write(out / 'config.json', config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with accelerator_lock():
        fit(args.stage, args.out)
