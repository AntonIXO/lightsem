"""Fit the aligned DFG audio branch and a raw-trajectory gesture objective."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import SongOnlyMotion, load_song_only
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.motion.refine_song_only import physical_loss
from scripts.motion.train_song_only import local_context_signal, loss_terms, read, write
from scripts.motion.train_song_only_gestures import geometry, kinetic_terms, load_training
from scripts.motion.train_song_only_peaks import peak_loss


def trajectory_terms(prediction, actor, reference):
    """Supervise signed gestures, their amplitude, and raw kinematic tails."""
    rotations, local = geometry(prediction.float())
    with torch.no_grad():
        actor_rotations, actor_local = geometry(actor.float())
    signed, amplitude = local.new_zeros(()), local.new_zeros(())
    for lag in (9, 21, 42):
        scale = .13 + .003 * lag
        step = local[:, lag:] - local[:, :-lag]
        target = actor_local[:, lag:] - actor_local[:, :-lag]
        turn = rotations[:, lag:] - rotations[:, :-lag]
        target_turn = actor_rotations[:, lag:] - actor_rotations[:, :-lag]
        signed = signed + (F.smooth_l1_loss(step / scale, target / scale)
                           + .35 * F.smooth_l1_loss(turn / .65, target_turn / .65)) / 3
        for value, expected, unit in ((step.norm(dim=-1), target.norm(dim=-1), scale),
                                      (turn.norm(dim=(-2, -1)), target_turn.norm(dim=(-2, -1)), .8)):
            q = torch.tensor((.5, .8), device=value.device)
            actual_q = torch.quantile(value, q, dim=1)
            target_q = torch.quantile(expected, q, dim=1)
            # A broad band around real actor motion allows timing differences,
            # while putting stronger pressure on gestures that are too small.
            low = F.relu(.90 * target_q - actual_q) / unit
            high = F.relu(actual_q - 1.15 * target_q) / unit
            amplitude = amplitude + (2 * low.square() + high.square()).mean() / 6

    world = joints_from_features(prediction.float())
    with torch.no_grad():
        base = joints_from_features(reference.float())
    tails = world.new_zeros(())
    for p, q in ((world, base), (world - world[:, :, :1], base - base[:, :, :1])):
        for order, margin in ((2, 1.15), (3, 1.0)):
            actual = p.diff(n=order, dim=1).norm(dim=-1).flatten(1)
            expected = q.diff(n=order, dim=1).norm(dim=-1).flatten(1)
            k = max(1, round(actual.size(1) * .03))
            actual_tail = actual.topk(k).values.mean(1)
            expected_tail = expected.topk(k).values.mean(1).clamp_min(1e-5)
            tails = tails + F.relu(actual_tail / expected_tail - margin).square().mean() / 4
    return signed, amplitude, tails


def train(args):
    lock_path = args.stage / 'LOCK.json'
    lock = read(lock_path)
    for pin in lock['pins'].values():
        if sha(pin['path']) != pin['sha256']:
            raise ValueError(f'Pinned input changed: {pin["path"]}')
    options = read(lock['pins']['protocol']['path'])['train']
    torch.set_num_threads(3)
    torch.manual_seed(options['seed'])
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(options['seed'])
    incumbent, parent_trace = load_song_only(lock['pins']['previous_weights']['path'])
    width = incumbent.input.out_features
    use_dfg = args.arm == 'dfg'
    model = incumbent
    if use_dfg:
        model = SongOnlyMotion(width, dfg=True)
        missing, unexpected = model.load_state_dict(incumbent.state_dict(), strict=False)
        if unexpected or not missing or any(not key.startswith('dfg.') for key in missing):
            raise ValueError('DFG must extend the same parent checkpoint')
    model = model.cuda().train()
    records = load_training(lock)
    values = model.audio_mean.cpu().numpy(), model.audio_scale.cpu().numpy()
    contexts = np.stack([local_context_signal(audio, *values) for audio, _, _ in records])
    args.out.mkdir(exist_ok=False)
    steps = 2 if args.smoke else options['steps']
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'], weight_decay=.002)
    order = np.concatenate([rng.permutation(len(records)) for _ in range((steps * 6) // len(records) + 1)])
    schedule = hashlib.sha256()
    start = time.monotonic()
    seen = set()
    whole_songs = largest = 0
    with (args.out / 'TRAIN.jsonl').open('x') as log:
        for i in range(steps):
            batch, frames = (1, None) if i % 20 == 0 else (3, 960) if i % 12 == 0 else (6, 360)
            ids = order[i * 6:i * 6 + batch]
            length = len(records[ids[0]][0]) if frames is None else min(
                frames, *(len(records[j][0]) // 12 * 12 for j in ids))
            seen.update(map(int, ids))
            whole_songs += frames is None
            largest = max(largest, length)
            windows = []
            for j in ids:
                audio, target, reference = records[j]
                offset = 0 if frames is None else 12 * rng.integers((len(audio) - length) // 12 + 1)
                schedule.update(f'{i}:{j}:{offset}:{length}\n'.encode())
                windows.append(tuple(item[offset:offset + length] for item in (audio, target, reference)))
            audio, target, reference = (torch.from_numpy(np.stack(items)).cuda() for items in zip(*windows))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(audio, torch.from_numpy(contexts[ids]).cuda())
            supervised, _, _ = loss_terms(prediction, target, model.motion_center, model.motion_scale)
            safety, _, _ = physical_loss(prediction, reference)
            angular, length_loss, continuity = kinetic_terms(prediction, target)
            loss = supervised + 5 * safety + 1.6 * angular + 1.4 * length_loss + .65 * continuity
            terms = {}
            if args.arm != 'control':
                signed, amplitude, tails = trajectory_terms(prediction, target, reference)
                peaks = peak_loss(prediction, reference)
                loss = loss + 1.5 * signed + 6 * amplitude + 2.5 * tails + 4 * peaks
                terms = dict(signed=signed, amplitude=amplitude, raw_tail=tails, raw_peak=peaks)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr'] = options['lr'] * (.2 + .8 * (1 - (i + 1) / steps))
            if i % 60 == 0 or i + 1 == steps:
                stats = dict(step=i + 1, elapsed_s=time.monotonic() - start, frames=length,
                             loss=float(loss.detach()), grad=float(grad),
                             **{k: float(v.detach()) for k, v in terms.items()})
                log.write(json.dumps(stats, allow_nan=False) + '\n')
                log.flush()
                print(stats, flush=True)

    training = dict(seed=options['seed'], updates=parent_trace['updates'] + steps,
                    continuation_updates=steps, arm=args.arm, n_compositions=len(seen),
                    full_song_updates=whole_songs, largest_real_training_span_frames=largest,
                    lock_sha256=sha(lock_path), protocol_sha256=lock['pins']['protocol']['sha256'],
                    schedule_sha256=schedule.hexdigest(), engineering_only=args.smoke,
                    parent_checkpoint_sha256=lock['pins']['previous_weights']['sha256'],
                    elapsed_s=time.monotonic() - start, max_gpu_bytes=torch.cuda.max_memory_allocated())
    weights = args.out / 'weights.pt'
    with weights.open('xb') as f:
        torch.save(dict(format='lightsem.song_only_dfg.v1' if use_dfg else 'lightsem.song_only.v1',
                        width=width, training=training, model=model.cpu().state_dict()), f)
    write(args.out / 'FIT.json', {**training, 'weights_sha256': sha(weights)})
    config = read(lock['pins']['parent_render']['path'])
    config.update(id=f'song-only-dfg-{args.arm}', status='research_candidate',
                  checkpoint={'path': str(weights.resolve()), 'sha256': sha(weights)})
    write(args.out / 'config.json', config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('control', 'loss', 'dfg'), required=True)
    parser.add_argument('--smoke', action='store_true')
    with accelerator_lock():
        train(parser.parse_args())
