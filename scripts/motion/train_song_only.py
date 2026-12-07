"""Fit the deterministic native song-to-motion network on pinned FineDance TRAIN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import REPO, sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import SongOnlyMotion
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.raw_guard import native_raw_guard


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    with Path(path).open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')


def verified(row, asset, digest):
    path = Path(row[asset])
    if sha(path) != row[digest]:
        raise ValueError(f"{row['id']} integrity changed for {asset}")
    return path


def sources(pins):
    cohort = read(pins['cohort']['path'])
    c_capture = {r['id']: r for r in read(pins['C_training_capture']['path'])['rows']}
    rows = sorted((r for r in cohort['rows'] if r['source_partition'] == 'train'), key=lambda r: r['id'])
    if len(rows) != len({r['group'] for r in rows}) or len(rows) != 109 or {r['id'] for r in rows} != set(c_capture):
        raise ValueError('Unexpected FineDance TRAIN membership')
    validation = read(pins['development']['path'])
    if {r['group'] for r in rows} & {r['group'] for r in validation['rows'].values()}:
        raise ValueError('Composition leak into development')
    return rows, c_capture


def load_record(row):
    """Read aligned original 30 Hz audio, validating the existing artifact pins."""
    path = verified(row, 'cache_path', 'cache_sha256')
    context = verified(row, 'stereo_context', 'stereo_context_sha256')
    with np.load(path, allow_pickle=False) as cache, np.load(context, allow_pickle=False) as ctx:
        base, extra = cache['x'], cache['extra']
        clock = np.arange(len(base))/30
        if clock[-1] > ctx['time30'][-1]+.1 or ctx['time30'][0] > .1:
            raise ValueError(f"Stereo and body clocks disagree on {row['id']}")
        stereo = np.stack([np.interp(clock, ctx['time30'], channel) for channel in ctx['fused30'].T], axis=1)
    audio = np.concatenate((base, extra, stereo), axis=1, dtype=np.float32)
    with np.load(verified(row, 'path', 'sha256'), allow_pickle=False) as actor:
        motion = actor['features'].astype(np.float32)
    if len(audio) != len(motion) or not np.isfinite(audio).all() or not np.isfinite(motion).all():
        raise ValueError(f"Invalid paired original arrays on {row['id']}")
    return audio, motion


def real_training_data(rows, captures, scratch):
    total = sum(r['frames'] for r in rows)
    # File-backed storage keeps the full 30 Hz features off GPU and avoids RAM duplication.
    audio_store = np.lib.format.open_memmap(scratch/'train_audio.npy', mode='w+', dtype=np.float32,
                                            shape=(total, 1281))
    records = []
    offset = 0
    for row in rows:
        rec = captures[row['id']]
        if (rec['waveform_sha256'], rec['actor_sha256'], rec['cache_sha256'], rec['stereo_sha256']) != (
                row['wav_sha256'], row['sha256'], row['cache_sha256'], row['stereo_context_sha256']):
            raise ValueError(f"C reference input changed for {row['id']}")
        audio, target = load_record(row)
        reference = np.load(verified(rec, 'native_path', 'native_sha256'), mmap_mode='r')
        if audio.shape != (row['frames'],1281) or reference.shape != target.shape or not np.isfinite(reference).all():
            raise ValueError(f"Invalid C reference or frame count for {row['id']}")
        full = audio_store[offset:offset+len(audio)]
        full[:] = audio
        offset += len(audio)
        records.append((full, target, reference))
    audio_store.flush()
    return records


def moments(items, stride):
    """Weight each original training composition equally."""
    means, squares = [], []
    for item in items:
        thin = item[::stride].astype(np.float64)
        means.append(thin.mean(0))
        squares.append(np.square(thin).mean(0))
    mean = np.mean(means, axis=0)
    return mean.astype(np.float32), np.sqrt(np.maximum(np.mean(squares, axis=0)-mean**2, 0)).astype(np.float32)


def local_context_signal(audio, mean, scale):
    return np.concatenate(((audio.mean(0)-mean)/scale, audio.std(0)/scale)).astype(np.float32)


def relative(body):
    return body[..., 1:, :] - body[..., :1, :]


def loss_terms(prediction, target, center, scale):
    p, q = (relative(joints_from_features(x.float())) for x in (prediction, target))
    local = F.smooth_l1_loss((prediction[..., :135]-center[:135])/scale[:135],
                             (target[..., :135]-center[:135])/scale[:135])
    position = F.smooth_l1_loss(p/.12, q/.12)
    displacement = p.new_zeros(())
    for lag in (4,12,30):
        delta = (p[:,lag:]-p[:,:-lag]) * (30/lag)
        actor_delta = (q[:,lag:]-q[:,:-lag]) * (30/lag)
        displacement += F.smooth_l1_loss(delta/.4, actor_delta/.4) / 3
    speed, actual = (torch.diff(w, dim=1).norm(dim=-1) * 30 for w in (p,q))
    # Pool loss observables only. Training and evaluation bodies stay at 30 Hz.
    expected, observed = (F.avg_pool1d(s.transpose(1,2), 12, 6) for s in (speed, actual))
    effort = F.smooth_l1_loss(expected/.45, observed/.45)
    excursion = F.smooth_l1_loss(p.std(1, unbiased=False)/.12, q.std(1, unbiased=False)/.12)
    contact = F.binary_cross_entropy(prediction[...,135:],target[...,135:].clamp(0,1))
    loss = .75*local + .7*position + 1.3*displacement + .8*effort + .55*excursion + .15*contact
    return loss, displacement, effort


def train(args):
    with accelerator_lock():
        return fit(args)


def fit(args):
    lock = read(args.lock)
    for pin in lock['pins'].values():
        if sha(pin['path']) != pin['sha256']:
            raise ValueError(f"Locked input drift: {pin['path']}")
    settings = read(lock['pins']['protocol']['path'])['train']
    torch.set_num_threads(3)
    torch.manual_seed(settings['seed'])
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(settings['seed'])
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    scratch = args.scratch.resolve()
    scratch.mkdir(exist_ok=False)
    device = 'cuda'
    rows, c_capture = sources(lock['pins'])
    n_stages = 1 if args.smoke else settings['steps']
    records = real_training_data(rows[:6] if args.smoke else rows, c_capture, scratch)

    mean, std = moments((r[0] for r in records), 4)
    center, motion_scale = moments((r[1] for r in records), 2)
    std = np.maximum(std, .001)
    motion_scale = np.maximum(motion_scale, .06)
    motion_scale[:2] = np.maximum(motion_scale[:2]/3, .007)
    contact = np.clip(center[135:], .01, .99)
    center[135:] = np.log(contact/(1-contact))
    context = np.stack([local_context_signal(rec[0],mean,std) for rec in records])
    model = SongOnlyMotion().to(device)
    for buf, data in zip((model.audio_mean,model.audio_scale,model.motion_center,model.motion_scale),
                         (mean,std,center,motion_scale),strict=True):
        buf.copy_(torch.from_numpy(data).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=.003)
    batch = settings['batch']
    order = np.concatenate([rng.permutation(len(records)) for _ in range((n_stages*batch)//len(records)+1)])
    start = time.monotonic()
    size = 0
    with (out/'TRAIN.jsonl').open('x') as log:
        for i in range(n_stages):
            ids = order[i*batch:(i+1)*batch]
            length = settings['frames'][int(i % settings['long_interval'] == 0)]
            selected = []
            for j in ids:
                rec = records[j]
                effective = min(length, len(rec[0]) // 3 * 3)
                if effective < 180:
                    raise ValueError('Expected at least six seconds of real training motion')
                interval = 3*rng.integers((len(rec[0])-effective)//3+1)
                selected.append(tuple(a[interval:interval+effective] for a in rec))
            length = min(len(x[0]) for x in selected)
            audio, target, reference = (torch.from_numpy(np.stack([x[j][:length] for x in selected])).to(device)
                                        for j in range(3))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                p = model(audio, torch.from_numpy(context[ids]).to(device))
            loss, displacement, effort = loss_terms(p, target, model.motion_center, model.motion_scale)
            weight = 1.3*min(1., (i+1)/350)
            phys = p.new_zeros(())
            if i % 4 == 0 or i % settings['long_interval'] == 0:
                phys, raw = native_raw_guard(p, reference)
                # Account for the deterministic guard subsampling in the loss.
                loss = loss + 3*weight*phys
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Song-only training diverged at {i}')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr'] = settings['lr']*(.15+.85*(1-(i+1)/n_stages))
            if i % 60 == 0 or i+1 == n_stages:
                latest = dict(step=i+1, loss=float(loss.detach()), variation=float(displacement.detach()),
                              effort=float(effort.detach()), physical=float(phys.detach()), grad=float(grad),
                              elapsed_s=time.monotonic()-start, frames=length)
                log.write(json.dumps(latest, allow_nan=False)+'\n')
                log.flush()
                print(latest,flush=True)
            size = max(size, length)
    training = dict(seed=settings['seed'], updates=n_stages, n_compositions=len(records),
                    source_sha256=lock['pins']['cohort']['sha256'], protocol_sha256=lock['pins']['protocol']['sha256'],
                    lock_sha256=sha(args.lock), measure='one-pass deterministic inference',
                    largest_real_training_span_frames=size, precision='bf16 conv; fp32 decode/FK/loss',
                    elapsed_s=time.monotonic()-start, device=torch.cuda.get_device_name(),
                    max_gpu_bytes=torch.cuda.max_memory_allocated(), engineering_only=args.smoke)
    final = out/'weights.pt'
    with final.open('xb') as f:
        torch.save(dict(format='lightsem.song_only.v1',width=model.input.out_features,
                        training=training,model=model.cpu().state_dict()), f)
    write(out/'FIT.json', {**training,'weights_sha256':sha(final)})
    print('complete',training,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    train(parser.parse_args())
