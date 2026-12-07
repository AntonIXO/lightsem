"""Matched physical continuation with and without pelvis-local gesture supervision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import load_song_only
from lightsem.experiments.motion_study.geometry import joints_from_features, rotation_6d_to_matrix
from scripts.motion.refine_song_only import physical_loss
from scripts.motion.train_song_only import (
    local_context_signal, loss_terms, read, sources, verified, write,
)


JOINTS = (3, 5, 6, 9, 12, 16, 17, 18, 19, 20, 21)
ENDPOINTS = (4, 5, 7, 8, 10, 11, 12, 15, 18, 19, 20, 21)
LAGS = (12, 30, 60)


def geometry(native):
    rotations = rotation_6d_to_matrix(native[..., 3:135].reshape(*native.shape[:2], 22, 6))
    world = joints_from_features(native)
    relative = world - world[..., :1, :]
    root = rotations[..., 0, :, :]
    local = torch.einsum('btjc,btci->btji', relative, root)
    return rotations[..., JOINTS, :, :], local[..., ENDPOINTS, :]


def mean_windows(signal):
    """Measure 240 ms low-frequency positions without filtering any output."""
    b, t = signal.shape[:2]
    pooled = F.avg_pool1d(signal.reshape(b, t, -1).transpose(1,2), 8, 4)
    return pooled.transpose(1,2).reshape(b, -1, *signal.shape[2:])


def kinetic_terms(prediction, target):
    """Teach actual joint range separately from timing and smooth continuity."""
    pr, p = map(mean_windows, geometry(prediction.float()))
    with torch.no_grad():
        tr, t = map(mean_windows, geometry(target.float()))
    angle, length = p.new_zeros(()), p.new_zeros(())
    for lag in LAGS:
        lag //= 4
        angular = ((pr[:,lag:]-pr[:,:-lag]).norm(dim=(-1,-2)) / (2**.5))
        real_angle = ((tr[:,lag:]-tr[:,:-lag]).norm(dim=(-1,-2)) / (2**.5))
        displacement = (p[:,lag:]-p[:,:-lag]).norm(dim=-1)
        real_displacement = (t[:,lag:]-t[:,:-lag]).norm(dim=-1)
        # Match magnitudes per region, not their mean across the body. Upper
        # and lower ranges are both measured, with no arbitrary output scales.
        for measure, real, scale in ((angular,real_angle,.4), (displacement,real_displacement,.18)):
            mean_loss = F.smooth_l1_loss(measure.mean(1)/scale, real.mean(1)/scale)
            q_loss = F.smooth_l1_loss(torch.quantile(measure, .8, dim=1)/scale,
                                     torch.quantile(real, .8, dim=1)/scale)
            if scale == .4:
                angle = angle + (mean_loss + q_loss)/len(LAGS)
            else:
                length = length + (mean_loss + q_loss)/len(LAGS)
    # Positively align consecutive displacements before measuring a gesture.
    # A vibrating joint that turns back every few frames gains no credit.
    def persistent(y):
        d = y[:,2:]-y[:,:-2]
        aligned = (d[:,2:]*d[:,:-2]).sum(-1)
        return torch.sqrt(F.relu(aligned)+1e-8).mean(1)
    continuity = F.smooth_l1_loss(persistent(p)/.06,persistent(t)/.06)
    return angle,length,continuity


def load_training(lock):
    rows,captures = sources(lock['pins'])
    imp = np.load(lock['pins']['audio_store']['path'],mmap_mode='r')
    records=[]
    offset=0
    for row in rows:
        rec=captures[row['id']]
        if rec['actor_sha256'] != row['sha256'] or rec['waveform_sha256'] != row['wav_sha256']:
            raise ValueError(f'C reference input changed for {row["id"]}')
        with np.load(verified(row,'path','sha256'),allow_pickle=False) as z:
            actor=z['features'].astype(np.float32)
        reference=np.load(verified(rec,'native_path','native_sha256'),mmap_mode='r')
        frames=row['frames']
        audio=imp[offset:offset+frames]
        if len(audio)!=len(actor) or actor.shape!=reference.shape:
            raise ValueError(f'Invalid staged training source: {row["id"]}')
        records.append((audio,actor,reference))
        offset+=frames
    assert offset==len(imp)
    return records


def fit(args):
    stage=args.stage.resolve()
    lock=read(stage/'LOCK.json')
    for pin in lock['pins'].values():
        if sha(pin['path'])!=pin['sha256']:
            raise ValueError(f"Pin changed: {pin['path']}")
    settings=read(lock['pins']['protocol']['path'])['train']
    torch.set_num_threads(3)
    torch.manual_seed(settings['seed'])
    torch.backends.cudnn.benchmark=False
    rng=np.random.default_rng(settings['seed'])
    parent=lock['pins']['previous_weights']
    model, trace=load_song_only(parent['path'],device='cuda')
    model.train()
    records=load_training(lock)
    values=model.audio_mean.cpu().numpy(),model.audio_scale.cpu().numpy()
    context_vectors=np.stack([local_context_signal(rec[0],*values) for rec in records])
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    steps=2 if args.smoke else settings['steps']
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=.002)
    order=np.concatenate([rng.permutation(len(records)) for _ in range((steps*6)//len(records)+1)])
    start=time.monotonic()
    largest=0
    whole=0
    hits=set()
    import hashlib
    schedule=hashlib.sha256()
    with (out/'TRAIN.jsonl').open('x') as log:
        for i in range(steps):
            batch,frames=(1,None) if i%30==0 else (3,960) if i%12==0 else (6,360)
            ids=order[i*6:i*6+batch]
            length=len(records[ids[0]][0]) if frames is None else min(
                frames,*(len(records[j][0])//3*3 for j in ids))
            whole+=int(frames is None)
            largest=max(largest,length)
            hits.update(map(int,ids))
            samples=[]
            for j in ids:
                track=records[j]
                anchor=0 if frames is None else 3*rng.integers((len(track[0])-length)//3+1)
                schedule.update(f'{i}:{j}:{anchor}:{length}\n'.encode())
                samples.append([a[anchor:anchor+length] for a in track])
            audio,target,reference=(torch.from_numpy(np.stack([v[k] for v in samples])).cuda()
                                    for k in range(3))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(audio,torch.from_numpy(context_vectors[ids]).cuda())
            supervised,_,_=loss_terms(p,target,model.motion_center,model.motion_scale)
            safety,slide,hf=physical_loss(p,reference)
            a,b,c=kinetic_terms(p,target)
            loss=supervised+5*safety
            if args.arm=='gestures':
                loss=loss+1.6*a+1.4*b+.65*c
            if not torch.isfinite(loss) or not torch.isfinite(a+b+c):
                raise FloatingPointError(f'Nonfinite loss at {i}')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr']=settings['lr']*(.20+.80*(1-(i+1)/steps))
            if i%60==0 or i+1==steps:
                stats=dict(step=i+1,loss=float(loss.detach()),supervised=float(supervised.detach()),
                           slide=float(slide),hf=float(hf),angular=float(a.detach()),
                           long_displacement=float(b.detach()),continuity=float(c.detach()),
                           grad=float(grad),frames=length,elapsed_s=time.monotonic()-start)
                log.write(json.dumps(stats,allow_nan=False)+'\n');log.flush()
                print(stats,flush=True)
    training={**trace,'updates':settings['initial_updates']+steps,'continuation_updates':steps,
              'arm':args.arm,'full_song_updates':whole,'schedule_sha256':schedule.hexdigest(),
              'n_compositions':len(hits),'parent_checkpoint_sha256':parent['sha256'],
              'protocol_sha256':lock['pins']['protocol']['sha256'],'lock_sha256':sha(stage/'LOCK.json'),
              'elapsed_s':time.monotonic()-start,'largest_real_training_span_frames':largest,
              'max_gpu_bytes':torch.cuda.max_memory_allocated(),'engineering_only':args.smoke}
    path=out/'weights.pt'
    with path.open('xb') as f:
        torch.save(dict(format='lightsem.song_only.v1',width=model.input.out_features,
                        training=training,model=model.cpu().state_dict()),f)
    write(out/'FIT.json',{**training,'weights_sha256':sha(path)})
    print('complete',training,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arm',choices=('control','gestures'),required=True)
    parser.add_argument('--smoke',action='store_true')
    with accelerator_lock():
        fit(parser.parse_args())
