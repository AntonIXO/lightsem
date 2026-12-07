"""Continue song-only training with explicit raw support and frequency penalties."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import load_song_only
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics import raw_guard as metrics
from scripts.motion.train_song_only import (
    sources, read, write, verified, local_context_signal, loss_terms,
)


def physical_loss(prediction, reference):
    with torch.no_grad():
        ref = joints_from_features(reference.float())
        floor = metrics._percentile(ref[:, :, metrics.FEET, 1], .02)
        base, _, available, _, _ = metrics._measure(ref, floor)
    world = joints_from_features(prediction.float())
    measurements, _, support, h, v = metrics._measure(world, floor)
    # The hard supported-foot p95 has gradients for selected rows. Include a
    # softly weighted tail over every contact to avoid sparse corrective updates.
    feet = world[:, :, metrics.FEET]
    velocity = torch.diff(feet, dim=1) * 30
    speed = velocity[..., [0,2]].norm(dim=-1)
    stance = torch.sigmoid(-h[:, :-1]/.02)*torch.sigmoid(-v[:, :-1]/.07)
    speed_limit = 0.95 * base['support_slide'].clamp_min(.08)
    tail = (F.relu(speed/speed_limit[:,None,None]-1).clamp_max(6).square()*stance).mean((1,2))
    slide = F.relu(measurements['support_slide']/speed_limit-1).square()
    slide = torch.where(support & available, slide, 0)
    coverage = F.relu(base['support_fraction'] - stance.mean((1,2)) - .03)
    penetration = F.relu(floor[:,None,None] - .015 - feet[...,1])
    hf = F.relu(measurements['articulation_hf']/base['articulation_hf'].clamp_min(1e-6)-1.04)
    root_hf = F.relu(measurements['root_hf']/base['root_hf'].clamp_min(1e-6)-1.04)
    activity = measurements['activity']/base['activity'].clamp_min(1e-7)
    spread = measurements['slow_spread']/base['slow_spread'].clamp_min(1e-7)
    stable = F.relu(.91-activity).square()+F.relu(activity-1.20).square()+F.relu(.93-spread).square()
    physical = (1.0*slide + 1.4*tail + .8*hf.square() + .6*root_hf.square()
                + 6*stable + 10*coverage.square() + 10*penetration.square().mean((1,2))).mean()
    return physical, slide.detach().mean(), hf.detach().mean()


def train(args):
    with accelerator_lock():
        fit(args)


def fit(args):
    stage = args.stage.resolve()
    lock = read(stage/'LOCK.json')
    for pin in lock['pins'].values():
        if sha(pin['path'])!=pin['sha256']:
            raise ValueError(f"Pin changed: {pin['path']}")
    rows, captures = sources(lock['pins'])
    initial = lock['pins']['previous_weights']['path']
    model, trace = load_song_only(initial,device='cuda')
    model.train()
    torch.set_num_threads(3)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    imp = np.load(lock['pins']['audio_store']['path'],mmap_mode='r')
    records = []
    offset = 0
    values = (model.audio_mean.cpu().numpy(),model.audio_scale.cpu().numpy())
    for row in rows:
        rec=captures[row['id']]
        with np.load(verified(row,'path','sha256'),allow_pickle=False) as z:
            actor=z['features'].astype(np.float32)
        reference=np.load(verified(rec,'native_path','native_sha256'),mmap_mode='r')
        frames=row['frames']
        audio=imp[offset:offset+frames]
        if len(audio)!=len(actor) or actor.shape!=reference.shape:
            raise ValueError(f"Invalid staged training source: {row['id']}")
        records.append((audio,actor,reference,local_context_signal(audio,*values)))
        offset += frames
    assert offset==len(imp)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    parameters = model.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=.00025,weight_decay=.002)
    steps = 1 if args.smoke else 900
    order = np.concatenate([rng.permutation(len(records)) for _ in range((steps*6)//len(records)+1)])
    start=time.monotonic()
    hits=set()
    full=0
    with (out/'TRAIN.jsonl').open('x') as log:
        for i in range(steps):
            whole=i%30==0
            large=i%12==0
            batch,frames=(1,None) if whole else (3,960) if large else (6,360)
            ids=order[i*6:i*6+batch]
            length=min(len(records[j][0]) for j in ids) if whole else min(
                frames, *(len(records[j][0])//3*3 for j in ids))
            full+=int(whole)
            hits.update(map(int,ids))
            samples=[];context=[]
            for j in ids:
                *track, song=records[j]
                anchor=0 if whole else 3*rng.integers((len(track[0])-length)//3+1)
                samples.append([a[anchor:anchor+length] for a in track])
                context.append(song)
            audio, target, reference = (torch.from_numpy(np.stack([v[k] for v in samples])).cuda()
                                        for k in range(3))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(audio,torch.from_numpy(np.stack(context)).cuda())
            target_loss,_,_=loss_terms(p,target,model.motion_center,model.motion_scale)
            safety,slide,hf=physical_loss(p,reference)
            loss=target_loss + 5*safety
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid continuation loss at {i}")
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr']=.00025*(.20+.80*(1-(i+1)/steps))
            if i%60==0 or i+1==steps:
                stats=dict(step=i+1,loss=float(loss.detach()),supervised=float(target_loss.detach()),
                           slide=float(slide),hf=float(hf),grad=float(grad),frames=length,
                           elapsed_s=time.monotonic()-start)
                import json
                log.write(json.dumps(stats,allow_nan=False)+'\n');log.flush()
                print(stats,flush=True)
    training={**trace,'updates':1800+steps,'continuation_updates':steps,'full_song_updates':full,
              'n_compositions':len(hits),'parent_checkpoint_sha256':sha(initial),
              'protocol_sha256':lock['pins']['protocol']['sha256'],'lock_sha256':sha(stage/'LOCK.json'),
              'elapsed_s':time.monotonic()-start,'engineering_only':args.smoke}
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
    parser.add_argument('--smoke',action='store_true')
    train(parser.parse_args())
