"""Refine articulation with a paired raw single-joint peak loss."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.dance.song_only import load_song_only
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.motion.refine_song_only import physical_loss
from scripts.motion.train_song_only import local_context_signal, loss_terms, read, write
from scripts.motion.train_song_only_gestures import kinetic_terms, load_training


def peak_loss(prediction, reference):
    candidate=joints_from_features(prediction.float())
    with torch.no_grad():
        reference=joints_from_features(reference.float())
    terms=[]
    for a,b in ((candidate,reference),
                (candidate-candidate[:,:,:1],reference-reference[:,:,:1])):
        for order,limit in enumerate((1.3,1.8,1.8)):
            a,b=torch.diff(a,dim=1)*30,torch.diff(b,dim=1)*30
            speed=a.norm(dim=-1).flatten(1)
            baseline_speed=b.norm(dim=-1).flatten(1)
            ratio=speed.amax(1)/baseline_speed.amax(1).clamp_min(1e-8)
            terms.append(F.relu(ratio/limit-1).square().mean())
            if order == 0:
                count=max(round(speed.shape[1]*.001),1)
                top=speed.topk(count,dim=1).values.mean(1)
                base=baseline_speed.topk(count,dim=1).values.mean(1).clamp_min(1e-8)
                terms.append(F.relu(top/(base*1.18)-1).square().mean())
    return torch.stack(terms).sum()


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
    ctx=np.stack([local_context_signal(rec[0],*values) for rec in records])
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    steps=2 if args.smoke else settings['steps']
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=.002)
    order=np.concatenate([rng.permutation(len(records)) for _ in range((steps*6)//len(records)+1)])
    schedule=hashlib.sha256()
    start=time.monotonic()
    largest,whole=0,0
    hits=set()
    with (out/'TRAIN.jsonl').open('x') as log:
        for i in range(steps):
            batch,frames=(1,None) if i%10==0 else (3,960) if i%12==0 else (6,360)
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
            x,t,b=(torch.from_numpy(np.stack([v[k] for v in samples])).cuda() for k in range(3))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=model(x,torch.from_numpy(ctx[ids]).cuda())
            supervised,_,_=loss_terms(p,t,model.motion_center,model.motion_scale)
            safety,_,_=physical_loss(p,b)
            local,magnitude,continuity=kinetic_terms(p,t)
            peaks=peak_loss(p,b)
            loss=supervised+5*safety+1.6*local+1.4*magnitude+.65*continuity+4.0*peaks
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at {i}')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr']=settings['lr']*(.20+.80*(1-(i+1)/steps))
            if i%40==0 or i+1==steps:
                stats=dict(step=i+1,loss=float(loss.detach()),supervised=float(supervised.detach()),
                           peaks=float(peaks.detach()),grad=float(grad),frames=length,elapsed_s=time.monotonic()-start)
                log.write(json.dumps(stats,allow_nan=False)+'\n');log.flush()
                print(stats,flush=True)
    training={**trace,'updates':settings['initial_updates']+steps,'continuation_updates':steps,
              'arm':'gestures_peaks','full_song_updates':whole,'schedule_sha256':schedule.hexdigest(),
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
    parser.add_argument('--smoke',action='store_true')
    with accelerator_lock():
        fit(parser.parse_args())
