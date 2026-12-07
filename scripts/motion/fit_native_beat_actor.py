"""Fit a group-balanced actor head on true beat bins; evaluate on head-held-out music."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from lightsem.dance.baseline import checked_asset, sha
from lightsem.experiments.native_dynamics.beat_actor import BeatActor, SCOPES, TARGETS
from scripts.motion.select_native_covariance import write


ROOT=Path('/root/lightsem/runs/20261127_motion_repair')
PROTOCOL=ROOT/'PROTOCOL_V8_ACTOR.json'
PIN='c77dbf0f82001f9bf125a7b5117dc9b28eff7995face2f7d736ac68fd669412d'
ROLES=('audio','phase','history','audio_history')


def init_actor():
    fit=json.loads((ROOT/'fit_v1/FIT.json').read_text())
    weight=checked_asset({'path':fit['candidate'],'sha256':fit['candidate_sha256']})
    state=torch.load(weight,map_location='cpu',weights_only=False)
    rng=np.random.default_rng(0)
    def projection(d,k):
        # QR yields stable columns with unit norm. The seed and projection itself are exported.
        return np.linalg.qr(rng.standard_normal((d,k)))[0].astype(np.float32)
    p={'source_mean':np.r_[state['audio_normalizers']['mean'],state['extra_normalizers']['mean'][:1044]].astype('f'),
       'source_std':np.r_[state['audio_normalizers']['std'],state['extra_normalizers']['std'][:1044]].astype('f'),
       'muq_projection':state['model']['articulation_prior.muq_projection'].numpy().astype('f'),
       'context_projection':projection(144,24),'event_projection':projection(144,16),
       'history_projection':projection(40,16),'target_names':np.asarray(TARGETS),'scopes':np.asarray(SCOPES)}
    return BeatActor(p),sha(weight)


def validate_manifest(rows):
    if not rows or len({(r['domain'],r['key']) for r in rows})!=len(rows):
        raise ValueError('Duplicate or empty actor corpus')
    memberships=defaultdict(set)
    for r in rows:
        if r['domain'] not in ('fd','jd') or r['partition'] not in ('train','val') or not r['group']:
            raise ValueError('Unexpected actor domain or partition')
        memberships[r['group']].add(r['partition'])
        for key in ('wav_sha256','audio_sha256','source_waveform_sha256'):
            if r.get(key):
                memberships['audio/'+r[key]].add(r['partition'])
    if any(len(s)!=1 for s in memberships.values()):
        raise ValueError('Canonical group or audio hash crosses training and held-out groups')
    return {d:{s:len({r['group'] for r in rows if r['domain']==d and r['partition']==s})
               for s in ('train','val')} for d in ('fd','jd')}


def record(row,head):
    from lightsem.eval.beat_actor_controls import target_scopes
    path=checked_asset({'path':row['path'],'sha256':row['sha256']})
    with np.load(path,allow_pickle=False) as d:
        y,valid=d['target'].astype('f'),d['valid'].astype(bool)
        phase,bar_phase=d['phase'].astype(int),d['bar_phase'].astype(int)
        if (tuple(d['target_names'].tolist())!=TARGETS or y.shape!=valid.shape or y.shape!=(len(phase),10)
                or not np.isfinite(y[valid]).all() or not np.isfinite(d['time']).all()
                or not np.all(np.diff(d['time'])>0) or (d['end']<=d['start']).any()):
            raise ValueError(f'Invalid actor labels or time: {row["key"]}')
        parts=head.audio_design(d['audio'],phase,bar_phase)
        targets,masks=target_scopes(y,valid,bar_phase)
        return {**row,'phase':phase,'bar_phase':bar_phase,'target':y,'valid':valid,'parts':parts,'beats':d['beats'].copy(),
                'scope_targets':targets,'scope_masks':masks}


def row_weights(records, masks):
    """Equal domain mass, then group, then coach recording, then valid bin."""
    nvalid=[m.sum() for m in masks]
    population=defaultdict(Counter)
    for r,n in zip(records,nvalid,strict=True):
        if n:
            population[r['domain']][r['group']]+=1
    out=[]
    for r,n,mask in zip(records,nvalid,masks,strict=True):
        if n:
            d=population[r['domain']]
            out.append(mask.astype('f')/float(len(population)*len(d)*d[r['group']]*n))
        else:
            out.append(np.zeros(len(mask),np.float32))
    if len(population)!=2:
        raise ValueError('A fitted target lacks training labels in a domain')
    return np.concatenate(out)


def fit(train,head):
    p=head.arrays
    all_targets=np.concatenate([r['target'] for r in train])
    # Causal history predictors receive TRAIN-scaled observed lags, with explicit
    # validity indicators that distinguish unresolved pose channels from true zero.
    hist_center,hist_scale=[],[]
    for k in range(len(TARGETS)):
        w=row_weights(train,[r['valid'][:,k] for r in train])
        vals=np.where(w>0,all_targets[:,k],0.)
        mu=float(np.sum(w*vals,dtype=np.float64))
        hist_center.append(mu)
        hist_scale.append(max(float(np.sqrt(np.sum(w*(vals-mu)**2,dtype=np.float64))),1e-4))
    p['history_mean']=np.asarray(hist_center,np.float32)
    p['history_scale']=np.asarray(hist_scale,np.float32)
    dims=[train[0]['parts'][0].shape[1],16,40,16]
    a,b,c,d=np.cumsum(dims)
    p['idx_audio']=np.arange(b);p['idx_phase']=np.arange(a,b);p['idx_history']=np.arange(a,c);p['idx_audio_history']=np.arange(d)
    X=np.concatenate([head.design(r['parts'],head.history_design(r['target'],r['valid'])) for r in train])
    w=row_weights(train,[np.ones(len(r['target']),bool) for r in train])
    # Float64 reductions, float32 standardized design, float64 normal equations.
    p['design_mean']=np.einsum('i,ij->j',w,X,dtype=np.float64).astype('f')
    X-=p['design_mean']
    p['design_scale']=np.sqrt(np.einsum('i,ij,ij->j',w,X,X,dtype=np.float64)).clip(1e-4).astype('f')
    X/=p['design_scale']
    np.clip(X,-6,6,out=X)
    Y=np.concatenate([r['scope_targets'].transpose(1,0,2) for r in train])
    # Reuse one weighted covariance when targets share exactly the same observed
    # intervals and group masses. Masks for one limb never supervise other limbs.
    groups=defaultdict(list)
    for i in range(len(SCOPES)):
        for j in range(len(TARGETS)):
            w=row_weights(train,[r['scope_masks'][i,:,j] for r in train])
            groups[hashlib.sha256(w.tobytes()).hexdigest()].append((i,j))
    for role in ROLES:
        width=len(p['idx_'+role])
        p[role+'_weight']=np.zeros((3,width,10),np.float32)
        p[role+'_intercept']=np.zeros((3,10),np.float32)
    for n,(key,indices) in enumerate(groups.items(),1):
        i,j=indices[0]
        w=row_weights(train,[r['scope_masks'][i,:,j] for r in train])
        valid=w>0; w=w[valid].astype(np.float64); w/=w.sum()
        # Solve in 4096-row blocks to bound temporary double-precision memory.
        ids=np.flatnonzero(valid)
        xtx=np.zeros((d,d),np.float64)
        xty=np.zeros((d,len(indices)),np.float64); xm=np.zeros(d);ym=np.zeros(len(indices))
        for start in range(0,len(ids),4096):
            idx=ids[start:start+4096]
            weights=w[start:start+len(idx)]
            x=X[idx].astype(np.float64)
            ys=np.column_stack([Y[idx,s,k] for s,k in indices]).astype(np.float64)
            if not np.isfinite(ys).all():
                raise ValueError('Nonfinite admitted target reached fitting')
            wx=x*weights[:,None]
            xm+=wx.sum(0);ym+=weights@ys
            xtx+=x.T@wx;xty+=wx.T@ys
        gram=xtx-np.outer(xm,xm); cov=xty-np.outer(xm,ym)
        for role in ROLES:
            ci=p['idx_'+role]
            g=gram[np.ix_(ci,ci)].copy()
            g.flat[::len(g)+1]+=.5
            beta=np.linalg.solve(g,cov[ci])
            bias=ym-xm[ci]@beta
            for k,(s,t) in enumerate(indices):
                p[role+'_weight'][s,:,t]=beta[:,k]
                p[role+'_intercept'][s,t]=bias[k]
        if n==len(groups) or n%4==0:
            print(f'Masked ridge {n}/{len(groups)} mask patterns',flush=True)
    return {'admitted_quarters':len(X),'mask_patterns':len(groups),'ridge':.5,'roles':list(ROLES),
            'design_columns':len(p['idx_audio_history']),'domains':'equal FD/JD mass then canonical group/recording/valid bin'}


def score(rows,head):
    from lightsem.eval.beat_actor_controls import evaluate
    dev=[record(r,head) for r in rows]
    for r in dev:
        hist=head.history_design(r['target'],r['valid'])
        design=head.design(r['parts'],hist)
        r['history']=hist
        r['pred']=head._prediction(design,'audio')
        r['phase_pred']=head._prediction(design,'phase')
    def history_counterfactual(row,donor,shift_quarters,common_n):
        own=row['parts'];n=common_n;end=len(own[0])//16*16
        history=row['history'][:n]
        factual=tuple(x[:n] for x in own)
        same_phase=own[1][:n]
        shifted=(np.roll(own[0][:end],shift_quarters,axis=0)[:n],same_phase,np.roll(own[2][:end],shift_quarters,axis=0)[:n])
        wrong=(donor['parts'][0][:n],same_phase,donor['parts'][2][:n])
        full=head.design(factual,history)
        return (head._prediction(full,'history'),head._prediction(full,'audio_history'),
                head._prediction(head.design(shifted,history),'audio_history'),
                head._prediction(head.design(wrong,history),'audio_history'))
    return evaluate(dev,history_counterfactual=history_counterfactual)


def run(args):
    if sha(PROTOCOL)!=PIN:
        raise ValueError('V8 gate changed before fitting')
    path=args.manifest.resolve(); corpus=json.loads(path.read_text())
    rows=corpus['entries']
    counts=validate_manifest(rows)
    if (corpus.get('test_access') is not False or tuple(corpus['target_names'])!=TARGETS
            or corpus['group_counts']!={f'{d}_{s}':n for d,v in counts.items() for s,n in v.items()}
            or counts['fd']!={'train':109,'val':31}
            or not (1<counts['jd']['train']<=125 and 1<counts['jd']['val']<=23)):
        raise ValueError('Actor table schema, split disclosure or predeclared population mismatch')
    for item in corpus['inputs'].values():
        checked_asset(item)
    head,source_pin=init_actor()
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    print('Admitted canonical groups',json.dumps(counts),flush=True)
    train=[record(r,head) for r in rows if r['partition']=='train']
    details=fit(train,head)
    del train; gc.collect()
    actor_path=args.out/'actor.npz'
    with actor_path.open('xb') as f:
        np.savez_compressed(f,**head.arrays)
    persisted=BeatActor.load(actor_path)
    del head
    print('TRAIN-only fit written; scoring serialized head on held-out groups',flush=True)
    result=score([r for r in rows if r['partition']=='val'],persisted)
    out={'protocol':str(PROTOCOL.resolve()),'protocol_sha256':PIN,'actor':str(actor_path),'actor_sha256':sha(actor_path),
         'code_sha256':sha(__file__),'interface_sha256':sha(Path(__file__).resolve().parents[2]/'lightsem/experiments/native_dynamics/beat_actor.py'),
         'controls_sha256':sha(Path(__file__).resolve().parents[2]/'lightsem/eval/beat_actor_controls.py'),
         'manifest':str(path),'manifest_sha256':sha(path),'v1_muq_projection_checkpoint_sha256':source_pin,
         'fit_seed':0,'group_counts':counts,'fit':details,'heldout':result}
    write(args.out/'REPORT.json',out)
    print('Completed',args.out/'REPORT.json',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=ROOT/'v8_actor_corpus/MANIFEST.json')
    ap.add_argument('--out',type=Path,default=ROOT/'v8_actor_fit')
    ap.add_argument('--threads',type=int,default=6)
    args=ap.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
