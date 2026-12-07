"""Frozen V9 observation study of coarse dance properties on source-clock windows."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lightsem.dance.baseline import sha, checked_asset
from lightsem.eval.phrase_gesture_targets import NAMES, phrase_targets, integral, time_grid
from scripts.motion.fit_native_beat_actor import init_actor, validate_manifest
from scripts.motion.select_native_covariance import write

ROOT=Path('/root/lightsem/runs/20261127_motion_repair')
PROTOCOL=ROOT/'PROTOCOL_V9_PHRASE.json'
PROTOCOL_HASH='5c92363a739b457da0e9ff99d14628c4b2dce685d48327f5be5d329b7ab74d65'
CORPUS=ROOT/'v8_actor_corpus/MANIFEST.json'
CORPUS_HASH='7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378'
WIDTHS=(4,2,8)
SIMPLE_DIM=5 # true tempo, global dB, local level, local spread and half-window dB contrast


def db(power):
    return 10*np.log10(np.maximum(power,1e-12))


def music_table(z,rms,start,end,width,bpm,energy):
    first,edges=time_grid(start,end,width); n=len(edges)-1
    if n<1:
        return np.empty((0,z.shape[1]*3+SIMPLE_DIM),'f')
    mid=(edges[:-1]+edges[1:])*.5
    integ=integral(start,end,z,edges)
    half=integral(start,end,z,mid)
    mean=np.diff(integ,axis=0)/width
    spread=np.sqrt(np.maximum(np.diff(integral(start,end,z*z,edges),axis=0)/width-mean*mean,0))
    contrast=(integ[1:]+integ[:-1]-2*half)/(width/2)
    # Simple temporal controls reflect only the amplitude of the waveform.
    power=rms.astype(float)**2; power_cum=integral(start,end,power,edges)
    half_cum=integral(start,end,power,mid)
    p1=(half_cum-power_cum[:-1])/(width/2); p2=(power_cum[1:]-half_cum)/(width/2)
    local_db=db(power)
    sd_db=np.sqrt(np.maximum(np.diff(integral(start,end,local_db**2,edges))/width
                   -(np.diff(integral(start,end,local_db,edges))/width)**2,0))
    simple=np.column_stack([np.full(n,np.log(bpm)),np.full(n,energy),db((p1+p2)/2),sd_db,db(p2)-db(p1)])
    return np.column_stack((mean,spread,contrast,simple)).astype('f')


def prepare(rows,p):
    tables={w:[] for w in WIDTHS}
    for r in rows:
        source=checked_asset({'path':r['timeline'],'sha256':r['timeline_sha256']})
        with np.load(source,allow_pickle=False) as timeline:
            full_rms=timeline['mixture'][:,0].astype(float)
            all_beats=timeline['beats']
        if not np.isfinite(full_rms).all() or (full_rms<0).any() or len(all_beats)<2:
            raise ValueError('Invalid full-song measured features')
        energy=float(db(np.mean(full_rms**2)))
        bpm=float(60/np.median(np.diff(all_beats)))
        with np.load(checked_asset({'path':r['path'],'sha256':r['sha256']}),allow_pickle=False) as d:
            if not np.array_equal(d['beats'],all_beats):
                raise ValueError('Full-source BeatThis timing differs from actor table')
            start,end=d['start'],d['end']
            audio=d['audio'].astype('f')
            compact=np.clip((audio-p['source_mean'])/p['source_std'],-12,12)
            compact=np.concatenate((compact[:,:92],compact[:,92:1116]@p['muq_projection'],compact[:,1116:]),axis=1)
            for width in WIDTHS:
                obs=phrase_targets(start,end,d['target'],d['valid'],d['coverage'],width)
                x=music_table(compact,audio[:,1132],start,end,width,bpm,energy)
                if len(obs['target'])!=len(x):
                    raise ValueError('Mismatched motion and audio clocks')
                tables[width].append({'key':r['key'],'domain':r['domain'],'partition':r['partition'],'group':r['group'],
                                      'bpm':bpm,'energy':energy,'first_window':obs['first_window'],'width_s':width,
                                      'target':obs['target'],'valid':obs['valid'],'inputs':x,'coverage':obs['coverage']})
    return tables


def weights(rows,masks):
    eligible=defaultdict(Counter)
    for r,m in zip(rows,masks,strict=True):
        if m.any(): eligible[r['domain']][r['group']]+=1
    chunks=[]
    for r,m in zip(rows,masks,strict=True):
        if m.any():
            pool=eligible[r['domain']]
            chunks.append(m.astype(float)/(len(eligible)*len(pool)*pool[r['group']]*m.sum()))
        else:
            chunks.append(np.zeros(len(m)))
    return np.concatenate(chunks)


def make_history(row,mu,sd):
    observed=row['valid']
    actual=np.clip((row['target']-mu)/sd,-6,6)
    y=np.column_stack([np.where(observed,actual,0.),observed])
    past=np.zeros_like(y)
    past[1:]=y[:-1]
    return np.column_stack((past,np.full(len(y),np.log(row['bpm'])))).astype('f')


def train(rows):
    y=np.concatenate([r['target'] for r in rows])
    mu=[];sd=[]
    for k in range(len(NAMES)):
        w=weights(rows,[r['valid'][:,k] for r in rows]); m=np.sum(w*y[:,k])
        mu.append(m);sd.append(max(float(np.sqrt(np.sum(w*(y[:,k]-m)**2))),1e-4))
    mu=np.asarray(mu);sd=np.asarray(sd)
    X=np.concatenate([r['inputs'] for r in rows])
    H=np.concatenate([make_history(r,mu,sd) for r in rows])
    d=X.shape[1]
    Z=np.column_stack([X,H]).astype(float)
    all_w=weights(rows,[np.ones(len(r['inputs']),bool) for r in rows])
    cm=all_w@Z
    cs=np.sqrt(np.maximum(all_w@((Z-cm)**2),0.)).clip(1e-4)
    Z=np.clip((Z-cm)/cs,-6,6)
    cols={'audio':np.arange(d),'simple':np.arange(d-SIMPLE_DIM,d),
          'history':np.arange(d,d+H.shape[1]),'full':np.arange(d+H.shape[1])}
    p={'history_mean':mu,'history_scale':sd,'center':cm,'scale':cs}
    for role,idx in cols.items():
        p[role+'_idx']=idx
        p[role+'_weight']=np.zeros((len(idx),len(NAMES)))
        p[role+'_intercept']=np.zeros(len(NAMES))
    for k in range(len(NAMES)):
        w=weights(rows,[r['valid'][:,k] for r in rows])
        if w.sum()<.99:
            raise ValueError('No usable training target: '+NAMES[k])
        zm=w@Z;ym=w@y[:,k]
        cov=(Z.T@(w[:,None]*Z))-np.outer(zm,zm)
        xy=Z.T@(w*(y[:,k]-ym))
        for role,idx in cols.items():
            g=cov[np.ix_(idx,idx)].copy()
            g.flat[::len(g)+1]+=.5
            beta=np.linalg.solve(g,xy[idx])
            p[role+'_weight'][:,k]=beta
            p[role+'_intercept'][k]=ym-zm[idx]@beta
    # Donor distances depend on TRAIN composition identities with equal domain,
    # then canonical group, then recording mass; number of windows is irrelevant.
    tempos=np.array([[np.log(r['bpm']),r['energy']] for r in rows])
    w=weights(rows,[np.ones(1,bool) for _ in rows])
    tm=w@tempos
    p['donor_scale']=np.sqrt(w@(tempos-tm)**2).clip(1e-6)
    return p


def predict(p,role,values):
    idx=p[role+'_idx']
    # values columns already match this role's input partition.
    x=np.clip((values-p['center'][idx])/p['scale'][idx],-6,6)
    return x@p[role+'_weight']+p[role+'_intercept']


def evaluate(rows,p):
    from lightsem.eval.phrase_gesture_controls import evaluate as ev
    working=[]
    for r in rows:
        x=r['inputs']; h=make_history(r,p['history_mean'],p['history_scale'])
        working.append({**r,'history':h,'pred':predict(p,'audio',x),
                        'simple_pred':predict(p,'simple',x[:,-SIMPLE_DIM:])})
    def ph(h): return predict(p,'history',h)
    def pf(x,h): return predict(p,'full',np.column_stack((x,h)))
    return ev(working,NAMES,ph,pf,p['donor_scale'])


def descriptive(rows):
    result={}
    for d in ('fd','jd'):
        for s in ('train','val'):
            select=[r for r in rows if r['domain']==d and r['partition']==s]
            valid=np.concatenate([r['valid'] for r in select])
            y=np.concatenate([r['target'] for r in select])
            result[d+'_'+s]={'records':len(select),'groups':len({r['group'] for r in select}),
                   'windows':len(y),'targets':{name:{'valid_fraction':float(valid[:,k].mean()),
                   'valid_windows':int(valid[:,k].sum()),'zero_fraction_on_valid':float((y[valid[:,k],k]==0).mean())
                     if valid[:,k].any() else None,
                   'q10_q50_q90':np.percentile(y[valid[:,k],k],[10,50,90]).tolist() if valid[:,k].any() else []}
                     for k,name in enumerate(NAMES)}}
    return result


def run(args):
    if sha(PROTOCOL)!=PROTOCOL_HASH or sha(CORPUS)!=CORPUS_HASH:
        raise ValueError('Frozen V9 protocol/corpus pins differ')
    corpus=json.loads(CORPUS.read_text())
    if validate_manifest(corpus['entries'])!={'fd':{'train':109,'val':31},'jd':{'train':124,'val':23}}:
        raise ValueError('V8 group split drift')
    head,muq_pin=init_actor()
    domain_tables=prepare(corpus['entries'],head.arrays)
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    result={'protocol':str(PROTOCOL),'protocol_sha256':PROTOCOL_HASH,'corpus':str(CORPUS),'corpus_sha256':CORPUS_HASH,
            'seed':0,'ridge':.5,'PCA32_checkpoint_sha256':muq_pin,'code_sha256':sha(__file__),
            'target_source_sha256':sha(Path(__file__).resolve().parents[2]/'lightsem/eval/phrase_gesture_targets.py'),
            'controls_source_sha256':sha(Path(__file__).resolve().parents[2]/'lightsem/eval/phrase_gesture_controls.py'),
            'target_order':list(NAMES),'sizes_s':list(WIDTHS),'widths':{},'cross_domain_4s':{},
            'target_definition':'Four-quarter piecewise-constant actor observations integrated on complete waveform-time windows. '
            'Overall log RMS and upper/lower log ratio use simultaneous fully observed quarter-beat RMS observations; '
            'quiet fractions use each observed duration below 0.10 torso lengths per second. Limb axis and bilateral '
            'coordination use squared or correlated quarter-mean signed displacement rates, not instantaneous squared speed. '
            'Outward points to the respective anatomical side. Missing/degenerate ratios/correlations are masked; '
            'each window target requires >=70% valid native-clock physical duration. All windows stay on original timeline.'}
    for w in WIDTHS:
        rows=domain_tables[w]
        train_rows=[r for r in rows if r['partition']=='train'];dev=[r for r in rows if r['partition']=='val']
        mdl=train(train_rows); report=evaluate(dev,mdl)
        model_file=args.out/f'phrase_head_{w}s.npz'
        with model_file.open('xb') as f:
            np.savez_compressed(f,target_names=np.array(NAMES),**mdl)
        # Keep per-group paired data once for the primary study. Auxiliary widths
        # retain the aggregate diagnostics, group counts and confidence intervals.
        if w!=4:
            report={k:v for k,v in report.items() if k not in ('groups','records')}
        result['widths'][str(w)]={'model':str(model_file),'model_sha256':sha(model_file),
                                  'targets':descriptive(rows),'evaluation':report}
        print(f'Completed mixed-domain {w}s',flush=True)
        if w==4:
            for d,test_domain in [('fd','jd'),('jd','fd')]:
                model=train([r for r in train_rows if r['domain']==d])
                cross=evaluate([r for r in dev if r['domain']==test_domain],model)
                result['cross_domain_4s'][d+'_to_'+test_domain]={k:v for k,v in cross.items() if k not in ('groups','records')}
            print('Completed both 4s cross-domain transfers',flush=True)
    write(args.out/'REPORT.json',result)
    print('Completed',args.out/'REPORT.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'v9_phrase')
    p.add_argument('--threads',type=int,default=6)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
