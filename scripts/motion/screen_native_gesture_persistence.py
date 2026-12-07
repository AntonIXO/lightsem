"""V10 group-held-out observation study of native 100-ms velocity persistence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lightsem.dance.baseline import checked_asset, sha
from scripts.motion.fit_native_beat_actor import init_actor, validate_manifest
from scripts.motion.select_native_covariance import write
from scripts.motion.screen_native_phrase_gestures import CORPUS, CORPUS_HASH, ROOT, weights, db

PROTOCOL=ROOT/'PROTOCOL_V10_TRANSITIONS.json'
PIN='2a271ae8086a3f269818b743709615574a4d5a99fbb7187b23b21ac7a421c6b0'
MOTION=ROOT/'v10_actor_corpus/MANIFEST.json'
MOTION_PIN='3e0c5704e8d7ab894a7364f0e91820188b1603bcb9cc1d626743aa0f995399b8'
SIZES=(4,8)


def bound(path,digest):
    return checked_asset({'path':str(path),'sha256':digest})


def clocks(time,hz):
    return np.allclose(time,np.arange(len(time))/hz,atol=1e-5,rtol=0)


def music(source,p):
    """Same 30-Hz measured descriptors for targets and all acoustic-only donors."""
    with np.load(bound(source['base'],source['base_sha256']),allow_pickle=False) as b:
        if source['domain']=='fd':
            base=b['x']
        else:
            base=b['x30']
            if not clocks(b['time30'],30):raise ValueError('JD Base92 clock drift')
    timeline=bound(source['timeline'],source['timeline_sha256'])
    meta=json.loads(bound(timeline.with_suffix('.json'),source['timeline_metadata_sha256']).read_text())
    if (meta['npz_sha256']!=source['timeline_sha256'] or meta['metadata']['input_sha256']!=source['wav_sha256']
            or meta['metadata'].get('intervention') is not None
            or meta['metadata']['base92']['original_waveform_sha256']!=source['wav_sha256']
            or meta['metadata']['muq']['layer']!=9):
        raise ValueError('Unpaired or invalid source identity')
    with np.load(timeline,allow_pickle=False) as d:
        t=d['time'];mt=d['muq_time'];muq=d['muq'].astype('f');beats=d['beats']
        mixture=d['mixture']; sources=d['sources']
    if not clocks(t,30) or np.any(np.diff(mt)<=0) or mt[0]>.04 or abs(mt[-1]-t[-1])>.1:
        raise ValueError('Authentic native/MuQ clock missing')
    n=min(len(base),len(t))
    if (base.shape[1]!=92 or muq.shape!=(len(mt),1024) or mixture.shape!=(len(t),4)
            or sources.shape!=(len(t),4,4) or len(beats)<2):
        raise ValueError('Invalid paired full-song feature shape')
    mean=p['source_mean'];s=p['source_std']
    # Project at the real embedding timestamps. Then interpolate the frozen
    # signed 32 coordinates on native time. Only the audio descriptors are interpolated.
    ma=np.clip((muq-mean[92:1116])/s[92:1116],-12,12)@p['muq_projection']
    proj=np.column_stack([np.interp(t[:n],mt,ma[:,j]) for j in range(ma.shape[1])]).astype('f')
    physical=np.column_stack((sources[:n].reshape(n,16),mixture[:n]))
    x=np.column_stack((np.clip((base[:n]-mean[:92])/s[:92],-12,12),proj,
                       np.clip((physical-mean[1116:])/s[1116:],-12,12)))
    if not np.isfinite(x).all() or not np.isfinite(mixture).all() or np.min(mixture[:,0])<0:
        raise ValueError('Nonfinite or negative physical source features')
    bpm=float(60/np.median(np.diff(beats)))
    e=float(db(np.square(mixture[:,0].astype(float)).mean()))
    return x,mixture[:n,0],bpm,e,np.asarray(beats)


def window_audio(x,rms,bpm,energy,width):
    size=width*30;n=len(x)//size;frames=n*size
    blocks=x[:frames].reshape(n,size,x.shape[1])
    power=rms[:frames].astype(float).reshape(n,size)**2
    first,second=np.split(power,2,axis=1)
    simple=np.column_stack([np.full(n,np.log(bpm)),np.full(n,energy),db(power.mean(1)),
                            db(power).std(1),db(second.mean(1))-db(first.mean(1))])
    return np.column_stack([blocks.mean(1),blocks.std(1),
                 blocks[:,size//2:].mean(1)-blocks[:,:size//2].mean(1),simple]).astype('f')


def prepare():
    bound(CORPUS,CORPUS_HASH);bound(MOTION,MOTION_PIN)
    corpus=json.loads(CORPUS.read_text());motion=json.loads(MOTION.read_text())
    if validate_manifest(corpus['entries'])!=validate_manifest(motion['entries']) or motion['source_manifest_sha256']!=CORPUS_HASH:
        raise ValueError('Frozen observed body and feature populations differ')
    targets=motion['target_names']+[f'{e}/{m}' for e in motion['effector_names'] for m in motion['effector_target_names']]
    ref={(r['domain'],r['key']):r for r in corpus['entries']}
    if set(ref)!={(r['domain'],r['key']) for r in motion['entries']}:
        raise ValueError('Missing or duplicated observed-record rows')
    head,pca_sha=init_actor(); tables={w:[] for w in SIZES}
    for r in motion['entries']:
        key=(r['domain'],r['key']);src=ref[key]
        for field in ('group','partition','wav_sha256','pose_sha256','timeline_sha256'):
            if src[field]!=r[field]:raise ValueError('V10 source drift: '+str(key)+' '+field)
        x,rms,bpm,e,beats=music(src,head.arrays)
        with np.load(bound(r['path'],r['sha256']),allow_pickle=False) as d:
            if not np.array_equal(d['beats'],beats):raise ValueError('Beat grid drift')
            for w in SIZES:
                inputs=window_audio(x,rms,bpm,e,w)
                times=d[f'time{w}'];first=int(d[f'first_window{w}'])
                if not np.allclose(times,(first+np.arange(len(times)))*w,atol=1e-6,rtol=0) or first<0:
                    raise ValueError('Raw persistence window origins drifted')
                n=min(len(times),len(inputs)-first)
                if n<0:
                    raise ValueError('Missing acoustic coverage at start of raw record')
                all_y=np.column_stack([d[f'target{w}'],d[f'effector{w}'].reshape(len(times),-1)])[:n]
                all_v=np.column_stack([d[f'valid{w}'],d[f'effector_valid{w}'].reshape(len(times),-1)])[:n].astype(bool)
                if all_y.shape!=(n,len(targets)) or not np.isfinite(all_y[all_v]).all():
                    raise ValueError('Invalid raw persistence labels')
                all_y=np.where(all_v,all_y,0.)
                tables[w].append({'key':r['key'],'group':r['group'],'domain':r['domain'],'partition':r['partition'],
                   'wav_sha256':r['wav_sha256'],'bpm':bpm,'energy':e,'first_window':first,
                   'width_s':w,'inputs':inputs[first:first+n],'donor_inputs':inputs,'target':all_y.astype(float),
                   'valid':all_v,'raw_windows':len(times),'paired_windows':n})
    return tables,targets,pca_sha


def center(rows,x):
    w=weights(rows,[np.ones(len(r['target']),bool) for r in rows])
    mu=w@x;sd=np.sqrt(w@((x-mu)**2)).clip(1e-4)
    return mu,sd


def masked_fit(rows,design,valid,y):
    """Masked, group-balanced ridge, preserving each target's TRAIN population."""
    x=np.concatenate(design).astype(float);Y=np.concatenate(y).astype(float)
    cm,cs=center(rows,x);x=np.clip((x-cm)/cs,-6,6)
    beta=np.zeros((x.shape[1],Y.shape[1]));intercept=np.zeros(Y.shape[1])
    # One solve for targets with exactly the same weighting/manifold.
    sets=defaultdict(list)
    for k in range(Y.shape[1]):
        w=weights(rows,[v[:,k] for v in valid])
        if w.sum()<.99: raise ValueError(f'Missing TRAIN labels for target {k}')
        sets[hashlib.sha256(w.tobytes()).hexdigest()].append(k)
    for ks in sets.values():
        w=weights(rows,[v[:,ks[0]] for v in valid]);xm=w@x;ym=w@Y[:,ks]
        gram=x.T@(x*w[:,None])-np.outer(xm,xm)
        gram.flat[::len(gram)+1]+=.5
        xy=x.T@(w[:,None]*(Y[:,ks]-ym))
        b=np.linalg.solve(gram,xy);beta[:,ks]=b;intercept[ks]=ym-xm@b
    return cm,cs,beta,intercept


def infer(m,x):
    mu,sd,weight,bias=m
    return (np.clip((x-mu)/sd,-6,6)@weight+bias) if len(x) else np.empty((0,weight.shape[1]))


def histories(rows):
    K=rows[0]['target'].shape[1]; y=np.concatenate([r['target'] for r in rows])
    mu=np.zeros(K);sd=np.zeros(K)
    for k in range(K):
        w=weights(rows,[r['valid'][:,k] for r in rows]);mu[k]=w@y[:,k];sd[k]=max(np.sqrt(w@(y[:,k]-mu[k])**2),1e-4)
    return mu,sd


def H(r,stats):
    mu,sd=stats;v=r['valid']
    prev=np.column_stack((np.where(v,np.clip((r['target']-mu)/sd,-6,6),0),v))
    h=np.zeros_like(prev);h[1:]=prev[:-1]
    return np.column_stack((h,np.full(len(h),np.log(r['bpm']))))


def fit(rows):
    Y=[r['target'] for r in rows];V=[r['valid'] for r in rows];X=[r['inputs'] for r in rows]
    stats=histories(rows);hist=[H(r,stats) for r in rows]
    sets={'audio':X,'local_energy':[x[:,-5:] for x in X],'minimal':[x[:,-5:-3] for x in X],
          'history':hist,'audio_history':[np.column_stack((x,h)) for x,h in zip(X,hist,strict=True)]}
    models={k:masked_fit(rows,ds,V,Y) for k,ds in sets.items()}
    # Estimate the persistence transfer on out-of-fold predicted acoustic effort,
    # never on the predictions of a model that saw that recording's pose.
    folds=np.array([int(hashlib.sha256(r['group'].encode()).hexdigest()[:16],16)%5 for r in rows])
    predicted=[None]*len(rows)
    for fold in range(5):
        idx=np.flatnonzero(folds!=fold)
        m=masked_fit([rows[k] for k in idx],[X[k] for k in idx],[V[k][:,:3] for k in idx],[Y[k][:,:3] for k in idx])
        for k in np.flatnonzero(folds==fold):
            predicted[k]=infer(m,X[k])
    models['strength_proxy']=masked_fit(rows,predicted,V,Y)
    # Diagnostic for information genuinely present in already-observed regional
    # effort; its evaluation explicitly uses measured strength, never the audio path.
    oracle_valid=[v & v[:,:3].all(axis=1)[:,None] for v in V]
    models['strength_oracle']=masked_fit(rows,[y[:,:3] for y in Y],oracle_valid,Y)
    seq=np.array([[np.log(r['bpm']),r['energy']] for r in rows])
    mass=weights(rows,[np.ones(1,bool) for _ in rows]);mean=mass@seq
    donor_scale=np.sqrt(mass@(seq-mean)**2).clip(1e-6)
    return models,stats,donor_scale


def score(evaluation,train_rows,models,stats,scale,targets):
    from lightsem.eval.gesture_persistence_controls import evaluate
    rows=[]
    for r in evaluation:
        oracle=infer(models['strength_oracle'],r['target'][:,:3])
        oracle[~r['valid'][:,:3].all(1)]=np.nan
        rows.append({**r,'history':H(r,stats),'oracle_strength_pred':oracle})
    # The donors never expose pose, target, validity, or observation history.
    donors=[{k:r[k] for k in ('key','group','domain','partition','wav_sha256','bpm','energy')} |
             {'first_window':0,'inputs':r['donor_inputs']} for r in train_rows]
    def pure(mode,x):
        if mode=='local_energy':return infer(models[mode],x[:,-5:])
        if mode=='minimal':return infer(models[mode],x[:,-5:-3])
        if mode=='strength_proxy':return infer(models[mode],infer(models['audio'],x)[:,:3])
        if mode!='audio':raise KeyError(mode)
        return infer(models['audio'],x)
    def hist(h):return infer(models['history'],h)
    def both(x,h):return infer(models['audio_history'],np.column_stack((x,h)))
    return evaluate(rows,donors,targets,pure,hist,both,scale)


def oracle_summary(rows,m):
    """How measured effort predicts *measured* persistence, on real valid windows."""
    info={}
    for domain in sorted({r['domain'] for r in rows}):
        groups=defaultdict(list)
        for r in rows:
            if r['domain']!=domain:continue
            y,v=r['target'],r['valid']; valid=v[:,:3].all(1)
            pred=infer(m,y[:,:3])
            scores=[]
            for k in (3,6):
                good=valid & v[:,k]
                if good.sum()<10 or min(np.std(pred[good,k]),np.std(y[good,k]))<1e-10:
                    scores.append(np.nan)
                else:
                    scores.append(np.corrcoef(pred[good,k],y[good,k])[0,1])
            groups[r['group']].append(scores)
        a=np.array([[np.mean(x) if len(x) else np.nan for x in
                     [np.asarray(rows)[:,k][np.isfinite(np.asarray(rows)[:,k])] for k in range(2)]] for rows in groups.values()])
        info[domain]={key:{'median_r':float(np.nanmedian(a[:,k])) if np.isfinite(a[:,k]).any() else None,
                           'groups':int(np.isfinite(a[:,k]).sum()),'total':len(a)}
                      for k,key in enumerate(('direction_lag8','envelope_lag15'))}
    return info


def run(args):
    bound(PROTOCOL,PIN)
    tables,targets,pca_hash=prepare()
    args.out=args.out.resolve();args.out.mkdir(exist_ok=False,parents=True)
    output={'protocol':str(PROTOCOL),'protocol_sha256':PIN,'source_manifest_sha256':CORPUS_HASH,
            'raw_motion_manifest_sha256':MOTION_PIN,'source_projection_checkpoint_sha256':pca_hash,
            'predictor_code_sha256':sha(__file__),'control_code_sha256':sha(Path(__file__).resolve().parents[2]/
            'lightsem/eval/gesture_persistence_controls.py'),'target_names':targets,'sizes':{},
            'predictors':'Matched native30 Base92, MuQ and physical source/mixture interval means, SD, half-window change. '
                         'Difference from V9: compute all descriptors on original native timestamps including song start '
                         'for eligible donor coverage, instead of requiring quarter-beat bins. Local acoustic level uses '
                         'BPM, full dB and local RMS dB, dB spread, half-window dB change. Previous raw-window masks explicit. '
                         'Five canonical TRAIN folds generate held-out acoustic effort predictions within TRAIN to fit '
                         'effort→persistence ridge. Oracle summary uses actual observed effort and is never causal model evidence.'}
    for width in SIZES:
        rows=tables[width];train=[r for r in rows if r['partition']=='train'];dev=[r for r in rows if r['partition']=='val']
        results={}
        for tag,tr,va in [('pooled',train,dev)]+([(source+'_to_'+target,[r for r in train if r['domain']==source],
                 [r for r in dev if r['domain']==target]) for source,target in [('fd','jd'),('jd','fd')]] if width==4 else []):
            models,stats,scale=fit(tr); res=score(va,tr,models,stats,scale,targets)
            oracle=oracle_summary(va,models['strength_oracle'])
            if tag!='pooled' or width!=4:
                for domain in res['domains'].values():
                    domain.pop('records',None)
                    domain.pop('per_group',None)
            results[tag]={'evaluation':res,'oracle_train_measured_effort_to_measured_persistence':oracle}
            if tag=='pooled':
                model_path=args.out/f'head_{width}s.npz'
                params={f'{name}_{key}':np.asarray(val) for name,b in models.items()
                        for key,val in zip(('center','scale','weight','bias'),b,strict=True)}
                with model_path.open('xb') as f:
                    np.savez_compressed(f,**params,observed_lag_mean=stats[0],observed_lag_scale=stats[1],donor_scale=scale,
                                        target_names=np.array(targets))
                results[tag].update(model=str(model_path),model_sha256=sha(model_path))
            print(f'Completed {width}s {tag} raw persistence evaluation',flush=True)
        output['sizes'][str(width)]=results
    write(args.out/'REPORT.json',output)
    print('Completed',args.out/'REPORT.json',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'v10_persistence')
    ap.add_argument('--threads',type=int,default=6)
    args=ap.parse_args()
    with threadpool_limits(limits=args.threads):run(args)
