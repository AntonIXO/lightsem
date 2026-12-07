"""Fit V14c acoustic predictors on 32 complete disjoint composition groups."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json

import numpy as np
from threadpoolctl import threadpool_limits

from lightsem.dance.baseline import checked_asset,sha
from lightsem.experiments.native_dynamics.inverse_source_law import (
    BAND_HZ,CHANNELS,SHRINK,SourceLaw,low_band,targets,symfun,pack)
from scripts.motion.select_native_covariance import write

ROOT=Path('/root/lightsem/runs/20261127_native_inverse_pilot')
COHORT_PIN='bafdedebd3a82b0515c39492e14b7fe17a8a1296ef587c6ee48c4395026472ef'
PROTOCOL_PIN='99e39202e212a34ffd67b2a0b0acbf75000b2962c72407e663c65b32054f1c45'
ACOUSTIC=('audio_sections_raw','audio_global_raw','section_rms_db','global_rms_db','bpm')


def bound(path,digest):return checked_asset({'path':str(path),'sha256':digest})


def read_cases(manifest):
    protocol=bound(ROOT/'PROTOCOL.json',PROTOCOL_PIN)
    cohort=json.loads(bound(ROOT/'COHORT.json',COHORT_PIN).read_bytes())
    rows=json.loads(manifest.read_text())
    if (rows.get('status')!='complete' or rows.get('counts')!={'groups':44,'windows':88,'roundtrip_passed':88}
            or rows.get('protocol_sha256')!=PROTOCOL_PIN or rows.get('cohort_sha256')!=COHORT_PIN
            or rows.get('baseline_checkpoint_sha256')!=json.loads(protocol.read_text())['baseline_sha256']
            or rows.get('seed')!=7001 or rows.get('noise_reference_frames')!=8320):
        raise ValueError('Incomplete or mismatched inverse sources')
    for item in rows['group_receipts']:bound(item['path'],item['sha256'])
    specs=cohort['rows'] if 'rows' in cohort else cohort['cohort']
    expected={(r['group'],int(t)):r for r in specs for t in r['starts']}
    result={}; counts=Counter()
    for r in rows['entries']:
        tag=(r['group'],int(r['start_frame']))
        if tag not in expected or tag in result:raise ValueError(f'Source coverage drift: {tag}')
        s=expected[tag]
        checks=r['checks']
        if (r['accepted'] is not True or not checks['stock_forward_pass'] or
                not all(checks[k]['pass'] for k in ('observed_gauge','generated_gauge','actor_roundtrip','canonical_roundtrip'))):
            raise ValueError(f'Unqualified actor or canonical preimage: {tag}')
        if r['ready_sha256']!=s['ready_sha256'] or r['id']!=s['id']:
            raise ValueError('Source identity differs from frozen row')
        for k in ('group','partition','style','frames'):
            if r[k]!=s[k]:raise ValueError(f'Frozen source specification differs for {tag}: {k}')
        path=bound(r['path'],r['sha256'])
        with np.load(path,allow_pickle=False) as d:
            time=d['time']
            if not np.allclose(time,np.arange(tag[1],tag[1]+360)/30,atol=1e-5,rtol=0):
                raise ValueError('Incorrect physical crop clock')
            record={k:np.asarray(d[k],float) for k in ACOUSTIC}
            if (record['audio_sections_raw'].shape!=(6,1136) or record['audio_global_raw'].shape!=(1136,)
                    or record['section_rms_db'].shape!=(6,) or not all(np.isfinite(v).all() for v in record.values())):
                raise ValueError('Invalid raw two-second music summary')
            sources=[]
            for key in ('actor_source','canonical_source'):
                src=d[key]
                if src.shape!=(360,139) or not np.isfinite(src).all():raise ValueError('Invalid normalized inverse source')
                sources.append(low_band(src[:,CHANNELS]).reshape(6,60,96))
        result[tag]={**record,'id':s['id']+'_'+str(tag[1]),'recording_id':s['id'],'group':s['group'],'style':s['style'],'partition':s['partition'],
                     'start_frame':tag[1],'rank_in_song':s['starts'].index(tag[1]),'actor':sources[0],'canonical':sources[1],
                     'source':str(path),'sha256':sha(path)}
        counts[(s['partition'],s['style'])]+=1
    if set(result)!=set(expected) or len(result)!=88 or sorted(counts.values())!=[6]*4+[16]*4:
        raise ValueError(f'Require every group, crop and source class: {dict(counts)}')
    return [result[k] for k in sorted(result)]


def standardized(v,threshold=1e-6):
    mu=v.mean(axis=0);sd=v.std(axis=0).clip(threshold)
    return np.clip((v-mu)/sd,-6,6),mu,sd


def principal(x,count):
    x=np.asarray(x,dtype=float)
    _,s,vt=np.linalg.svd(x-x.mean(0),full_matrices=False)
    if s[count-1]<=s[0]*1e-10:raise ValueError('TRAIN data do not span declared PCA rank')
    v=vt[:count].T.copy()
    peak=np.abs(v).argmax(0)
    v*=np.sign(v[peak,np.arange(count)])[None]
    return v


def ridge(x,y):
    # Predict effects about the equal-group unconditional center; no additional intercept.
    cov=x.T@x/len(x);cov.flat[::len(cov)+1]+=.5
    return np.linalg.solve(cov,x.T@y/len(x))


def predicted_scales(x,w,rng):
    # Match each target's variation from the trained predictor on TRAIN only.
    # Directions of this initialization remain independent of all actor labels.
    random=rng.normal(size=w.shape)
    a=(x@random).std(0)
    return random*np.divide((x@w).std(0),a,out=np.zeros_like(a),where=a>1e-12)


def fit(train):
    p={'channels':CHANNELS.copy(),'band_hz':np.array(BAND_HZ),'shrink':np.array(SHRINK)}
    if len(train)!=64 or len({r['group'] for r in train})!=32:raise ValueError('Unbalanced inverse source training set')
    # Each group has exactly two crops and 12 bins, so a training concatenation
    # assigns identical total mass per group, per crop, and per physical section.
    pooled=np.concatenate([r['audio_sections_raw'] for r in train])
    z,p['raw_center'],p['raw_scale']=standardized(pooled)
    p['muq_basis']=principal(z[:,92:1116],32)
    gesture=np.concatenate([(r[key]-r[key].mean(axis=1,keepdims=True)).reshape(-1,96)
                           for r in train for key in ('actor','canonical')])
    p['gesture_basis']=principal(gesture,12)
    bygroup=defaultdict(list)
    for r in train:bygroup[r['group']].append(r)
    for cases in bygroup.values():
        cases.sort(key=lambda r:r['rank_in_song'])
        if not np.allclose(cases[0]['audio_global_raw'],cases[1]['audio_global_raw'],rtol=0,atol=1e-6):
            raise ValueError('Full-song descriptors differ between windows')
    reference_logs=[]
    law=SourceLaw(p)
    for r in train:
        r['target'],logs=targets(r['actor'],r['canonical'],p['gesture_basis']);reference_logs.extend(logs)
    avg=np.mean(reference_logs,axis=0)
    ref=symfun(avg,np.exp,positive=False)
    ref*=12/np.trace(ref)
    p.update(ref_log=symfun(ref,np.log),ref_sqrt=symfun(ref,np.sqrt),ref_inv_sqrt=symfun(ref,lambda v:v**-.5))
    p['unconditional']=np.concatenate([r['target'] for r in train]).mean(0)
    groups=sorted(bygroup)
    cases=[r for group in groups for r in bygroup[group]]
    g=np.stack([law.features(bygroup[group][0])[0] for group in groups])
    l=np.concatenate([law.features(r)[1] for r in cases])
    g,p['g_center'],p['g_scale']=standardized(g)
    l,p['l_center'],p['l_scale']=standardized(l)
    p['global_basis']=principal(g,8);p['local_basis']=principal(l,12)
    _,p['gp_center'],p['gp_scale']=standardized(g@p['global_basis'])
    _,p['lp_center'],p['lp_scale']=standardized(l@p['local_basis'])
    xg=np.stack([law._design(bygroup[group][0])[0] for group in groups])
    xl=np.concatenate([law._design(r)[1] for r in cases])
    yg=np.stack([np.concatenate([r['target'] for r in bygroup[group]]).mean(0)-p['unconditional'] for group in groups])
    yl=np.stack([r['target']-r['target'].mean(0,keepdims=True) for r in cases]).reshape(32,2,6,-1)
    p['factual_global']=ridge(xg,yg);p['factual_local']=ridge(xl,yl.reshape(len(xl),-1))
    ng=np.stack([law._nuisance(bygroup[group][0])[0] for group in groups])
    nl=np.concatenate([law._nuisance(r)[1] for r in cases])
    ng,p['ng_center'],p['ng_scale']=standardized(ng)
    nl,p['nl_center'],p['nl_scale']=standardized(nl)
    ng=np.clip(ng,-5,5);nl=np.clip(nl,-5,5).reshape(-1,6,2)
    nl=(nl-nl.mean(1,keepdims=True)).reshape(-1,2)
    p['nuisance_global']=ridge(ng,yg);p['nuisance_local']=ridge(nl,yl.reshape(len(xl),-1))
    rng=np.random.default_rng(0)
    perm=rng.permutation(len(groups))
    while np.any(perm==np.arange(len(groups))):perm=rng.permutation(len(groups))
    p['shuffle_global']=ridge(xg,yg[perm]);p['shuffle_local']=ridge(xl,yl[perm].reshape(len(xl),-1))
    p['random_global']=predicted_scales(xg,p['factual_global'],rng)
    p['random_local']=predicted_scales(xl,p['factual_local'],rng)
    report={'training_groups':groups,'shuffled_label_by_feature_group':{s:groups[i] for s,i in zip(groups,perm,strict=True)},
            'target_dimensions':{'active_6d_mean':96,'signed_isometric_log_cov':78},
            'samples':{'groups':32,'crops':64,'bins':384,'frames_per_bin':60},
            'source_units':'pre-flow standardized Native139 innovations',
            'random_control':'seed0 random unit pretraining readout with each output SD scaled only from fitted TRAIN variation'}
    return law,report


def score(cases,law):
    from lightsem.eval.inverse_source_predictability import evaluate
    groups=defaultdict(list)
    for r in cases:groups[r['group']].append(r)
    for items in groups.values():items.sort(key=lambda r:r['rank_in_song'])
    gfeat={k:law._nuisance(v[0])[0] for k,v in groups.items()}
    scale=law.p['ng_scale']
    donors={g:min((k for k in groups if k!=g),key=lambda k:(np.linalg.norm((gfeat[g]-gfeat[k])/scale),k))
            for g in groups}
    rows=[];raw=[]
    for r in cases:
        donor=groups[donors[r['group']]][r['rank_in_song']]
        shift=dict(r)
        # Wrap the six 2-second acoustic sections; global signature is invariant.
        for k in ('audio_sections_raw','section_rms_db'):
            shift[k]=np.roll(shift[k],3,axis=0)
        pred={k:law.predict(r,k) for k in ('factual','global','local','unconditional','nuisance','random','shuffle')}
        pred.update(shift=law.predict(shift),donor=law.predict(donor))
        target,_=targets(r['actor'],r['canonical'],law.p['gesture_basis'])
        rows.append({'id':r['recording_id'],'style':r['style'],'group':r['group'],'start_frame':r['start_frame'],
                     'target':target,'pred':pred})
        raw.append((r['id'],r['group'],donor['id'],target,pred))
    return evaluate(rows),donors,raw


def main(args):
    bound(ROOT/'PROTOCOL.json',PROTOCOL_PIN);bound(ROOT/'COHORT.json',COHORT_PIN)
    cases=read_cases(args.manifest)
    train=[r for r in cases if r['partition']=='fit'];held=[r for r in cases if r['partition']=='heldout']
    if len(train)!=64 or len(held)!=24 or set(x['group'] for x in train)&set(x['group'] for x in held):
        raise ValueError('V14c split contamination')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    law,info=fit(train)
    artifact=out/'source_law.npz'
    with artifact.open('xb') as f:np.savez_compressed(f,**law.p)
    loaded=SourceLaw.load(artifact)
    fit_evaluation,_,_=score(train,loaded)
    evaluation,donors,raw=score(held,loaded)
    export=out/'heldout_predictions.npz'
    with export.open('xb') as f:
        np.savez_compressed(f,ids=np.array([x[0] for x in raw]),groups=np.array([x[1] for x in raw]),
                            donors=np.array([x[2] for x in raw]),target=np.stack([x[3] for x in raw]),
                            **{k:np.stack([x[4][k] for x in raw]) for k in raw[0][4]})
    report={'source_model':str(artifact),'source_model_sha256':sha(artifact),'source_manifest':str(args.manifest.resolve()),
            'source_manifest_sha256':sha(args.manifest),'protocol_sha256':PROTOCOL_PIN,'cohort_sha256':COHORT_PIN,
            'implementation_sha256':sha(__file__),'law_code_sha256':sha(Path(__file__).resolve().parents[2]/
                'lightsem/experiments/native_dynamics/inverse_source_law.py'),'scorer_sha256':sha(Path(__file__).resolve().parents[2]/
                'lightsem/eval/inverse_source_predictability.py'),'fit':info,'heldout_donors':donors,
            'heldout_predictions':str(export),'heldout_predictions_sha256':sha(export),'evaluation':evaluation,
            'fit_diagnostics':{'partition':'fit','measured_groups':fit_evaluation['measured_groups'],
                               'summary':fit_evaluation['summary']}}
    write(out/'REPORT.json',report)
    print('Saved frozen V14c source law and heldout audit',str(out/'REPORT.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=ROOT/'sources/MANIFEST.json')
    ap.add_argument('--out',type=Path,default=ROOT/'source_fit')
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    with threadpool_limits(limits=args.threads):main(args)
