"""Localize the V11 effort response on its paired population and estimate acoustic uncertainty."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lightsem.eval.native_gesture_persistence import persistence_windows
from scripts.evaluation.audit_native_persistence_repeats import second_fd, same_video, saved, V9_PIN
from scripts.motion.build_native_beat_actor_corpus import checked, project_world, read_json, sha
from scripts.motion.screen_native_gesture_persistence import infer, masked_fit, music, weights, window_audio


PILOT_PIN="b480453ff3f7386322602d6bd267a499fae719103ef7fc2aba37a1fd9d29bfe9"
NATIVE_PIN="98203d4876140b046ebfe459b4363636df2a0aa35d00bf40ab35e8446dbfc55c"
V8_PIN="7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378"
V10_PIN="3e0c5704e8d7ab894a7364f0e91820188b1603bcb9cc1d626743aa0f995399b8"


def weighted(x,w):
    return float(np.average(x,weights=w))


def quantiles(x,w,qs):
    order=np.argsort(x); w=np.asarray(w)[order]
    return np.interp(qs,(w.cumsum()-.5*w)/w.sum(),np.asarray(x)[order]).tolist()


def relation(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    xc=x-x.mean(); yc=y-y.mean(); ss=xc@xc
    if len(x)<3 or np.std(x)<1e-8 or np.std(y)<1e-8:return {"r":None,"centered_slope":None}
    return {"r":float((xc@yc)/np.sqrt(ss*(yc@yc))),"centered_slope":float((xc@yc)/ss)}


def residual(y,x):
    design=np.column_stack((np.ones(len(x)),x));return y-design@np.linalg.lstsq(design,y,rcond=None)[0]


def trained_comparators(root):
    rep=read_json(checked(root/'v11_native_fit/REPORT.json',NATIVE_PIN))
    data=[]
    for key, pin in rep['stencils'].items():
        if not key.startswith('fd_'):continue
        row=read_json(checked(pin['path'],pin['sha256']));center=row['arms']['stationary'];checked(center['body'],center['body_sha256'])
        t=np.asarray(row['time']);t_base=np.asarray(center['time']);assert np.array_equal(t,t_base)
        idx=np.round(t/4).astype(int);assert np.allclose(t,4*idx)
        h=np.asarray(row['human_effort']);c=np.asarray(center['effort']);p=np.asarray(row['provenance']['effort']['sections'])[idx]
        mask=np.asarray(row['human_valid'],bool) & np.asarray(center['effort_valid'],bool)
        data.append((row['group'],h[mask],c[mask],p[mask],list(t[mask])))
    if len(data)!=16 or len(set(r[0] for r in data))!=16:raise ValueError("Incorrect FD TRAIN cohort")
    w=np.concatenate([np.full(len(h),1/len(data)/len(h)) for _,h,*_ in data])
    h,c,p=[np.concatenate([r[i] for r in data]) for i in (1,2,3)]
    output={}
    for name,X in [('only_C',c[:,None]),('C_and_P',np.column_stack((c,p)))]:
        A=np.column_stack((np.ones(len(c)),X)); beta=np.linalg.lstsq(A*np.sqrt(w[:,None]),h*np.sqrt(w),rcond=None)[0]
        output[name]={"coef":beta.tolist(),"columns":['intercept','C']+(['P'] if name=='C_and_P' else [])}
    return output,{rid:{"n":len(h),"times":times} for rid,h,c,p,times in data},set(r[0] for r in data)


def pilot(root):
    rep=read_json(checked(root/'v11_fd_pilot/REPORT.json',PILOT_PIN))
    models,tr,train_groups=trained_comparators(root)
    result={}
    for code,row in rep['rows'].items():
        if row['data']['group'] in train_groups:raise ValueError("Cross-split group overlap")
        factual=row['full_factual']; starts=np.asarray(factual['section_starts_s']); common=np.asarray(factual['paired_valid'],bool)
        h=np.asarray(factual['human']); arms=row['raw_and_provenance']; b=arms['baseline/full'];v=arms['candidate/full']
        p=np.asarray(v['learned_control']['raw_section_log_effort'],float)[np.round(starts/4).astype(int)][common]
        body=[]
        for art in (b['artifact'],v['artifact']):
            with np.load(checked(art['path'],art['sha256'])) as z:
                world=z['world']; time=z['time'];xy=project_world(world)
            vals=persistence_windows(time,xy,np.isfinite(xy).all(-1),4)
            n=len(starts)
            if not np.array_equal(vals['time'][:n],starts) or not vals['valid'][:n,0][common].all():
                raise ValueError(f"Cannot reproduce native complete mask in {code}")
            body.append(vals['target'][:n,0][common].astype(float))
        c,v11=body
        relations={}
        for name,x,y in [('H_from_P',p,h),('C_from_P',p,c),('V11_from_P',p,v11),('H_from_C',c,h),('H_from_V11',v11,h),
                         ('V11_minus_C_from_P',p,v11-c),('H_minus_C_from_delta',v11-c,h-c),
                         ('P_H_partial_given_C',residual(p,c),residual(h,c))]:
            relations[name]=relation(x,y)
        for arm,raw in [('baseline','H_from_C'),('candidate','H_from_V11')]:
            if abs(relations[raw]['r']-factual['scores'][arm]['r'])>1.e-5:raise ValueError("Pilot scorer disagreement")
        pred_c=np.column_stack((np.ones(len(c)),c)) @ models['only_C']['coef']
        pred_cp=np.column_stack((np.ones(len(c)),c,p)) @ models['C_and_P']['coef']
        mse_c=float(np.mean((h-pred_c)**2)); mse_cp=float(np.mean((h-pred_cp)**2))
        rc=relation(pred_c,h)['r'];rcp=relation(pred_cp,h)['r']
        result[code]={"group":row['data']['group'],"window_starts":starts[common].tolist(),"n":len(h),"relations":relations,
                      "log_effort":{"human":h.tolist(),"P":p.tolist(),"C":c.tolist(),"V11":v11.tolist()},
                      "within_track_sd":{k:float(np.std(vv)) for k,vv in [('H',h),('P',p),('C',c),('V11',v11),('V11_minus_C',v11-c)]},
                      "mean_change":float((v11-c).mean()),"rms_change":float(np.sqrt(np.mean((v11-c)**2))),
                      "relative_sd_change":float(np.std(v11-c)/np.std(c)),
                      "acoustic_vs_human_rmse":float(np.sqrt(np.mean((h-p)**2))),
                      "incremental":{"C_only_r":rc,"C_plus_P_r":rcp,"correlation_gain":rcp-rc,"C_only_mse":mse_c,
                                     "C_plus_P_mse":mse_cp,"mse_gain":mse_c-mse_cp},
                      "original_control_common_windows":row['common']['windows'],
                      "original_control_r":{k:v['r'] for k,v in row['common']['scores'].items()}}
    rel={k:float(np.median([v['relations'][k]['r'] for v in result.values()])) for k in next(iter(result.values()))['relations']}
    gains={k:np.array([v['incremental'][k] for v in result.values()]) for k in ('correlation_gain','mse_gain')}
    return {"training_models":models,"train_windows":tr,"rows":result,"median_correlations":rel,
            "median_change_sd":float(np.median([v['within_track_sd']['V11_minus_C'] for v in result.values()])),
            "median_change_relative_sd":float(np.median([v['relative_sd_change'] for v in result.values()])),
            "incremental":{k:{"median_gain":float(np.median(g)),"improved_groups":int((g>0).sum()),"groups":len(g)} for k,g in gains.items()},
            "evidence_scope":"Six fixed FD pilot files, exact released full-factual common mask. Original control scores use separate narrower all-roles mask. P is the native forward's saved unsmoothed 4s control section before cubic interpolation. H/C/V11 measured on raw native body. Partial correlation is within-recording residualization on C + intercept."}


def acoustic_uncertainty(root,meta,motion):
    with np.load(checked(root/'v11_effort_head/weights.npz',read_json(root/'v11_effort_head/PACK.json')['weights_sha256'])) as z:
        params={k:z[k] for k in ('source_mean','source_std','muq_projection')}
    rows=[]
    mref={(r['domain'],r['key']):r for r in motion['entries']}
    for src in meta['entries']:
        if src['partition']!='train':continue
        x,rms,bpm,e,_=music(src,params);inputs=window_audio(x,rms,bpm,e,4)
        r=mref[src['domain'],src['key']]
        with np.load(checked(r['path'],r['sha256'])) as z:
            first=int(z['first_window4']); n=min(len(inputs)-first,len(z['target4']))
            y=z['target4'][:n,:1].astype(float);mask=z['valid4'][:n,:1].astype(bool)
        fold=int(hashlib.sha256(src['group'].encode()).hexdigest()[:16],16)%5
        rows.append({"key":src['key'],"domain":src['domain'],"group":src['group'],"fold":fold,
                     "inputs":inputs[first:first+n],"target":y,"valid":mask})
    folds=[]
    for f in range(5):
        train=[r for r in rows if r['fold']!=f];test=[r for r in rows if r['fold']==f]
        if {r['group'] for r in train}&{r['group'] for r in test}:raise ValueError("OOF split contamination")
        m=masked_fit(train,[r['inputs'] for r in train],[r['valid'] for r in train],[r['target'] for r in train])
        for r in test:r['pred']=infer(m,r['inputs'])[:,0]
        folds.append({"fold":f,"held_groups":sorted({r['group'] for r in test}),"training_groups":len({r['group'] for r in train})})
    out={}
    for scope in ('pooled','fd','jd'):
        sample=[r for r in rows if scope=='pooled' or r['domain']==scope]
        ws=weights(sample,[r['valid'][:,0] for r in sample])
        mask=np.concatenate([r['valid'][:,0] for r in sample])
        w=ws[mask];y=np.concatenate([r['target'][:,0] for r in sample])[mask];p=np.concatenate([r['pred'] for r in sample])[mask]
        centered=[];ctarg=[];cpred=[];groupmean=[]
        for r in sample:
            m=r['valid'][:,0]
            if not m.any():continue
            yr=r['target'][:,0][m];pr=r['pred'][m];err=pr-yr
            centered.extend(err-err.mean());ctarg.extend(yr-yr.mean());cpred.extend(pr-pr.mean());groupmean.extend(np.full(len(err),err.mean()))
        err=p-y;centered=np.asarray(centered);ce=np.asarray(cpred);cy=np.asarray(ctarg)
        wt_corr=weighted(ce*cy,w)/np.sqrt(weighted(ce**2,w)*weighted(cy**2,w))
        total_var=weighted((y-weighted(y,w))**2,w);wvar=weighted(cy**2,w)
        abs_pct=quantiles(np.abs(err),w,[.50,.68,.90,.95]);median=quantiles(err,w,[.5])[0]
        out[scope]={"clips":len(sample),"groups":len({r['group'] for r in sample}),"windows":len(y),"possible_windows":len(mask),
            "oof_raw_rmse_log":float(np.sqrt(weighted(err**2,w))),"oof_within_track_rmse_log":float(np.sqrt(weighted(centered**2,w))),
            "oof_between_track_rmse_log":float(np.sqrt(weighted(np.square(groupmean),w))),"mean_residual":weighted(err,w),
            "median_residual":median,"MAD_log":quantiles(np.abs(err-median),w,[.5])[0],"abs_err_q50_q68_q90_q95":abs_pct,
            "within_centered_oof_r":float(wt_corr),"observed_variance":total_var,"oof_R2_vs_constant":1-weighted(err**2,w)/total_var,
            "observed_within_variance":wvar,"oof_within_R2_vs_record_mean":1-weighted(centered**2,w)/wvar,
            "within_linear_reliability_slope":weighted(ce*cy,w)/weighted(ce**2,w)}
    return {"folds":folds,"summary":out,"scope":"Exact V10 five-fold canonical SHA grouping, ridge and input standardization independently refitted per TRAIN fold; V1 PCA is the original frozen TRAIN-only input transform. Held-out historic DEV excluded. Equal domain/group/recording mass with observed windows only. Out-of-fold error includes model error, weak observations and multiple admissible human performances; it is not an irreducible-noise estimator."}


def repeat_disagreement(root,motion):
    v9=read_json(checked(root/'v9_actor_repeatability_v2/REPEATABILITY.json',V9_PIN))
    rows={(r['domain'],r['key']):r for r in motion['entries']}
    native=Path('/mnt/lightsem-data/experiments/lightsem/native_dynamics_full_all_20261007_seed0_v1/data/MANIFEST.json')
    original={r['recording_id']:r for r in read_json(checked(native,v9['new_raw_actor_admission_manifest_sha256']))['entries']}
    groups=defaultdict(lambda:defaultdict(list));details=[]
    for pair in v9['pairs']:
        if pair['partition']!='train' or pair['status']!='authenticated_pair':continue
        d=pair['domain']
        if d=='fd':
            a=saved(rows[d,pair['a']]);b=second_fd(rows[d,pair['b']],pair['offset_b_minus_a_seconds'])
            ident=[pair['a'],pair['b']]
        else:
            a,b=same_video(pair,original[pair['key']]);ident=[pair['key'],*pair['track_ids']]
        t=np.array(sorted(set(a['time'])&set(b['time'])&set(pair['verified_4s_window_starts'])))
        ia,ib=[np.searchsorted(r['time'],t) for r in (a,b)]
        valid=a['valid'][ia,0]&b['valid'][ib,0]
        if valid.sum()<4:continue
        residual=a['target'][ia[valid],0].astype(float)-b['target'][ib[valid],0].astype(float)
        est=np.array([np.mean(residual**2),np.mean((residual-residual.mean())**2),residual.mean()**2])/2
        groups[d][pair['group']].append(est)
        details.append({"domain":d,"canonical_group":pair['group'],"ids":ident,"valid_joint_windows":len(residual),"half_mean_square_difference":est.tolist()})
    summary={}
    for d,gr in groups.items():
        a=np.stack([np.mean(vals,axis=0) for vals in gr.values()])
        draw=np.random.default_rng(0).choice(a[:,0],(2000,len(a)),replace=True)
        summary[d]={"n_groups":len(gr),"n_pairs":sum(map(len,gr.values())),"windows":sum(x['valid_joint_windows'] for x in details if x['domain']==d),
                    "repeat_sd_proxy_log":float(np.sqrt(a[:,0].mean())),"repeat_sd_proxy_log_ci95":np.quantile(np.sqrt(draw.mean(1)),[.025,.975]).tolist(),
                    "within_recording_repeat_sd_log":float(np.sqrt(a[:,1].mean())),
                    "between_recording_repeat_sd_log":float(np.sqrt(a[:,2].mean()))}
    return {"summary":summary,"pairs":details,"scope":"Conditional human repeat disagreement estimate sqrt(E[(actor1-actor2)^2]/2), equal weight across TRAIN canonical groups then independent recording pairs, minimum 4 jointly observed source-time windows. Interpretable as conditional variance only for conditionally independent identically distributed unbiased performers. Choreographies can be shared, source projections noisy and performer identities incomplete; this estimates observed ambiguity and does not identify a universal irreducible noise floor."}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    meta=read_json(checked(args.root/'v8_actor_corpus/MANIFEST.json',V8_PIN))
    motion=read_json(checked(args.root/'v10_actor_corpus/MANIFEST.json',V10_PIN))
    with threadpool_limits(limits=2):
        seam=pilot(args.root);print('pilot',json.dumps(seam['median_correlations']),json.dumps(seam['incremental']),flush=True)
        oof=acoustic_uncertainty(args.root,meta,motion);repeat=repeat_disagreement(args.root,motion)
    out={"v11_pilot_sha256":PILOT_PIN,"native_fit_sha256":NATIVE_PIN,"v8_manifest_sha256":V8_PIN,"v10_manifest_sha256":V10_PIN,
         "v10_weight_sha256":sha(args.root/'v10_persistence_retry1/head_4s.npz'),"code_sha256":sha(__file__),
         "human_to_native_global_log_intercept":read_json(args.root/'v11_fd_pilot/REPORT.json')['training_actor_to_native_offset'],
         "intercept_scope":"ODF human targets and acoustically predicted human effort share original log units; adding the human-to-native intercept to both leaves error unchanged. Native-vs-human pilot's calibrated native error convention equals native-human-offset. Linear comparators estimate independent intercepts using TRAIN only.",
         "pilot":seam,"train_oof":oof,"paired_human_ambiguity":repeat}
    with (args.out/'SEAM.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print('done',json.dumps({k:r['oof_raw_rmse_log'] for k,r in oof['summary'].items()}),json.dumps(repeat['summary']),flush=True)
if __name__=='__main__':main()
