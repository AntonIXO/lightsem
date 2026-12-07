"""Cross-fit real between-song dance changes and time-specific music prediction on native TRAIN."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.utils.extmath import randomized_svd

from lightsem.dance.baseline import sha
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from scripts.evaluation.audit_annotated_dance_style import CentroidClassifier, unit


FROZEN = Path("runs/20261127_fd_stereo_full/FROZEN.json")
ACTORS = Path("runs/20261127_motion_repair/v8_actor_corpus/MANIFEST.json")
ORIG = Path("/mnt/lightsem-data/experiments/lightsem/dynamic_dance_20261005_v1/learning/cache/manifest.json")
REPEATS = Path("runs/20261127_motion_repair/v9_actor_repeatability_v2/REPEATABILITY.json")
CLASSES = np.array(["Classic", "Folk", "Mix", "Street"])
REGIONS = [20,21,18,19,4,5,7,8]
WIDTHS = (.5, 2.)
MODES = {"relative":slice(0,4), "absolute":slice(4,8), "gross":slice(8,9)}


def checked(path, pin):
    if sha(path) != pin:
        raise ValueError(f"Source changed: {path}")
    return Path(path)


def vectors(world):
    w = np.asarray(world, np.float64)
    side = w[:,2]-w[:,1]
    side[:,1] = 0
    side = unit(side[1:]+side[:-1])
    up = np.broadcast_to([0.,1.,0.],side.shape)
    basis = np.stack((side,up,np.cross(side,up)),1)
    v = np.einsum("tjk,tak->tja",30*np.diff(w[:,REGIONS]-w[:,:1],axis=0),basis)
    # Log absolute speeds are dimensionless in torso-lengths per second.
    return v / max(1e-6, np.median(np.linalg.norm(w[:,12]-w[:,0],axis=-1)))


def shape(v):
    s = v - v.mean(0)
    s /= max(1e-10, np.sqrt(np.mean(s**2)))
    axes = (s**2).mean(0).flatten()
    dot = np.einsum("tja,tka->jk",s,s)
    norm = np.maximum(np.sqrt(np.diag(dot)),1e-8)
    sync = (dot / np.outer(norm,norm))[np.triu_indices(8,1)]
    return np.r_[axes,sync]


def target_bins(v, frames, start_frames=None):
    if start_frames is None:
        start_frames = np.arange(0,len(v)-frames+1,frames)
    z = np.stack([np.mean(v[i:i+frames].reshape(frames,4,2,3)**2,axis=(0,2,3)) for i in start_frames])
    global_e = z.mean(1,keepdims=True)
    ab = .5*np.log(z.clip(1e-10))
    gr = .5*np.log(global_e.clip(1e-10))
    re = ab-gr
    re[global_e[:,0]<1e-10] = np.nan
    return np.column_stack((re,ab,gr))


def phase(t, events):
    i = np.searchsorted(events,t,side="right")-1
    i = np.clip(i,0,len(events)-2)
    a = 2*np.pi*(t-events[i])/np.maximum(events[i+1]-events[i],1e-5)
    return np.column_stack((np.sin(a),np.cos(a)))


def read_record(native, actor, original):
    k = native["key"]
    master = native["wav_sha256"]
    if (native["split"]!="train" or actor["partition"]!="train" or original["partition"]!="train"
        or any(x!=master for x in (actor["wav_sha256"],original["wav_sha256"]))
        or native["group"]!=actor["group"] or native["group"]!=original["canonical_id"]):
        raise ValueError(f"Wrong paired source {k}")
    timeline = MusicTimeline.load(checked(actor["timeline"],actor["timeline_sha256"]))
    if timeline.metadata["input_sha256"]!=master or timeline.metadata.get("intervention") is not None:
        raise ValueError(f"Invalid music binding {k}")
    with np.load(checked(actor["pose"],actor["pose_sha256"])) as z:
        v = vectors(z["joints"])
    with np.load(checked(actor["base"],actor["base_sha256"])) as z:
        onset = np.asarray(z["x"][:,77],float)
    n = min(len(v), len(onset), len(timeline.time))
    v=v[:n]; onset=onset[:n];mix = timeline.mixture[:n].astype(np.float64)
    timbre = timeline.muq.astype(np.float32)
    global_music = np.r_[timbre.mean(0,dtype=float),timbre.std(0,dtype=float)]
    samp = np.arange(n,dtype=np.float64)/30
    # Reuse the exact release interpolation, without resampling motion.
    j = np.searchsorted(timeline.muq_time,samp).clip(1,len(timbre)-1)
    a = ((samp-timeline.muq_time[j-1])/(timeline.muq_time[j]-timeline.muq_time[j-1])).clip(0,1).astype(np.float32)
    mf = timbre[j-1]+a[:,None]*(timbre[j]-timbre[j-1])
    bpm = 60/np.median(np.diff(timeline.beats)); loud = np.log(np.sqrt(np.mean(mix[:,0]**2)).clip(1e-8))
    record = dict(key=k,group=actor["group"],style=native["label"]["style1"],match=np.array([np.log(bpm),loud]),
                  global_music=global_music,shape=shape(v),widths={})
    for sec in WIDTHS:
        w=round(30*sec); count=n//w
        blocks=lambda val: val[:count*w].reshape((count,w)+val.shape[1:])
        center = (np.arange(count)+.5)*sec; u=center/(n/30); lb=np.log(blocks(mix[:,0]).clip(1e-8))
        nuisance = np.column_stack((np.full(count,np.log(bpm)), np.full(count,loud),lb.mean(1),lb.std(1),
                                     u,u*u,phase(center,timeline.beats),phase(center,timeline.downbeats)))
        def shape_audio(val):
            b = blocks(val)
            return np.column_stack((b.mean(1),b.std(1),b[:,:w//2].mean(1)-b[:,w//2:].mean(1)))
        muq = blocks(mf)
        record["widths"][sec]=dict(nuisance=nuisance,time=center,target=target_bins(v,w),
                                   muq=muq.mean(1),muq_diff=muq[:,:w//2].mean(1)-muq[:,w//2:].mean(1),
                                   onsets=np.column_stack((shape_audio(onset),shape_audio(mix[:,3]))))
    return record


def summaries(values, labels):
    y = np.array(values,dtype=float); h=np.array(labels); ok=np.isfinite(y); h=h[ok];y=y[ok]
    if not len(y):
        return {"n":0,"median":None,"mean":None,"positive":0,"ci95":[None,None],"sign_p":None}
    rng=np.random.default_rng(0)
    index = np.concatenate([rng.choice(np.flatnonzero(h==c),(2000,np.sum(h==c))) for c in sorted(set(h))],axis=1)
    med=float(np.median(y))
    return dict(n=len(y),median=med,mean=float(y.mean()),positive=int((y>0).sum()),
                sign_p=float(binomtest(int((y>0).sum()),len(y),.5,alternative='greater').pvalue),
                ci95=np.quantile(np.median(y[index],axis=1),[.025,.975]).tolist(),
                class_means={c:float(y[h==c].mean()) for c in sorted(set(h))})


def donor(target, candidates, match_sd):
    return min(candidates,key=lambda r:(float(np.sum(((r['match']-target['match'])/match_sd)**2)),r['group']))


def fold_shape(train,test,match_sd):
    ys = np.stack([x["shape"] for x in train]); labels=np.array([x["style"] for x in train])
    mean=ys.mean(0); sd=ys.std(0).clip(1e-4)
    # Euclidean norm in these coordinates weights the two descriptor families equally.
    weights=np.r_[np.full(24,1/np.sqrt(24)),np.full(28,1/np.sqrt(28))]
    transform=lambda row: (row["shape"]-mean)/sd*weights
    proto=np.stack([np.stack([transform(r) for r in train if r["style"]==c]).mean(0) for c in CLASSES])
    cls=CentroidClassifier(np.stack([r["global_music"] for r in train]),labels,CLASSES)
    def post(row):
        sc=(unit(cls.project(row["global_music"]))@cls.centroids.T)/.25
        z=np.exp(sc-sc.max());return z/z.sum()
    predictions={r["group"]:post(r)@proto for r in test}
    dist=lambda a,b:float(np.mean((a-b)**2))
    rows={}
    for t in test:
        y=transform(t); labels_i=int(np.where(CLASSES==t["style"])[0][0])
        def one(s):
            wrong=donor(t,[r for r in test if r["group"] not in {s["group"],t["group"]} and r["style"]!=t["style"]],match_sd)
            d=predictions[t["group"]]-predictions[s["group"]]
            truth=y-transform(s)
            fake=predictions[wrong["group"]]-predictions[s["group"]]
            hard=proto[labels_i]-proto[np.where(CLASSES==s["style"])[0][0]]
            e=dist(d,truth)
            errors={k:dist(x,truth) for k,x in {"copy":0,"wrong":fake,"reversed":-d,"oracle":hard}.items()}
            return dict(source=s["group"],wrong=wrong["group"],error=e,errors=errors,
                        gains={k:1-e/max(v,1e-12) for k,v in errors.items()},delta_cosine=float(unit(d)@unit(truth)),
                        posterior_only_error=dist(y,predictions[t["group"]]),global_only_error=dist(y,0),
                        source_residual_contribution=float(1-e/max(dist(y,predictions[t["group"]]),1e-12)))
        diff=donor(t,[r for r in test if r["style"]!=t["style"]],match_sd)
        same=[r for r in test if r["style"]==t["style"] and r['group']!=t['group']]
        rows[t["group"]]={"style":t["style"],"cross":one(diff),"same_style":one(donor(t,same,match_sd)) if same else None}
    return rows


def weighted_mean(x,w): return w@x


def ridge(design,targets,weights):
    valid=np.isfinite(targets).all(axis=1)
    x=design[valid]; y=targets[valid];w=weights[valid];w=w/w.sum()
    m=weighted_mean(x,w); sd=np.sqrt(weighted_mean((x-m)**2,w)).clip(1e-4)
    yc=weighted_mean(y,w); xx=((x-m)/sd).clip(-6,6); reg=np.eye(xx.shape[1])*.5
    coef=np.linalg.solve(xx.T@(xx*w[:,None])+reg,xx.T@((y-yc)*w[:,None]))
    return lambda a:(((a-m)/sd).clip(-6,6)@coef)+yc


def metrics(obs,cands):
    arrs=[obs,*cands.values()]
    ok=np.concatenate([np.isfinite(a) for a in arrs],axis=1).all(axis=1)
    if ok.sum()<8:
        return None
    y=obs[ok];y=y-y.mean(0)
    p={k:a[ok]-a[ok].mean(0) for k,a in cands.items()}
    common=(y.std(0)>1e-8)
    for a in p.values(): common&=a.std(0)>1e-8
    if not np.any(common):return None
    y=y[:,common]
    def evaluate(a):
        a=a[:,common]
        return dict(rho=float(np.mean(np.sum(a*y,axis=0)/np.maximum(np.linalg.norm(a,axis=0)*np.linalg.norm(y,axis=0),1e-12))),
                    mse=float(np.mean((a-y)**2)))
    results={k:evaluate(a) for k,a in p.items()}
    nuis=[k for k in results if k!='own']
    return dict(n=int(ok.sum()),channels=int(sum(common)),series=results,
                delta_rho=results['own']['rho']-max(results[k]['rho'] for k in nuis),
                gain_mse=1-results['own']['mse']/max(1e-12,min(results[k]['mse'] for k in nuis)))


def fold_timing(train,test,width,match_sd):
    rows=[r["widths"][width] for r in train]
    w=np.concatenate([np.full(len(r["muq"]),1/(len(r["muq"])*len(rows)),dtype=np.float32) for r in rows])
    x=np.concatenate([r["muq"] for r in rows])
    m0=w@x
    _,_,v=randomized_svd((x-m0)*np.sqrt(w[:,None]),n_components=16,n_iter=3,random_state=0)
    def make(r):
        x=(r["muq"]-m0)@v.T; d=r['muq_diff']@v.T
        return np.column_stack((r['nuisance'],r['onsets'],x,x-x.mean(0),d,np.diff(x,axis=0,prepend=x[:1])))
    y=np.concatenate([r["target"] for r in rows])
    main=ridge(np.concatenate([make(r) for r in rows]),y,w)
    nuisance=ridge(np.concatenate([r["nuisance"] for r in rows]),y,w)
    scores={}
    for t in test:
        source=donor(t,[r for r in test if r["style"]!=t["style"]],match_sd)
        wrong=donor(t,[r for r in test if r["group"]!=t["group"]],match_sd)
        third=donor(t,[r for r in test if r["group"] not in {source['group'],t['group']} and r["style"]!=t["style"]],match_sd)
        a,b,c,e=[r['widths'][width] for r in (t,wrong,source,third)]
        n=min(len(a['time']),len(b['time']))
        p=main(make(a))[:n]
        estimates={"own":p,"nuisance":nuisance(a["nuisance"])[:n],"quarter":np.roll(p,n//4,axis=0),
                   "half":np.roll(p,n//2,axis=0),"donor":main(make(b))[:n]}
        rec={"donor":wrong['group'],"differential_source":source['group'],"differential_wrong":third['group'],"modes":{}}
        for mode,sl in MODES.items():
            direct=metrics(a['target'][:n,sl],{k:v[:,sl] for k,v in estimates.items()})
            n2=min(len(a['time']),len(c['time']),len(e['time']))
            truth=a["target"][:n2,sl]-c["target"][:n2,sl]
            delta=(main(make(a))[:n2]-main(make(c))[:n2])[:,sl]
            wrong_delta=(main(make(e))[:n2]-main(make(c))[:n2])[:,sl]
            mask=np.isfinite(truth).all(1)
            result=None
            if sum(mask)>=8:
                diff=truth[mask]-truth[mask].mean(0); pred=delta[mask]-delta[mask].mean(0); fake=wrong_delta[mask]-wrong_delta[mask].mean(0)
                mse=lambda x:float(np.mean(x**2)); err=mse(pred-diff)
                result={'n':int(mask.sum()),'gain_over_copy':1-err/max(mse(diff),1e-12),'gain_over_wrong':1-err/max(mse(fake-diff),1e-12)}
            rec['modes'][mode]={'direct':direct,'differential':result}
        scores[t['group']]=rec
    return scores


def repeats(repeat_json, actors, records):
    # The V9 pin includes acoustic landmarks, alignment sign, identity checks, and used pose digests.
    lookup={r['key']:r for r in actors}
    by_group={r['group']:r for r in records}
    out=[]
    for pair in repeat_json['pairs']:
        if pair['domain']!='fd' or pair['partition']!='train' or pair['status']!='authenticated_pair':
            continue
        aa,bb=lookup[pair['a']],lookup[pair['b']]
        dr = by_group[pair['group']]
        controls=[r for r in records if r['group']!=pair['group']]
        sd=np.stack([r['match'] for r in records]).std(0).clip(1e-6);other=donor(dr,controls,sd)
        cc=lookup[other['key']]
        def vel(r):
            with np.load(checked(r['pose'],r['pose_sha256'])) as z: return vectors(z["joints"])
        av,bv,cv=(vel(r) for r in (aa,bb,cc))
        of=int(round(pair["offset_b_minus_a_seconds"]*30))
        starts=list(pair["verified_4s_window_starts"])
        rec={"group":pair['group'],"style":dr['style'],"a":aa['key'],"b":bb['key'],"donor":cc['key'],
             "offset_seconds":pair["offset_b_minus_a_seconds"],"min_acoustic_correlation":pair["min_accepted_audio_corr"],"widths":{}}
        for width in WIDTHS:
            f=int(round(30*width)); ai=np.array([i*30+d for i in starts for d in range(0,120,f)])
            bi=ai+of
            good=(ai>=0)&(bi>=0)&(ai+f<=min(len(av),len(cv)))&(bi+f<=len(bv))
            ai,bi=ai[good],bi[good]
            if len(ai)<8:continue
            a,b,c=target_bins(av,f,ai),target_bins(bv,f,bi),target_bins(cv,f,ai)
            rec['widths'][str(width)]={mode:metrics(a[:,sl],{'own':b[:,sl],'quarter':np.roll(b[:,sl],len(b)//4,axis=0),
                                                'half':np.roll(b[:,sl],len(b)//2,axis=0),'donor':c[:,sl]}) for mode,sl in MODES.items()}
        out.append(rec)
    return out


def main(args):
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
    proto=json.loads(args.protocol.read_text());pins=proto["input_sha256"]
    for f,h in pins.items():checked(f,h)
    source=[r for r in json.loads(FROZEN.read_text())['rows'] if r['split']=='train']
    am=[r for r in json.loads(ACTORS.read_text())['entries'] if r['domain']=='fd' and r['partition']=='train']
    ad={r['key']:r for r in am}; origins={r['key']:r for r in json.loads(ORIG.read_text())['entries'] if r['partition']=='train' and r['audio_eligible'] and not r['excluded']}
    if len(source)!=109 or len({r['group'] for r in source})!=109:raise ValueError("Unexpected membership")
    records=[read_record(r,ad[r['key']],origins[r['key']]) for r in source]
    fold={}
    for cls in CLASSES:
        members=sorted((r for r in records if r['style']==cls),key=lambda r:hashlib.sha256(r['group'].encode()).hexdigest())
        fold.update({r['group']:i%5 for i,r in enumerate(members)})
    style_rows={}; temporal={str(k):{} for k in WIDTHS}
    for i in range(5):
        train=[r for r in records if fold[r['group']]!=i];test=[r for r in records if fold[r['group']]==i]
        sd=np.stack([r['match'] for r in train]).std(0).clip(1e-6)
        style_rows.update(fold_shape(train,test,sd))
        for width in WIDTHS:
            temporal[str(width)].update(fold_timing(train,test,width,sd))
        print(f"Fold {i+1}/5 evaluated with {len(test)} groups",flush=True)
    ids=sorted(style_rows);styles=np.array([style_rows[g]['style'] for g in ids])
    shape_summary={source:{k:summaries([style_rows[g][source]['gains'][k] for g in ids],styles) for k in ('copy','wrong','reversed','oracle')} for source in ('cross','same_style')}
    shape_summary['source_residual_vs_target_mean']=summaries([style_rows[g]['cross']['source_residual_contribution'] for g in ids],styles)
    shape_summary['soft_target_vs_global']=summaries([1-style_rows[g]['cross']['posterior_only_error']/max(style_rows[g]['cross']['global_only_error'],1e-12) for g in ids],styles)
    shape_gate=all(v['median']>=.10 and v['positive']>.60*len(ids) and v['ci95'][0]>0 for v in (shape_summary['cross'][k] for k in ('copy','wrong')))
    ts={}
    for width in WIDTHS:
        query=temporal[str(width)]
        ts[str(width)]={}
        for mode in MODES:
            rs=[query[g]['modes'][mode]['direct'] for g in ids]
            def summary(fn):
                return summaries([fn(r) if r is not None else float('nan') for r in rs],styles)
            ds=[query[g]['modes'][mode]['differential'] for g in ids]
            ts[str(width)][mode]={'rho':summary(lambda r:r['delta_rho']),'mse':summary(lambda r:r['gain_mse']),
                                 'per_control_rho':{k:summary(lambda r:r['series']['own']['rho']-r['series'][k]['rho']) for k in ('nuisance','quarter','half','donor')},
                                 'differential_mse':{k:summaries([d[k] if d is not None else float('nan') for d in ds],styles) for k in ('gain_over_copy','gain_over_wrong')}}
    order=sorted(ts,key=lambda k:ts[k]['relative']['rho']['sign_p'] or 1);previous=0.;temporal_gate=False
    for i,k in enumerate(order):
        val=ts[k]['relative'];v=val['rho']
        p=v['sign_p'] if v['sign_p'] is not None else 1.
        holm=min(1,max(previous,(len(order)-i)*p));previous=holm
        passed=(v['n']>=.8*109 and v['median']>=.05 and v['positive']>.6*v['n'] and v['ci95'][0]>0 and holm<=.05 and val['mse']['median']>0)
        val['holm_p']=holm;val['gate_pass']=bool(passed);temporal_gate|=bool(passed)
    rep=repeats(json.loads(REPEATS.read_text()),am,records)
    rep_summary={}
    for w in map(str,WIDTHS):
        rep_summary[w]={}
        for mode in MODES:
            groups=defaultdict(list);groupstyle={}
            for r in rep:
                m=r['widths'].get(w,{}).get(mode)
                if m:
                    groups[r['group']].append(m['delta_rho']);groupstyle[r['group']]=r['style']
            rep_summary[w][mode]=summaries([np.mean(v) for v in groups.values()],[groupstyle[k] for k in groups])
    report={'protocol_sha256':sha(args.protocol),'script_sha256':sha(__file__),'scope':'Human TRAIN composition-group crossfit only; actual generator unmeasured.','composition_folds':fold,
            'rows':style_rows,'timing':temporal,'repeated_actor_pairs':rep,'shape_summary':shape_summary,'timing_summary':ts,'repeat_summary':rep_summary,
            'shape_gate':shape_gate,'temporal_gate':temporal_gate}
    with (root/'REPORT.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print('shape',shape_gate,'temporal',temporal_gate, 'receipt',sha(root/'REPORT.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
