"""Bounded, group-disjoint test of audio/dance compatibility; no native generation."""
import argparse
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from lightsem.dance.baseline import checked_asset,sha
from lightsem.eval.native_gesture_persistence import native_endpoints
from lightsem.experiments.native_dynamics.dance_compatibility import DanceCompatibility
from scripts.motion.build_native_beat_actor_corpus import project_world
from scripts.motion.fit_native_beat_actor import validate_manifest
from scripts.motion.screen_native_gesture_persistence import music

ROOT=Path('/root/lightsem/runs/20261127_compatibility_critic')
CORPUS=Path('/root/lightsem/runs/20261127_motion_repair/v8_actor_corpus/MANIFEST.json')
CORPUS_SHA='7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378'
ARCH=Path('/root/lightsem/lightsem/experiments/native_dynamics/dance_compatibility.py')
LEN=60
STEPS=768
BATCH=12
DOMAINS=('fd','jd')


def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def api():
    rows=json.loads(checked_asset({'path':str(CORPUS),'sha256':CORPUS_SHA}).read_text())['entries']
    validate_manifest(rows)
    order={}
    for d in DOMAINS:
        groups=sorted({r['group'] for r in rows if r['domain']==d and r['partition']=='train'},
                      key=lambda g:key('crit-v12-group/'+g))
        order[d]=set(groups[::5])
    for r in rows:
        r['split']='confirmation' if r['partition']=='val' else 'pilot' if r['group'] in order[r['domain']] else 'fit'
    for fld in ('group','wav_sha256','pose_sha256'):
        found={}
        for r in rows:
            if found.setdefault(r[fld],r['split'])!=r['split']:raise ValueError(f'{fld} leakage')
    return rows


def fit_audio_transform(rows):
    sample=[];w=[]
    groups=Counter((r['domain'],r['group']) for r in rows)
    for r in rows:
        with np.load(checked_asset({'path':r['base'],'sha256':r['base_sha256']})) as f:
            base=f['x' if r['domain']=='fd' else 'x30']
        with np.load(checked_asset({'path':r['timeline'],'sha256':r['timeline_sha256']})) as f:
            z=f['muq'];p=np.column_stack((f['sources'].reshape(-1,16),f['mixture']))
        def representative(x):
            return x[np.linspace(0,len(x)-1,64).round().astype(int)].astype(float)
        sample.append(np.column_stack(tuple(map(representative,(base,z,p)))))
        ng=sum(d==r['domain'] for d,_ in groups)
        w.extend([.5/(ng*groups[r['domain'],r['group']]*64)]*64)
    x=np.concatenate(sample);wt=np.asarray(w)
    mean=wt@x;std=np.maximum(np.sqrt(wt@(x-mean)**2),1e-4)
    muq=np.clip((x[:,92:1116]-mean[92:1116])/std[92:1116],-12,12)
    _,basis=np.linalg.eigh(muq.T@(muq*wt[:,None]))
    return {'source_mean':mean.astype('f'),'source_std':std.astype('f'),'muq_projection':basis[:,-32:].astype('f')}


def tracks(rows,pca):
    audio=[];poses=[];masks=[];simple=[];meta=[]
    for r in rows:
        x,rms,bpm,full_level,_=music(r,pca)
        with np.load(checked_asset({'path':r['pose'],'sha256':r['pose_sha256']})) as f:
            if r['domain']=='fd':
                xy=project_world(f['joints']); valid=np.isfinite(xy).all(-1);t=np.arange(len(xy))/30
            else:xy,valid,t=f['pose'],f['mask'],f['time']
        t,q,edge=native_endpoints(t,xy,valid)
        s0=int(round(t[0]*30))
        if not np.allclose(t,np.arange(len(t))/30+s0/30,atol=1e-5,rtol=0):raise ValueError('Unaligned native clock')
        start=4*math.ceil(max(0,s0)/4)
        aidx=np.arange(start,min(len(x),s0+len(q)-1)-3,4);pi=aidx-s0
        if not len(pi):continue
        ix=pi[:,None]+np.arange(4)
        m=edge[ix].all(1)
        pts=q[ix].mean(1);vel=(q[pi+4]-q[pi])*7.5
        v=np.concatenate((pts,vel),-1).astype('f')
        ai=aidx[:,None]+np.arange(4);a=x[ai].mean(1)
        level=10*np.log10(np.maximum((rms[ai].astype(float)**2).mean(1),1e-12))
        audio_simple=np.column_stack((level, np.diff(level,prepend=level[0]), a[:,77], np.full(len(a),np.log(bpm)))).astype('f')
        for lo in range(0,len(a)-LEN+1,LEN//2):
            sl=slice(lo,lo+LEN); mask=m[sl]
            if mask.mean(0).min()<.70:continue
            power=(v[sl,:,2:]**2).sum(-1)
            e=float(.5*np.log(max(1e-8,power[mask].mean())))
            if e < -5 or not np.isfinite(v[sl][mask]).all():continue
            meta.append({'domain':r['domain'],'record':r['key'],'group':r['group'],'wav':r['wav_sha256'],
                         'pose':r['pose_sha256'],'frame':int(aidx[lo]),'bpm':bpm,'level':float(10*np.log10(np.maximum(1e-12,np.mean(10**(level[sl]/10))))),
                         'motion_log_rms':e,'coverage':mask.mean(0).tolist()})
            audio.append(a[sl]);poses.append(v[sl]);masks.append(mask);simple.append(audio_simple[sl])
    return {'a':np.asarray(audio,dtype='f'),'p':np.asarray(poses,dtype='f'),'m':np.asarray(masks,dtype=bool),
            's':np.asarray(simple,dtype='f'),'meta':meta}


def motion_features(p,mask,normalized):
    """Interpolate the diagnostic input only; every paired alternative shares exactly the same mask."""
    p=np.array(p,copy=True);t=np.arange(LEN)
    e=np.sqrt(max(1e-10,(p[:,:,2:]**2).sum(-1)[mask].mean()))
    for j in range(4):
        good=mask[:,j]
        if good.sum()<2:raise ValueError('Insufficient observed limb')
        for col in range(4):
            if col<2:p[:,j,col]-=p[good,j,col].mean()
            if not good.all():p[~good,j,col]=np.interp(t[~good],t[good],p[good,j,col])
    if normalized:p/=e
    speed=np.sqrt(np.maximum(0,(p[:,:,2:]**2).sum(-1)))
    return np.clip(np.concatenate((p.reshape(LEN,16),speed),1),-10,10).astype('f')


def fixed_simple(ds):
    xx=[];yy=[];ww=[]
    counts=Counter(r['group'] for r in ds['meta'])
    nd=Counter({d:len({r['group'] for r in ds['meta'] if r['domain']==d}) for d in DOMAINS})
    for i,r in enumerate(ds['meta']):
        val=np.sqrt(np.maximum(0,(ds['p'][i,:,:,2:]**2).sum(-1)))
        good=ds['m'][i];mask=good.sum(1)>=2
        y=np.log(np.maximum(1e-4,(val*good).sum(1)/good.sum(1).clip(1)))
        xx.append(ds['s'][i,mask]);yy.append(y[mask]);ww.append(np.full(mask.sum(),1/(nd[r['domain']]*counts[r['group']]*mask.sum()*2)))
    x=np.concatenate(xx).astype(float);y=np.concatenate(yy);w=np.concatenate(ww);w/=w.sum()
    mu=w@x;sd=np.sqrt(w@(x-mu)**2).clip(.0001);x=(x-mu)/sd
    weight=np.linalg.solve(x.T@(x*w[:,None])+.1*np.eye(x.shape[1]),x.T@(w*(y-w@y)))
    return mu,sd,weight,float(w@y)


def sample_index(meta):
    group=defaultdict(list)
    for i,r in enumerate(meta):group[r['domain'],r['group'],r['record']].append(i)
    by_dom={d:defaultdict(list) for d in DOMAINS}
    for (dom,g,rec),ii in group.items():
        if any(meta[ii[-1]]['frame']-meta[i]['frame']>=240 for i in ii):
            by_dom[dom][g].append(np.array(ii))
    return by_dom


def schedule(ds):
    rng=np.random.default_rng(0);by_dom=sample_index(ds['meta']); seq=[]
    frames=np.array([r['frame'] for r in ds['meta']])
    for step in range(STEPS):
        groups=by_dom[DOMAINS[step%2]]
        selected=rng.choice(sorted(groups),BATCH,replace=False)
        ii=[]
        for g in selected:
            rec=groups[g][rng.integers(len(groups[g]))]
            safe=rec[(np.abs(frames[rec]-frames[rec[0]])>=240)|(np.abs(frames[rec]-frames[rec[-1]])>=240)]
            u=int(rng.choice(safe));other=rec[np.abs(frames[rec]-frames[u])>=240]
            ii.extend([u,int(rng.choice(other))])
        seq.append(ii)
    return np.asarray(seq)


def matched_queries(ds):
    meta=ds['meta']; record=defaultdict(list)
    for i,r in enumerate(meta):record[r['domain'],r['group'],r['record']].append(i)
    queries=[]; eligible=Counter()
    logb=np.log([r['bpm'] for r in meta]); e=np.array([r['motion_log_rms'] for r in meta]);lev=np.array([r['level'] for r in meta])
    g=np.array([r['group'] for r in meta]);d=np.array([r['domain'] for r in meta])
    f=np.array([r['frame'] for r in meta])
    cov=ds['m'].mean(1)
    for (dom,grp,rec),ii in sorted(record.items()):
        for i in np.asarray(ii)[np.linspace(0,len(ii)-1,min(12,len(ii))).round().astype(int)]:
            eligible[dom]+=1
            shared=(abs(e-e[i])<=np.log(1.5)) & (abs(lev-lev[i])<=5) & (np.max(abs(cov-cov[i]),1)<=.2)
            same=np.asarray(ii);same=same[(abs(f[same]-f[i])>=240)&shared[same]]
            other=np.flatnonzero((d==dom)&(g!=grp)&shared&(abs(logb-logb[i])<=np.log(1.12)))
            cost=((logb-logb[i])/.06)**2 + ((lev-lev[i])/3)**2 + ((e-e[i])/.3)**2
            same=same[np.argsort(cost[same],kind='stable')][:12];other=other[np.argsort(cost[other],kind='stable')][:48]
            used=None
            for j in same:
                mask=ds['m'][i]&ds['m'][j]
                for k in other:
                    if (mask&ds['m'][k]).mean(0).min()>=.50:
                        used=(int(i),int(j),int(k));break
                if used:break
            if used:queries.append(used)
    return np.array(queries),eligible


def cov_geometry(h):
    x=np.asarray(h,float)
    x=x.mean(1)
    u=x/np.linalg.norm(x,axis=1).clip(1e-9)[:,None]
    k=np.triu_indices(min(512,len(x)),1);cos=(u[:512]@u[:512].T)[k]
    z=np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    p=z/z.sum().clip(1e-20);p=p[p>0]
    return {'rank':float(np.exp(-np.dot(p,np.log(p)))) if len(p) else 0.,
            'median_cos':float(np.median(cos)), 'duplicates':int(len(x)-len(np.unique(x,axis=0)))}


def train_one(model,ds,plan,arm,root):
    meta=ds['meta'];opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.001)
    data=torch.from_numpy(ds['a']); raw=[];norm=[]
    for p,m in zip(ds['p'],ds['m']):
        raw.append(motion_features(p,m,False));norm.append(motion_features(p,m,True))
    raw=torch.from_numpy(np.stack(raw));norm=torch.from_numpy(np.stack(norm))
    grp=np.array([r['group'] for r in meta]);b=np.log([r['bpm'] for r in meta]);e=np.array([r['motion_log_rms'] for r in meta]);v=np.array([r['level'] for r in meta])
    losses=[]
    for step,idx in enumerate(plan):
        if len(set(idx))!=len(idx) or len(set(grp[idx]))!=BATCH:raise ValueError('Duplicate TRAIN example or group')
        same=grp[idx,None]==grp[idx][None,:]; diag=np.eye(len(idx),dtype=bool)
        other=~same
        standard=other|diag
        dist=(np.subtract.outer(b[idx],b[idx])/.06)**2+(np.subtract.outer(e[idx],e[idx])/.3)**2+(np.subtract.outer(v[idx],v[idx])/3)**2
        nearest=np.where(other,dist,np.inf).argsort(1)[:,:4]
        hard=same.copy();np.put_along_axis(hard,nearest,True,axis=1);hard=hard|hard.T
        ax=model.audio(data[idx])[1];vals=[]
        for input_motion in (raw, raw if arm=='incumbent' else norm):
            z=model.matrix(ax,model.motion(input_motion[idx])[1])/.12
            logits=z.masked_fill(~torch.from_numpy(standard if arm=='incumbent' else hard),-1e4)
            labels=torch.arange(len(idx))
            vals.append(.5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels)))
        loss=torch.stack(vals).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        losses.append([float(i.detach()) for i in vals])
    path=root/f'{arm}.pt';torch.save(model.state_dict(),path)
    np.savez_compressed(root/f'{arm}_losses.npz',loss=np.asarray(losses))
    return {'checkpoint':str(path.resolve()),'sha256':sha(path),'last_loss':losses[-1],'steps':len(plan)}


def correlation(a,b):
    a=a-a.mean();b=b-b.mean()
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))


def fair(scores):
    return np.where(scores>1e-7,1.,np.where(scores< -1e-7,0.,.5))


@torch.inference_mode()
def evaluate(model,ds,queries,simple):
    # Compute each triplet with identical observed joint/time support, in BOTH choice directions.
    model.eval();records=[];a_h=[];a_z=[];m_h=[];m_z=[]
    for start in range(0,len(queries),48):
        tr=queries[start:start+48];aas=[];mms=[];raws=[];ss=[]
        for ii in tr:
            mask=np.all(ds['m'][ii],axis=0);ma=[];mr=[]
            for j in ii:
                ma.append(motion_features(ds['p'][j],mask,True));mr.append(motion_features(ds['p'][j],mask,False))
            mms.extend(ma);raws.extend(mr);aas.extend(ds['a'][ii])
            mu,sd,w,b=simple
            pred=(ds['s'][ii]-mu)/sd@w+b
            env=np.log(np.maximum(1e-4,[m[:,-4:].mean(1) for m in ma]))
            ss.append([[correlation(x,y) for y in env] for x in pred])
        ah,az=model.audio(torch.from_numpy(np.stack(aas)));mh,mz=model.motion(torch.from_numpy(np.stack(mms)))
        _,rz=model.motion(torch.from_numpy(np.stack(raws)))
        for seq,dest in ((ah,a_h),(az,a_z),(mh,m_h),(mz,m_z)):dest.append(seq[::3].cpu().numpy())
        def pairs(x,y):
            x=x.view(-1,3,x.shape[-2],x.shape[-1]);y=y.view(-1,3,y.shape[-2],y.shape[-1])
            return np.stack([model.pair(x[:,i],y[:,j]).numpy() for i,j in ((0,0),(1,0),(0,1),(2,0),(0,2))],1)
        n=pairs(az,mz);r=pairs(az,rz);s=np.asarray(ss)[:,[0,1,0,2,0],[0,0,1,0,2]]
        for k,q in enumerate(tr):
            records.append({'i':int(q[0]),'shift':int(q[1]),'donor':int(q[2]),
                            'score':n[k].tolist(),'raw':r[k].tolist(),'simple':s[k].tolist()})
    dom=np.array([ds['meta'][int(q[0])]['domain'] for q in queries])
    geom={d+'/'+k:cov_geometry(np.concatenate(v)[dom==d]) for d in DOMAINS
          for k,v in [('audio_native',a_h),('audio_projected',a_z),('motion_native',m_h),('motion_projected',m_z)]}
    return records,geom


def aggregate(records,meta,field,partition):
    allres={}
    for dom in DOMAINS:
        groups=defaultdict(list)
        for idx,row in enumerate(records):
            m=meta[row['i']]
            if m['domain']!=dom:continue
            s=np.array(row[field]);acc=fair(s[0]-s[1:])
            salt=int(key('v12-permute/'+m['group']+'/'+str(m['frame'])+'/'+m['record'])[:8],16)
            flip=(np.array([(salt>>j)&1 for j in (0,1,2,3)])==0)
            groups[m['group']].append(np.r_[acc,np.where(flip,1-acc,acc)])
        vals=np.array([np.mean(v,0) for v in groups.values()])
        if len(vals)<2:raise ValueError('Insufficient matched group coverage')
        rng=np.random.default_rng(0);bs=rng.integers(len(vals),size=(2000,len(vals)))
        out={}
        for name,ids in [('shift',(0,1)),('donor',(2,3))]:
            g=vals[:,ids].mean(1);boot=np.mean(g[bs],1)
            out[name]={'accuracy':float(g.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
                       'directions':vals[:,ids].mean(0).tolist(),'permutation':float(vals[:,np.array(ids)+4].mean()),
                       'positive_groups':int(np.sum(g>.5)),'measured':len(vals),'total':partition[dom],
                       'n_queries':sum(map(len,groups.values()))}
        allres[dom]=out
    return allres

def smoke():
    torch.manual_seed(0); model=DanceCompatibility()
    a=torch.randn(12,60,144);m=torch.randn(12,60,20)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(2):
        z=model(a,m);loss=F.cross_entropy(z,torch.arange(12));opt.zero_grad();loss.backward();opt.step()
    assert model.motion.input.weight.grad.norm()>0 and model.audio.project[-1].weight.grad.norm()>0
    z=torch.randn(6,60,32);assert torch.allclose(model.pair(z,z),torch.ones(6),atol=1e-5)
    assert np.all(fair(np.zeros(5))==.5)
    print('engineering_smoke: 2 finite gradient updates, direct score and tie checks passed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['smoke','pilot','confirmation'])
    p.add_argument('--protocol',type=Path);p.add_argument('--out',type=Path);p.add_argument('--lock',type=Path);args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    if args.stage=='smoke':smoke();return
    from threadpoolctl import threadpool_limits
    blas=threadpool_limits(limits=4)
    args.out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(args.protocol.read_text())
    if protocol['fit_seed']!=0 or protocol['steps']!=STEPS:raise ValueError('Frozen settings drift')
    if sha(__file__)!=protocol['code_sha256'] or sha(ARCH)!=protocol['model_code_sha256']:raise ValueError('Frozen code drift')
    rows=api(); partition={d:len({r['group'] for r in rows if r['domain']==d and r['split']==args.stage}) for d in DOMAINS}
    fit=[r for r in rows if r['split']=='fit'];test=[r for r in rows if r['split']==args.stage]
    init=DanceCompatibility(); init_state={k:v.detach().clone() for k,v in init.state_dict().items()}
    if args.stage=='pilot':
        pca=fit_audio_transform(fit);np.savez_compressed(args.out/'fit_transform.npz',**pca)
        ds=tracks(fit,pca);schedule_ids=schedule(ds)
        sequence=[{k:r[k] for k in ('domain','record','group','wav','pose','frame')} for r in ds['meta']]
        save(args.out/'training_windows.json',sequence)
        np.savez_compressed(args.out/'batch_plan.npz',indices=schedule_ids)
        mu,sd,w,b=fixed_simple(ds);np.savez_compressed(args.out/'simple.npz',mu=mu,sd=sd,w=w,b=b)
        simple=(mu,sd,w,b)
        torch.save(init_state,args.out/'untrained.pt')
        checkpoints={'untrained':{'checkpoint':str((args.out/'untrained.pt').resolve()),'sha256':sha(args.out/'untrained.pt')}}
        for arm in ('incumbent','hard'):
            m=DanceCompatibility();m.load_state_dict(init_state);m.train()
            checkpoints[arm]=train_one(m,ds,schedule_ids,arm,args.out)
        del ds
    else:
        if not args.lock:raise ValueError('No immutable pilot selection lock')
        lock=json.loads(args.lock.read_text());pilot=Path(lock['pilot'])
        if sha(pilot)!=lock['pilot_sha256'] or not lock['eligible']:raise ValueError('Invalid lock')
        prev=json.loads(pilot.read_text())
        if prev['selected']!=lock['selected'] or prev['protocol_sha256']!=sha(args.protocol):raise ValueError('Pilot/lock mismatch')
        with np.load(checked_asset(prev['transform'])) as d:pca={k:d[k] for k in d.files}
        with np.load(checked_asset(prev['simple_fit'])) as d:simple=tuple(d[k] for k in ('mu','sd','w','b'))
        checkpoints={a:prev['checkpoints'][a] for a in dict.fromkeys(('untrained','incumbent',lock['selected']))}
    check=tracks(test,pca);queries,total=matched_queries(check)
    if not len(queries):raise ValueError('Missing matched comparisons')
    save(args.out/'evaluation_windows.json',check['meta']);np.savez_compressed(args.out/'queries.npz',indices=queries)
    metrics={};geometry={}
    for arm,ref in checkpoints.items():
        ck=Path(ref['checkpoint'])
        if sha(ck)!=ref['sha256']:raise ValueError('Changed checkpoint')
        model=DanceCompatibility();model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        pred,geometry[arm]=evaluate(model,check,queries,simple)
        save(args.out/(arm+'_predictions.json'),pred);metrics[arm]=aggregate(pred,check['meta'],'score',partition)
        metrics[arm+'_raw']=aggregate(pred,check['meta'],'raw',partition)
        if arm=='untrained':metrics['simple']=aggregate(pred,check['meta'],'simple',partition)
    checks={}
    def conditions(arm):
        conditions={}
        for d in DOMAINS:
            for kind in ('shift','donor'):
                cell=metrics[arm][d][kind]
                floor=max(.5,metrics['untrained'][d][kind]['accuracy'],metrics['simple'][d][kind]['accuracy'])
                conditions[d+'_'+kind]=bool(cell['measured']>=.80*cell['total'] and cell['accuracy']>=.58 and
                         cell['ci95'][0]>.50 and cell['accuracy']>=floor+.03 and min(cell['directions'])>.5
                         and abs(cell['permutation']-.5)<=.10)
        conditions['geometry']=all(v['rank']>=5 and v['median_cos']<.95 and v['duplicates']==0 for v in geometry[arm].values())
        return conditions
    for arm in checkpoints:
        if arm!='untrained':checks[arm]=conditions(arm)
    available=[arm for arm,v in checks.items() if all(v.values())]
    def primary(arm):return min(metrics[arm][d][kind]['accuracy'] for d in DOMAINS for kind in ('shift','donor'))
    selected=max(available,key=lambda arm:(primary(arm),arm=='incumbent')) if available else None
    if args.stage=='confirmation':selected=lock['selected'] if lock['selected'] in available else None
    report={'stage':args.stage,'protocol':str(args.protocol.resolve()),'protocol_sha256':sha(args.protocol),
            'corpus':str(CORPUS),'corpus_sha256':CORPUS_SHA,'source_counts':{d:{s:len({r['group'] for r in rows if r['domain']==d and r['split']==s})
                   for s in ('fit','pilot','confirmation')} for d in DOMAINS},
            'checkpoints':checkpoints,'metrics':metrics,'geometry':geometry,'gates':checks,'selected':selected,
            'evaluation_manifest_sha256':sha(args.out/'evaluation_windows.json'),'queries_sha256':sha(args.out/'queries.npz'),
            'match_eligible_before_pairing':total,'n_queries':len(queries),'device':str(next(model.parameters()).device),
            'torch':torch.__version__,'duplicate_policy':'Distinct physical windows, canonical IDs and wav/pose hashes group-disjoint; same-group negative only nonoverlapping from same recording, standard excludes it from negatives; alternative owns the shift treatment.',
            'mask_policy':'Common triple intersection in both directions and all features, no mask or absolute time input; ties mean 0.5.',
            'confirmation_opened':args.stage=='confirmation'}
    if args.stage=='pilot':
        for name,path in [('transform','fit_transform.npz'),('simple_fit','simple.npz'),('window_manifest','training_windows.json'),('batch_plan','batch_plan.npz')]:
            report[name]={'path':str((args.out/path).resolve()),'sha256':sha(args.out/path)}
    save(args.out/'REPORT.json',report)
    print(json.dumps({'stage':args.stage,'selected':selected,'gates':checks,'primary':{arm:primary(arm) for arm in checkpoints}},indent=2),flush=True)
    if selected and args.stage=='pilot':
        save(args.out/'LOCK.json',{'eligible':True,'selected':selected,'pilot':str((args.out/'REPORT.json').resolve()),
                                   'pilot_sha256':sha(args.out/'REPORT.json'),'weights_sha256':checkpoints[selected]['sha256'],
                                   'confirmation':'Fixed original heldout canonicals; same snapshot, no new seeds or refits.'})


if __name__=='__main__':main()
