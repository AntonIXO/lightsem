"""Proper-scoring experiment on next actual movement patterns; no native generation."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from lightsem.dance.baseline import checked_asset,sha
from lightsem.eval.motion_motif_likelihood import evaluate
from lightsem.experiments.native_dynamics.motif_likelihood import SphericalVocabulary,ConditionalMotif

ROOT=Path('/root/lightsem/runs/20261127_motif_likelihood')
DOM=('fd','jd');K=16
PINS=[('PROTOCOL.json','b284b4be4a1cdb7338420353342e5614d1212a04800ae1e4b744eca52599830b'),
      ('SPLIT.json','d640e41f33ac55173b8aaf99d3ffcc51dfb10f6b105e7502a4e1338a21355be4'),
      ('SECONDARY_NUISANCE.json','0e8ab1b45edb835a670e1bb014ee1d2d424887f831746ea0edfcbaa96f576299')]


def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,allow_nan=False,indent=2);f.write('\n')


def bind(path,digest):
    return checked_asset({'path':str(path),'sha256':digest})


def collect(path,splits):
    d=json.loads(Path(path).read_text());data=[]; memberships=defaultdict(set)
    for m in d['entries']:
        if m['split'] not in splits:continue
        with np.load(bind(m['path'],m['sha256']),allow_pickle=False) as f:record={k:f[k] for k in f.files}
        record.update(meta=m)
        if (record['audio'].shape!=(m['windows'],5,144) or record['nuisance'].shape!=(m['windows'],5,17)
                or not np.array_equal(record['time'],np.arange(m['windows']))):
            raise ValueError('Nonphysical input clock or schema')
        for field in ('group','wav_sha256','pose_sha256'):memberships[field,m[field]].add(m['split'])
        data.append(record)
    if any(len(v)>1 for v in memberships.values()):raise ValueError('Group or payload leakage')
    return data,d


def mass(groups,domains):
    g=np.asarray(groups);d=np.asarray(domains)
    count=Counter(zip(d,g)); n={s:len(set(g[d==s])) for s in set(d)}
    return np.asarray([1/(len(n)*n[s]*count[s,j]) for s,j in zip(d,g)])


def target_weights(records):
    features=[];weights=[];groups=[];domains=[]
    for r in records:
        take=r['valid'];x=r['target'][take]
        if len(x):
            features.append(x);groups.extend([r['meta']['group']]*len(x));domains.extend([r['meta']['domain']]*len(x))
    w=mass(groups,domains);return np.concatenate(features),w


def prepare_records(records,vocab):
    for r in records:
        z=r['target'];label,sse=vocab.assign(z)
        r['label']=label;r['sse']=sse;r['rand_sse']=vocab.assign(z,True)[1]
        r['even']=np.where(r['reliability_valid'],vocab.assign(r['even_target'])[0],np.nan)
        r['odd']=np.where(r['reliability_valid'],vocab.assign(r['odd_target'])[0],np.nan)
        similarity=z@vocab.centroids.T
        top=np.sort(similarity,axis=-1)[:,-2:];r['margin']=top[:,1]-top[:,0]
        n=len(z);idx=np.arange(2,n)
        ok=r['valid'][idx]&r['valid'][idx-1]&r['valid'][idx-2]&r['position_end_valid'][idx-1].all(1)&r['nuisance_valid'][idx]
        take=idx[ok]
        r['samples']=take
        h=np.column_stack((r['target'][take-1],r['target'][take-2],
                           np.eye(K,dtype='f')[label[take-1]],np.eye(K,dtype='f')[label[take-2]],
                           r['position_end'][take-1].reshape(-1,8),np.log(r['effector_rms'][take-1].clip(1e-4)),
                           np.log(r['effector_rms'][take-2].clip(1e-4))))
        if not np.isfinite(h).all():raise ValueError('Nonfinite observed history')
        r['history']=h
    return records


def fit_scales(records):
    rs=[r for r in records if len(r['samples'])]
    w=mass([r['meta']['group'] for r in rs for _ in r['samples']],
           [r['meta']['domain'] for r in rs for _ in r['samples']])
    h=np.concatenate([r['history'] for r in rs]).astype(float)
    n=np.concatenate([r['nuisance'][r['samples']] for r in rs]).astype(float)
    hmu=w@h;hs=((w@((h-hmu)**2)).clip(1e-6))**.5
    nmu=w@n.mean(1);ns=(w@((n-nmu)**2).mean(1)).clip(1e-6)**.5
    rng=np.random.default_rng(0);proj=rng.normal(size=(n.shape[-1],144))/np.sqrt(n.shape[-1])
    freq=np.bincount(np.concatenate([r['label'][r['samples']] for r in rs]),weights=w,minlength=K)
    freq=(freq*len(w)+1)/(len(w)+K)
    return {k:np.asarray(v,dtype='f') for k,v in {'hmu':hmu,'hs':hs,'nmu':nmu,'ns':ns,'proj':proj,'freq':freq}.items()}


def standardized(r,sc):
    h=np.clip((r['history']-sc['hmu'])/sc['hs'],-6,6)
    n=np.clip((r['nuisance']-sc['nmu'])/sc['ns'],-6,6)
    return h.astype('f'),n.astype('f')


def train_data(records,sc):
    h=[];n=[];a=[];y=[];gs=[];ds=[];samples=[]
    for r in records:
        idx=r['samples'];hyp,nu=standardized(r,sc);h.append(hyp);n.append(nu[idx])
        a.append(r['audio'][idx]);y.append(r['label'][idx]);gs.extend([r['meta']['group']]*len(idx));ds.extend([r['meta']['domain']]*len(idx))
        samples.extend((r['meta']['key'],int(j)) for j in idx)
    return [torch.from_numpy(np.concatenate(v)) for v in (h,n,a,y)],gs,ds,samples


def batches(groups,domains):
    by={d:defaultdict(list) for d in DOM}
    for i,(g,d) in enumerate(zip(groups,domains)):by[d][g].append(i)
    rng=np.random.default_rng(0);out=[]
    for _ in range(768):
        idx=[]
        for d in DOM:
            for g in rng.choice(sorted(by[d]),16,replace=False):
                pool=by[d][g];idx.extend(rng.choice(pool,4,replace=len(pool)<4))
        out.append(idx)
    return np.asarray(out)


def call(m,h,n,a,role,proj):
    if role=='full' or role=='untrained':sample=a
    elif role=='history_nuisance':sample=n@proj
    elif role=='history':
        n=torch.zeros_like(n);sample=n@proj
    else:raise ValueError(role)
    return m(h,n,sample)


def train(m,data,batch,role,sc):
    torch.manual_seed(0);m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.01)
    losses=[];proj=torch.from_numpy(sc['proj'])
    h,n,a,y=data
    for ids in batch:
        logits=call(m,h[ids],n[ids],a[ids],role,proj)
        loss=F.cross_entropy(logits,y[ids])
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
        losses.append(loss.item())
    return np.asarray(losses)


@torch.inference_mode()
def logits(m,h,n,a,role,sc):
    m.eval();p=torch.from_numpy(sc['proj']);v=[]
    for i in range(0,len(h),256):
        tensors=[torch.from_numpy(np.ascontiguousarray(z[i:i+256],dtype='f')) for z in (h,n,a)]
        v.append(call(m,*tensors,role,p).numpy())
    return np.concatenate(v).astype(float) if v else np.empty((0,K))


def temperature(model,role,records,sc):
    vals=[];truth=[];groups=[];domains=[]
    for r in records:
        take=r['samples'];h,n=standardized(r,sc)
        vals.append(logits(model,h,n[take],r['audio'][take],role,sc));truth.extend(r['label'][take]);groups.extend([r['meta']['group']]*len(take));domains.extend([r['meta']['domain']]*len(take))
    z=np.concatenate(vals);y=np.asarray(truth);w=mass(groups,domains)
    def nll(t):
        zt=z/t
        return float(w@(logsumexp(zt,axis=1)-zt[np.arange(len(zt)),y]))/np.log(2)
    f=minimize_scalar(nll,bounds=(.67,3.),method='bounded',options={'xatol':1e-5})
    return float(f.x),{'temperature':float(f.x),'nll_uncalibrated':nll(1.),'nll_scaled':nll(f.x),'records':len(set(groups)),'examples':len(y)}


def phase(r):
    n=r['nuisance'][:,2]
    return (np.arctan2(n[:,3],n[:,4])/(2*np.pi)) % 1


def db(r):
    return 10*np.log10(np.maximum(1e-12,np.mean(10.**(r['nuisance'][:,:,0].astype(float)/10),axis=1)))


def controls(records):
    """No donor actor or score access; select authentic acoustic windows only."""
    result={};stats={}
    levels={i:db(r) for i,r in enumerate(records)}; phases={i:phase(r) for i,r in enumerate(records)}
    for ix,r in enumerate(records):
        m=r['meta'];opts={}
        for j,d in enumerate(records):
            u=d['meta']
            if u['domain']!=m['domain'] or u['group']==m['group'] or u['wav_sha256']==m['wav_sha256']:continue
            delta_t=abs(np.log(u['bpm']/m['bpm']));delta_e=abs(u['level']-m['level'])
            if delta_t>np.log(1.12) or delta_e>6:continue
            k=(delta_t/.07)**2+(delta_e/3)**2
            old=opts.get(u['group'])
            if old is None or (k,u['key'])<(old[0],records[old[1]]['meta']['key']):opts[u['group']]=(k,j)
        pool=sorted(opts.values(),key=lambda z:(z[0],records[z[1]]['meta']['key']))[:6]
        row=[];n=len(r['audio'])
        for k in r['samples']:
            q=(k+n//4)%n;hh=(k+n//2)%n
            if not (r['nuisance_valid'][q] and r['nuisance_valid'][hh]):continue
            best=None
            for globaldist,j in pool:
                dl=levels[j]-levels[ix][k];dp=np.abs(phases[j]-phases[ix][k]);dp=np.minimum(dp,1-dp)
                keep=np.flatnonzero((abs(dl)<=3)&(dp<=.20)&records[j]['nuisance_valid'])
                if not len(keep):continue
                cost=globaldist+(dl[keep]/2)**2+(dp[keep]/.10)**2
                pick=int(np.argmin(cost));cand=(float(cost[pick]),records[j]['meta']['key'],int(keep[pick]),j)
                if best is None or cand<best:best=cand
            if best is not None:row.append((int(k),int(q),int(hh),int(best[3]),int(best[2])))
        result[ix]=np.asarray(row,dtype=int).reshape(-1,5)
        stats[m['domain']+'/'+m['key']]={'observed_history':len(r['samples']),'matched':len(row),'eligible_donor_groups':[records[j]['meta']['group'] for _,j in pool]}
    return result,stats


def predict(records,sc,vocab,models,temps,out,claims):
    match,support=controls(records);write(out/'match_coverage.json',support)
    outrows=[];pred_export={};qerr={}
    for ix,r in enumerate(records):
        m=r['meta'];ids=match[ix];i,s1,s2,j,si=ids.T;h0,n=standardized(r,sc);pos=np.searchsorted(r['samples'],i);h=h0[pos];a=r['audio'];n0=n[i]
        donor_a=np.stack([records[t]['audio'][z] for t,z in zip(j,si)]) if len(i) else a[:0]
        donor_n=np.stack([records[t]['nuisance'][z] for t,z in zip(j,si)]) if len(i) else r['nuisance'][:0]
        donor_n=np.clip((donor_n-sc['nmu'])/sc['ns'],-6,6).astype('f');donor_n[:,:,15:17]=n0[:,:,15:17]
        n1=n[s1].copy();n2=n[s2].copy();n1[:,:,15:17]=n0[:,:,15:17];n2[:,:,15:17]=n0[:,:,15:17]
        def pr(name,nu,rich):
            return softmax(logits(models[name],h,nu,rich,name,sc)/temps.get(name,1.),axis=1)
        probs={'frequency':np.broadcast_to(sc['freq'],(len(i),K)).copy(),
          'untrained':pr('untrained',n0,a[i]),
          'history_nuisance':pr('history_nuisance',n0,a[i])}
        if 'full' in claims:
            probs.update(full=pr('full',n0,a[i]),shift_quarter=pr('full',n0,a[s1]),shift_half=pr('full',n0,a[s2]),
                         donor=pr('full',n0,donor_a),song_mean=pr('full',n0,np.broadcast_to(a.mean(0,keepdims=True),(len(i),5,144))))
        if 'history_nuisance' in claims:
            probs.update(history=pr('history',n0,a[i]),hn_shift_quarter=pr('history_nuisance',n1,a[i]),
                         hn_shift_half=pr('history_nuisance',n2,a[i]),hn_donor=pr('history_nuisance',donor_n,a[i]))
        y=r['label'][i];single=np.sum((r['target'][i]-sc['single_mean'])**2,axis=1)
        outrows.append({'domain':m['domain'],'key':m['key'],'group':m['group'],'target':y,'probabilities':probs,
                        'split_a':r['even'][i],'split_b':r['odd'][i],'quantization_sse':r['sse'][i],'baseline_sse':single,
                        'random_sse':r['rand_sse'][i],'distance_margin':r['margin'][i],'energy':r['activity_rms'][i],
                        'missingness':1-r['coverage'][i].mean((1,2))})
        prefix=f'{ix}_';pred_export[prefix+'pair_ids']=ids;pred_export[prefix+'target']=y
        for k,v in probs.items():pred_export[prefix+k]=v.astype('f')
        pred_export[prefix+'even']=r['even'][i];pred_export[prefix+'odd']=r['odd'][i]
    np.savez_compressed(out/'predictions.npz',**pred_export)
    write(out/'record_index.json',[{k:r['meta'][k] for k in ('domain','group','key','sha256','wav_sha256')} for r in records])
    return outrows


def run(args):
    torch.manual_seed(0);torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
    cores=threadpool_limits(limits=4)
    for file,pin in PINS:bind(ROOT/file,pin)
    split=json.loads((ROOT/'SPLIT.json').read_text())
    if args.stage=='smoke':
        m=ConditionalMotif(200,17); d=torch.randn(8,200);n=torch.randn(8,5,17);a=torch.randn(8,5,144)
        loss=F.cross_entropy(m(d,n,a),torch.arange(8));loss.backward()
        assert all(float(p.grad.norm())>0 for p in (m.history[0].weight,m.acoustic[0].weight,m.output[-1].weight))
        v=np.random.default_rng(0).normal(size=(128,76));v/=np.linalg.norm(v,axis=1,keepdims=True);cb=SphericalVocabulary.fit(v,np.ones(len(v)))
        assert max(cb.assign(cb.centroids)[1])<1e-5
        print('Engineering control: gradients and exactly recovered true code centers pass.');return
    args.out.mkdir(parents=True,exist_ok=False)
    if args.stage=='pilot':
        allrows,prepared=collect(args.data,('core','calibration','pilot'))
        by={s:[r for r in allrows if r['meta']['split']==s] for s in ('core','calibration','pilot')}
        for d in DOM:
            for s in by:
                if set(split[d][s])!={r['meta']['group'] for r in by[s] if r['meta']['domain']==d}:raise ValueError('Incomplete frozen split')
        x,w=target_weights(by['core']);vocab=SphericalVocabulary.fit(x,w,K)
        for s in by:prepare_records(by[s],vocab)
        sc=fit_scales(by['core']);sc['single_mean']=(w@x).astype('f')
        np.savez_compressed(args.out/'vocabulary.npz',centroids=vocab.centroids,initial=vocab.initial,**sc)
        data,gs,ds,sample_ids=train_data(by['core'],sc);batch=batches(gs,ds)
        np.savez_compressed(args.out/'schedule.npz',indices=batch)
        schedule_meta={'steps':len(batch),'batch':batch.shape[1],'distinct_example_rows':len(set(batch.flatten().tolist())),
                       'core_samples':len(gs),'unique_groups':len(set(gs)),'index_pairs':[list(x) for x in sample_ids]}
        write(args.out/'exposure.json',schedule_meta)
        init=ConditionalMotif(data[0].shape[1],17);initial={k:v.detach().clone() for k,v in init.state_dict().items()}
        models={'untrained':init.eval()};temps={};temp_records={}
        torch.save(initial,args.out/'untrained.pt')
        for name in ('history','history_nuisance','full'):
            m=ConditionalMotif(data[0].shape[1],17);m.load_state_dict(initial)
            ls=train(m,data,batch,name,sc);torch.save(m.state_dict(),args.out/(name+'.pt'))
            np.savez_compressed(args.out/(name+'_loss.npz'),loss=ls)
            temps[name],temp_records[name]=temperature(m,name,by['calibration'],sc)
            models[name]=m.eval()
            print(f'Sealed {name}, temperature={temps[name]:.4f}',flush=True)
        write(args.out/'TEMPERATURES.json',temp_records)
        claims=['full','history_nuisance']; records=by['pilot']
    else:
        lk=json.loads(args.lock.read_text());p=Path(lk['pilot']);bind(p,lk['pilot_sha256']);prev=json.loads(p.read_text())
        claims=lk['claims']
        if not claims or any(prev['scores']['claims_pass'].get(c)!=True for c in claims):raise ValueError('No eligible independent lock')
        parent=p.parent;bundle=np.load(bind(parent/'vocabulary.npz',lk['pins']['vocabulary.npz']));sc={k:bundle[k] for k in bundle.files}
        vocab=SphericalVocabulary(sc.pop('centroids'),sc.pop('initial'));temp_records=json.loads(bind(parent/'TEMPERATURES.json',lk['pins']['TEMPERATURES.json']).read_text())
        temps={k:v['temperature'] for k,v in temp_records.items()}
        records,prepared=collect(args.data,['confirmation']);prepare_records(records,vocab);models={}
        for name in set(['untrained','history_nuisance']+(['full'] if 'full' in claims else [])+(['history'] if 'history_nuisance' in claims else [])):
            m=ConditionalMotif(len(sc['hmu']),17)
            m.load_state_dict(torch.load(bind(parent/(name+'.pt'),lk['pins'][name+'.pt']),map_location='cpu',weights_only=True));models[name]=m.eval()
    outrows=predict(records,sc,vocab,models,temps,args.out,claims)
    result=evaluate(outrows,expected_groups={d:split[d][args.stage] for d in DOM},k=K,bootstrap=2000,seed=0,claims=tuple(claims))
    pins={k:sha(args.out/k) for k in (['vocabulary.npz','untrained.pt','history.pt','history_nuisance.pt','full.pt','TEMPERATURES.json','schedule.npz'] if args.stage=='pilot' else [])}
    out={'stage':args.stage,'source_manifest':str(args.data.resolve()),'data_sha256':sha(args.data),'split_sha256':PINS[1][1],
         'protocol_sha256':PINS[0][1],'secondary_sha256':PINS[2][1],'implementation_sha256':sha(__file__),
         'model_sha256':sha(Path('lightsem/experiments/native_dynamics/motif_likelihood.py')),'evaluator_sha256':sha(Path('lightsem/eval/motion_motif_likelihood.py')),
         'exposed_to_confirmation':args.stage=='confirmation','selected_claims':claims,'temperatures':temp_records,
         'prediction_sha256':sha(args.out/'predictions.npz'),'matching_sha256':sha(args.out/'match_coverage.json'),'pins':pins,'scores':result}
    write(args.out/'REPORT.json',out)
    print(json.dumps({'phase':args.stage,'claims_pass':result['claims_pass']}),flush=True)
    if args.stage=='pilot' and any(result['claims_pass'].values()):
        good=[k for k in claims if result['claims_pass'][k]]
        write(args.out/'LOCK.json',{'claims':good,'pilot':str((args.out/'REPORT.json').resolve()),
                                    'pilot_sha256':sha(args.out/'REPORT.json'),'pins':pins})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('smoke','pilot','confirmation'))
    ap.add_argument('--data',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--lock',type=Path)
    run(ap.parse_args())
