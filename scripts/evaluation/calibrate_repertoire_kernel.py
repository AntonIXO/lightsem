"""Prospective human population and clock calibration for the V18 repertoire loss."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd

from lightsem.dance.baseline import sha
from lightsem.eval.native_repertoire_kernel import BINS, anatomical_velocity, normalized_flat, window_features
from lightsem.eval.repertoire_local_kernel import local_scores
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from scripts.evaluation.audit_annotated_dance_style import CentroidClassifier, unit
from scripts.evaluation.calibrate_repertoire_differences import ACTORS, CLASSES, FROZEN, REPEATS, checked, phase, summaries

WIDTHS=(2,4,6)


def lin(n,k=24):
    return np.unique(np.linspace(0,n-1,min(n,k)).round().astype(int))


def sha_text(x):
    return hashlib.sha256(x.encode()).hexdigest()


def data(source,actors):
    records=[]
    for row in source:
        a=actors[row['key']]
        if row['group']!=a['group'] or row['wav_sha256']!=a['wav_sha256'] or a['partition']!='train':
            raise ValueError('Actor split or waveform mismatch')
        tl=MusicTimeline.load(checked(a['timeline'],a['timeline_sha256']))
        if tl.metadata['input_sha256']!=row['wav_sha256'] or tl.metadata.get('intervention') is not None:
            raise ValueError('Timeline is not original audio')
        with np.load(checked(a['pose'],a['pose_sha256'])) as z:
            v=anatomical_velocity(torch.as_tensor(z['joints']).float()).numpy()
        with np.load(checked(a['base'],a['base_sha256'])) as z:
            on=np.array(z['x'][:,77],dtype=np.float32)
        m=tl.muq.astype(np.float32)
        global_audio=np.r_[m.mean(0,dtype=np.float64),m.std(0,dtype=np.float64)]
        n=min(len(v),len(on),len(tl.time)); t=np.arange(n)/30
        j=np.searchsorted(tl.muq_time,t).clip(1,len(m)-1)
        w=((t-tl.muq_time[j-1])/(tl.muq_time[j]-tl.muq_time[j-1])).clip(0,1).astype(np.float32)
        m=m[j-1]+(m[j]-m[j-1])*w[:,None];mix=tl.mixture[:n].astype(np.float64)
        bpm=np.log(60/np.median(np.diff(tl.beats)));loud=np.log(np.sqrt(np.mean(mix[:,0]**2)).clip(1e-8))
        rec=dict(group=row['group'],style=int(np.where(CLASSES==row['label']['style1'])[0][0]),key=row['key'],
                 match=np.array([bpm,loud]),global_audio=global_audio,log_effort=float(np.log(np.mean(v[:n]**2).clip(1e-10))*.5), windows={})
        for sec in WIDTHS:
            f=int(sec*30); count=n//f
            block=lambda x: x[:count*f].reshape((count,f)+x.shape[1:])
            feat=window_features(torch.from_numpy(block(v))).numpy().astype(np.float32)
            base=block(mix[:,0]); centers=(np.arange(count)+.5)*sec
            nuis=np.column_stack((np.full(count,bpm),np.full(count,loud),np.log(np.mean(base**2,1).clip(1e-10))*.5,
                                  np.std(np.log(base.clip(1e-8)),axis=1),phase(centers,tl.beats),phase(centers,tl.downbeats)))
            onflux=np.stack((on[:n],mix[:,3]),axis=1)
            temporal=onflux[:count*f].reshape(count,BINS,f//BINS,2).mean(2).reshape(count,-1)
            muq=block(m); muqmean=muq.mean(1)
            rec['windows'][sec]=dict(x=feat, nuisance=nuis, onflux=temporal,
                                      muq=muqmean-muqmean.mean(0),change=muq[:,:f//2].mean(1)-muq[:,f//2:].mean(1))
        records.append(rec)
    return records


def sqdist(x,y):
    d=(x*x).sum(-1)[:,None]+(y*y).sum(-1)[None,:]-2*x@y.T
    return np.maximum(d,0)


def kernel(x,y,sigma):
    d=sqdist(x,y)
    return sum(np.exp(d*(-.5/(sigma*t)**2)) for t in (.5,1.,2.))/3


def kernel_block_means(k,left,right):
    return np.stack([np.stack([float(k[np.ix_(a['idx'],b['idx'])].mean(dtype=np.float64)) for b in right]) for a in left])


def class_gram(k,train):
    labels=np.array([r['style'] for r in train]);g=np.zeros((4,4));c=np.zeros((4,len(train)))
    for i in range(4):
        ids=labels==i;c[i,ids]=1/ids.sum()
        for j in range(4):
            block=k[np.ix_(ids,labels==j)].astype(float)
            if i==j:
                n=len(block)
                if n<2:raise ValueError('No distinct compositions in class')
                g[i,j]=(block.sum()-np.trace(block))/(n*(n-1))
            else:g[i,j]=block.mean()
    return g,c


def fold_data(train0,test0,sec,seed=0):
    train=[];test=[];start=0
    for part,src,trim in ((train,train0,True),(test,test0,False)):
        for r in src:
            s=r['windows'][sec]; ids=lin(len(s['x'])) if trim else np.arange(len(s['x']))
            row={k:r[k] for k in ('key','group','style','match','global_audio','log_effort')}
            row.update({k:val[ids] for k,val in s.items()});row['idx']=np.arange(start,start+len(ids))
            start+=len(ids);part.append(row)
    mean0=np.stack([r['x'].mean((0,1),dtype=np.float64) for r in train]).mean(0)
    var0=np.stack([np.mean((r['x']-mean0)**2,axis=(0,1)) for r in train]).mean(0)
    mean=torch.tensor(mean0,dtype=torch.float32);sd=torch.tensor(var0**.5,dtype=torch.float32)
    normalize=lambda x:normalized_flat(torch.from_numpy(x).float(),mean,sd).numpy()
    everything=train+test
    matchsd=np.stack([r['match'] for r in train]).std(0).clip(1e-5)
    esd=np.std([r['log_effort'] for r in train]).clip(1e-5)
    for r in everything:
        r['z']=normalize(r['x']);r['match']=r['match']/matchsd
        r['match_actor']=np.r_[r['match'],r['log_effort']/esd]
    # Median kernel distance from a reproducible population of cross-composition pairs.
    rng=np.random.default_rng(seed)
    left=rng.integers(len(train),size=4096);right=(left+rng.integers(1,len(train),size=len(left)))%len(train)
    d=[]
    for i,j in zip(left,right):
        a,b=train[i]['z'],train[j]['z']
        d.append(np.linalg.norm(a[rng.integers(len(a))]-b[rng.integers(len(b))]))
    sigma=float(np.median(d))
    if not np.isfinite(sigma) or sigma<=1e-6:raise ValueError('Collapsed TRAIN reference descriptors')
    # Independent window subbin permutation. All marginal subbins are preserved.
    z=np.concatenate([r['z'] for r in everything])
    shuffled=[]
    for r in train:
        x=r['x']; perm=np.argsort(rng.random((len(x),BINS)),axis=1)
        shuffled.append(normalize(np.take_along_axis(x,perm[:,:,None],axis=1)))
    zsh=np.concatenate(shuffled)
    # Local audio descriptors are standardized on reference groups only.
    locals_=np.concatenate([r['muq'] for r in train])
    weight=np.concatenate([np.full(len(r['muq']),1/(len(r['muq'])*len(train)),np.float32) for r in train])
    _,_,v=randomized_svd((locals_-weight@locals_)*np.sqrt(weight[:,None]),n_components=16,n_iter=3,random_state=0)
    for r in everything:
        r['local']=np.column_stack((r['muq']@v.T,r['change']@v.T,r['onflux'],r['nuisance']))
    for key in ('local','nuisance'):
        mu=np.stack([r[key].mean(0) for r in train]).mean(0)
        scale=np.stack([np.mean((r[key]-mu)**2,axis=0) for r in train]).mean(0)**.5
        for r in everything:r[key]=((r[key]-mu)/scale.clip(1e-4)).clip(-6,6)
    return train,test,z,zsh,sigma,normalize


def soft(clf,x):
    logits=(unit(clf.project(x))@clf.centroids.T)/.25
    e=np.exp(logits-logits.max());return e/e.sum()


def nearest(tracks,target,key,other_class=False):
    rows=[r for r in tracks if r['group']!=target['group'] and (not other_class or r['style']!=target['style'])]
    return min(rows,key=lambda r:(np.sum((r[key]-target[key])**2),r['group']))


def dispersion_class_mmd(train,test,ktr,ktx,ktt,post):
    g,weights=class_gram(ktr,train);out={}
    for c in range(4):
        ids=[i for i,r in enumerate(test) if r['style']==c]
        yy=ktt[np.ix_(ids,ids)]
        yyu=(yy.sum()-np.trace(yy))/(len(ids)*(len(ids)-1))
        q=np.mean([post[test[i]['group']] for i in ids],axis=0)
        pi=np.array([r['style'] for r in train]);globalp=np.bincount(pi,minlength=4)/len(pi)
        row={"n_test_distinct":len(ids),"real_real_u":yyu,"actor_dispersion":1-yyu}
        for name,p in [('soft',q),('global',globalp),('oracle',np.eye(4)[c])]:
            xx=float(p@g@p);xy=float(p@weights@ktx[:,ids].mean(1))
            row[name]={"mmd2":xx+yyu-2*xy,"ref_ref_u":xx,"ref_real":xy,"reference_dispersion":1-xx}
        out[str(CLASSES[c])]=row
    return out


def repeated(rec_pairs,actormap,bykey,test,train,kern,normalize,sigma):
    result=[]
    for pair in rec_pairs:
        if pair['group'] not in bykey or pair['status']!='authenticated_pair':continue
        t=bykey[pair['group']]
        def velocity(k):
            a=actormap[k]
            with np.load(checked(a['pose'],a['pose_sha256'])) as z:
                return anatomical_velocity(torch.from_numpy(z['joints']).float())
        av,bv=velocity(pair['a']),velocity(pair['b'])
        starts=np.array(sorted(pair['verified_4s_window_starts']))*30
        bstarts=starts+int(round(30*pair['offset_b_minus_a_seconds']))
        ok=(starts>=0)&(bstarts>=0)&(starts+120<=len(av))&(bstarts+120<=len(bv))
        if ok.sum()<2:continue
        def take(vel,idx):return normalize(window_features(torch.stack([vel[int(i):int(i)+120] for i in idx])).numpy())
        a,b=take(av,starts[ok]),take(bv,bstarts[ok])
        same=[r for r in train if r['style']==t['style']]
        d=nearest(same,t,'match'); other=d['z']
        def stat(x,y):
            kx,ky,xy=kernel(x,x,sigma),kernel(y,y,sigma),kernel(x,y,sigma)
            u=lambda k:(k.sum(dtype=float)-np.trace(k,dtype=float))/(len(k)*(len(k)-1))
            return dict(mmd2=float(u(kx)+u(ky)-2*xy.mean(dtype=float)),cross=float(xy.mean(dtype=float)))
        result.append({"group":pair['group'],"style":t['style'],"waveform_offset_s":pair['offset_b_minus_a_seconds'],
                       "take_a":pair['a'],"take_b":pair['b'],"n_authenticated_windows":int(ok.sum()),
                       "same_composition":stat(a,b),"same_style_other":stat(a,other),"wrong_id":d['group']})
    return result


def evaluate(train0,test0,sec,reps,actormap):
    tr,te,x,xsh,sigma,normalize=fold_data(train0,test0,sec);allr=tr+te
    k=kernel(x,x,sigma)
    song=kernel_block_means(k,allr,allr)
    n=len(tr);ktr,ktx,ktt=song[:n,:n],song[:n,n:],song[n:,n:]
    x_test=np.concatenate([r['z'] for r in te])
    sh_tr=kernel_block_means(kernel(xsh,xsh,sigma),tr,tr)
    # Cross-shuffled columns use absolute test indices; translate them to the test buffer.
    offset=te[0]['idx'][0]
    tsh=[{**r,'idx':r['idx']-offset} for r in te]
    sh_tx=kernel_block_means(kernel(xsh,x_test,sigma),tr,tsh)
    labels=np.array([str(CLASSES[r['style']]) for r in tr])
    style_audio=CentroidClassifier(np.stack([r['global_audio'] for r in tr]),labels,CLASSES)
    nuisance=CentroidClassifier(np.stack([r['match'] for r in tr]),labels,CLASSES)
    oracle_nuis=CentroidClassifier(np.stack([r['match_actor'] for r in tr]),labels,CLASSES)
    post={r['group']:soft(style_audio,r['global_audio']) for r in te}
    pglobal=np.bincount([r['style'] for r in tr],minlength=4)/n
    gm,wclass=class_gram(ktr,tr);gsm,_=class_gram(sh_tr,tr)
    # Supplement: representative whole-recording RKHS embedding, equally sampled on both sides.
    small=[{**r,'idx':r['idx'][lin(len(r['idx']))]} for r in allr]
    embed=kernel_block_means(k,small,small)
    dist=(np.diag(embed)[:,None]+np.diag(embed)[None,:]-2*embed).clip(0)
    scale2=float(np.median(dist[:n,:n][np.triu_indices(n,1)]))
    track_kernel=np.exp(-dist/(2*max(scale2,1e-10)));gtrack,_=class_gram(track_kernel[:n,:n],tr)
    zmean=np.stack([r['z'].mean(0) for r in tr]);records={}
    for j,t in enumerate(te):
        p=post[t['group']];wr=nearest(te,t,'match',True);aw=nearest(te,t,'match_actor',True)
        posteriors={'own':p,'global':pglobal,'nuisance':soft(nuisance,t['match']),
                    'wrong':post[wr['group']], 'actor_nuisance':soft(oracle_nuis,t['match_actor']),
                    'wrong_actor_matched':post[aw['group']],'oracle':np.eye(4)[t['style']]}
        wrong_oracle=np.eye(4)[wr['style']]
        for proportion in (0,.25,.5,.75,1):
            posteriors['corrupt_'+str(proportion)]=(1-proportion)*np.eye(4)[t['style']]+proportion*wrong_oracle
        def scores(g,xref):
            return {name:float(1+q@g@q-2*(q@wclass@xref)) for name,q in posteriors.items()}
        sc=scores(gm,ktx[:,j]);ct=scores(gtrack,track_kernel[:n,n+j])
        z_center=(p@wclass@zmean).reshape(1,-1)
        pred=int(np.argmax(p));d=nearest([r for r in tr if r['style']==pred],t,'match')
        d_i=next(i for i,r in enumerate(tr) if r['group']==d['group'])
        sc['mean']=float(2-2*kernel(z_center,t['z'],sigma).mean(dtype=float))
        sc['copy']=float(2-2*k[d['idx'][len(d['idx'])//2],t['idx']].mean(dtype=float))
        # Distance between a point at the weighted mean track embedding and the target empirical mean.
        ww=p@wclass
        dmu=ww@embed[:n,:n]@ww+embed[n+j,n+j]-2*ww@embed[:n,n+j]
        ct['mean']=float(2-2*np.exp(-max(0,dmu)/(2*scale2)))
        ct['copy']=float(2-2*track_kernel[d_i,n+j])
        sc['shuffled_subbins']=float(1+p@gsm@p-2*p@wclass@sh_tx[:,j])
        sc['shuffled_global']=float(1+pglobal@gsm@pglobal-2*pglobal@wclass@sh_tx[:,j])
        records[t['group']]={'style':t['style'],'wrong_id':wr['group'],'wrong_actor_matched':aw['group'],'clip_source':d['group'],
                             'windows':len(t['idx']),'style_posterior':p.tolist(),'score':sc,'composition_score':ct}
    local=local_scores(tr,te,k,post)
    class_mmd=dispersion_class_mmd(tr,te,ktr,ktx,ktt,post)
    cmmd=dispersion_class_mmd(tr,te,track_kernel[:n,:n],track_kernel[:n,n:],track_kernel[n:,n:],post)
    rep=repeated(reps,actormap,{r['group']:r for r in te},te,tr,k,normalize,sigma) if sec==4 else []
    return records,local,{'clip':class_mmd,'composition':cmmd,'sigma':sigma,'track_sigma2':scale2},rep


def aggregate(rows,local):
    ids=sorted(rows);styles=np.array([str(CLASSES[rows[i]['style']]) for i in ids])
    summary=lambda vals:summaries(vals,styles)
    result={}
    for name in ('score','composition_score'):
        allscores=[rows[i][name] for i in ids]
        results={key:summary([1-s['own']/max(s[key],1e-12) for s in allscores]) for key in allscores[0] if key!='own'}
        means=[float(np.mean([s['corrupt_'+str(c)] for s in allscores])) for c in (0,.25,.5,.75,1)]
        passed=all(results[k]['median']>=min_gain and results[k]['positive']>share*len(ids) and results[k]['ci95'][0]>0
                   for k,min_gain,share in [('global',.02,.6),('nuisance',.02,.6),('wrong',.02,.6),('mean',.05,.5),('copy',.05,.5)])
        result[name]={'relative_reduction':results,'proper_mean_corruption_scores':means,
                      'oracle_monotone':bool(np.all(np.diff(means)>0)),'pass':bool(passed and np.all(np.diff(means)>0))}
    true=[local[i]['scores'] for i in ids]
    relative=summary([min(s[k] for k in ('quarter','half','donor','nuisance','static'))-s['own'] for s in true])
    paired={k:summary([s[k]-s['own'] for s in true]) for k in ('quarter','half','donor','nuisance','static')}
    order=summary([rows[i]['score']['shuffled_subbins']-rows[i]['score']['own'] for i in ids])
    interaction=summary([(rows[i]['score']['shuffled_subbins']-rows[i]['score']['own'])-
                         (rows[i]['score']['shuffled_global']-rows[i]['score']['global']) for i in ids])
    result['local']={'own_vs_strongest':relative,'by_control':paired,'distinct_shift_controls':sum(local[i]['distinct_shift_controls'] for i in ids),
                     'ordered_vs_permuted_subbins':order,'style_specific_order_interaction':interaction,
                     'pass':bool(relative['median']>=.01 and relative['positive']>.6*len(ids) and
                                 relative['ci95'][0]>0 and order['positive']>.5*len(ids) and order['median']>0)}
    return result


def main(args):
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    check=json.loads(args.protocol.read_text())
    for p,h in check['input_hashes'].items():checked(p,h)
    torch.set_num_threads(2);torch.manual_seed(0)
    rows=[r for r in json.loads(FROZEN.read_text())['rows'] if r['split']=='train']
    amap={a['key']:a for a in json.loads(ACTORS.read_text())['entries'] if a['domain']=='fd' and a['partition']=='train'}
    if len(rows)!=109 or len({r['group'] for r in rows})!=109:raise ValueError('Expected 109 canonical compositions')
    rep=[p for p in json.loads(REPEATS.read_text())['pairs'] if p['domain']=='fd' and p['partition']=='train' and p['status']=='authenticated_pair']
    records=data(rows,amap);fold={}
    for c in range(4):
        for i,r in enumerate(sorted([r for r in records if r['style']==c],key=lambda r:sha_text(r['group']))):fold[r['group']]=i%5
    report={'protocol_sha256':sha(args.protocol),'supplement_sha256':sha(args.protocol.with_name('SUPPLEMENT.md')),
            'code_sha256':sha(__file__),'descriptor_sha256':sha('lightsem/eval/native_repertoire_kernel.py'),
            'local_score_sha256':sha('lightsem/eval/repertoire_local_kernel.py'),'composition_folds':fold,'results':{}}
    for sec in (4,2,6):
        raw={};local={};fold_stats=[];repeats=[]
        for i in range(5):
            tr=[r for r in records if fold[r['group']]!=i];te=[r for r in records if fold[r['group']]==i]
            a,b,c,d=evaluate(tr,te,sec,rep,amap);raw.update(a);local.update(b);fold_stats.append(c);repeats.extend(d)
            print('width',sec,'fold',i,'complete',flush=True)
        reduced=aggregate(raw,local);repeat_group=defaultdict(list);style={}
        for r in repeats:
            repeat_group[r['group']].append(r['same_style_other']['mmd2']-r['same_composition']['mmd2']);style[r['group']]=str(CLASSES[r['style']])
        reduced['repeat_same_composition_vs_style_donor']=summaries([np.mean(v) for v in repeat_group.values()],[style[g] for g in repeat_group])
        report['results'][sec]={'summary':reduced,'songs':raw,'local':local,'fold_class_mmd':fold_stats,'repeatability':repeats}
    primary=report['results'][4]['summary'];report['population_pass']=primary['score']['pass'];report['chronology_pass']=primary['local']['pass'];report['composition_supplement_pass']=primary['composition_score']['pass']
    with (out/'REPORT.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print('Primary population',report['population_pass'],'chronology',report['chronology_pass'],'supplement',report['composition_supplement_pass'],sha(out/'REPORT.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
