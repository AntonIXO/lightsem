"""Four release-style readouts on real recordings, fit exclusively on FineDance."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,hashlib,math
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly,stft,welch,correlate
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CLASSES=('Breaking','Popping','Hiphop','Jazz')
ROLES=('muq','audio_simple','motion','motion_simple','shuffled_motion','fd_id')
SMPL=(1,2,16,17,18,19,20,21,4,5,7,8)
COCO=(11,12,5,6,7,8,9,10,13,14,15,16)
BANDS=((.25,1),(1,2),(2,4),(4,8),(8,15.001))

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pin(p,d):
    if sha(p)!=d:raise ValueError(f'Digest changed: {p}')
    return Path(p)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def wave_nuisance(path,seconds):
    with sf.SoundFile(path) as f:
        sr=f.samplerate
        x=f.read(round(sr*seconds),dtype='float32',always_2d=True).mean(1)
    g=math.gcd(sr,11025);x=resample_poly(x,11025//g,sr//g)
    freq,t,z=stft(x,fs=11025,nperseg=512,noverlap=384,boundary=None,padded=False)
    magnitude=np.abs(z);power=magnitude**2;total=power.sum(0).clip(1e-12)
    level=10*np.log10(total); centroid=(freq[:,None]*magnitude).sum(0)/magnitude.sum(0).clip(1e-12)
    flux=np.maximum(np.diff(np.log1p(100*magnitude),axis=1),0.).sum(0)
    centered=flux-flux.mean();ac=correlate(centered,centered,mode='full',method='fft')[len(centered)-1:]
    hop=128/11025;lo=round(.3/hop);hi=min(round(1.1/hop)+1,len(ac))
    lag=lo+int(np.argmax(ac[lo:hi])); strength=ac[lag]/max(ac[0],1e-12)
    return np.array([level.mean(),np.std(level),np.quantile(level,.9)-np.quantile(level,.1),np.mean(centroid),
                     np.mean(power[freq<200].sum(0)/total),60/(lag*hop),strength],float)


def music(t,z):
    t=np.asarray(t,dtype=float);z=np.asarray(z,dtype=np.float32)
    if len(t)!=len(z) or z.shape[1]!=1024 or not np.isfinite(z).all() or not np.all(np.diff(t)>0):
        raise ValueError('Invalid genuine native MuQ clock')
    n=min(4,int(np.floor((t[-1]+.041)/8)))
    features=[]
    for j in range(n):
        use=(t>=j*8)&(t<(j+1)*8);a=z[use]
        if len(a)<195:raise ValueError('Incomplete 8s MuQ block')
        features.append(np.r_[a.mean(0),a.std(0)])
    if not features:raise ValueError('No complete 8s audio block')
    return np.mean(features,0),8*n


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)


def actor_velocity(a):
    # 12 common landmarks, in order hips, shoulders, elbows, wrists, knees and ankles.
    midhip=a[:,:2].mean(1);midsh=a[:,2:4].mean(1)
    vertical=midsh-midhip;left=norm(a[:,2]-a[:,3])
    up=norm(vertical-left*np.sum(vertical*left,axis=-1,keepdims=True))
    frontal=norm(np.cross(left,up))
    if min(np.linalg.norm(up,axis=-1).min(),np.linalg.norm(left,axis=-1).min())<.8:
        raise ValueError('Degenerate anatomical axes')
    basis=np.stack((left,up,frontal),axis=1)
    relative=a[:,4:]-a[:,[2,3,2,3,0,1,0,1]]
    fixed_scale=np.median(np.linalg.norm(vertical,axis=1))
    if fixed_scale<1e-6:raise ValueError('Zero observed torso')
    q=np.einsum('tjc,tac->tja',relative/fixed_scale,basis)
    q[:,1::2,0]*=-1  # same anatomical outward coordinate on both sides
    return np.diff(q,axis=0)*30


def spectrum(x):
    f,p=welch(x.astype(float),fs=30,nperseg=min(120,len(x)),axis=0)
    p=p[f>=.25];f=f[f>=.25];total=p.sum(0).clip(1e-12)
    return np.stack([p[(f>=lo)&(f<hi)].sum(0)/total for lo,hi in BANDS],-1)


def descriptors(v):
    speed=np.linalg.norm(v,axis=-1)
    vigor=float(np.sqrt(np.mean(speed**2)));global_series=np.sqrt(np.mean(speed**2,axis=1))
    nuisance=np.r_[np.log(max(vigor,1e-8)),np.std(global_series)/(global_series.mean()+1e-8),
                   np.quantile(global_series,[.1,.5,.9]),spectrum(global_series)]
    v=v/max(vigor,1e-9)
    regions=v.reshape(len(v),4,2,3)
    rs=np.sqrt(np.sum(regions**2,axis=-1).mean(-1)); power=(regions**2).mean((0,2))
    quant=np.quantile(rs,[.1,.5,.9,.98],axis=0)
    pairdot=(regions[:,:,0]*regions[:,:,1]).mean((0,2))
    a=np.sqrt((regions[:,:,0]**2).mean((0,2))*(regions[:,:,1]**2).mean((0,2)))
    spread=rs-rs.mean(0);spread/=np.linalg.norm(spread,axis=0).clip(1e-8)
    cov=(spread.T@spread)[np.triu_indices(4,1)]
    f=np.concatenate([x.reshape(-1) for x in (power,quant,pairdot/a.clip(1e-8),cov,spectrum(rs))])
    return np.nan_to_num(f),nuisance


def motion(positions,kind):
    a=np.asarray(positions,dtype=float)
    if kind=='aist':
        if a.ndim!=3 or a.shape[1:]!=(17,3):raise ValueError('Unexpected AIST format')
        a=a[::2,COCO]
    else:
        if a.ndim!=3 or a.shape[1:]!=(22,3):raise ValueError('Unexpected native format')
        a=a[:,SMPL]
    if not np.isfinite(a).all():raise ValueError('Nonfinite real 3D landmark')
    n=min(4,(len(a)-1)//240)
    if not n:raise ValueError('No complete source motion window')
    raw=[];small=[];shuffled=[]
    for i in range(n):
        v=actor_velocity(a[i*240:i*240+241])
        full,low=descriptors(v);raw.append(full);small.append(low)
        # Same permutation on every recording. Spatial covariance of raw
        # velocities remains unchanged; only temporal signal changes.
        perm=np.random.default_rng(0).permutation(len(v))
        shuffled.append(descriptors(v[perm])[0])
    return {k:np.mean(x,0) for k,x in [('motion',raw),('motion_simple',small),('shuffled_motion',shuffled)]},8*n


def fd_data(p):
    source=Path(p['fd_manifest']);d=read(source);groups=defaultdict(set);out=[];excluded=[]
    for r in d['entries']:
        if r['partition'] in ('train','val') and r['audio_eligible'] and not r['excluded']:
            groups[r['canonical_id']].add(str(r['label']['style2']))
    for r in d['entries']:
        label=r['label']['style2'];g=r['canonical_id']
        if r['partition'] not in ('train','val') or not r['audio_eligible'] or r['excluded'] or label not in CLASSES:continue
        if len(groups[g])!=1:excluded.append(g);continue
        timeline=next(Path(f) for f in r['inputs'] if '/features/timelines/' in f and f.endswith('.npz'))
        meta=read(timeline.with_suffix('.json'))
        pin(timeline,r['inputs'][str(timeline)])
        enc=meta['metadata']['muq'];checkpoint=enc['model_receipt']
        if (enc['layer']!=9 or checkpoint['revision']!='0562a57814f6f8bbd9fdea0a25921a2fce1a841a' or
            checkpoint['artifacts']['model.safetensors']['sha256']!='273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6'
            or meta['metadata']['input_sha256']!=r['wav_sha256']):raise ValueError('Incorrect FD feature identity')
        with np.load(timeline) as z:audio,aw=music(z['muq_time'],z['muq'])
        with np.load(pin(r['path'],r['sha256'])) as z:dynamic,mw=motion(z['joints'],'fd')
        x={'muq':audio,'audio_simple':wave_nuisance(pin(r['wav_path'],r['wav_sha256']),aw),
           'fd_id':np.array([int(r['key'])]),**dynamic}
        out.append({'id':r['key'],'label':CLASSES.index(label),'group':g,'split':r['partition'],'features':x,'support':[aw,mw]})
    return out,sorted(set(excluded))


def fit(rows,role):
    labels=np.array([r['label'] for r in rows]);a=np.stack([r['features'][role] for r in rows])
    groups={c:Counter(r['group'] for r in rows if r['label']==c) for c in range(4)}
    w=np.array([1/(4*len(groups[r['label']])*groups[r['label']][r['group']]) for r in rows])
    if abs(w.sum()-1)>1e-6:raise ValueError('Missing source style')
    mean=w@a;sd=np.sqrt(w@(a-mean)**2).clip(1e-5)
    normalized=((a-mean)/sd).clip(-8,8);_,s,vt=np.linalg.svd(normalized*np.sqrt(w)[:,None],full_matrices=False)
    dim=min(16,int((s>1e-7).sum()))
    if not dim:raise ValueError('Constant source representation')
    basis=vt[:dim].T
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-7).fit(normalized@basis,labels,sample_weight=w*len(rows))
    return dict(mean=mean,sd=sd,basis=basis,coeff=model.coef_,bias=model.intercept_)


def probability(features,model):
    x=((np.asarray(features)-model['mean'])/model['sd']).clip(-8,8)@model['basis']
    return softmax(x@model['coeff'].T+model['bias'],axis=-1)


def external(p,manifest):
    frozen=read(p['aist_frozen']); locked={r['id']:r for r in frozen['rows']};data=read(manifest)
    if set(locked)!={r['id'] for r in data['rows']}:raise ValueError('External corpus membership changed')
    rows=[]
    for q in data['rows']:
        k=q['id'];original=locked[k]
        if q['class_name']!=original['class_name'] or q['wav_sha256']!=original['wav_sha256']:raise ValueError('Frozen target or source drift')
        with np.load(pin(q['muq'],q['muq_sha256'])) as z:audio,aw=music(z['muq_time'],z['muq'])
        waveform=wave_nuisance(pin(q['wav'],q['wav_sha256']),aw)
        actors=[]
        for a in q['takes']:
            if not a['sync']['strict']:continue
            with np.load(pin(a['pose'],a['pose_sha256'])) as z:
                if not np.allclose(z['time60'],np.arange(len(z['time60']))/60,rtol=0,atol=1e-8):raise ValueError('Unexpected AIST source timestamps')
                f,mw=motion(z['world_coco17'],'aist')
            actors.append({'id':a['take'],'dancer':a['dancer'],'seconds':mw,'features':f})
        rows.append(dict(group=k,label=CLASSES.index(q['class_name']),audio={'muq':audio,'audio_simple':waveform},
                         audio_s=aw,actors=actors,independent=bool(q['primary_pair'] and len(actors)==2),
                         source=q['wav_sha256']))
    return rows


def grouped(rows):
    merged={}
    for row in rows:
        key=row['group']
        if key not in merged:merged[key]={'group':key,'label':row['label'],'p':defaultdict(list)}
        if merged[key]['label']!=row['label']:raise ValueError('Mixed song label')
        for role,prob in row['p'].items():merged[key]['p'][role].append(prob)
    return [{'group':v['group'],'label':v['label'],'p':{k:np.mean(a,axis=0).tolist() for k,a in v['p'].items()}} for v in merged.values()]


def metrics(rows,role,nuisance):
    usable=[r for r in rows if role in r['p'] and nuisance in r['p']]
    y=np.array([r['label'] for r in usable]);pred=np.array([np.argmax(r['p'][role]) for r in usable])
    control=np.array([np.argmax(r['p'][nuisance]) for r in usable])
    if len(set(y.tolist()))!=4:return {'unqualified':'missing class','n':len(y)}
    labels=[np.flatnonzero(y==c) for c in range(4)]
    def balanced(hit):return np.mean([hit[ix].mean() for ix in labels])
    hit=pred==y; delta=(pred==y).astype(float)-(control==y).astype(float)
    rng=np.random.default_rng(0);rates=[];gains=[]
    for ix in labels:
        draw=rng.choice(ix,(5000,len(ix)),replace=True)
        rates.append(hit[draw].mean(1));gains.append(delta[draw].mean(1))
    ba=balanced(hit);gap=balanced(delta)
    # Restricted permutation of the fixed held-out WORK labels with class counts preserved.
    perm=np.stack([rng.permutation(y) for _ in range(5000)]);acc=sum(((pred[None]==perm)&(perm==c)).sum(1)/len(ids) for c,ids in enumerate(labels))/4
    tab=np.zeros((4,4),int);np.add.at(tab,(y,pred),1)
    return {'n':len(y),'class_n':[len(a) for a in labels],'bacc':float(ba),'ci95':np.quantile(np.mean(rates,0),[.025,.975]).tolist(),
            'accuracy':float(hit.mean()),'nuisance_bacc':float(balanced(control==y)),'paired_gain':float(gap),
            'paired_gain_ci95':np.quantile(np.mean(gains,0),[.025,.975]).tolist(),'fixed_label_perm_p':float((1+(acc>=ba-1e-10).sum())/5001),
            'class_recall':[float(hit[ix].mean()) for ix in labels],'confusion':tab.tolist()}


def fold(rows,train,roles):
    result=[{'group':r['group'],'label':r['label'],'p':{}} for r in rows]
    for role in roles:
        model=fit(train,role)
        for r,rec in zip(rows,result):rec['p'][role]=probability(r['features'][role],model).tolist()
    return result


def measure(rows):
    return {k:metrics(rows,k,nu) for k,nu in [('muq','audio_simple'),('motion','motion_simple'),('shuffled_motion','motion_simple'),('fd_id','fd_id')] if any(k in r['p'] for r in rows)}


def fit_stage(opts,protocol,out):
    p=read(protocol);out.mkdir(parents=True,exist_ok=False)
    for f,h in p['bindings'].items():pin(f,h)
    rows,ambiguous=fd_data(p);train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='val']
    if {r['group'] for r in train}&{r['group'] for r in dev}:raise ValueError('Source split leak')
    oof=[]
    for g in sorted({r['group'] for r in train}):
        oof.extend(fold([r for r in train if r['group']==g],[r for r in train if r['group']!=g],ROLES))
    val=grouped(fold(dev,train,ROLES));oof=grouped(oof)
    arrays={role+'__'+k:v for role in ROLES for k,v in fit(train,role).items()}
    dest=out/'fd_readouts.npz'
    with dest.open('xb') as f:np.savez_compressed(f,**arrays)
    m=measure(oof);report={'class_order':list(CLASSES),'protocol_sha256':sha(protocol),'procedure_sha256':sha(__file__),
        'weights':str(dest.resolve()),'weights_sha256':sha(dest),'ambiguous_excluded':ambiguous,
        'training_count':len(train),'dev_count':len(dev),'canonical_oof':m,'original_fd_validation':measure(val),'oof_predictions':oof,'dev_predictions':val}
    report['adequate_source_calibration']={k:bool(m[k]['bacc']>=.50 and m[k]['ci95'][0]>.25 and m[k]['paired_gain']>=.10) for k in ('muq','motion')}
    write(out/'FD_CALIBRATION.json',report)
    print('FD calibration',[(k,round(m[k]['bacc'],3),round(m[k]['paired_gain'],3)) for k in ('muq','motion','shuffled_motion','fd_id')],flush=True)


def transfer(args):
    p=read(args.protocol);fd=read(args.fit);weights=pin(fd['weights'],fd['weights_sha256'])
    if fd['protocol_sha256']!=sha(args.protocol):raise ValueError('Source calibration protocol drift')
    for f,h in p['bindings'].items():pin(f,h)
    with np.load(weights) as z:
        model={role:{k.split('__',1)[1]:z[k] for k in z.files if k.startswith(role+'__')} for role in ROLES}
    rows=external(p,args.manifest)
    predictions=[];individual=[];paired_all=[];same_take=[];weak=[]
    for r in rows:
        pa={k:probability(x,model[k]).tolist() for k,x in r['audio'].items()}
        actors=[{'take':a['id'],'dancer':a['dancer'],'seconds':a['seconds'],'p':{k:probability(v,model[k]).tolist() for k,v in a['features'].items()}} for a in r['actors']]
        motion_p={k:np.mean([a['p'][k] for a in actors],0).tolist() for k in ('motion','motion_simple','shuffled_motion')} if len(actors)==2 else {}
        base={'group':r['group'],'label':r['label'],'audio_seconds':r['audio_s']}
        predictions.append({**base,'p':{**pa,**(motion_p if r['independent'] else {})},'actors':actors,'primary_pair':r['independent']})
        paired_all.append({**base,'p':{**pa,**motion_p}})
        if r['independent']:
            # Per-composition paired invariance and conservative lower of the two true-class probabilities.
            same_take.append(int(np.argmax(actors[0]['p']['motion'])==np.argmax(actors[1]['p']['motion'])))
            weak.append(int(all(np.argmax(a['p']['motion'])==r['label'] for a in actors)))
            individual.append([a['p']['motion'] for a in actors])
    stats=measure(predictions); ordered=sorted((stats[k]['fixed_label_perm_p'],k) for k in ('muq','motion'))
    prev=0
    for i,(prob,k) in enumerate(ordered):
        correction=min(1.,max(prev,(2-i)*prob));prev=correction;t=stats[k]
        t['holm_p']=correction
        t['qualified_on_this_source']=bool(fd['adequate_source_calibration'][k] and min(t['class_n'])>=2 and t['bacc']>=.45 and
                                      t['ci95'][0]>.25 and t['paired_gain']>=.10 and t['paired_gain_ci95'][0]>0 and correction<.05)
    out={'scope':'Release-label style transfer on real audio/actors only. Styles mapped by published broad names. No protected body output or generator inference used.',
         'class_order':list(CLASSES),'protocol_sha256':sha(args.protocol),'code_sha256':sha(__file__),
         'source_calibration':str(args.fit.resolve()),'source_calibration_sha256':sha(args.fit),'source_manifest_sha256':sha(args.manifest),
         'source_weights_sha256':sha(weights),'registered_primary':stats,'all_observable_companion_sensitivity':measure(paired_all),
         'primary_pair_count':len(same_take),'same_work_two_performer_predicted_label_agreement':float(np.mean(same_take)) if same_take else None,
         'primary_work_both_dancers_individually_correct':sum(weak),'source_catalog_id_prefix_reproduces_gold_accuracy':1.,
         'catalog_id_oracle_valid':False,'predictions':predictions}
    write(args.out/'REPORT.json',out)
    print('AIST',[(k,round(stats[k]['bacc'],3),round(stats[k]['paired_gain'],3),stats[k]['qualified_on_this_source']) for k in ('muq','motion')],flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest='stage',required=True)
    q=sub.add_parser('fit');q.add_argument('--protocol',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('evaluate');q.add_argument('--protocol',type=Path,required=True);q.add_argument('--fit',type=Path,required=True);q.add_argument('--manifest',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    with threadpool_limits(2):
        if args.stage=='fit':fit_stage(args,args.protocol,args.out)
        else:transfer(args)


if __name__=='__main__':main()
