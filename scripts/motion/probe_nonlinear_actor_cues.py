"""Compare one temporal audio head to same-input ridge on measured actor windows."""
import argparse
from collections import defaultdict, Counter
import copy, json, math, time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import torch
from torch import nn
from torch.nn import functional as F

from lightsem.dance.baseline import sha
from lightsem.eval.phrase_gesture_targets import phrase_targets, time_grid, integral, NAMES
from scripts.motion.fit_native_beat_actor import init_actor, validate_manifest
from scripts.motion.screen_native_phrase_gestures import music_table
from scripts.motion.train_articulation_field import write

DOMAINS=('fd','jd')
N=len(NAMES)
PHASE_NUISANCE=9
H=2*N
FAMILIES={'overall':[0],'recruitment':[1],'coordination':[6,7,8,9]}
NULLS=('ridge','nuisance','ridge_nuisance','previous','shift_quarter','shift_half','donor1','donor2')


def read_rows(entries, params):
    rows=[]
    for r in entries:
        if sha(r['path'])!=r['sha256'] or sha(r['timeline'])!=r['timeline_sha256']:
            raise ValueError(f"Corrupt actor table or timeline {r['key']}")
        with np.load(r['timeline'],allow_pickle=False) as timeline:
            beats=timeline['beats']; energy=float(10*np.log10(max(1e-12,np.mean(timeline['mixture'][:,0].astype(float)**2))))
            bpm=float(60/np.median(np.diff(beats)))
        with np.load(r['path'],allow_pickle=False) as z:
            if not np.array_equal(beats,z['beats']):raise ValueError('Beat clock changed')
            start,end=z['start'],z['end']
            raw=z['audio'].astype(np.float32)
            a=np.clip((raw-params['source_mean'])/params['source_std'],-12,12)
            acoustic=np.column_stack((a[:,:92],a[:,92:1116]@params['muq_projection'],a[:,1116:]))
            first,edges=time_grid(start,end,2)
            table=music_table(acoustic,raw[:,1132],start,end,2,bpm,energy)
            phi=2*np.pi*(z['phase'].astype(float)+.5)/4
            bar=2*np.pi*(z['bar_phase'].astype(float)+.5)/16
            phase=np.column_stack((np.sin(phi),np.cos(phi),np.sin(bar),np.cos(bar)))
            local_phase=np.diff(integral(start,end,phase,edges),axis=0)/2
            simple=np.column_stack((table[:,-5:],local_phase))
            t=phrase_targets(start,end,z['target'],z['valid'],z['coverage'],8)
        rows.append(dict(key=r['domain']+'/'+r['key'],domain=r['domain'],group=r['group'],partition=r['partition'],
                         z=table[:,:-5],simple=simple.astype('f'),start_token=first,first=t['first_window'],y=t['target'].astype('f'),
                         mask=t['valid'].astype(bool),bpm=bpm,energy=energy))
    return rows


def group_weights(train):
    by={d:Counter(r['group'] for r in train if r['domain']==d) for d in DOMAINS}
    return [1/(2*len(by[r['domain']])*by[r['domain']][r['group']]) for r in train]


def normalizers(train):
    w=group_weights(train)
    def moments(key):
        mu=sum(weight*r[key].mean(0,dtype='d') for r,weight in zip(train,w))
        var=sum(weight*np.mean((r[key]-mu)**2,0) for r,weight in zip(train,w))
        return mu.astype('f'),np.sqrt(var).clip(1e-4).astype('f')
    am,sd=moments('z');sm,ss=moments('simple');cov=np.zeros((len(am),len(am)),'d')
    for r,weight in zip(train,w):
        x=((r['z']-am)/sd).clip(-6,6).astype('d')
        cov+=weight*(x.T@x)/len(x)
    vals,pca=np.linalg.eigh(cov);pca=pca[:,-64:][:,::-1].astype('f')
    # All 64 axes have comparable numerical scale without amplifying near-null dimensions.
    ps=np.sqrt(vals[-64:][::-1]).clip(.20).astype('f')
    ym=np.zeros(N);ys=np.ones(N)
    for k in range(N):
        avail=[(r['y'][r['mask'][:,k],k],ww) for r,ww in zip(train,w) if r['mask'][:,k].any()]
        total=sum(ww for _,ww in avail);mu=sum(ww*z.mean() for z,ww in avail)/total
        ym[k]=mu;ys[k]=max(.001,np.sqrt(sum(ww*np.mean((z-mu)**2) for z,ww in avail)/total))
    return dict(am=am,sd=sd,sm=sm,ss=ss,pca=pca,ps=ps,ym=ym.astype('f'),ys=ys.astype('f'))


def encode(rows,p):
    for r in rows:
        z=(((r.pop('z')-p['am'])/p['sd']).clip(-6,6)@p['pca']/p['ps']).clip(-6,6)
        simple=((r.pop('simple')-p['sm'])/p['ss']).clip(-6,6)
        token=np.column_stack((z,simple,np.ones(len(z),'f')))
        ticks=(np.arange(len(r['y']))+r['first'])*4-r['start_token']
        pos=ticks[:,None]+np.arange(-7,11)[None]
        valid=(pos>=0)&(pos<len(token))
        r['x']=torch.from_numpy(np.where(valid[:,:,None],token[pos.clip(0,len(token)-1)],0).astype('f'))
        y=np.where(r['mask'],(r['y']-p['ym'])/p['ys'],0).astype('f')
        past=np.column_stack((y,r['mask'])).astype('f')
        r['h']=torch.from_numpy(np.concatenate((np.zeros((1,H),'f'),past),0)[:len(y)])
        r['yn']=torch.from_numpy(y)
    return rows


class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.conv=nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
    def forward(self,x):
        return x+F.gelu(self.conv(self.norm(x).transpose(1,2)).transpose(1,2))


class TemporalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(64+PHASE_NUISANCE+1,48)
        self.layers=nn.Sequential(*(Block(48,d) for d in (1,2,4)))
        self.music=nn.Linear(48,N)
        self.simple=nn.Sequential(nn.Linear(18*(PHASE_NUISANCE+1),32),nn.GELU(),nn.Linear(32,24))
        self.past=nn.Sequential(nn.Linear(24+H,32),nn.GELU(),nn.Linear(32,N))
        self.combined=nn.Sequential(nn.Linear(48+H+24,48),nn.GELU(),nn.Linear(48,N))
    def features(self,x):
        return self.layers(self.project(x))[:,7:11].mean(1),self.simple(x[:,:,64:].flatten(1))
    def heads(self,m,e,h):
        return self.music(m),self.past(torch.cat((e,h),1)),self.combined(torch.cat((m,e,h),1))
    def forward(self,x,h):
        m,e=self.features(x);return self.heads(m,e,h)


def train_network(train,opts):
    model=TemporalHead()
    initial=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(0);by={d:defaultdict(list) for d in DOMAINS}
    for r in train:by[r['domain']][r['group']].append(r)
    batch=opts['batch_groups_per_domain'];curve=[]
    for epoch in range(opts['epochs']):
        for g in optimizer.param_groups:g['lr']=.0001+.0009*(1+math.cos(math.pi*epoch/(opts['epochs']-1)))/2
        per={d:[by[d][g][int(rng.integers(len(by[d][g])))] for g in rng.permutation(sorted(by[d]))] for d in DOMAINS}
        losses=[]
        for start in range(0,max(map(len,per.values())),batch):
            songs=[r for d in DOMAINS for r in per[d][start:start+batch] if len(r['y'])>0]
            sizes=[len(r['y']) for r in songs]
            x=torch.cat([r['x'] for r in songs]);h=torch.cat([r['h'] for r in songs])
            predictions=model(x,h);Y=torch.cat([r['yn'] for r in songs])
            mask=torch.from_numpy(np.concatenate([r['mask'] for r in songs])).float()
            # Split by recording before centering; silence or missing targets are
            # never converted into an observed moving dancer.
            loss=0.
            for pred in predictions:
                for err,valid,r in zip((pred-Y).split(sizes),mask.split(sizes),songs):
                    denom=valid.sum(0).clamp_min(1);avg=(err*valid).sum(0)/denom
                    loss=loss+((((err.square()+(err-avg).square())*valid).sum(0)/denom).mean()
                                /(len(by[r['domain']])*2))
            loss=loss*max(map(len,by.values()))/(3*batch)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step();losses.append(float(loss.detach()))
        curve.append(float(np.mean(losses)))
        if (epoch+1)%20==0:print('epoch',epoch+1,'loss',round(curve[-1],4),flush=True)
    return initial,model.eval(),curve


def matrix(r,k,inputs=None,history=None):
    x=r['x'].numpy() if inputs is None else inputs
    h=r['h'].numpy() if history is None else history
    if k=='pure':z=x.reshape(len(x),-1)
    elif k=='nuisance':z=np.column_stack((x[:,:,64:].reshape(len(x),-1),h))
    else:z=np.column_stack((x.reshape(len(x),-1),h))
    return np.column_stack((z,np.ones(len(z),'f')))


def train_ridge(train):
    # The three arms share one design matrix; nuisance/pure are principal submatrices.
    X=[matrix(r,'full') for r in train];D=X[0].shape[1];full=np.arange(D);cut=18*(64+PHASE_NUISANCE+1)
    ids={'full':full,'pure':np.r_[np.arange(cut),D-1],
         'nuisance':np.r_[np.arange(cut).reshape(18,-1)[:,64:].ravel(),np.arange(cut,D)]}
    coeff={k:[] for k in ids};wg=group_weights(train);X0=np.concatenate(X).astype('f')
    for j in range(N):
        raw=[];cent=[];yy=[];cy=[];w=[]
        for r,z,ww in zip(train,X,wg):
            valid=r['mask'][:,j];n=int(valid.sum())
            if not n:continue
            a=z[valid];b=r['yn'].numpy()[valid,j];raw.append(a);cent.append(a-a.mean(0));yy.append(b);cy.append(b-b.mean())
            w.append(np.full(n,ww/n,'f'))
        z=np.concatenate(raw);xc=np.concatenate(cent);b=np.concatenate(yy);bc=np.concatenate(cy);weights=np.concatenate(w);weights/=weights.sum()
        C=z.T@(weights[:,None]*z)+xc.T@(weights[:,None]*xc);xy=z.T@(weights*b)+xc.T@(weights*bc)
        for k,idx in ids.items():
            g=C[np.ix_(idx,idx)].astype('d');g[np.diag_indices(len(g)-1)]+=.5
            coeff[k].append(np.linalg.solve(g,xy[idx]).astype('f'))
    return {k:np.stack(v,axis=1) for k,v in coeff.items()}


def cscore(x,y,m):
    scores=np.full(N,np.nan); mse=np.full(N,np.nan)
    for j in range(N):
        mask=m[:,j]&np.isfinite(x[:,j]);n=mask.sum()
        if n<6:continue
        a=x[mask,j];b=y[mask,j]
        if b.std()<1e-7:continue
        mse[j]=np.mean((a-b)**2);scores[j]=np.corrcoef(a,b)[0,1] if a.std()>1e-7 else 0.
    return scores,mse


def score_rows(rows,initial,model,ridge,scales):
    with torch.inference_mode():
        for r in rows:r['feat']=model.features(r['x']);r['init']=initial(r['x'],r['h'])[-1].numpy()
        result=[]
        for r in rows:
            def dist(k):
                return np.linalg.norm((np.array((np.log(r['bpm']/k['bpm']),r['energy']-k['energy'])))/scales[r['domain']])
            sorted_d=sorted((k for k in rows if k['domain']==r['domain'] and k['group']!=r['group']),key=lambda k:(dist(k),k['group'],k['key']))
            donors=[]
            for k in sorted_d:
                if not any(d['group']==k['group'] for d in donors):donors.append(k)
                if len(donors)==2:break
            low=max(x['first'] for x in [r]+donors); high=min(x['first']+len(x['y']) for x in [r]+donors)
            if high-low<6:continue
            i=np.arange(low-r['first'], high-r['first'])
            di=[np.arange(low-k['first'],high-k['first']) for k in donors]
            h=r['h'][i];own,e=r['feat'];mus=own[i];en=e[i]
            pure,nuis,full=model.heads(mus,en,h)
            pp={'full':full.numpy(),'pure':pure.numpy(),'nuisance':nuis.numpy(),'initial':r['init'][i],
                'ridge':matrix(r,'full')[i]@ridge['full'],'ridge_nuisance':matrix(r,'nuisance')[i]@ridge['nuisance'],
                'ridge_pure':matrix(r,'pure')[i]@ridge['pure'],'previous':h.numpy()[:,:N]}
            yp=r['yn'].numpy()[i];valid=r['mask'][i].copy()
            valid=valid&(h.numpy()[:,N:]>0) # true history is required for every arm
            for cutoff,frac in (('shift_quarter',.25),('shift_half',.5)):
                idx=(i-max(1,int(np.floor(len(own)*frac+.5))))%len(own)
                pp[cutoff]=model.heads(own[idx],en,h)[-1].numpy()
                pp['pure_'+cutoff]=model.music(own[idx]).numpy()
            for j,(k,idx) in enumerate(zip(donors,di),1):
                pp['donor'+str(j)]=model.heads(k['feat'][0][idx],en,h)[-1].numpy()
                pp['pure_donor'+str(j)]=model.music(k['feat'][0][idx]).numpy()
            ss={k:cscore(v,yp,valid) for k,v in pp.items()}
            result.append({'key':r['key'],'domain':r['domain'],'group':r['group'],'donors':[k['key'] for k in donors],
                           'donor_group_count':len({k['group'] for k in donors}),'donor_tempo_energy_distance':[float(dist(k)) for k in donors],
                           'common_windows':valid.sum(0).tolist(),'scores':ss,'full_std':pp['full'].std(0).tolist(),
                           'embedding_variance':float(mus.var(0).mean()),'network_input_rms':float(r['x'][i].square().mean().sqrt())})
    return result


def family_summary(rows,eligible,draw_count,positive=False):
    out={}
    for domain in DOMAINS:
        groups=sorted(eligible[domain]);size=len(groups);rng=np.random.default_rng(0)
        idx=rng.integers(0,size,(draw_count,size));families={}
        for fam,jj in FAMILIES.items():
            alternatives=(*NULLS,'initial','pure','ridge_pure','pure_shift_quarter','pure_shift_half','pure_donor1','pure_donor2')
            metric={k:[] for k in alternatives};mse={k:[] for k in alternatives}; absolute=[]
            for group in groups:
                samples=[r for r in rows if r['group']==group and r['domain']==domain]
                def mean(values):
                    v=np.asarray(values,float)
                    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
                absolute.append(mean([s['scores']['full'][0][j] for s in samples for j in jj]))
                for k in alternatives:
                    factual='pure' if k.startswith('pure_') or k=='ridge_pure' else 'full'
                    metric[k].append(mean([s['scores'][factual][0][j]-s['scores'][k][0][j] for s in samples for j in jj]))
                    mse[k].append(mean([s['scores'][k][1][j]-s['scores'][factual][1][j] for s in samples for j in jj]))
            def stat(vals):
                arr=np.asarray(vals);mask=np.isfinite(arr);avail=arr[mask]
                if not len(avail):return {'n':0,'median':None,'lo':None,'hi':None,'positive':0}
                med=np.nanmedian(arr[idx],axis=1)
                return {'n':int(len(avail)),'median':float(np.median(avail)),'lo':float(np.nanquantile(med,.025)),
                        'hi':float(np.nanquantile(med,.975)),'positive':int((avail>0).sum())}
            delta={k:stat(a) for k,a in metric.items()}
            mse_delta={k:stat(a)['median'] for k,a in mse.items()}
            core=np.stack([metric[x] for x in NULLS]); strict=np.min(core,axis=0);avail=strict[np.isfinite(strict)]
            passing=all(delta[k]['n']>=.8*size and delta[k]['median']>=(.02 if k=='ridge' else .05) and delta[k]['lo']>0 and
                        delta[k]['positive']>=.6*delta[k]['n'] for k in NULLS)
            passing=passing and all(mse_delta[k] is not None and mse_delta[k]>0 for k in ('ridge','nuisance','ridge_nuisance','previous'))
            families[fam]={'median_absolute_conditional_r':stat(absolute),'gain_r':delta,'median_standardized_mse_gain':mse_delta,
                           'strongest_null_sign_p':float(binomtest(int((avail>0).sum()),len(avail),.5,alternative='greater').pvalue) if len(avail) else 1.,
                           'passes_effect_gates':bool(passing),'groups':size}
        pvalues=sorted((families[k]['strongest_null_sign_p'],k) for k in ('recruitment','coordination'));last=0
        for n,(pv,k) in enumerate(pvalues):
            adjusted=min(1.,max(last,(2-n)*pv));last=adjusted;families[k]['holm_sign_p']=adjusted
            families[k]['pass']=families[k]['passes_effect_gates'] and adjusted<.05
        overall=families['overall'];checks=overall['gain_r']
        families['train_positive_control_pass']= bool(overall['median_absolute_conditional_r']['median'] is not None and overall['median_absolute_conditional_r']['median']>=.15 and
                                                    all(checks[k]['median'] is not None and checks[k]['median']>=.05 for k in ('initial','shift_quarter','shift_half')))
        out[domain]=families
    return out


def json_ready(x):
    if isinstance(x,dict):return {k:json_ready(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [json_ready(t) for t in x]
    if isinstance(x,np.ndarray):return json_ready(x.tolist())
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();opt=json.load(open(args.protocol))
    if sha(opt['corpus'])!=opt['corpus_sha256']:raise ValueError('Changed corpus')
    for f,h in opt['quarantine_input_sha256'].items():
        if sha(f)!=h:raise ValueError('Changed reserved groups')
    args.out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    torch.manual_seed(0);torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    corpus=json.load(open(opt['corpus']));removed=set(opt['exclude_before_any_payload_access'])
    records=[r for r in corpus['entries'] if r['group'] not in removed]
    counts=validate_manifest(records)
    if counts!={'fd':{'train':109,'val':19},'jd':{'train':124,'val':23}}:raise ValueError(counts)
    train_src=[r for r in records if r['partition']=='train'];dev_src=[r for r in records if r['partition']=='val']
    if {r['wav_sha256'] for r in train_src}&{r['wav_sha256'] for r in dev_src}:raise ValueError('Waveform duplicate across split')
    init,pca_pin=init_actor()
    train=read_rows(train_src,init.arrays);p=normalizers(train);encode(train,p)
    ridge=train_ridge(train);print('Ridge trained; nonlinear schedule starting',flush=True)
    initial,model,curve=train_network(train,opt)
    ck=args.out/'final.pt';torch.save({'model':model.state_dict(),'initial':initial.state_dict(),'normalization':p,
        'ridge':ridge,'protocol_sha256':sha(args.protocol),'source_MuQ32_sha256':pca_pin},ck)
    # Read the unreserved development actor payloads only after fitting and saving.
    dev=encode(read_rows(dev_src,init.arrays),p)
    scales={}
    for d in DOMAINS:
        unique={r['group']:(np.log(r['bpm']),r['energy']) for r in train if r['domain']==d}
        scales[d]=np.std(list(unique.values()),axis=0).clip(1e-6)
    out={}
    for partition,data in (('train',train),('dev',dev)):
        eligible={d:{r['group'] for r in data if r['domain']==d} for d in DOMAINS}
        scores=score_rows(data,initial,model,ridge,scales)
        out[partition]={'summary':family_summary(scores,eligible,opt['bootstrap']),'songs':scores}
    pos=all(out['train']['summary'][d]['train_positive_control_pass'] for d in DOMAINS)
    surviving=[k for k in ('recruitment','coordination') if pos and all(out['dev']['summary'][d][k]['pass'] for d in DOMAINS)]
    report={'scope':opt['claim'],'protocol_sha256':sha(args.protocol),'code_sha256':sha(__file__),'checkpoint_sha256':sha(ck),'seed':0,
            'split':counts,'reserved_FD_excluded':sorted(removed),'source_muQ32_checkpoint':pca_pin,'target_names':list(NAMES),
            'elapsed_s':time.monotonic()-started,'loss':curve,'train_positive_control_both':pos,'surviving':surviving,**out}
    write(args.out/'REPORT.json',json_ready(report))
    print('train control',pos,'surviving',surviving,'elapsed',round(report['elapsed_s'],1),flush=True)


if __name__=='__main__':main()
