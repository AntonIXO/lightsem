"""Invert the frozen discrete native flow on original-clock, true paired TRAIN windows."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.stats import spearmanr
from lightsem.dance.baseline import checked_asset,load_model,load_config,sha
from lightsem.dance.pipeline import load_stereo_context
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise,setup
from lightsem.experiments.native_dynamics.local_audio_fusion import masked_energy_quantile
from scripts.motion.audit_native_pairing import canonical_inputs

R=Path('/root/lightsem/runs/20261127_native_inverse')
CORPUS=Path('/root/lightsem/runs/20261127_motion_repair/v8_actor_corpus/MANIFEST.json')
FROZEN=Path('/root/lightsem/runs/20261127_fd_stereo_full/FROZEN.json')


def write(path, info):
    with path.open('x') as f:json.dump(info,f,indent=2,allow_nan=False);f.write('\n')


def pin(path,digest):
    return checked_asset({'path':str(path),'sha256':digest})


def norm(x):
    return float(torch.sqrt(x.double().square().mean()))


def maxabs(x):
    return float(x.abs().max())


def load_case(spec,config,state,actor):
    row=json.loads(pin(spec['ready'],spec['ready_sha256']).read_text())
    if row['split']!='train' or row['source_partition']!='train' or row['group']!=spec['group'] or row['label']['style1']!=spec['style']:
        raise ValueError('TRAIN composition or broad style changed')
    if row['clock_check']['source_wav_time_zero_corr']<.99 or row['clock_check']['winning_lag_frames']!=0:
        raise ValueError('Unacceptable music clock')
    with np.load(pin(row['path'],row['sha256'])) as d:
        human=d['features'].astype('f');joints=d['joints'].astype('f')
    with np.load(pin(row['cache_path'],row['cache_sha256'])) as d:
        base=d['x'].astype('f')
    source=actor[row['key']]
    if source['group']!=row['group'] or source['wav_sha256']!=row['wav_sha256']:raise ValueError('Wrong actor pair')
    pin(Path(source['timeline']).with_suffix('.json'),source['timeline_metadata_sha256'])
    tl=MusicTimeline.load(pin(source['timeline'],source['timeline_sha256']))
    if tl.metadata['input_sha256']!=row['wav_sha256'] or tl.metadata.get('intervention') is not None:
        raise ValueError('Wrong musical input')
    path=pin(row['wav_path'],row['wav_sha256']);manifest=pin(row['stereo_manifest'],row['stereo_manifest_sha256'])
    n=min(len(base),len(human),len(joints))
    if n!=row['frames']:raise ValueError('Unexpected common clock')
    st,binding=load_stereo_context(path,SimpleNamespace(time=np.arange(n)/30),config,automatic_manifest=manifest)
    if binding['context_sha256']!=row['stereo_context_sha256']:raise ValueError('Stereo source drift')
    args,kw=canonical_inputs(tl,base[:n],st,state,config,'cpu')
    start,length=spec['start_frame'],spec['frames']
    sl=slice(start,start+length)
    fine,coarse,valid,idx=args
    kw['stereo_context']=kw['stereo_context'][:,sl]
    y=torch.from_numpy(human[sl])[None]
    jw=torch.from_numpy(joints[sl])[None]
    fk=joints_from_features(y)
    if maxabs((jw-jw[...,0:1,:])-(fk-fk[...,0:1,:]))>5e-5:raise ValueError('Real joints and rotations do not agree')
    return (fine[:,sl],coarse,valid,idx[:,sl]),kw,y,binding


class EulerWindow:
    def __init__(self,model,args,kwargs):
        self.model=model
        fine,coarse,valid,indices=args
        c,_=model.condition(*args,**kwargs)
        self.base,self.biases=model.flow.prepare_conditioning(c)
        energy=None
        if model.config.audio_energy_relative:
            energy=masked_energy_quantile(fine[...,92+1040],torch.ones_like(indices,dtype=torch.bool),model.config.audio_energy_quantile)
        ctx=model.flow.prepare_audio_context(c,energy_reference=energy)
        self.kw={'audio_context':ctx} if ctx is not None else {}
        if model.config.temporal_energy_gate:self.kw['temporal_energy']=c[...,92+1040]
        if len(fine[0])>960 or model.config.steps!=32 or model.articulation_prior is not None or model.config.noise_energy_gate:
            raise ValueError('Expected one native core under stationary initial law')

    def v(self,x,i):
        return self.model.flow.prepared_vector_field(self.base,self.biases,x,x.new_full((len(x),),i/32),**self.kw)/32

    def forward(self,x):
        for i in range(32):x=x+self.v(x,i)
        return x

    def inverse(self,y):
        reports=[]
        for i in reversed(range(32)):
            x=y.clone();xs=[];errs=[];first=None;last=None;rat=[];accepted=0
            for it in range(64):
                inc=self.v(x,i);r=(x+inc)-y
                rr=norm(r);mm=maxabs(r)
                if first is None:first=rr
                if last and last>1e-12:rat.append(rr/last)
                last=rr
                if not torch.isfinite(r).all() or maxabs(x)>1e5:
                    reports.append({'step':i,'iterations':it+1,'converged':False,'failure':'nonfinite_or_unbounded'})
                    return x,reports,False
                if rr<=4e-7 and mm<=8e-6:
                    reports.append({'step':i,'iterations':it+1,'converged':True,'rms':rr,'max':mm,
                                    'initial_rms':first,'observed_max_ratio':max(rat,default=0),'anderson_accepted':accepted})
                    break
                g=y-inc;xs.append(g);errs.append((g-x).flatten());xs=xs[-5:];errs=errs[-5:]
                if it>=10 and len(xs)==5:
                    er=torch.stack(errs).double();gram=er@er.T
                    eye=torch.eye(len(xs),dtype=gram.dtype)
                    al=torch.linalg.solve(gram+eye*max(float(gram.trace())/len(xs)*1e-4,1e-27),torch.ones(len(xs),dtype=gram.dtype))
                    al=(al/al.sum()).to(x.dtype)
                    mix=torch.einsum('m,m...->...',al,torch.stack(xs))
                    if torch.isfinite(mix).all() and norm(mix+self.v(mix,i)-y)<norm(g+self.v(g,i)-y):
                        g=mix;accepted+=1
                x=g
            else:
                reports.append({'step':i,'iterations':64,'converged':False,'rms':rr,'max':mm,'initial_rms':first,
                                'observed_max_ratio':max(rat,default=0),'anderson_accepted':accepted})
                return x,reports,False
            y=x
        return x,reports,True


def covariance(x):
    x=x-x.mean(0);c=x.T@x/max(len(x)-1,1)
    sd=np.sqrt(np.maximum(c.diagonal(),1e-16));corr=c/(sd[:,None]*sd[None,:])
    ev=np.maximum(np.linalg.eigvalsh(c),0);p=ev[ev>0]/max(ev.sum(),1e-16)
    return corr,float(np.exp(-np.dot(p,np.log(p))))


def properties(x):
    x=x[0].detach().cpu().double().numpy()
    a=x[:,9:123];ac=a-a.mean(0)
    h=np.fft.rfft(ac*np.hanning(len(a))[:,None],axis=0)
    freq=np.fft.rfftfreq(len(a),d=1/30);pw=(h*h.conj()).real.sum(1)
    lags={}
    for lag in (1,3,6,12):
        l,r=ac[lag:],ac[:-lag]
        denom=np.sqrt((l*l).sum(0)*(r*r).sum(0))
        lags[str(lag)]=float(np.mean((l*r).sum(0)/denom.clip(1e-15)))
    co,rank=covariance(a)
    legal=np.triu_indices(len(co),1)
    groups={}
    for j,k in [('root',x[:,:3]),('upper',x[:,np.concatenate([np.arange(3+6*u,9+6*u) for u in (3,6,9,12,13,14,16,17,18,19)])]),
                ('legs',x[:,np.concatenate([np.arange(3+6*u,9+6*u) for u in (1,2,4,5,7,8)])]),('contacts',x[:,-4:])]:
        groups[j]=float(np.sqrt(np.mean(k*k)))
    def rms(z):return float(np.sqrt(np.mean(z*z)))
    return {'rms':rms(x),'art_rms':rms(a),'delta_rms':rms(np.diff(x,axis=0)), 'art_delta_rms':rms(np.diff(a,axis=0)),
            'mean':float(x.mean()),'max_abs':float(np.max(np.abs(x))),
            'art_mean_channel_abs_bias':float(abs(a.mean(0)).mean()),'art_rank':rank,
            'art_offdiag_mean_abs':float(abs(co[legal]).mean()),'art_lags':lags,
            'art_above6hz':float(pw[freq>6].sum()/max(pw[1:].sum(),1e-30)), 'region_rms':groups}


def plausible(a,b):
    ratios={k:a[k]/max(b[k],1e-15) for k in ('rms','art_rms','delta_rms','art_delta_rms','art_rank')}
    checks={k:.5<=r<=2 for k,r in ratios.items()}
    checks['temporal_lags']=max(abs(a['art_lags'][k]-b['art_lags'][k]) for k in a['art_lags'])<=.20
    checks['above6hz']=a['art_above6hz']<=max(5*b['art_above6hz'],1e-4)
    return {'ratios_to_stationary':ratios,'checks':checks,'pass':all(checks.values())}


def descriptor(x):
    z=x[0,:,9:123].cpu().double().numpy()
    co,_=covariance(np.diff(z,axis=0));tri=np.triu_indices(len(co),1)
    return np.r_[co[tri]/np.sqrt(len(tri[0])), z.mean(0)/np.sqrt(z.shape[1]),np.diff(z,axis=0).std(0)/np.sqrt(z.shape[1])]


def evaluate(step,target,target_raw,expected_noise,stem):
    before=properties(expected_noise)
    x,iterations,ok=step.inverse(target)
    rec={'converged':ok,'inverse_steps':iterations}
    arrays={'last_inverse_state':x[0].cpu().numpy(),'target_preclamp':target_raw[0].cpu().numpy()}
    if not ok:
        rec['partial_reached_step']=iterations[-1]['step']
        np.savez_compressed(stem,**arrays);return rec,None
    replay=step.forward(x); model=step.model
    replay_raw=replay*model.flow.std+model.flow.mean
    body=joints_from_features(model.flow.codec.decode(replay_raw))
    desired=joints_from_features(model.flow.codec.decode(target_raw)); rel=(body-body[:,:,:1])-(desired-desired[:,:,:1])
    rec.update(normalized_roundtrip_rms=norm(replay-target),normalized_roundtrip_max=maxabs(replay-target),
               preclamp_native_rms=norm(replay_raw-target_raw),preclamp_noncontacts_max=maxabs((replay_raw-target_raw)[...,:135]),
               decoded_contacts_max=maxabs(model.flow.codec.decode(replay_raw)[...,-4:]-model.flow.codec.decode(target_raw)[...,-4:]),
               root_relative_fk_rms=norm(rel),world_fk_rms=norm(body-desired),
               contact_lift_differs_when_replayed=bool(not torch.equal(replay_raw[...,135:],model.flow.codec.decode(replay_raw)[...,135:])))
    rec['roundtrip_pass']=rec['normalized_roundtrip_rms']<=3e-5 and rec['normalized_roundtrip_max']<=1e-3 and rec['root_relative_fk_rms']<=1e-5
    rec['code']=properties(x);rec['stationary_reference']=before;rec['plausibility']=plausible(rec['code'],before)
    arrays.update(replayed_preclamp=replay_raw[0].cpu().numpy(),replayed_world=body[0].cpu().numpy())
    np.savez_compressed(stem,**arrays);return rec,x


def run(args):
    proto=json.loads(args.protocol.read_text());cfg,_=load_config();setup()
    model,_,identity=load_model(cfg,'cpu'); state=torch.load(pin(cfg['checkpoint']['path'],proto['baseline_sha256']),map_location='cpu',weights_only=False)
    if sha(FROZEN)!=proto['fd_manifest_sha256'] or sha(CORPUS)!=proto['actor_manifest_sha256']:raise ValueError('Manifest drift')
    actors={r['key']:r for r in json.loads(CORPUS.read_text())['entries'] if r['domain']=='fd' and r['partition']=='train'}
    cases=proto['cohort'];xnoise=cpu_noise(model.flow,proto['reference_frames'],proto['seed']).cpu()
    args.out.mkdir(parents=True,exist_ok=False);reports={};desc=default_desc={}
    for stage in ('positive','actor'):
        for idx,spec in enumerate(cases):
            name=spec['id'];folder=args.out/name;folder.mkdir(exist_ok=True)
            inputs,kw,actor,binding=load_case(spec,cfg,state,actors)
            mapper=EulerWindow(model,inputs,kw);start,n=spec['start_frame'],spec['frames'];noise=xnoise[:,start:start+n].contiguous()
            native_end=mapper.forward(noise);orig=native_end*model.flow.std+model.flow.mean;model_native=model.generate(*inputs,noise,**kw)[0]
            agreement=maxabs(model.flow.codec.decode(orig)-model_native)
            if agreement>4e-6:raise ValueError(f'Noncanonical native forward: {agreement}')
            if stage=='positive':
                rec,x=evaluate(mapper,native_end,orig,noise,folder/'positive.npz')
                if x is not None:
                    rec['source_recovery_rms']=norm(x-noise);rec['source_recovery_max']=maxabs(x-noise)
                rec['canonical_native_max']=agreement
                rec['pass']=bool(rec['converged'] and rec['roundtrip_pass'] and rec['source_recovery_rms']<=3e-4 and rec['source_recovery_max']<=3e-3)
                if idx%2==0 and x is not None:
                    perturb=torch.roll(noise,17,1).sign()*1e-5
                    pert,it,ok=mapper.inverse(native_end+perturb)
                    rec['local_inverse_response']={'finite_and_converged':ok,'perturbation_rms':norm(perturb),
                       'rms_gain_single_direction':norm(pert-x)/norm(perturb) if ok else None,'steps_reversed':len(it)}
                reports[name]={'source':spec,'stereo_sha256':binding['context_sha256'],'positive':rec}
            else:
                if not all(v['positive']['pass'] for v in reports.values()):raise RuntimeError('Do not interpret actors before a verified positive matrix')
                target=(actor-model.flow.mean)/model.flow.std
                rec,x=evaluate(mapper,target,actor,noise,folder/'actor.npz')
                rec['observed_contacts']={'zero_fraction':float((actor[...,135:]==0).float().mean()),
                  'one_fraction':float((actor[...,135:]==1).float().mean()),
                  'interior_fraction':float(((actor[...,135:]>0)&(actor[...,135:]<1)).float().mean()),
                  'representative':'Recorded bounded value fixed pre-clamp, not a unique preimage of decoded contacts.'}
                if x is not None:
                    default_desc[name]={'recovered':descriptor(x),'noise':descriptor(noise),'actor':descriptor(actor),
                                         'output':descriptor(orig),'music':inputs[0][0,:,92:1116].mean(0).cpu().numpy()}
                if idx%2==0:
                    alt=actor.clone();c=alt[...,135:];alt[...,135:]=torch.where(c==0,-.05,torch.where(c==1,1.05,c))
                    assert torch.equal(model.flow.codec.decode(alt),model.flow.codec.decode(actor))
                    alt_rec,xx=evaluate(mapper,(alt-model.flow.mean)/model.flow.std,alt,noise,folder/'contact_alternative.npz')
                    alt_rec['code_difference_rms']=norm(x-xx) if x is not None and xx is not None else None
                    rec['contact_alternative']=alt_rec
                reports[name]['actor']=rec
            file=folder/f'{stage}.json';write(file,reports[name][stage])
            print(stage,name,resume_status(reports[name][stage]),flush=True)
        if stage=='positive' and not all(x['positive']['pass'] for x in reports.values()):break
    summary=digest(reports)
    if len(default_desc)>=3:
        ids=list(default_desc);pairs=[];a=[];b=[]
        for i,left in enumerate(ids):
            for right in ids[i+1:]:
                l,r=default_desc[left],default_desc[right]
                d={k:float(np.linalg.norm(l[k]-r[k])) for k in ('noise','recovered','actor','output','music')}
                pairs.append({'left':left,'right':right,'same_style':reports[left]['source']['style']==reports[right]['source']['style'],**d})
                a.append(d['music']);b.append(d['recovered'])
        rr=float(spearmanr(a,b).statistic)
        summary['descriptive_pairs']={'pairs':pairs,'music_vs_recovered_code_distance_spearman':rr if np.isfinite(rr) else None,
          'note':'Pairwise distances are dependent; no training, group-level significance or broad style inference.'}
    final={'protocol':str(args.protocol.resolve()),'protocol_sha256':sha(args.protocol),'code_sha256':sha(__file__),
           'checkpoint':identity,'torch':torch.__version__,'device':'cpu','seed':proto['seed'],'cases':reports,'summary':summary}
    write(args.out/'REPORT.json',final);print(json.dumps({k:v for k,v in summary.items() if k!='descriptive_pairs'}),flush=True)


def resume_status(v):
    return {'converged':v['converged'],'roundtrip':v.get('roundtrip_pass'),'noise_envelope':v.get('plausibility',{}).get('pass')}


def digest(reports):
    positives=sum(r['positive']['pass'] for r in reports.values());actors=[r for r in reports.values() if 'actor' in r]
    numerical=sum(bool(r['actor'].get('roundtrip_pass')) for r in actors)
    realistic=[r for r in actors if r['actor'].get('roundtrip_pass') and r['actor']['plausibility']['pass']]
    return {'known_positive_passes':positives,'records':len(reports),'actor_evaluated':len(actors),'actor_roundtrips':numerical,
            'actor_source_envelope_passes':len(realistic),'per_style_plausible':{s:sum(r['source']['style']==s for r in realistic) for s in ('Classic','Folk','Mix','Street')},
            'consider_training':positives==8 and numerical==8 and len(realistic)>=6 and len({r['source']['style'] for r in realistic})==4}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    with torch.inference_mode():run(ap.parse_args())
