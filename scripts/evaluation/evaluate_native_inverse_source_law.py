"""Calibrate and test two source distributions on exact native forward trajectories."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from lightsem.dance.baseline import load_config,load_model,sha
from lightsem.eval.native_effort_trust import raw_log_ratios,RATIO_NAMES,RATIO_SIGNS,LOG_LIMITS
from lightsem.experiments.motion_study.geometry import joints_from_features,rotation_6d_to_matrix
from lightsem.experiments.native_dynamics.evaluation import setup
from lightsem.experiments.native_dynamics.inverse_source_law import SourceLaw,CHANNELS,low_band
from scripts.evaluation.audit_native_discrete_inverse import pin,write
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.evaluation.prepare_native_inverse_sources import read_conditioning,load_forward,unpack_audio,power_db

ROOT=Path('/root/lightsem/runs/20261127_native_inverse_pilot')
PIN='99e39202e212a34ffd67b2a0b0acbf75000b2962c72407e663c65b32054f1c45'
ACTIVE=[1,2,3,4,5,6,7,8,9,12,13,14,16,17,18,19]
PAIRS=[(1,7),(2,8),(7,8),(4,5),(16,20),(17,21),(20,21),(20,1),(21,2),(20,7),(21,8),(15,20),(15,21)]
AUDIO=('audio_sections_raw','audio_global_raw','global_rms_db','section_rms_db','bpm')
WEIGHTS={'coord':.50,'shape':.25,'timing':.25}


def signature(native):
    x=torch.as_tensor(native,device='cpu',dtype=torch.float32)
    rotations=rotation_6d_to_matrix(x[:,3:135].reshape(-1,22,6)).numpy().astype(float)
    world=joints_from_features(x).numpy()
    local=np.einsum('tji,tkj->tki',rotations[:,0],world-world[:,:1])
    shapes=np.stack([np.linalg.norm(local[:,a]-local[:,b],axis=-1) for a,b in PAIRS],axis=1)
    shape=np.r_[shapes.mean(0),np.quantile(shapes,.90,axis=0)-np.quantile(shapes,.10,axis=0)]
    gram=[]
    for lag in (3,12):
        rot=rotations[:,ACTIVE]
        inc=rot[:-lag].transpose(0,1,3,2) @ rot[lag:]
        log=Rotation.from_matrix(inc.reshape(-1,3,3)).as_rotvec().reshape(len(inc),-1)
        log-=log.mean(0)
        cov=log.T@log
        cov/=np.trace(cov).clip(1e-12)
        # Saving all entries gives exactly the Frobenius metric without guessing triangular weights.
        gram.append(cov.flatten())
    motion=local[:,[20,21,7,8]]
    velocity=30*np.diff(motion,axis=0)
    energy=np.linalg.norm(velocity,axis=-1)
    profile=np.stack([np.log(np.maximum(1e-5,np.sqrt((energy[k:k+15]**2).mean(0))))
                      for k in range(0,len(energy),15)])
    return world,{'coord':np.concatenate(gram),'shape':shape,'timing':(profile-profile.mean(0)).flatten(),
                  'profile':profile,'velocity':velocity,'local':local}


def error(a,b,key):
    return float(((a[key]-b[key])**2).mean())


def corr(x,y,axis=0):
    x=x-x.mean(axis,keepdims=True);y=y-y.mean(axis,keepdims=True)
    den=np.sqrt((x*x).sum(axis)*(y*y).sum(axis))
    return (x*y).sum(axis)/np.maximum(1e-12,den)


def measurements(x,y):
    z={k+'_mse':error(x,y,k) for k in WEIGHTS}
    z['effort_correlation']=float(corr(x['profile'],y['profile']).mean())
    z['effort_shift_margin']=z['effort_correlation']-float(corr(x['profile'],np.roll(y['profile'],len(y['profile'])//4,axis=0)).mean())
    a=x['velocity']-x['velocity'].mean(0);b=y['velocity']-y['velocity'].mean(0)
    z['true_velocity_cosine']=float(np.vdot(a,b)/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
    z['rootlocal_rms_m']=float(np.sqrt(np.square(x['local']-y['local']).mean()))
    z['rootlocal_centered_rms_m']=float(np.sqrt(np.square((x['local']-x['local'].mean(0))-(y['local']-y['local'].mean(0))).mean()))
    return z


def save_native(path,x,world):
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,native=x,world=world)


class Case:
    def __init__(self,meta,model,law,ctx):
        self.row=meta;self.id=meta['window_id'];self.group=meta['group'];self.style=meta['style']
        self.map=load_forward(meta,model,ctx)
        self.ctx=ctx if meta['partition']=='heldout' else None
        with np.load(pin(meta['path'],meta['sha256'])) as z:
            self.audio={k:z[k] for k in AUDIO}
            self.noise=torch.from_numpy(z['noise'].copy())[None]
            self.real_world,self.target=signature(z['actor_native'])
            self.reference_world,self.reference=signature(z['baseline_native'])
            self.gauge_world,self.gauge=signature(z['canonical_native'])
        self.U,self.D=law.bases(self.audio,self.noise)
        self.law=law;self.model=model
        self.factual={};self.gates={};self.quality={}
        # The raw recorded actor is never passed to the forward model.
        if self.U.shape!=self.noise.shape or self.D.shape!=self.noise.shape:
            raise ValueError('Invalid source-innovation response')
        self.all_gates={}

    def forward(self,alpha,beta,*,source=None,decoder=None,mode='factual'):
        if source is None and mode=='factual':
            U,D=self.U,self.D
        else:
            other=self if source is None else source
            U,D=self.law.bases(other.audio,self.noise,mode=mode)
        src=self if decoder is None else decoder
        state=src.map.forward(self.noise+float(alpha)*U+float(beta)*D)
        x=self.model.flow.codec.decode(state*self.model.flow.std+self.model.flow.mean)[0].numpy()
        if not np.isfinite(x).all():raise ValueError(f'Nonfinite raw candidate for {self.id}')
        world,sig=signature(x)
        return x,world,sig

    def measured(self,path,alpha,beta,label,*,source=None,decoder=None,mode='factual',reference=None):
        x,world,sig=self.forward(alpha,beta,source=source,decoder=decoder,mode=mode)
        save_native(path,x,world)
        gate=raw_gate(world,self.reference_world if reference is None else reference)
        self.all_gates[label]=gate
        packed={'gate':gate['status'],'raw_body_sha256':sha(path),'body':str(path.resolve()),
                'error':measurements(sig,self.target)}
        if gate['status']!='pass':
            packed['failed']=[k for k,v in gate['raw_native_checks'].items() if not v]
            packed['world_gate']=gate['world'];packed['relative_gate']=gate['root_relative']
        return sig,gate,packed,world


def calibrate(cases,role,alpha,parent_dir):
    """One scalar weighted primal solve under every window's first-order health constraints."""
    lower,upper=0.,1.;linear=0.;quad=.02;baseline_loss=0.;steps=.10; constraints=[]
    scales={k:np.mean([error(c.reference,c.target,k) for c in cases]) for k in WEIGHTS}
    quality_available=True
    for c in cases:
        folder=parent_dir/c.id
        center=c.reference if role=='U' else c.factual['U']
        center_gate=raw_gate(c.reference_world,c.reference_world) if role=='U' else c.gates['U']
        if center_gate['status']!='pass':quality_available=False
        plus=(steps,0) if role=='U' else (alpha,steps)
        minus=(-steps,0) if role=='U' else (alpha,-steps)
        sp,gp,ip,_=c.measured(folder/f'{role}_plus.npz',*plus,role+'_plus')
        sm,gm,im,_=c.measured(folder/f'{role}_minus.npz',*minus,role+'_minus')
        c.quality[role+'_stencils']={'plus':ip,'minus':im}
        w=1/len(cases)
        for k,mix in WEIGHTS.items():
            v=(sp[k]-sm[k])/(2*steps);e=center[k]-c.target[k];scale=max(scales[k],1e-14)
            linear+=w*mix*np.mean(v*e)/scale
            quad+=w*mix*np.mean(v*v)/scale
            baseline_loss+=w*mix*np.mean(e*e)/scale
        try:
            logs=raw_log_ratios(center_gate);slope=(raw_log_ratios(gp)-raw_log_ratios(gm))/(2*steps)
        except ValueError as err:
            quality_available=False;constraints.append({'window':c.id,'missing':str(err)});continue
        for name,sg,limit,cen,h in zip(RATIO_NAMES,RATIO_SIGNS,LOG_LIMITS,logs,slope,strict=True):
            bnd=sg*(.65*limit-cen);coef=sg*h
            if coef>1e-12:upper=min(upper,bnd/coef)
            elif coef< -1e-12:lower=max(lower,bnd/coef)
            elif bnd< -1e-8:quality_available=False
        constraints.append({'window':c.id,'min_remaining_log_headroom':float(min(RATIO_SIGNS*(.65*LOG_LIMITS-logs)))})
    feasible=quality_available and lower<=upper+1e-10
    coefficient=float(np.clip(-linear/quad,max(0,lower),min(1,upper))) if feasible else 0.
    report={'arm':role,'fitted_coefficient':coefficient,'weighted_squared_errors_at_center':float(baseline_loss),
            'linear_term_half':float(linear),'quadratic_term':float(quad),'box_and_health_intersection':[float(lower),float(upper)],
            'feasible':bool(feasible),'ridge':.02,'stencil':steps,'baseline_scales':scales,'constraints':constraints,
            'intervention_fits_on':'32 fit compositions, two windows each, equal mass.'}
    write(parent_dir/f'{role}_CALIBRATION.json',report)
    label='U' if role=='U' else 'C'
    for c in cases:
        params=(coefficient,0.) if role=='U' else (alpha,coefficient)
        sig,g,packed,_=c.measured(parent_dir/c.id/f'{label}.npz',*params,label)
        c.factual[label]=sig;c.gates[label]=g;c.quality[label]=packed
    return coefficient,report


def cases_for(entries,part,model,law):
    result=[];seen={}
    for r in entries:
        if r['partition']!=part:continue
        if not r['accepted']:raise ValueError(f"Source inversion gate failed: {r['window_id']}")
        if r['id'] not in seen:seen[r['id']]=read_conditioning(r)
        result.append(Case(r,model,law,seen[r['id']]))
    if len(result)!=(64 if part=='fit' else 24) or any(v!=2 for v in Counter(c.group for c in result).values()):
        raise ValueError('Missing original paired windows')
    return result


def donors(cases,model,state):
    # Target and wrong-source planner receive IDENTICAL absolute frame indices, physical duration and noise.
    # Require original donor waveform coverage; no cycling or feature-time stretching.
    representative={c.group:c for c in cases}; result={}
    for c in cases:
        st,n=c.row['start_frame'],c.row['frames']
        poss=[d for d in representative.values() if c.group!=d.group and d.ctx['fine'].shape[1]>=st+n]
        def dist(d):
            return ((np.log(float(c.audio['bpm'])/float(d.audio['bpm']))/.07)**2+
                    ((float(c.audio['global_rms_db'])-float(d.audio['global_rms_db']))/3)**2,d.group)
        if not poss:
            result[c.id]=None
            continue
        d=min(poss,key=dist)
        raw=unpack_audio(d.ctx,state)[st:st+n].reshape(n//60,60,1136)
        info={**d.audio,'audio_sections_raw':raw.mean(1,dtype=np.float64).astype('f'),
              'section_rms_db':power_db(raw[:,:,1132],axis=1)}
        result[c.id]=SimpleNamespace(group=d.group,style=d.style,id=d.row['id']+'@'+str(st),audio=info,
                                    map=load_forward(d.row,model,d.ctx,clock_row=c.row))
    return result


def bootstrap(vals):
    rng=np.random.default_rng(0);styles=sorted(set(s for s,_ in vals))
    parts=[np.array([v for t,v in vals if t==s],float) for s in styles]
    boot=np.median(np.concatenate([z[rng.integers(len(z),size=(2000,len(z)))] for z in parts],axis=1),axis=1)
    v=np.concatenate(parts)
    return {'median':float(np.median(v)),'mean':float(v.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'positive_groups':int((v>0).sum()),'groups':len(v),
            'style_medians':{s:float(np.median(z)) for s,z in zip(styles,parts,strict=True)}}


def summarize(cases):
    groups=defaultdict(list)
    for c in cases:groups[c.group].append(c)
    summary={}
    for treatment,control in [('U','stationary'),('C','U'),('C','stationary')]:
        a={}
        for met in ('coord_mse','shape_mse','timing_mse','rootlocal_centered_rms_m','true_velocity_cosine','effort_shift_margin'):
            vals=[]
            for group,pair in groups.items():
                sig=lambda label:np.mean([c.quality[label]['error'][met] for c in pair])
                first,second=sig(control),sig(treatment)
                gain=(first-second)/max(first,1e-12) if met.endswith('_mse') or met.endswith('_m') else second-first
                vals.append((pair[0].style,gain))
            a[met]=bootstrap(vals)
        summary[treatment+'_minus_'+control]=a
    return summary


def test(cases,alpha,beta,folder,model,state,prototypes):
    cross=donors(cases,model,state);info={};same_group=defaultdict(list)
    for c in cases:same_group[c.group].append(c)
    style_names=sorted(prototypes)
    def nearest_style(sig):
        dist={k:float(np.sqrt(np.mean((sig-prototypes[k])**2))) for k in style_names}
        return {'class':min(dist,key=dist.get),'distances':dist}
    for c in cases:
        donor=cross[c.id]
        for label,a,b in [('stationary',0,0),('U',alpha,0),('C',alpha,beta),('nuisance',alpha,beta),('random',alpha,beta),('shuffle',alpha,beta)]:
            mode=label if label in ('nuisance','random','shuffle') else 'factual'
            sig,g,out,w=c.measured(folder/c.id/f'{label}.npz',a,b,label,mode=mode)
            c.quality[label]=out;c.gates[label]=g
            if label in ('stationary','U','C'):c.factual[label]=sig
        c.quality['direct_model_change']={}
        for after,before in [('U','stationary'),('C','U'),('C','stationary')]:
            va,vb=c.factual[after],c.factual[before]
            dp=va['local']-vb['local']
            av=va['velocity']-va['velocity'].mean(0);bv=vb['velocity']-vb['velocity'].mean(0)
            c.quality['direct_model_change'][after+'_vs_'+before]={
                'rootlocal_rms_m':float(np.sqrt(np.mean(dp**2))),
                'rootlocal_demeaned_rms_m':float(np.sqrt(np.mean((dp-dp.mean(0))**2))),
                'effector_velocity_rms_difference_m_s':float(np.sqrt(np.mean((va['velocity']-vb['velocity'])**2))),
                'centered_effector_velocity_cosine':float(np.vdot(av,bv)/max(1e-12,np.linalg.norm(av)*np.linalg.norm(bv)))}
        c.quality['nearest_actor_coordination_prototype']={'actor':nearest_style(c.target['coord']),**{
                method:nearest_style(c.factual[method]['coord']) for method in ('stationary','U','C')}}
        other=next(x for x in same_group[c.group] if x is not c)
        for name,a,b in [('U',alpha,0.),('C',alpha,beta)]:
            lab=name+'_time_shift'
            sx,gx,ox,wx=c.measured(folder/c.id/f'{lab}.npz',a,b,lab,source=other,decoder=other)
            c.quality[lab]=ox
        _,_,ox,_=c.measured(folder/c.id/'C_law_only_time_shift.npz',alpha,beta,'C_law_only_time_shift',source=other)
        c.quality['C_law_only_time_shift']=ox
        if donor is None:
            c.quality['donor_target']={'status':'missing_source_covering_absolute_frame'}
            info[c.id]=c.quality
            continue
        # Entire native input changes on the target's exact absolute original frame indices.
        # The Gaussian slice still comes from the target. No temporal warping.
        c.quality['donor_target']={'group':donor.group,'style':donor.style,'window':donor.id,'bpm':float(donor.audio['bpm']),
                                   'own_bpm':float(c.audio['bpm']),'db_difference':float(donor.audio['global_rms_db']-c.audio['global_rms_db'])}
        for name,a,b in [('stationary',0,0),('U',alpha,0),('C',alpha,beta)]:
            label=name+'_donor'
            sig,g,out,world=c.measured(folder/c.id/f'{label}.npz',a,b,label,source=donor,decoder=donor,
                                       reference=None if name=='stationary' else donor_ref)
            c.quality[label]=out
            if name=='stationary':donor_ref=world # correct matched donor baseline for subsequent treatments
        sig,g,out,_=c.measured(folder/c.id/'C_law_only_donor.npz',alpha,beta,'C_law_only_donor',source=donor)
        c.quality['C_law_only_donor']=out
        c.quality['C_law_only_donor']['rootlocal_change_rms_m']=float(np.sqrt(np.mean((sig['local']-c.factual['C']['local'])**2)))
        ou,od=c.law.bases(donor.audio,c.noise)
        ua=c.U[0].cpu().numpy();da=c.D[0].cpu().numpy();inactive=np.setdiff1d(np.arange(139),CHANNELS)
        c.quality['source_intervention']={'input_donor_U_identical':bool(torch.equal(ou,c.U)),
                'max_abs_protected_U_and_D_source':float(max(np.abs(ua[:,inactive]).max(),np.abs(da[:,inactive]).max())),
                'max_above2hz_source_rounding_residual':float(max(np.abs(ua-low_band(ua)).max(),np.abs(da-low_band(da)).max())),
                'applied_common_rms':float((alpha*c.U).square().mean().sqrt()),
                'applied_conditional_rms':float((beta*c.D).square().mean().sqrt()),
                'applied_conditional_swap_rms':float((beta*(c.D-od)).square().mean().sqrt())}
        info[c.id]=c.quality
    scope=summarize(cases);gvals=defaultdict(list);safety={}
    for label in ('stationary','U','C','nuisance','random','shuffle','U_donor','C_donor','C_law_only_donor'):
        safety[label]={'pass':sum(c.all_gates.get(label,{}).get('status')=='pass' for c in cases),
                       'failed':[c.id for c in cases if c.all_gates.get(label,{}).get('status')!='pass']}
    groups=defaultdict(list)
    for c in cases:groups[c.group].append(c)
    for group,pair in groups.items():
        complete=all('C_donor' in c.quality for c in pair)
        for name in (('C','U','stationary') if complete else ()):
            vals=[]
            for c in pair:
                mb=c.quality['stationary']['error']['coord_mse'];xm=c.quality[name]['error']['coord_mse'];xd=c.quality[name+'_donor']['error']['coord_mse']
                vals.append((xd-xm)/max(mb,1e-12))
            gvals[name].append((pair[0].style,np.mean(vals)))
        for lab in ('C_law_only_donor','C_law_only_time_shift','C_time_shift','U_time_shift'):
            if any(lab not in c.quality for c in pair):continue
            factual='U' if lab.startswith('U_') else 'C'
            gvals[lab+'_margin'].append((pair[0].style,float(np.mean([(c.quality[lab]['error']['coord_mse']-c.quality[factual]['error']['coord_mse'])/max(c.quality['stationary']['error']['coord_mse'],1e-12) for c in pair]))))
        for name in ('nuisance','random','shuffle'):
            a=np.mean([c.quality[name]['error']['coord_mse'] for c in pair]);b=np.mean([c.quality['C']['error']['coord_mse'] for c in pair])
            gvals['factual_vs_'+name].append((pair[0].style,(a-b)/max(a,1e-12)))
    donor={name:bootstrap(v) for name,v in gvals.items()}
    donor['increment_U_minus_stationary']=bootstrap([(a[0],a[1]-b[1]) for a,b in zip(gvals['U'],gvals['stationary'],strict=True)]) if gvals['U'] else {'groups':0,'mean':0.,'positive_groups':0}
    donor['increment_C_minus_U']=bootstrap([(a[0],a[1]-b[1]) for a,b in zip(gvals['C'],gvals['U'],strict=True)]) if gvals['C'] else {'groups':0,'mean':0.,'positive_groups':0}
    style_accuracy={}
    for role in ('actor','stationary','U','C'):
        scores={s:[] for s in style_names}
        for _,pair in groups.items():
            distances={s:np.mean([c.quality['nearest_actor_coordination_prototype'][role]['distances'][s] for c in pair]) for s in style_names}
            scores[pair[0].style].append(int(min(distances,key=distances.get)==pair[0].style))
        style_accuracy[role]={'balanced_accuracy':float(np.mean([np.mean(v) for v in scores.values()])),
                           'correct_groups_by_style':{k:sum(v) for k,v in scores.items()}}
    return scope,donor,safety,info,style_accuracy


@torch.inference_mode()
def run(opt):
    setup();torch.set_num_threads(2)
    protocol=pin(ROOT/'PROTOCOL.json',PIN)
    sources=json.loads(opt.sources.read_text());entries=sources['entries']
    source_report=json.loads(opt.source_report.read_text())
    if (source_report['source_model_sha256']!=sha(opt.law) or source_report['source_manifest_sha256']!=sha(opt.sources)
            or source_report['protocol_sha256']!=PIN or source_report['cohort_sha256']!=sha(ROOT/'COHORT.json')):
        raise ValueError('The source-law manifest, weights, split or protocol binding changed')
    if opt.out.exists():raise FileExistsError(opt.out)
    opt.out.mkdir(parents=True)
    cfg,_=load_config()
    if cfg['checkpoint']['sha256']!=json.loads(protocol.read_text())['baseline_sha256']:raise ValueError('Wrong native parent')
    model,_,identity=load_model(cfg,'cpu');torch.set_num_threads(4)
    state=torch.load(cfg['checkpoint']['path'],map_location='cpu',weights_only=False)
    law=SourceLaw.load(opt.law)
    fit=cases_for(entries,'fit',model,law)
    for c in fit:
        sig,g,q,world=c.measured(opt.out/'fit'/c.id/'stationary.npz',0,0,'stationary')
        if not np.allclose(world,c.reference_world,rtol=0,atol=5e-6):raise ValueError('Historical stationary forward drift')
        c.quality['stationary']=q
    alpha,ufit=calibrate(fit,'U',0,opt.out/'fit')
    beta,cfit=calibrate(fit,'D',alpha,opt.out/'fit')
    seal={'protocol':str(protocol.resolve()),'protocol_sha256':PIN,'source_manifest':str(opt.sources.resolve()),'source_manifest_sha256':sha(opt.sources),
          'predictor':str(opt.law.resolve()),'predictor_sha256':sha(opt.law),'source_fit_report':str(opt.source_report.resolve()),
          'source_fit_report_sha256':sha(opt.source_report),'code_sha256':sha(__file__),'model':identity,'alpha_U':alpha,
          'beta_D':beta,'conditioned_prior_input_only':True,'fit_groups':sorted({c.group for c in fit}),
          'fit_raw_status':{k:{'passed':sum(c.gates[k]['status']=='pass' for c in fit),
                              'failed':[c.id for c in fit if c.gates[k]['status']!='pass']} for k in ('U','C')},
          'fit_agreement':summarize(fit)}
    write(opt.out/'CALIBRATION.json',seal)
    write(opt.out/'FIT_WINDOWS.json',{c.id:c.quality for c in fit})
    prototypes={key:np.mean([c.target['coord'] for c in fit if c.style==key],0) for key in sorted({c.style for c in fit})}
    del fit
    held=cases_for(entries,'heldout',model,law)
    scope,donor,safety,detail,style_accuracy=test(held,alpha,beta,opt.out/'heldout',model,state,prototypes)
    u=scope['U_minus_stationary']['coord_mse'];c=scope['C_minus_U']['coord_mse'];c0=scope['C_minus_stationary']['coord_mse']
    # Look at each independent registered gate; never replace a source gate with a movement result.
    raw=lambda k:len(safety[k]['failed'])==0
    music_margin=donor['increment_C_minus_U']
    source_status=source_report['evaluation']['gates']['numeric_source_gate']
    dec={'unconditional_generic_pilot':bool(u['median']>=.05 and u['positive_groups']>6 and raw('U') and not seal['fit_raw_status']['U']['failed']),
         'native_conditional_physical_gain':bool(c['median']>=.05 and c0['median']>=.05 and c['positive_groups']>=8 and c['ci95'][0]>0 and sum(v>0 for v in c['style_medians'].values())>=3),
         'native_conditional_donor_gain':bool(music_margin['groups']==12 and music_margin['mean']>=.02 and music_margin['positive_groups']>6),
         'native_conditional_raw':bool(raw('U') and raw('C') and raw('U_donor') and raw('C_donor') and raw('C_law_only_donor') and not seal['fit_raw_status']['C']['failed'] and not seal['fit_raw_status']['U']['failed']),
         'source_gate_pass':source_status}
    dec['conditional_pilot']=all(v is True for k,v in dec.items() if k!='unconditional_generic_pilot')
    report={'calibration':str((opt.out/'CALIBRATION.json').resolve()),'calibration_sha256':sha(opt.out/'CALIBRATION.json'),
            'fit':seal,'heldout_groups':sorted({c.group for c in held}),'heldout_source_domain':'Independent compositions for this source law; preexisting native backbone previously exposed to FD.',
            'heldout_comparisons':scope,'descriptive_heldout_style_from_train_actor_centroids':style_accuracy,'native_music_swap':donor,'raw_safety':safety,'verdicts':dec,'per_window':detail}
    write(opt.out/'REPORT.json',report)
    print(json.dumps({'alpha_U':alpha,'beta_D':beta,'coord_U':u,'coord_C_vs_U':c,'donor_gain':music_margin,'verdicts':dec}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('sources','law','source-report','out'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
