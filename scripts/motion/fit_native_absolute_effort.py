"""Fit three native variance coefficients on actual FineDance trajectories."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, sha_array
from lightsem.eval.native_effort_trust import fit_native_effort
from lightsem.eval.native_gesture_persistence import persistence_windows
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.evaluation.run_dance_feature_causal import _prepare_generation
from scripts.motion.build_native_beat_actor_corpus import project_world
from scripts.motion.select_native_covariance import FROZEN, ROOT, SENTINELS, pin, read_jd, write
from scripts.motion.select_native_upper_band import MUSIC_MANIFEST, full_fd
from scripts.motion.screen_native_gesture_persistence import MOTION, MOTION_PIN

PORTS=('upper_slow','upper_fast','lower_slow')
STEP=.12
ZERO=np.zeros(3)
STENCIL={'stationary':ZERO,**{f'{name}_{port}':sgn*STEP*np.eye(3)[i]
         for i,port in enumerate(PORTS) for name,sgn in (('plus',1),('minus',-1))}}


def actor_effort(world):
    clock=np.arange(len(world))/30
    xy=project_world(world)
    measured=persistence_windows(clock,xy,np.isfinite(xy).all(-1),4)
    return {'time':measured['time'],'effort':measured['target'][:,0], 'valid':measured['valid'][:,0]}


def authentic_control(model, music, base, wav, n):
    head=model.section_effort_prior.predictor
    with torch.inference_mode():
        frames,rms,tempo,energy=head.frame_features(music,base,base_waveform_sha256=wav,
                                                    base_time=np.arange(len(base))/30.)
        sections=head.sections(frames,rms,tempo,energy)
        scalar=head.curve(sections,n,standardized=True).detach().cpu().float().reshape(1,n)
    if not torch.isfinite(scalar).all():
        raise ValueError('The authenticated effort control is nonfinite')
    return scalar,{'sections':sections.detach().cpu().reshape(-1).tolist(),
                   'frames':int(n),'standardized_curve_sha256':sha_array(scalar.numpy()),'control_source_sha256':wav}


def inputs(args,base,model,split):
    manifest=json.loads(FROZEN.read_text())
    for path,h in manifest['inputs'].items():pin(path,h)
    rows=[r for r in manifest['rows'] if r['source_partition']==split]
    if len(rows)!=(16 if split=='train' else 6):
        raise ValueError('Frozen FineDance cohort cardinality changed')
    records={}
    lookup={r['key']:r for r in json.loads(MUSIC_MANIFEST.read_text())['entries']}
    pin(MOTION,MOTION_PIN)
    original={r['key']:r for r in json.loads(MOTION.read_text())['entries'] if r['domain']=='fd'}
    for i,row in enumerate(rows):
        x,truth,audio,prov=full_fd(row,i,base,lookup)
        timeline=MusicTimeline.load(prov['phrase_beat_timeline'])
        wav=prov['audio_sha256']
        s,source=authentic_control(model,timeline,x[0],wav,len(x[0]))
        human=actor_effort(truth)
        other=original[row['key']]
        if other['group']!=row['group'] or other['partition']!=split or other['wav_sha256']!=wav:
            raise ValueError('FineDance calibration motion does not match registered V10 source')
        with np.load(pin(other['path'],other['sha256'])) as z:
            k=min(len(z['time4']),len(human['time']))
            mask=z['valid4'][:k,0]&human['valid'][:k]
            if (not np.array_equal(z['time4'][:k],human['time'][:k]) or not np.any(mask)
                    or not np.allclose(z['target4'][:k,0][mask],human['effort'][:k][mask],rtol=0,atol=1e-4)):
                raise ValueError('Released human and V10 torso-effort clocks or samples differ')
        records[row['id']]={'id':row['id'],'domain':'fd','group':row['group'],'x':x,'control':s,
            'human':human,'tempo':float(60/np.median(np.diff(timeline.beats))),
            'provenance':{**prov,'effort':source,'original_v10_table_sha256':other['sha256']}}
    if split=='train' and args.jd_sentinels:
        for song in SENTINELS:
            x,_,prov=read_jd(song,base)
            tl=MusicTimeline.load(prov['timeline_path'])
            with np.load(prov['base92_path']) as z:whole=z['x30']
            s,source=authentic_control(model,tl,whole,prov['audio_sha256'],len(x[0]))
            records[song]={'id':song,'domain':'jd','group':prov['group'],'x':x,'control':s,'human':None,
                    'tempo':float(60/np.median(np.diff(tl.beats))),'provenance':{**prov,'effort':source}}
    return records


def assign(model,beta):
    weight=dict(model.section_effort_prior.named_buffers()).get('weights')
    if weight is None or weight.shape!=(3,) or np.asarray(beta).shape!=(3,):
        raise ValueError('Three section effort scales required')
    weight.copy_(torch.as_tensor(beta,device=weight.device,dtype=weight.dtype))


def forward(path,model,norm,entry,noise,beta,device):
    x=entry['x'];n=len(x[0])
    conditional=beta is not None
    if conditional: assign(model,beta)
    norm=[tuple(a.to(device) for a in p) for p in norm]
    opts={'effort_control':entry['control'].to(device)} if conditional else {}
    with torch.inference_mode():
        native,_,_,_,_=_prepare_generation(model,norm,*x,norm[2],n,noise,**opts)
        raw=native[0].cpu().float()
        world=joints_from_features(raw).numpy().astype('f')
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        np.savez_compressed(f,time=np.arange(n)/30,world=world,native=raw.numpy(),contacts=raw[:,-4:].numpy())
    with np.load(path) as f:return f['world']


def evaluate_native(world,ref,domain):
    if not np.isfinite(world).all():
        return {'raw_pass':False,'raw':{'full':{'status':'rejected_raw_safety','reason':'nonfinite'}}}
    result={'raw':{'full':raw_gate(world,ref)}}
    if domain=='fd':
        result['raw']['prefix']=raw_gate(world[:1200],ref[:1200])
        metric=actor_effort(world)
        result.update(effort=metric['effort'].tolist(),effort_valid=metric['valid'].tolist(),time=metric['time'].tolist())
    result['raw_pass']=all(row['status']=='pass' for row in result['raw'].values())
    return result


def stencil_rows(row,entry):
    values=row['arms'];center=values['stationary']
    base={'key':entry['id'],'group':entry['group'],'domain':entry['domain'],'center':center['raw'],
          'plus':[values['plus_'+k]['raw'] for k in PORTS],'minus':[values['minus_'+k]['raw'] for k in PORTS]}
    truth=entry['human']
    if truth is not None:
        mask=truth['valid'].copy()
        for arm in values.values():
            if not np.array_equal(arm['time'],truth['time']):raise ValueError('Unmatched actual-motion effort clock')
            mask&=np.asarray(arm['effort_valid'])
        base.update(effort_center=np.asarray(center['effort'])[mask],human_effort=truth['effort'][mask],
                    effort_plus=[np.asarray(values['plus_'+k]['effort'])[mask] for k in PORTS],
                    effort_minus=[np.asarray(values['minus_'+k]['effort'])[mask] for k in PORTS])
        row.update(stencil_common_window_ids=np.flatnonzero(mask).tolist(),human_effort=truth['effort'].tolist(),
                   human_valid=truth['valid'].tolist(),time=truth['time'].tolist())
    return base


def correlation(x,y):
    if len(x)<3 or min(np.std(x),np.std(y))<=1e-9:return None
    return float(np.corrcoef(x,y)[0,1])


def development(records,base_arms,final_arms,offset):
    fd={k:r for k,r in records.items() if r['domain']=='fd'}
    result={}
    for name,row in fd.items():
        donor=min((d for d in fd.values() if d['group']!=row['group']),
                  key=lambda other:(abs(other['tempo']-row['tempo']),other['group']))
        human=row['human'];other=donor['human'];n=min(len(human['time']),len(other['time']))
        bv=base_arms[name];fv=final_arms[name]
        y=human['effort'][:n];m=human['valid'][:n]
        sy=np.roll(human['effort'],max(1,len(human['time'])//4))[:n]
        sm=np.roll(human['valid'],max(1,len(human['time'])//4))[:n]
        mask=m & sm & other['valid'][:n]
        if 'effort_valid' not in bv or 'effort_valid' not in fv:
            result[name]={'status':'unqualified_raw','donor':donor['id']};continue
        mask &= np.asarray(bv['effort_valid'][:n]) & np.asarray(fv['effort_valid'][:n])
        out={'donor':donor['id'],'donor_bpm':donor['tempo'],'own_bpm':row['tempo'],'windows':int(mask.sum())}
        for key,arm in (('baseline',bv),('candidate',fv)):
            obs=y[mask]+offset; x=np.asarray(arm['effort'][:n])[mask]
            score={lab:correlation(x,t[mask]) for lab,t in (('own',y),('shift',sy),('donor',other['effort'][:n]))}
            for lab in ('shift','donor'):
                score['own_minus_'+lab]=None if None in (score['own'],score[lab]) else score['own']-score[lab]
            score['mse'] = float(np.mean((obs-x)**2)) if mask.any() else None
            # Separate full-chart agreement even if the nearest donor is shorter.
            full=human['valid']&np.asarray(bv['effort_valid'])&np.asarray(fv['effort_valid'])
            score['full_windows']=int(full.sum())
            score['full_own']=correlation(np.asarray(arm['effort'])[full],human['effort'][full])
            score['full_mse']=float(np.mean((np.asarray(arm['effort'])[full]-human['effort'][full]-offset)**2)) if full.any() else None
            out[key]=score
        result[name]=out
    summary={}
    for metric in ('full_own','own','own_minus_shift','own_minus_donor','mse','full_mse'):
        changes=[r['candidate'][metric]-r['baseline'][metric] for r in result.values()
                 if 'candidate' in r and r['candidate'][metric] is not None and r['baseline'][metric] is not None]
        summary[metric]={'mean_change':float(np.mean(changes)) if changes else None,'median_change':float(np.median(changes)) if changes else None,
                         'positive':sum(x>0 for x in changes),'n':len(changes)}
    return {'songs':result,'paired_changes':summary,'metric':'Pearson versus own human, quarter-shifted human and nearest-BPM different human; raw 4s time, equal shared support.'}


def materialize(path,cfg,coeff,fit):
    state=torch.load(pin(cfg['checkpoint']['path'],cfg['checkpoint']['sha256']),map_location='cpu',weights_only=False)
    weight=state['model']['section_effort_prior.weights']
    weight.copy_(torch.as_tensor(coeff,dtype=weight.dtype))
    state['identity']={**state['identity'],'native_effort_calibration':{
        'fit':str(fit),'fit_sha256':sha(fit),'weights':list(coeff),'parent_template_sha256':cfg['checkpoint']['sha256']}}
    path.mkdir(parents=True,exist_ok=False); cp=path/'candidate.pt'
    with cp.open('xb') as f:torch.save(state,f)
    sealed={**cfg,'id':'native-fitted-section-effort','checkpoint':{'path':str(cp),'sha256':sha(cp)}}
    q=path/'candidate.json';write(q,sealed)
    model,_,_=load_model(sealed,device='cpu')
    if not np.allclose(model.section_effort_prior.weights.cpu().numpy(),coeff,atol=1e-7,rtol=0):
        raise ValueError('Saved nonlinear fit differs from deployed coefficients')
    return {'config':str(q),'config_sha256':sha(q),'checkpoint':sealed['checkpoint']}


def run(args):
    cfg,path=load_config(); protocol=args.protocol.resolve()
    if sha(protocol)!=args.protocol_sha256:raise ValueError('Protocol changed')
    if json.loads(protocol.read_text())['baseline']!=cfg['checkpoint']['sha256']:
        raise ValueError('Baseline differs from registered protocol')
    tmp=args.template.resolve(); template=json.loads(tmp.read_text()); model,norms,identity=load_model(template)
    incumbent,bnorm,bid=load_model(cfg)
    if set(k for k in model.state_dict() if not k.startswith('section_effort_prior.'))!=set(incumbent.state_dict()):
        raise ValueError('Unexpected non-effort changes in native model topology')
    for key,a in incumbent.state_dict().items():
        if not torch.equal(a,model.state_dict()[key]): raise ValueError('Original native checkpoint changed: '+key)
    if any(not torch.equal(a,b) for c,d in zip(norms,bnorm,strict=True) for a,b in zip(c,d,strict=True)):
        raise ValueError('Paired normalizer mismatch')
    split='val' if args.selection else 'train'
    records=inputs(args,cfg,model,split)
    nsum=sum(len(r['x'][0]) for r in records.values()); reps=9 if split=='train' else 2
    args.out=args.out.resolve();args.out.mkdir(exist_ok=False,parents=True)
    if shutil.disk_usage(args.out).free < 2*1024**3+nsum*845*reps:raise OSError('Insufficient local disk for all raw attempts')
    manifest={'split':split,'fd_groups':[r['group'] for r in records.values() if r['domain']=='fd'],
              'protocol':str(protocol),'protocol_sha256':args.protocol_sha256,'frozen':str(FROZEN),'frozen_sha256':sha(FROZEN),
              'template':str(tmp),'template_sha256':sha(tmp),'template_weights':identity,'baseline':bid,
              'seed':7001,'reference_frames':8320,'ports':list(PORTS),'device':args.device,'step':STEP,
              'code_sha256':sha(__file__),'optimizer_sha256':sha(Path(__file__).resolve().parents[2]/'lightsem/eval/native_effort_trust.py'),
              'jd_sentinels':args.jd_sentinels,'selection':str(args.selection.resolve()) if args.selection else None}
    write(args.out/'RUN.json',manifest)
    noises={k:cpu_noise(incumbent.flow,max(8320,len(r['x'][0])),7001)[:,:len(r['x'][0])].contiguous() for k,r in records.items()}
    check={}
    base_arms={}
    fit_rows=[]
    for idx,(key,r) in enumerate(records.items()):
        stencil=STENCIL if split=='train' and r['domain']=='fd' else {'stationary':ZERO}
        row={'id':key,'domain':r['domain'],'group':r['group'],'provenance':r['provenance'],
             'innovation_sha256':sha_array(noises[key].numpy()),'arms':{}}
        with accelerator_lock() if args.device=='cuda' else nullcontext():
            model.to(args.device);incumbent.to(args.device)
            for label,coeff in stencil.items():
                stationary=label=='stationary'
                dest=args.out/key/label/'body.npz'
                world=forward(dest,incumbent if stationary else model,bnorm if stationary else norms,r,noises[key],
                              None if stationary else coeff,args.device)
                if stationary:
                    ref=world
                    if idx==0 and split=='train':
                        zero=forward(args.out/key/'zero_identity/body.npz',model,norms,r,noises[key],ZERO,args.device)
                        error=float(np.max(np.abs(zero-world)))
                        row['zero_identity_max_abs_m']=error
                        if not np.allclose(zero,world,atol=1e-6,rtol=0):
                            raise ValueError('Zero variance controls do not reproduce original native body')
                arm=evaluate_native(world,ref,r['domain'])
                arm.update(coefficients=coeff.tolist(),body=str(dest),body_sha256=sha(dest))
                row['arms'][label]=arm
                if stationary:base_arms[key]=arm
            model.cpu();incumbent.cpu()
        if split=='train' and r['domain']=='fd': fit_rows.append(stencil_rows(row,r))
        receipt=args.out/key/'STENCIL.json';write(receipt,row)
        check[key]={'path':str(receipt),'sha256':sha(receipt)}
        print(f'{key}: authenticated {len(stencil)} complete native stencils',flush=True)
    if split=='train':
        fit=fit_native_effort(fit_rows);fitpath=args.out/'FIT.json'
        write(fitpath,{**manifest,'stencils':check,**fit})
        coefficient=np.asarray(fit['coefficients'],float)
        offset=fit['global_human_to_native_log_offset']
    else:
        prev=json.loads(pin(args.selection,json.loads(args.selection.with_suffix('.json.sha256.json').read_text())['sha256']).read_text())
        if (prev['status']!='fitted_raw_safe' or prev['protocol_sha256']!=args.protocol_sha256
                or prev['frozen_sha256']!=sha(FROZEN) or prev['template_sha256']!=sha(tmp)
                or set(prev['fd_groups'])&set(manifest['fd_groups'])):
            raise ValueError('Validation requires disjoint verified fit')
        coefficient=np.asarray(prev['coefficients'],float);offset=prev['global_human_to_native_log_offset']
        fitpath=pin(prev['fit'],prev['fit_sha256'])
    attempts=[];final_arms={}; passed=False
    for attempt,fraction in enumerate((1,.5) if split=='train' else (1,)):
        final_arms={}; coeff=coefficient*fraction
        for key,r in records.items():
            refpath=Path(base_arms[key]['body'])
            pin(refpath,base_arms[key]['body_sha256'])
            with np.load(refpath) as z:ref=z['world']
            directory=args.out/key/('candidate' if attempt==0 else 'candidate_half')
            dest=directory/'body.npz'
            with accelerator_lock() if args.device=='cuda' else nullcontext():
                model.to(args.device)
                world=forward(dest,model,norms,r,noises[key],coeff,args.device)
                model.cpu()
            arm=evaluate_native(world,ref,r['domain'])
            arm.update(song=key,body=str(dest),body_sha256=sha(dest),coefficients=coeff.tolist(),raw_safety_gate={
                'status':'pass' if arm['raw_pass'] else 'rejected_raw_safety','full':arm['raw']['full'],
                'prefix':arm['raw'].get('prefix')},d4max=False,d6=False,inputs=r['provenance'])
            write(directory/'GENERATION.json',arm)
            final_arms[key]=arm
        failed=[k for k,a in final_arms.items() if not a['raw_pass']]
        passed=not failed
        attempts.append({'scale':fraction,'coefficients':coeff.tolist(),'rejected_raw':failed,
                         'raw_results':{k:{'body':a['body'],'body_sha256':a['body_sha256'],'passed':a['raw_pass']}
                                        for k,a in final_arms.items()}})
        if passed:break
    agreement=development(records,base_arms,final_arms,offset)
    candidate=materialize(args.out/'selected',template,coeff.tolist(),fitpath) if passed and split=='train' else None
    report={**manifest,'status':('fitted_raw_safe' if split=='train' else 'validation_raw_safe') if passed else 'rejected_raw_safety',
            'fit':str(fitpath),'fit_sha256':sha(fitpath),'coefficients':coeff.tolist(),
            'global_human_to_native_log_offset':offset,'stencils':check,'attempts':attempts,
            'agreement':agreement,'candidate':candidate}
    write(args.out/'REPORT.json',report)
    print(json.dumps({'status':report['status'],'coefficients':coeff.tolist(),'full_own':agreement['paired_changes']['full_own'],
                      'candidate':candidate}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template',required=True,type=Path);p.add_argument('--protocol',required=True,type=Path)
    p.add_argument('--protocol-sha256',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--selection',type=Path,help='Sealed calibration report for validation on six original val groups')
    p.add_argument('--jd-sentinels',action='store_true');p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    run(p.parse_args())
