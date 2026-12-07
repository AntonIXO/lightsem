"""Validate V11 section effort against measured actor motion and fixed-audio nulls."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import zipfile
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from lightsem.dance.baseline import checked_asset,load_config,load_model,sha
from lightsem.dance.pipeline import accelerator_lock,load_stereo_context,sha_array
from lightsem.eval.native_gesture_persistence import persistence_windows
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate,write_receipt
from scripts.evaluation.run_dance_feature_causal import _load_inputs,_prepare_generation
from scripts.motion.build_native_beat_actor_corpus import project_world
from scripts.motion.select_native_upper_band import MUSIC_MANIFEST,full_fd

ROOT=Path('/root/lightsem/runs')
STUDY=ROOT/'20261127_motion_repair'
FD=ROOT/'20261127_fd_stereo'
AIST=ROOT/'20261127_unseen_effort'
PROTOCOL=STUDY/'PROTOCOL_V11_EFFORT.json'
PROTOCOL_SHA='281f8902b1e91fa81d86a8e07046d6caf838a10ca54ec1b644db3d1c133ee618'
SCOPE='0940fd6eded02b947591837f778a526752de043957436bcec4ba72a88e059ad2'
FD_IDS={'fd_159','fd_173','fd_027','fd_067','fd_030','fd_181'}
COCO13=[0,5,6,7,8,9,10,11,12,13,14,15,16]


def read(path):return json.loads(Path(path).read_text())
def pinned(path,h):return checked_asset({'path':str(path),'sha256':h})


def freeze(out):
    pinned(PROTOCOL,PROTOCOL_SHA)
    scope=read(pinned(AIST/'EVALUATION_SCOPE.json',SCOPE))
    for path,h in scope['sources'].items():pinned(AIST/path,h)
    cohorts={}; all_inputs={str(PROTOCOL):PROTOCOL_SHA,str(AIST/'EVALUATION_SCOPE.json'):SCOPE}
    for name,manifest in (('fd',FD/'COHORT.json'),('aist',AIST/'COHORT.json')):
        all_inputs[str(manifest)]=sha(manifest)
        if name=='aist':pinned(manifest,'689793a0db873b0aac93f4fdcc67ceb750e4e887c74d5582095f962dd90a4ae9')
        entries=read(manifest)['rows'];meta={}
        if name=='fd':
            actors=STUDY/'v8_actor_corpus/MANIFEST.json'
            pinned(actors,'7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378')
            groups={r['key']:r for r in read(actors)['entries'] if r['domain']=='fd' and r['partition']=='val'}
            entries=[r for r in entries if r['id'] in FD_IDS and r['split']=='dev'];primary=[r['id'] for r in entries]
            if set(primary)!=FD_IDS:raise ValueError('Incorrect FD validation membership')
        else:
            primary=scope['primary_ids']
            if set(scope['sensitivity_ids'])!={r['id'] for r in entries} or len(primary)!=7:raise ValueError('Incorrect narrow AIST membership')
        for r in entries:
            if name=='fd':
                original=groups[r['key']]
                if original['wav_sha256']!=r['wav_sha256'] or original['group']!=r['group']:raise ValueError('FD waveform/group drift')
                tl=pinned(original['timeline'],original['timeline_sha256']);wave=r['wav_sha256']
            else:tl=pinned(r['timeline'],r['timeline_sha256']);wave=r['wav_sha256']
            with np.load(tl) as v:
                beats=v['beats']; rms=v['mixture'][:,0].astype(float)
                bpm=float(60/np.median(np.diff(beats)));db=float(10*np.log10(np.mean(rms**2).clip(1e-12)))
            meta[r['id']]={'bpm':bpm,'db':db,'wave':wave,'timeline':str(tl),'timeline_sha256':sha(tl)}
        for key,m in meta.items():
            candidates=[k for k in primary if k!=key and meta[k]['wave']!=m['wave']]
            other=min(candidates,key=lambda k:(abs(np.log(meta[k]['bpm']/m['bpm'])),abs(meta[k]['db']-m['db']),k))
            m.update(donor=other,donor_bpm_gap=abs(meta[other]['bpm']-m['bpm']))
        cohorts[name]={'tracks':meta,'primary':primary,'all':[r['id'] for r in entries]}
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    write_receipt(out,{'protocol_sha256':PROTOCOL_SHA,'binding':all_inputs,'cohorts':cohorts,
        'scoring':'One complete factual and common-prefix own/quarter/half shift/closest-BPM donor, draw 7001 from stationary 8320-field. Preserve actual source seconds (no warping). Target and generated share original actor observation masks. Source-matched curves independently recomputed for each whole acoustic intervention. Stratifications separate; no training or tuning.',
        'geometry':'FD and native use exact V10 project_world and persistence_windows on native30. AIST triangulations use checked c01 camera rotation, orthographic frontal camera x and upward y, no fitted view or perspective, COCO13 layout. Observe original frames [::2] at zero origin and crop to common actual clock. Physical squared error is log-torso-length/s squared with the single saved TRAIN actor-to-native intercept.',
        'coverage':'FD all six factual raw gates and >half improvement, median >=.03. External strict primary seven and all-eight sensitivity exactly as EVALUATION_SCOPE, no all-eight strict pass when a clock is ambiguous. Require all factual and common counterfactual gates; at least 10 complete valid 4s sections for external, 4 for FD correlation. Onset/phrase/artistic claims not endpoints.',
        'uncertainty':'2000 paired bootstrap resamples of composition IDs, seed=0, medians and pairwise finite coverage. Acoustic donor/shift controls recompute actual generation; pose, observed interval and standardized Gaussian held fixed.'})


def load_tracks(scope,cfg,frozen):
    if scope=='fd':
        lookup={r['key']:r for r in read(MUSIC_MANIFEST)['entries']}
        rows={r['id']:r for r in read(FD/'FROZEN.json')['rows']}
        result={}
        for i,k in enumerate(frozen['all']):
            r=rows[k]
            values,world,_,prov=full_fd(r,i,cfg,lookup)
            timeline=MusicTimeline.load(frozen['tracks'][k]['timeline'])
            xy=project_world(world);t=np.arange(len(xy))/30.
            result[k]=dict(track=r,timeline=timeline,values=tuple(v.astype(np.float32) for v in values),
                           waveform=r['wav_sha256'],xy=xy,observed=np.isfinite(xy).all(-1),pose_time=t,inputs=prov)
        return result
    manifest=read(AIST/'COHORT.json')
    cameras=read(AIST/'sync/CAMERAS.json');archive=pinned(cameras['archive_path'],cameras['archive_sha256'])
    cal={r['id']:r for r in cameras['rows']};result={}
    with zipfile.ZipFile(archive) as zipfile_:
        for r in manifest['rows']:
            k=r['id']; c=cal[k];member=zipfile_.read(c['calibration_member'])
            if hashlib.sha256(member).hexdigest()!=c['calibration_sha256'] or c['take']!=r['take']:raise ValueError('Unknown camera calibration')
            c01=next(v for v in json.loads(member) if v['name']=='c01')
            wav=pinned(r['wav'],r['wav_sha256'])
            tl,base,binding=_load_inputs(wav,pinned(r['timeline'],r['timeline_sha256']),pinned(r['base92'],r['base92_sha256']),cfg)
            st,sinfo=load_stereo_context(wav,tl,cfg,automatic_manifest=pinned(r['stereo_manifest'],r['stereo_manifest_sha256']))
            if sinfo['context_sha256']!=r['stereo_context_sha256']:raise ValueError('Stereo mismatch')
            extra,_=model_features(tl,np.arange(len(base))/30)
            with np.load(pinned(r['pose'],r['pose_sha256'])) as z:
                t=z['time60']; xyz=z['world_coco17']
            if not np.allclose(t,np.arange(len(t))/60) or xyz.shape!=(len(t),17,3):raise ValueError('Wrong original triangulation clock')
            camera=xyz[::2,COCO13]@Rotation.from_rotvec(c01['rotation']).as_matrix().T
            xy=camera[...,:2]*np.array([1.,-1.])
            result[k]=dict(track=r,timeline=tl,values=(base.astype(np.float32),extra.astype(np.float32),st.astype(np.float32)),
                           waveform=r['wav_sha256'],xy=xy,observed=np.isfinite(xy).all(-1),pose_time=t[::2],inputs={**binding,'stereo':sinfo,'camera':c})
    return result


def human(record,body=None):
    t=record['pose_time'];mask=record['observed'];xy=record['xy']
    if body is not None:
        n=min(len(body),len(t));t=t[:n];mask=mask[:n];xy=project_world(body[:n]);mask=mask&np.isfinite(xy).all(-1)
    # Missing actor coordinates stay missing, both in velocities and masks.
    a=persistence_windows(t,np.nan_to_num(xy,nan=0,posinf=0,neginf=0),mask,4.)
    return {k:a[k][:,0] for k in ('target','valid','coverage')}|{'time':a['time']}


def paired_scores(actor,bodies,offset,min_windows):
    curves={'actor':actor,**bodies}
    n=min(len(c['time']) for c in curves.values());time=actor['time'][:n]
    mask=np.ones(n,bool)
    for c in curves.values():
        if not np.array_equal(time,c['time'][:n]):raise ValueError('Section clocks differ')
        mask&=c['valid'][:n]
    y=actor['target'][:n][mask].astype(float)
    scores={}
    for k,c in bodies.items():
        v=c['target'][:n][mask].astype(float)
        use=len(y)>=min_windows and np.std(y)>1e-7 and np.std(v)>1e-7
        scores[k]={'r':float(np.corrcoef(y,v)[0,1]) if use else None,
                   'calibrated_log_effort_mse':float(np.mean((v-y-offset)**2)) if len(y) else None,
                   'uncalibrated_log_effort_mse':float(np.mean((v-y)**2)) if len(y) else None,
                   'native_mean':float(v.mean()) if len(y) else None}
    return dict(windows=int(mask.sum()),total=n,section_starts_s=time.tolist(),paired_valid=mask.tolist(),human=y.tolist(),scores=scores)


def bootstrap(values):
    valid=[float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:return {'n':0,'positive':0,'median':None,'ci95':None}
    x=np.array(valid);bs=np.random.default_rng(0).choice(x,(2000,len(x)),replace=True)
    return {'n':len(x),'positive':int((x>0).sum()),'median':float(np.median(x)),
            'ci95':np.percentile(np.median(bs,axis=1),[2.5,97.5]).tolist()}


def margins(scoring):
    s=scoring['scores']
    def sub(a,b):return None if a is None or b is None else a-b
    out={}
    for role in ('baseline','candidate'):
        own=s[role+'/own']['r']
        for arm in ('quarter','half','donor'):
            out[role+'_own_minus_'+arm]=sub(own,s[role+'/'+arm]['r'])
    out['direct_own_gain']=sub(s['candidate/own']['r'],s['baseline/own']['r'])
    for arm in ('quarter','half','donor'):out['gain_margin_'+arm]=sub(out['candidate_own_minus_'+arm],out['baseline_own_minus_'+arm])
    out['calibrated_mse_gain']=sub(s['baseline/own']['calibrated_log_effort_mse'],s['candidate/own']['calibrated_log_effort_mse'])
    return out


def run(args):
    frozen=read(args.freeze)
    if frozen['protocol_sha256']!=PROTOCOL_SHA:raise ValueError('Protocol changed')
    for p,h in frozen['binding'].items():pinned(p,h)
    config,base_path=load_config(); proto=read(PROTOCOL);fit=read(args.train_report)
    if fit.get('status')!='fitted_raw_safe' or fit['protocol_sha256']!=PROTOCOL_SHA:raise ValueError('No eligible authenticated training report')
    source=fit['candidate']
    if sha(args.candidate_config)!=source['config_sha256']:raise ValueError('Candidate drift from TRAIN selection')
    candidate=read(args.candidate_config)
    if candidate['checkpoint']['sha256']!=source['checkpoint']['sha256'] or config['checkpoint']['sha256']!=proto['baseline']:
        raise ValueError('Matched checkpoint identities changed')
    if args.cohort=='aist':
        if not args.pilot_report:raise ValueError('Narrow held-out external cohort requires a passing FD pilot')
        pilot=read(args.pilot_report)
        if not (pilot['scope']=='fd' and pilot['candidate_checkpoint']==candidate['checkpoint']['sha256'] and
                pilot['freeze_sha256']==sha(args.freeze) and pilot['primary']['pilot_pass']):
            raise ValueError('FD pilot did not pass')
    cfgs={'baseline':config,'candidate':candidate};scope=frozen['cohorts'][args.cohort]
    tracks=load_tracks(args.cohort,config,scope)
    args.out.mkdir(parents=True,exist_ok=False)
    with accelerator_lock() if args.device=='cuda' else nullcontext():
        models={k:load_model(v,device=args.device)[:2] for k,v in cfgs.items()};torch.set_num_threads(4)
        predictor=models['candidate'][0].section_effort_prior.predictor
        for k,r in tracks.items():
            a,rm,b,db=predictor.frame_features(r['timeline'],r['values'][0],base_waveform_sha256=r['waveform'],
                                               base_time=np.arange(len(r['values'][0]))/30)
            r.update(acoustic=a.detach(),rms=rm.detach(),bpm=b,db=db)
            if not np.isclose(b,scope['tracks'][k]['bpm']):raise ValueError('Frozen tempo mismatch')
        recordings={}
        for k in scope['all']:
            rec=tracks[k];donor_id=scope['tracks'][k]['donor'];donor=tracks[donor_id]
            f=len(rec['values'][0]);n=min(f,len(donor['values'][0]))
            if min(len(rec['acoustic']),len(donor['acoustic']))<n:raise ValueError('Truncated live acoustic input')
            actor=human(rec);masks={};arms={};baselines={};noise_pins={}
            full= {}
            for role,(model,norms) in models.items():
                for arm,length,src,shift in (('full',f,rec,0),('own',n,rec,0),('quarter',n,rec,n//4),
                                             ('half',n,rec,n//2),('donor',n,donor,0)):
                    if arm=='own' and f==n:
                        arms[role+'/own']=arms[role+'/full'];masks[role+'/own']=full[role];continue
                    values=tuple(np.roll(y[:length],shift,axis=0) if shift else y[:length] for y in src['values'])
                    noise=cpu_noise(model.flow,max(8320,length),7001)[:,:length].contiguous()
                    nh=sha_array(noise.numpy())
                    if length in noise_pins and noise_pins[length]!=nh:raise ValueError('Mismatched stationary draw')
                    noise_pins[length]=nh
                    control=None;metadata=None
                    if role=='candidate':
                        af=src['acoustic'][:length].roll(shift,0);rm=src['rms'][:length].roll(shift,0)
                        sections=predictor.sections(af,rm,src['bpm'],src['db'])
                        control=predictor.curve(sections,length,standardized=True).reshape(1,length)
                        metadata={'raw_section_log_effort':sections.cpu().tolist(),'standardized_curve_sha256':sha_array(control.cpu().numpy())}
                    native,_,_,_,_=_prepare_generation(model,norms,*values,norms[2],length,noise,effort_control=control)
                    world=joints_from_features(native)[0].cpu().numpy();raw=native[0].cpu().numpy()
                    if role=='baseline':baselines[arm]=world
                    gate=raw_gate(world,baselines[arm])
                    item={'frames':length,'draw_sha256':nh,'raw':gate,'world_sha256':sha_array(world),
                          'native_sha256':sha_array(raw),'actual_source':src['waveform'],'shift_frames':shift,'learned_control':metadata}
                    if arm=='full' or gate['status']!='pass':
                        path=args.out/k/role/(arm+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(path,native=raw,world=world,time=np.arange(length)/30)
                        item['artifact']={'path':str(path.resolve()),'sha256':sha(path)}
                        with np.load(path) as saved:
                            world=saved['world'];item['raw']=raw_gate(world,baselines[arm])
                    metric=human(rec,world)
                    arms[role+'/'+arm]=item
                    if arm=='full':full[role]=metric
                    else:masks[role+'/'+arm]=metric
            common=paired_scores(actor,masks,fit['global_human_to_native_log_offset'],10 if args.cohort=='aist' else 4)
            fact=paired_scores(actor,full,fit['global_human_to_native_log_offset'],10 if args.cohort=='aist' else 4)
            v=[fact['scores'][role]['r'] for role in ('baseline','candidate')]
            full_gain=None if None in v else v[1]-v[0]
            recordings[k]={'donor':donor_id,'tempo_gap':scope['tracks'][k]['donor_bpm_gap'],'raw_and_provenance':arms,
                           'data':rec['inputs'],'common':common,'full_factual':fact,'full_own_gain':full_gain,'margins':margins(common)}
            print(k,'full own gain',full_gain,'common windows',common['windows'],flush=True)
    def summary(ids):
        d={g:bootstrap([recordings[k]['margins'][g] for k in ids]) for g in recordings[ids[0]]['margins']}
        d['full_own_gain']=bootstrap([recordings[k]['full_own_gain'] for k in ids])
        d['raw_all_full']=all(recordings[k]['raw_and_provenance'][r+'/full']['raw']['status']=='pass' for k in ids for r in models)
        d['raw_all_controls']=all(i['raw']['status']=='pass' for k in ids for i in recordings[k]['raw_and_provenance'].values())
        d['ids']=ids; g=d['full_own_gain']; d['pilot_pass']=args.cohort=='fd' and d['raw_all_full'] and len(ids)==6 and g['n']==6 and g['positive']>3 and g['median']>=.03
        d['numeric_narrow_gates']=args.cohort=='aist' and d['raw_all_full'] and d['raw_all_controls'] and all(
            d[metric]['n']>=6 and d[metric]['positive']>d[metric]['n']/2 and d[metric]['median']>=.05 for metric in
            ('direct_own_gain','gain_margin_quarter','gain_margin_half','gain_margin_donor'))
        return d
    a=summary(scope['primary']);b=summary(scope['all'])
    write_receipt(args.out/'REPORT.json',{'scope':args.cohort,'freeze_sha256':sha(args.freeze),'protocol_sha256':PROTOCOL_SHA,
       'code_sha256':sha(__file__),'baseline_checkpoint':config['checkpoint']['sha256'],'candidate_checkpoint':candidate['checkpoint']['sha256'],
       'train_report_sha256':sha(args.train_report),'training_actor_to_native_offset':fit['global_human_to_native_log_offset'],
       'pilot_sha256':sha(args.pilot_report) if args.pilot_report else None,'primary':a,'sensitivity':b,'rows':recordings,
       'all_eight_independent_strict_gate':bool(args.cohort=='aist' and len(scope['primary'])==8 and a['numeric_narrow_gates'])})


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('freeze');p.add_argument('--out',required=True,type=Path)
    p=sub.add_parser('score');p.add_argument('--cohort',choices=['fd','aist'],required=True)
    for name in ('freeze','train-report','candidate-config','out'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--pilot-report',type=Path);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=ap.parse_args()
    if args.action=='freeze':freeze(args.out)
    else:run(args)


if __name__=='__main__':main()
