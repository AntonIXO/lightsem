#!/usr/bin/env python3
"""Generate paired own-song bodies for a paper-method checkpoint (no mapper/video)."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np, torch
from lightsem.experiments.native_dynamics.evaluation import setup, cpu_noise
from lightsem.experiments.native_dynamics.model import Config, NativeDynamicsModel
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.motion_study.music_model import MusicConfig
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.eval.training_health import motion_metrics
from scripts.motion.generate_native_stereo_demos import pool_native

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(saved,key,x,device):
    mu=torch.tensor(saved[key]['mean'],device=device); sd=torch.tensor(saved[key]['std'],device=device)
    return (torch.from_numpy(x).to(device)-mu)/sd

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--baseline',type=Path,required=True); ap.add_argument('--context-manifest',type=Path,required=True); ap.add_argument('--features-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--seed',type=int,default=7001); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    setup(); args.out.mkdir(parents=True)
    ctx=json.loads(args.context_manifest.read_text()); rows={r['id']:r for r in ctx['rows']}
    cand_saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False); base_saved=torch.load(args.baseline,map_location='cpu',weights_only=False)
    cand_cfg=Config(**cand_saved['config']); base_cfg=Config(**base_saved['config'])
    if cand_cfg.stereo_dim < 0: raise ValueError('candidate stereo_dim must be nonnegative')
    cand=NativeDynamicsModel(MusicConfig(**cand_saved['base_config']),cand_saved['normalizers'],cand_cfg).to(args.device).eval(); cand.load_state_dict(cand_saved['model'],strict=True)
    base=NativeDynamicsModel(MusicConfig(**base_saved['base_config']),base_saved['normalizers'],base_cfg).to(args.device).eval(); base.load_state_dict(base_saved['model'],strict=True)
    report={'schema':'lightsem.paper_method_own_song.v1','checkpoint':str(args.checkpoint),'checkpoint_sha256':sha(args.checkpoint),'baseline':str(args.baseline),'baseline_sha256':sha(args.baseline),'context_manifest':str(args.context_manifest),'context_manifest_sha256':sha(args.context_manifest),'seed':args.seed,'songs':{}}
    for song in ('shpongle','cure_for_me'):
        tag='shpongle_retry1' if song=='shpongle' else 'cure_for_me'
        root=args.features_root/tag
        timeline=MusicTimeline.load(root/'features/timelines/input.npz'); target=timeline.time.astype(np.float64)
        extra,_=model_features(timeline,target)
        with np.load(root/'features/base92/input.npz',allow_pickle=False) as z: base92=z['x30'].astype(np.float32); base_time=z['time30'].astype(np.float64)
        if len(target)!=len(base92): raise ValueError(f'{song}: feature length mismatch')
        row=rows.get(song) if cand_cfg.stereo_dim else None
        if cand_cfg.stereo_dim:
            with np.load(row['context_path'],allow_pickle=False) as z: stereo=np.stack([np.interp(target,z['time30'],z['fused30'][:,i]) for i in range(cand_cfg.stereo_dim)],axis=1).astype(np.float32)
        else:
            stereo=np.zeros((len(target),0),np.float32)
        base_t=norm(cand_saved,'audio_normalizers',base92,args.device)[None]; extra_t=norm(cand_saved,'extra_normalizers',extra,args.device)[None]; coarse_np=pool_native(extra,(len(target)+14)//15); coarse_t=norm(cand_saved,'extra_normalizers',coarse_np,args.device)[None]
        stereo_t=None; coarse_stereo_t=None
        if cand_cfg.stereo_dim:
            stereo_t=(torch.from_numpy(stereo).to(args.device)-torch.tensor(cand_saved['stereo_mean'],device=args.device))/torch.tensor(cand_saved['stereo_std'],device=args.device); stereo_t=stereo_t[None]
            coarse_stereo_np=pool_native(stereo,(len(target)+14)//15); coarse_stereo_t=(torch.from_numpy(coarse_stereo_np).to(args.device)-torch.tensor(cand_saved['stereo_mean'],device=args.device))/torch.tensor(cand_saved['stereo_std'],device=args.device); coarse_stereo_t=coarse_stereo_t[None]
        coarse_valid=torch.ones(1,coarse_t.shape[1],dtype=torch.bool,device=args.device); valid=torch.ones(1,len(target),dtype=torch.bool,device=args.device); idx=torch.arange(len(target),device=args.device,dtype=torch.long)[None]; noise=cpu_noise(cand.flow,len(target),args.seed).to(args.device)
        with torch.inference_mode():
            cb,_=cand.generate(torch.cat((base_t,extra_t),-1),coarse_t,coarse_valid,idx,noise,stereo_context=stereo_t,coarse_stereo=coarse_stereo_t,core_frames=960)
            bb,_=base.generate(torch.cat((norm(base_saved,'audio_normalizers',base92,args.device),norm(base_saved,'extra_normalizers',extra,args.device)),-1)[None],norm(base_saved,'extra_normalizers',coarse_np,args.device)[None],coarse_valid,idx,noise,core_frames=960)
        cbody=joints_from_features(cb.float())[0].cpu().numpy(); bbody=joints_from_features(bb.float())[0].cpu().numpy(); cm=motion_metrics(cbody,fps=30); bm=motion_metrics(bbody,fps=30); ratios={'speed':cm['speed_p95']/max(bm['speed_p95'],1e-6),'acceleration':cm['acceleration_raw']['p95']/max(bm['acceleration_raw']['p95'],1e-6),'jerk':cm['jerk_raw']['p95']/max(bm['jerk_raw']['p95'],1e-6)}; safe=bool(cm['finite'] and ratios['speed']<=1.5 and ratios['acceleration']<=2 and ratios['jerk']<=2)
        np.savez_compressed(args.out/f'{song}_candidate.npz',time=target,body=cbody,native=cb[0].float().cpu().numpy()); np.savez_compressed(args.out/f'{song}_baseline.npz',time=target,body=bbody,native=bb[0].float().cpu().numpy())
        report['songs'][song]={'candidate':str(args.out/f'{song}_candidate.npz'),'baseline':str(args.out/f'{song}_baseline.npz'),'candidate_sha256':sha(args.out/f'{song}_candidate.npz'),'baseline_sha256':sha(args.out/f'{song}_baseline.npz'),'frames':len(target),'ratios':ratios,'raw_safety':'pass' if safe else 'rejected_raw_safety','candidate_metrics':cm,'baseline_metrics':bm,'audio_feature_root':str(root),'context_row':row['id'] if row else None}
    out=args.out/'REPORT.json'; out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n'); (args.out/'REPORT.json.sha256.json').write_text(json.dumps({'sha256':sha(out)})+'\n'); print(json.dumps({'songs':{k:v['raw_safety'] for k,v in report['songs'].items()}}))
if __name__=='__main__': main()
