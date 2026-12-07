#!/usr/bin/env python3
"""Generate one paired TRAIN body and run the mandatory raw-body safety gate."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from lightsem.experiments.native_dynamics.evaluation import setup, cpu_noise
from lightsem.experiments.native_dynamics.model import Config, NativeDynamicsModel
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.motion_study.music_model import MusicConfig
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.eval.training_health import motion_metrics
from scripts.motion.generate_native_stereo_demos import pool_native
from scripts.motion.train_native_stereo_e2e import PilotRecords


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--context-manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=7001)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    setup(); args.out.mkdir(parents=True)
    # PilotRecords authenticates source/context hashes and the TRAIN-only split.
    records=PilotRecords(args.manifest,args.context_manifest,limit_frames=960)
    row=records.rows[0]
    def load_model(path):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        cfg=Config(**saved['config'])
        m=NativeDynamicsModel(MusicConfig(**saved['base_config']),saved['normalizers'],cfg)
        m.load_state_dict(saved['model'],strict=True); m.to(args.device).eval()
        return saved,m,cfg
    cand_saved,cand,cand_cfg=load_model(args.checkpoint); base_saved,base,base_cfg=load_model(args.baseline)
    if cand_saved.get('context_schema') != json.loads(args.context_manifest.read_text()).get('schema'):
        raise ValueError('candidate context schema mismatch')
    target_len=row['length']; base_np=row['base']; extra_np=row['extra']; stereo_np=row['stereo']
    dev=args.device
    def norm(saved, key, x):
        return (torch.from_numpy(x).to(dev)-torch.tensor(saved[key]['mean'],device=dev))/torch.tensor(saved[key]['std'],device=dev)
    base_t=norm(cand_saved,'audio_normalizers',base_np)[None]
    extra_t=norm(cand_saved,'extra_normalizers',extra_np)[None]
    stereo_t=None
    if cand_cfg.stereo_dim:
        stereo_t=(torch.from_numpy(stereo_np).to(dev)-torch.tensor(cand_saved['stereo_mean'],device=dev))/torch.tensor(cand_saved['stereo_std'],device=dev)
        stereo_t=stereo_t[None]
    coarse=pool_native(extra_np,(target_len+14)//15)
    coarse_t=norm(cand_saved,'extra_normalizers',coarse)[None]
    coarse_stereo_t=None
    if cand_cfg.stereo_dim:
        coarse_stereo=pool_native(stereo_np,(target_len+14)//15)
        coarse_stereo_t=(torch.from_numpy(coarse_stereo).to(dev)-torch.tensor(cand_saved['stereo_mean'],device=dev))/torch.tensor(cand_saved['stereo_std'],device=dev)
        coarse_stereo_t=coarse_stereo_t[None]
    valid=torch.ones(1,target_len,dtype=torch.bool,device=dev)
    coarse_valid=torch.ones(1,coarse_t.shape[1],dtype=torch.bool,device=dev)
    idx=torch.arange(target_len,device=dev,dtype=torch.long)[None]
    noise=cpu_noise(cand.flow,target_len,args.seed).to(dev)
    with torch.inference_mode():
        cb,_=cand.generate(torch.cat((base_t,extra_t),-1),coarse_t,coarse_valid,idx,noise,stereo_context=stereo_t,coarse_stereo=coarse_stereo_t,core_frames=960)
        if int(getattr(base_cfg,'stereo_dim',0)):
            bb,_=base.generate(torch.cat((base_t,extra_t),-1),coarse_t,coarse_valid,idx,noise,stereo_context=stereo_t,coarse_stereo=coarse_stereo_t,core_frames=960)
        else:
            bb,_=base.generate(torch.cat((base_t,extra_t),-1),coarse_t,coarse_valid,idx,noise,core_frames=960)
    cn=joints_from_features(cb.float())[0].cpu().numpy(); bn=joints_from_features(bb.float())[0].cpu().numpy()
    cm=motion_metrics(cn,fps=30); bm=motion_metrics(bn,fps=30)
    ratios={'speed':cm['speed_p95']/max(bm['speed_p95'],1e-6),'acceleration':cm['acceleration_raw']['p95']/max(bm['acceleration_raw']['p95'],1e-6),'jerk':cm['jerk_raw']['p95']/max(bm['jerk_raw']['p95'],1e-6)}
    safety=bool(cm['finite'] and ratios['speed']<=1.5 and ratios['acceleration']<=2.0 and ratios['jerk']<=2.0)
    np.savez_compressed(args.out/'candidate_body.npz',body=cn,native=cb[0].float().cpu().numpy())
    np.savez_compressed(args.out/'baseline_body.npz',body=bn,native=bb[0].float().cpu().numpy())
    report={'schema':'lightsem.paper_method_raw_audit.v1','status':'pass' if safety else 'rejected_raw_safety','checkpoint':str(args.checkpoint),'checkpoint_sha256':sha(args.checkpoint),'baseline':str(args.baseline),'baseline_sha256':sha(args.baseline),'manifest':str(args.manifest),'manifest_sha256':sha(args.manifest),'context_manifest':str(args.context_manifest),'context_manifest_sha256':sha(args.context_manifest),'row_key':row['key'],'seed':args.seed,'candidate_body':str(args.out/'candidate_body.npz'),'baseline_body':str(args.out/'baseline_body.npz'),'candidate_metrics':cm,'baseline_metrics':bm,'ratios':ratios,'gates':{'finite':bool(cm['finite']),'speed':ratios['speed']<=1.5,'acceleration':ratios['acceleration']<=2.0,'jerk':ratios['jerk']<=2.0,'phrase_metrics':'missing_for_train_row_pilot','own_song_audio_conditioning':'missing_for_train_row_pilot'}}
    out=args.out/'REPORT.json'; out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n'); (args.out/'REPORT.json.sha256.json').write_text(json.dumps({'sha256':sha(out)})+'\n')
    print(json.dumps({'status':report['status'],'row_key':row['key'],'ratios':ratios}))
if __name__=='__main__': main()
