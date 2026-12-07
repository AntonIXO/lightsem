#!/usr/bin/env python3
"""Map saved own-song candidate/baseline bodies through the fresh fixed mapper and emit endpoint metrics."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from lightsem.conductor.body_transfer_v2 import make_outputs
from lightsem.conductor.body_transfer import decode
from lightsem.dance.lighting import _load_p2_colors,_resample_body_full_interval
from lightsem.experiments.dynamic_dance_combo.brightness import load_verified_loudness
from lightsem.experiments.dynamic_dance_combo.campaign import compile_world

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dup(dmx,patch):
    streams={}
    for f in patch:
        a=int(f['address'])-1; w=int(f['n_channels']); u=int(f['universe']); key=np.ascontiguousarray(dmx[:,u,a:a+w]).tobytes(); streams.setdefault(key,[]).append(f['name'])
    groups=[v for v in streams.values() if len(v)>1]; return sum(map(len,groups))/max(len(patch),1),groups
def map_one(body_path,audio,colors,loud,transfer,counts):
    with np.load(body_path,allow_pickle=False) as z: body=z['body'].astype(np.float32); time=z['time'].astype(np.float64)
    with np.load(colors,allow_pickle=False) as z: frames=len(z['left'])
    t40=np.arange(frames,dtype=np.float64)/40.; world=_resample_body_full_interval(body,time,t40); left,right,_,_,_=_load_p2_colors(colors,audio,len(t40)); lv,_=load_verified_loudness(loud,audio); dmx,patch,intent,brightness,hard=compile_world(world,t40,make_outputs(**counts),left,right,lv,transfer,mapper_id='01'); d=decode(dmx,patch); duplicate_rate,groups=dup(dmx,patch); luma=d['dimmer']*np.maximum(np.max(d['rgb'],axis=-1),1e-6); return {'time':t40,'dmx':dmx,'decoded':d,'intent':intent,'patch':patch,'hard':hard,'duplicate_rate':duplicate_rate,'duplicate_groups':groups,'luma':luma}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args();
    if args.out.exists(): raise FileExistsError(args.out)
    root=Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1'); cfg=json.loads(Path('/root/lightsem/configs/dance/fixed_c.json').read_text()); counts=cfg['lighting']['counts']; transfer=cfg['lighting']['transfer']; args.out.mkdir(parents=True)
    out={'schema':'lightsem.paper_method_dmx_followup.v1','method_root':str(args.method_root),'songs':{}}
    for song in ('shpongle','cure_for_me'):
        audio=root/f'source/{"shpongle.wav" if song=="shpongle" else "cure_for_me.wav"}'; colors=root/f'light_p2/{song}/P2.npz'; loud=root/f'loudness/{song}/loudness.json'; cand=args.method_root/'own_song'/f'{song}_candidate.npz'; base=args.method_root/'own_song'/f'{song}_baseline.npz'; c=map_one(cand,audio,colors,loud,transfer,counts); b=map_one(base,audio,colors,loud,transfer,counts); ca,ba=c['decoded'],b['decoded']; angle=(ca['angles_deg']-ba['angles_deg']+180)%360-180; rgb=ca['rgb'].astype(float)-ba['rgb'].astype(float); dim=ca['dimmer']-ba['dimmer']; luma=c['luma']-b['luma']; np.savez_compressed(args.out/f'{song}.npz',time=c['time'],candidate_dmx=c['dmx'],baseline_dmx=b['dmx'],candidate_pan_deg=ca['angles_deg'][...,0],candidate_tilt_deg=ca['angles_deg'][...,1],baseline_pan_deg=ba['angles_deg'][...,0],baseline_tilt_deg=ba['angles_deg'][...,1],candidate_rgb=ca['rgb'],baseline_rgb=ba['rgb'],candidate_dimmer=ca['dimmer'],baseline_dimmer=ba['dimmer']); out['songs'][song]={'audio':str(audio),'audio_sha256':sha(audio),'p2':str(colors),'p2_sha256':sha(colors),'loudness':str(loud),'loudness_sha256':sha(loud),'candidate_body':str(cand),'candidate_body_sha256':sha(cand),'baseline_body':str(base),'baseline_body_sha256':sha(base),'emission':str(args.out/f'{song}.npz'),'emission_sha256':sha(args.out/f'{song}.npz'),'finite':bool(np.isfinite(c['dmx']).all()),'angular_rms_deg':float(np.sqrt(np.mean(angle**2))),'angular_max_deg':float(np.max(np.abs(angle))),'rgb_rms_8bit':float(np.sqrt(np.mean(rgb**2))),'brightness_rms':float(np.sqrt(np.mean(luma**2))),'brightness_inactive_fraction':float(np.mean(ca['dimmer']<.02)),'brightness_saturation_high_fraction':float(np.mean(ca['dimmer']>=254/255)),'rgb_zero_channel_fraction':float(np.mean(ca['rgb']==0)),'duplicate_fixture_rate':float(c['duplicate_rate']),'duplicate_groups':c['duplicate_groups'],'hard_checks':c['hard'],'mapper':'01','p2_fixed':True,'brightness_fixed':True,'fixture_limits_off':transfer.get('apply_motion_limits') is False,'status':'pass' if c['hard'].get('finite',False) and c['duplicate_rate']<.1 else 'failed_endpoint_gate'}
    p=args.out/'DMX_ENDPOINTS.json'; p.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n'); (p.with_name(p.name+'.sha256.json')).write_text(json.dumps({'sha256':sha(p)})+'\n'); print(json.dumps({'status':'complete','songs':{s:r['status'] for s,r in out['songs'].items()}}))
if __name__=='__main__': main()
