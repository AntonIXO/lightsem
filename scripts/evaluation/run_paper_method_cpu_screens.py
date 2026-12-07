#!/usr/bin/env python3
"""CPU-only CKA/CMI screening on fresh two-song MuQ/Base92 features."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from sklearn.feature_selection import mutual_info_regression

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cka(a,b):
    a=a-a.mean(0,keepdims=True); b=b-b.mean(0,keepdims=True); k=a@a.T; l=b@b.T
    k=k-k.mean(0)-k.mean(1)[:,None]+k.mean(); l=l-l.mean(0)-l.mean(1)[:,None]+l.mean()
    return float((k*l).sum()/max(np.sqrt((k*k).sum()*(l*l).sum()),1e-12))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    root=Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1'); rows=[]
    for song,tag in [('shpongle','shpongle_retry1'),('cure_for_me','cure_for_me')]:
        feat=root/'features'/tag/'features'; body=(root/'native'/('shpongle_gpu_retry1' if song=='shpongle' else 'cure_for_me_gpu')/'full'/'body.npz')
        with np.load(feat/'timelines/input.npz',allow_pickle=False) as z: t=z['time']; muq=z['muq'];
        with np.load(feat/'base92/input.npz',allow_pickle=False) as z: b=z['x30']; bt=z['time30']
        with np.load(body,allow_pickle=False) as z: pos=z['world']
        # MuQ -> native 30 Hz and body root-relative speed proxy.
        q=t.astype(np.float64); mu=np.stack([np.interp(q,z if False else np.arange(len(muq)),muq[:,i]) for i in range(muq.shape[1])],1) if len(muq)==len(q) else np.stack([np.interp(q,np.linspace(q[0],q[-1],len(muq)),muq[:,i]) for i in range(muq.shape[1])],1)
        x=np.concatenate([mu,b],1); speed=np.linalg.norm(np.diff(pos,axis=0,prepend=pos[:1]),axis=-1).mean(1); n=min(len(x),len(speed)); rows.append({'song':song,'x':x[:n].astype(np.float32),'speed':speed[:n].astype(np.float32),'feature_sha256':sha(feat/'base92/input.npz'),'body_sha256':sha(body)})
    x=np.concatenate([r['x'] for r in rows]); y=np.concatenate([r['speed'] for r in rows]); rng=np.random.default_rng(7001); idx=rng.choice(len(x),min(1200,len(x)),replace=False); z=x[idx].astype(np.float64); yz=y[idx].astype(np.float64)
    # CMI screen: MI for family against speed, normalized only for ranking.
    mi_muq=mutual_info_regression(z[:,:z.shape[1]-92],yz,random_state=7001,n_neighbors=3); mi_base=mutual_info_regression(z[:,-92:],yz,random_state=7001,n_neighbors=3)
    report={'schema':'lightsem.paper_method_cpu_screens.v1','status':'screening_only','songs':[{k:v for k,v in r.items() if k not in ('x','speed')} for r in rows],'sample_frames':int(len(idx)),'cka':{'muq_vs_base92':cka(z[:,:-92],z[:,-92:]),'muq_vs_speed_proxy':cka(z[:,:-92],yz[:,None]),'base92_vs_speed_proxy':cka(z[:,-92:],yz[:,None])},'cmi_proxy':{'muq_mean_mi':float(np.mean(mi_muq)),'muq_top_mi':float(np.max(mi_muq)),'base92_mean_mi':float(np.mean(mi_base)),'base92_top_mi':float(np.max(mi_base))},'jacobian_screen':'not_run_without matched autograd forward capture','attention_routing':'not available in frozen native checkpoint','causal_boundary':'screening ranks only; matched forward interventions remain required'}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n'); (args.out.with_name(args.out.name+'.sha256.json')).write_text(json.dumps({'sha256':sha(args.out)})+'\n'); print(json.dumps({'status':report['status'],'sample_frames':len(idx),'cka':report['cka']}))
if __name__=='__main__': main()
