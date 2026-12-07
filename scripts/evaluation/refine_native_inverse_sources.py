"""Repeat every V14c numerical inversion on the original inputs with tighter local solves."""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config,load_model,sha
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import setup
from scripts.evaluation.audit_native_discrete_inverse import maxabs,norm
from scripts.evaluation.prepare_native_inverse_sources import (array_sha,atomic_json,forward_inputs,load_forward,
                                                            read_conditioning,save_arrays)
from scripts.motion.build_native_beat_actor_corpus import checked,read_json


V1="27003a16a307b46015f5b00e3770ab5442e16b2abc8928a3aabcb8c82e35fabd"
COHORT="bafdedebd3a82b0515c39492e14b7fe17a8a1296ef587c6ee48c4395026472ef"
CONTEXT={}


def local_inverse(step,goal):
    y=goal
    reports=[]
    for i in reversed(range(32)):
        x=y.clone();prev=[];errs=[];proposals=[];best=None;best_r=float("inf");best_m=float("inf")
        best_qualified=None;qual_r=float("inf");qual_m=float("inf");reason="64_iteration_limit";accelerated=0
        for it in range(64):
            v=step.v(x,i);res=(x+v)-y;rr=norm(res);mx=maxabs(res)
            if not np.isfinite(rr) or maxabs(x)>1e5:reason="nonfinite_or_unbounded";break
            if (rr,mx)<(best_r,best_m):best=x;best_r,best_m=rr,mx
            if rr<=4e-7 and mx<=8e-6 and (rr,mx)<(qual_r,qual_m):best_qualified=x;qual_r,qual_m=rr,mx
            if rr<=3e-8 and mx<=2e-6:reason="tight_residual";break
            g=y-v
            proposals.append(g);errs.append((g-x).flatten());proposals=proposals[-5:];errs=errs[-5:]
            if it>=10:
                E=torch.stack(errs).double();gram=E@E.T
                ridge=max(float(gram.trace())/len(errs)*1e-4,1e-27)
                alpha=torch.linalg.solve(gram+ridge*torch.eye(len(errs),dtype=E.dtype),torch.ones(len(errs),dtype=E.dtype))
                if torch.isfinite(alpha).all() and abs(float(alpha.sum()))>1e-15:
                    extrap=torch.einsum("m,m...->...",(alpha/alpha.sum()).float(),torch.stack(proposals))
                    if torch.isfinite(extrap).all():
                        r_ex=(extrap+step.v(extrap,i))-y
                        r_gp=(g+step.v(g,i))-y
                        if (norm(r_ex),maxabs(r_ex)) < (norm(r_gp),maxabs(r_gp)):
                            g=extrap;accelerated+=1
            # If Picard reaches an exact fixed point, Anderson has also had
            # an opportunity to advance. A true fixed point is a floating plateau.
            if it>=10 and torch.equal(g,x):reason="float_fixed_point";break
            x=g
        passed=best_qualified is not None
        if passed:y=best_qualified
        else:y=best if best is not None else x
        reports.append({"step":i,"iterations":it+1,"termination":reason,"converged":passed,
                        "rms":qual_r if passed else (best_r if np.isfinite(best_r) else None),
                        "max":qual_m if passed else (best_m if np.isfinite(best_m) else None),"anderson_accepted":accelerated})
        if not passed:return y,reports,False
    return y,reports,True


def replay(step,source,endpoint,desired):
    generated=step.forward(source);model=step.model
    raw=generated*model.flow.std+model.flow.mean
    world=joints_from_features(model.flow.codec.decode(raw))
    target_world=joints_from_features(model.flow.codec.decode(endpoint))
    rel=(world-world[:,:,:1])-(target_world-target_world[:,:,:1])
    err=generated-desired
    report={"normalized_rms":norm(err),"normalized_max":maxabs(err),"native_raw_rms":norm(raw-endpoint),
            "native_noncontacts_max":maxabs(raw[...,:135]-endpoint[...,:135]),"decoded_contacts_max":maxabs(
                 model.flow.codec.decode(raw)[...,135:]-model.flow.codec.decode(endpoint)[...,135:]),
            "fk_relative_rms_m":norm(rel),"fk_world_rms_m":norm(world-target_world)}
    rank=max(report["normalized_rms"]/3e-5,report["normalized_max"]/1e-3,report["fk_relative_rms_m"]/1e-5)
    return report,rank,err.detach()


def refine(step,endpoint):
    desired=(endpoint-step.model.flow.mean)/step.model.flow.std
    root=desired; best=None;best_rank=float("inf");best_trace=None;best_report=None;best_attempt=0;trials=[]
    for j in range(3):
        source,trace,ok=local_inverse(step,root)
        if not ok:
            trials.append({"attempt":j,"step_converged":False,"trace":trace})
            if best is None:best=source;best_report={"pass":False};best_trace=trace
            break
        report,rank,error=replay(step,source,endpoint,desired)
        trials.append({"attempt":j,"step_converged":True,**report,
                       "max_step_rms":max(s["rms"] for s in trace),"max_iterations":max(s["iterations"] for s in trace),
                       "plateau_steps":sum(s["termination"]!="tight_residual" for s in trace)})
        if rank<best_rank:
            best=source;best_report=report;best_trace=trace;best_rank=rank;best_attempt=j
        if rank<=1:break
        # Numerical defect correction only. Final error always compares replay
        # with the untouched original observed/canonical endpoint.
        root=root-error
    return best,{"pass":best_rank<=1,"converged":len(best_trace)==32 and all(t["converged"] for t in best_trace),
                 "steps_reversed":len(best_trace),"chosen_attempt":best_attempt,**best_report,"attempts":trials,
                 "step_trace":best_trace}


def initialize(out):
    setup();cfg,_=load_config();model,_,_=load_model(cfg,"cpu")
    model.eval().requires_grad_(False);CONTEXT.update(out=Path(out),model=model)


@torch.inference_mode()
def group(records):
    out=CONTEXT["out"]/records[0]["id"];out.mkdir(exist_ok=False)
    model=CONTEXT["model"];rows=[]; ctx=read_conditioning(records[0])
    for row in records:
        source=checked(row["path"],row["sha256"])
        with np.load(source) as z:arr={k:z[k] for k in z.files if k not in ("actor_source","canonical_source")}
        all_shas={k:array_sha(v) for k,v in arr.items()}
        step=load_forward(row,model,ctx);args,kw=forward_inputs(row,ctx)
        noise=torch.from_numpy(arr["noise"])[None]
        normalized=step.forward(noise);stock_raw=normalized*model.flow.std+model.flow.mean
        reference=torch.from_numpy(arr["baseline_native"])[None]
        input_error=maxabs(stock_raw-reference)
        true_stock=model.generate(*args,noise,**kw)[0]
        production_error=maxabs(model.flow.codec.decode(stock_raw)-true_stock)
        if input_error or production_error>4e-6:
            raise ValueError("Frozen stationary initial state or stock map drift")
        rec={**{k:row["checks"][k] for k in ("observed_gauge","generated_gauge")},
             "stock_forward_max":production_error,"stock_forward_pass":production_error<=4e-6,
             "stationary_native_preclamp_vs_v1_max":input_error}
        for kind in ("actor","canonical"):
            s,r=refine(step,torch.from_numpy(arr[kind+"_native"])[None])
            rec[kind+"_roundtrip"]=r;arr[kind+"_source"]=s[0].numpy()
        path=out/source.name;save_arrays(path,arr,compress=True)
        with np.load(path) as z:
            if any(array_sha(z[k])!=h for k,h in all_shas.items()):raise ValueError("Original input array altered")
        ok=rec["stock_forward_pass"] and all(rec[k]["pass"] for k in ("observed_gauge","generated_gauge","actor_roundtrip","canonical_roundtrip"))
        rows.append({**row,"origin_path":row["path"],"origin_sha256":row["sha256"],"original_accepted":row["accepted"],
                     "original_input_shas":all_shas,"path":str(path.resolve()),"sha256":sha(path),
                     "accepted":ok,"checks":rec})
    rp=out/"SOURCE.json";atomic_json(rp,{"id":rows[0]["id"],"entries":rows})
    return str(rp),sha(rp),sum(r["accepted"] for r in rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True);ap.add_argument("--algorithm",type=Path,required=True)
    ap.add_argument("--algorithm-sha256",required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    src=read_json(checked(a.source,V1));algo=read_json(checked(a.algorithm,a.algorithm_sha256))
    if (algo["code_sha256"]!=sha(__file__) or src["cohort_sha256"]!=COHORT or algo["old_source_sha256"]!=V1 or
            algo["precise_steps"]!=[3e-8,2e-6] or algo["max_endpoint_corrections"]!=2):
        raise ValueError("Changed recovery protocol")
    a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
    grouped={}
    for row in src["entries"]:grouped.setdefault(row["id"],[]).append(row)
    pins={"algorithm":str(a.algorithm.resolve()),"algorithm_sha256":a.algorithm_sha256,"code_sha256":sha(__file__),
          "original_manifest":str(a.source.resolve()),"original_manifest_sha256":V1,"protocol_sha256":src["protocol_sha256"],
          "cohort_sha256":COHORT,"baseline_checkpoint_sha256":src["baseline_checkpoint_sha256"],"cpu_workers":3}
    atomic_json(a.out/"FREEZE.json",pins)
    ordered={};receipts=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn"),
             initializer=initialize,initargs=(str(a.out.resolve()),)) as pool:
        jobs={pool.submit(group,r):k for k,r in grouped.items()}
        for future in concurrent.futures.as_completed(jobs):
            path,pin,count=future.result();id=jobs[future];rr=read_json(checked(path,pin))
            ordered[id]=rr["entries"];receipts.append({"path":path,"sha256":pin})
            print(f"{len(ordered)}/{len(grouped)} {id} precise passes {count}/2",flush=True)
    rows=[e for id in grouped for e in ordered[id]]
    passed=sum(e["accepted"] for e in rows)
    out={**src,**pins,"entries":rows,"group_receipts":sorted(receipts,key=lambda r:r["path"]),
         "counts":{"groups":len(grouped),"windows":len(rows),"roundtrip_passed":passed},
         "status":"complete" if passed==len(rows) else "incomplete_inverse_roundtrips"}
    atomic_json(a.out/"MANIFEST.json",out);print(json.dumps(out["counts"]),flush=True)
    if passed!=len(rows):raise SystemExit(2)

if __name__=="__main__":main()
