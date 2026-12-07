"""Fixed-map correction of the archived V14c native inverse using its entire forward path."""
import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config,load_model,sha
from lightsem.experiments.native_dynamics.evaluation import setup
from scripts.evaluation.audit_native_discrete_inverse import norm,maxabs
from scripts.evaluation.prepare_native_inverse_sources import array_sha,atomic_json,forward_inputs,load_forward,read_conditioning,save_arrays
from scripts.evaluation.refine_native_inverse_sources import V1,COHORT,refine,replay
from scripts.motion.build_native_beat_actor_corpus import checked,read_json


PROCESS={}


def warm(step,initial,desired):
    trajectory=[initial]
    for i in range(32):
        trajectory.append(trajectory[-1]+step.v(trajectory[-1],i))
    y=desired; reports=[]
    for i in reversed(range(32)):
        x=trajectory[i]+(y-trajectory[i+1])
        best=None;best_r=float("inf");best_m=float("inf");stale=0;reason="10_updates"
        for it in range(10):
            v=step.v(x,i);error=x+v-y;rr=norm(error);mx=maxabs(error)
            if not np.isfinite(rr) or not np.isfinite(mx):
                return initial,reports,False
            if rr<best_r:
                best=x;best_r=rr;best_m=mx;stale=0
            else:stale+=1
            if rr<=3e-8 and mx<=2e-6:reason="tight_residual";break
            if stale>=2:reason="two_nonimprovements";break
            x=y-v
        ok=best_r<=4e-7 and best_m<=8e-6
        reports.append({"step":i,"iterations":it+1,"rms":best_r,"max":best_m,"termination":reason,"converged":ok})
        if not ok:return best,reports,False
        y=best
    return y,reports,True


def solve(step,initial,endpoint):
    goal=(endpoint-step.model.flow.mean)/step.model.flow.std
    src,trace,ok=warm(step,initial,goal)
    record={"step_trace":trace,"steps_reversed":len(trace),"converged":ok,
            "field_calls_to_reverse":32+sum(t["iterations"] for t in trace)}
    if ok:
        audit,rank,_=replay(step,src,endpoint,goal)
        record.update(audit)
        ok=rank<=1
    record["pass"]=ok
    return src,record


def init(out,threads):
    setup();torch.set_num_threads(threads)
    model,_,_=load_model(load_config()[0],"cpu")
    model.eval().requires_grad_(False)
    PROCESS.update(model=model,out=Path(out))


def get_inputs(row):
    npz=checked(row["path"],row["sha256"])
    with np.load(npz) as z:return {k:z[k] for k in z.files}


@torch.inference_mode()
def engineering(args):
    init(args.out,args.threads)
    orig=read_json(args.source);r=next(r for r in orig["entries"] if r["id"]=="fd_024" and r["start_frame"]==510)
    prec=read_json(args.precise/"fd_024"/"SOURCE.json")["entries"][0]
    data=get_inputs(r); md=PROCESS["model"];ctx=read_conditioning(r);step=load_forward(r,md,ctx)
    pars,kw=forward_inputs(r,ctx);noise=torch.as_tensor(data["noise"])[None]
    raw=step.forward(noise)*md.flow.std+md.flow.mean
    expected=torch.as_tensor(data["baseline_native"])[None];stock=md.generate(*pars,noise,**kw)[0]
    initial_error=maxabs(raw-expected)
    result={"threads":torch.get_num_threads(),"original_source_manifest_sha256":sha(args.source),
            "precision_group_sha256":sha(args.precise/"fd_024"/"SOURCE.json"),"case":r["window_id"],
            "stock_vs_sealed_preclamp_max":initial_error,"stock_vs_euler_decoded_max":maxabs(md.flow.codec.decode(raw)-stock),
            "engineering_code_sha256":sha(__file__),"roles":{}}
    with np.load(checked(prec["path"],prec["sha256"])) as reference:
        for role in ("actor","canonical"):
            start=time.monotonic()
            src,record=solve(step,torch.from_numpy(data[role+"_source"])[None],torch.from_numpy(data[role+"_native"])[None])
            ds=norm(src-torch.as_tensor(reference[role+"_source"])[None])
            result["roles"][role]={k:v for k,v in record.items() if k!="step_trace"}|{"precision_v2_source_rms_difference":ds,"elapsed_s":time.monotonic()-start,
                             "worst_step_rms":max(x["rms"] for x in record["step_trace"]),"worst_step_max":max(x["max"] for x in record["step_trace"])}
    result["pass"]=initial_error==0 and result["stock_vs_euler_decoded_max"]<=4e-6 and all(
        r["pass"] and r["precision_v2_source_rms_difference"]<=1e-4 for r in result["roles"].values())
    atomic_json(args.out,result);print(json.dumps(result,allow_nan=False))
    if not result["pass"]:raise SystemExit(2)


@torch.inference_mode()
def process(records):
    folder=PROCESS["out"]/records[0]["id"];folder.mkdir(exist_ok=False)
    md=PROCESS["model"];ctx=read_conditioning(records[0]);rows=[]
    for row in records:
        original=get_inputs(row); arrays={k:v for k,v in original.items() if k not in ("actor_source","canonical_source")}
        hashes={k:array_sha(v) for k,v in arrays.items()}
        step=load_forward(row,md,ctx);args,kw=forward_inputs(row,ctx)
        noise=torch.from_numpy(arrays["noise"])[None]
        raw=step.forward(noise)*md.flow.std+md.flow.mean
        actual=md.generate(*args,noise,**kw)[0]
        old_delta=maxabs(raw-torch.as_tensor(arrays["baseline_native"])[None])
        stock=maxabs(md.flow.codec.decode(raw)-actual)
        if old_delta!=0 or stock>4e-6:raise ValueError("Stationary finite map/stock changed")
        result={k:row["checks"][k] for k in ("observed_gauge","generated_gauge")}
        result.update(stock_forward_max=stock,stock_forward_pass=True,stationary_native_preclamp_vs_v1_max=old_delta)
        for role in ("actor","canonical"):
            ep=torch.from_numpy(arrays[role+"_native"])[None]
            src,record=solve(step,torch.from_numpy(original[role+"_source"])[None],ep)
            if not record["pass"]:
                src,precise=refine(step,ep)
                record={"warm_attempt":record,"fallback":"sealed_precision_v2",**precise}
            else:record["fallback"]=None
            arrays[role+"_source"]=src[0].numpy()
            result[role+"_roundtrip"]=record
        ok=all(result[k]["pass"] for k in ("observed_gauge","generated_gauge","actor_roundtrip","canonical_roundtrip"))
        path=folder/Path(row["path"]).name;save_arrays(path,arrays,compress=True)
        with np.load(path) as z:
            if any(array_sha(z[k])!=h for k,h in hashes.items()):raise ValueError("Original target changed")
        rows.append({**row,"origin_path":row["path"],"origin_sha256":row["sha256"],"original_input_shas":hashes,
                     "original_accepted":row["accepted"],"accepted":ok,"checks":result,"path":str(path.resolve()),"sha256":sha(path)})
    rec=folder/"SOURCE.json";atomic_json(rec,{"id":rows[0]["id"],"entries":rows});return str(rec),sha(rec),sum(r["accepted"] for r in rows)


def full(args):
    src=read_json(checked(args.source,V1));algo=read_json(checked(args.algorithm,args.algorithm_sha256))
    if (algo["code_sha256"]!=sha(__file__) or src["cohort_sha256"]!=COHORT or algo["old_source_sha256"]!=V1 or
        algo["fallback_code_sha256"]!=sha(Path(__file__).with_name("refine_native_inverse_sources.py"))):
        raise ValueError("Warm source freeze drift")
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    groups={}
    for r in src["entries"]:groups.setdefault(r["id"],[]).append(r)
    pins={"algorithm":str(args.algorithm.resolve()),"algorithm_sha256":sha(args.algorithm),"code_sha256":sha(__file__),
          "original_manifest":str(args.source.resolve()),"original_manifest_sha256":V1,"protocol_sha256":src["protocol_sha256"],
          "cohort_sha256":COHORT,"cpu_workers":3,"threads_per_worker":algo["production_threads"]}
    atomic_json(args.out/"FREEZE.json",pins)
    ordered={};receipts=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context("spawn"),
                initializer=init,initargs=(str(args.out.resolve()),algo["production_threads"])) as pool:
        jobs={pool.submit(process,rr):k for k,rr in groups.items()}
        for job in concurrent.futures.as_completed(jobs):
            path,pin,count=job.result();ordered[jobs[job]]=read_json(checked(path,pin))["entries"]
            receipts.append({"path":path,"sha256":pin});print(f"{len(ordered)}/{len(groups)} {jobs[job]} passes {count}/2",flush=True)
    entries=[e for key in groups for e in ordered[key]]
    passed=sum(e["accepted"] for e in entries)
    report={**src,**pins,"entries":entries,"group_receipts":sorted(receipts,key=lambda v:v["path"]),"counts":{
         "groups":len(groups),"windows":len(entries),"roundtrip_passed":passed},"status":"complete" if passed==len(entries) else "incomplete_inverse_roundtrips"}
    atomic_json(args.out/"MANIFEST.json",report);print(json.dumps(report["counts"]),flush=True)
    if passed!=len(entries):raise SystemExit(2)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("mode",choices=("engineering","full"))
    ap.add_argument("--source",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--precise",type=Path);ap.add_argument("--threads",type=int,choices=(2,4),default=4)
    ap.add_argument("--algorithm",type=Path);ap.add_argument("--algorithm-sha256")
    args=ap.parse_args()
    if args.mode=="engineering":engineering(args)
    else:full(args)

if __name__=="__main__":main()
