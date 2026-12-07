"""Authenticate and invert paired TRAIN motion at a frozen, single-clock native flow."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise, setup
from scripts.evaluation.audit_native_discrete_inverse import CORPUS, EulerWindow, load_case, maxabs, norm, pin
from scripts.evaluation.audit_native_inverse_gauge import canon, fk_pair_fields, rotations


CONTEXT_KEYS = ("fine","coarse","valid","indices","stereo_context","coarse_stereo")
BASELINE = "75a5969dd0116c19ce5886e9cb51b6250b9238fad86d91baac5f8926d067ba52"
ACTORS = "7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378"
STATE = {}


def atomic_json(path, payload):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("x") as f:
        json.dump(payload,f,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    tmp.rename(path)


def save_arrays(path, arrays, *, compress):
    if path.exists(): raise FileExistsError(path)
    temp=path.with_suffix(path.suffix+".partial")
    with temp.open("xb") as f:
        (np.savez_compressed if compress else np.savez)(f,**arrays)
        f.flush();os.fsync(f.fileno())
    temp.rename(path)


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def full_context(row, config, state, actors):
    ready=json.loads(pin(row["ready"],row["ready_sha256"]).read_text())
    spec={**row,"start_frame":0,"frames":ready["frames"]}
    inputs,kw,human,binding=load_case(spec,config,state,actors)
    ctx={k:x.detach().cpu().numpy() for k,x in zip(CONTEXT_KEYS[:4],inputs,strict=True)}
    ctx.update({k:kw[k].detach().cpu().numpy() for k in CONTEXT_KEYS[4:]})
    return ctx,human,binding,ready


def original_inputs():
    cfg,_=load_config()
    state=torch.load(pin(cfg["checkpoint"]["path"],BASELINE),map_location="cpu",weights_only=False)
    corpus=json.loads(pin(CORPUS,ACTORS).read_text())
    actors={r["key"]:r for r in corpus["entries"] if r["domain"]=="fd" and r["partition"]=="train"}
    return cfg,state,actors


def read_conditioning(row):
    """Reload complete verified actor-free features; rederive if volatile storage is gone."""
    path=Path(row["conditioning_path"])
    if path.exists():
        with np.load(pin(path,row["conditioning_sha256"])) as z:
            return {k:z[k] for k in CONTEXT_KEYS}
    cfg,state,actors=original_inputs()
    ctx,_,_,_=full_context(row,cfg,state,actors)
    if {k:array_sha(x) for k,x in ctx.items()}!=row["conditioning_array_shas"]:
        raise ValueError("Reconstituted native input arrays differ from frozen tensors")
    return ctx


def forward_inputs(row, ctx=None, *, device="cpu", clock_row=None):
    """Window of origin row's own song at its declared frame; override only for explicit controls.

    When clock_row is supplied, take that row's absolute start and length in
    this song. No modulo, interpolation, phase shift or duration alignment.
    Retain this song's complete native planner/stereo context.
    """
    c=read_conditioning(row) if ctx is None else ctx
    clock=row if clock_row is None else clock_row
    start,n=clock["start_frame"],clock["frames"]
    if start<0 or start+n>c["fine"].shape[1]:
        raise ValueError("This physical clock is outside the donor song")
    sl=slice(start,start+n)
    tensor=lambda x:torch.as_tensor(np.ascontiguousarray(x),device=device)
    args=(tensor(c["fine"][:,sl]),tensor(c["coarse"]),tensor(c["valid"]),tensor(c["indices"][:,sl]))
    kw={"stereo_context":tensor(c["stereo_context"][:,sl]),"coarse_stereo":tensor(c["coarse_stereo"])}
    return args,kw


def load_forward(row,model,ctx=None,*,clock_row=None):
    args,kw=forward_inputs(row,ctx,device=next(model.parameters()).device,clock_row=clock_row)
    return EulerWindow(model,args,kw)


def _initialize(out,tmpfs):
    setup()
    cfg,state,actors=original_inputs()
    model,_,_=load_model(cfg,"cpu")
    model.eval().requires_grad_(False)
    STATE.update(out=Path(out),tmpfs=Path(tmpfs),config=cfg,state=state,actors=actors,
                 model=model,noise=cpu_noise(model.flow,8320,7001).contiguous())


def invariance(target,actual):
    info={"root_identical":torch.equal(target[...,:3],actual[...,:3]),
          "contacts_identical":torch.equal(target[...,135:],actual[...,135:]),
          "rotation_matrix_max":maxabs(rotations(target)-rotations(actual)),
          "root_relative_fk_max":maxabs(fk_pair_fields(target)-fk_pair_fields(actual))}
    info["pass"]=info["root_identical"] and info["contacts_identical"] and info["rotation_matrix_max"]<=3e-6 and info["root_relative_fk_max"]<=5e-6
    return info


def invert(step, endpoint, model):
    normalized=(endpoint-model.flow.mean)/model.flow.std
    source,trace,ok=step.inverse(normalized)
    info={"converged":ok,"steps_reversed":len(trace),"max_iterations":max(i["iterations"] for i in trace),
          "anderson_accepted":sum(i.get("anderson_accepted",0) for i in trace),
          "largest_converged_step_rms":max((i.get("rms",0) for i in trace),default=0.)}
    if not ok:
        return source, {**info,"pass":False,"failed_trace":trace}
    replay=step.forward(source)
    raw=replay*model.flow.std+model.flow.mean
    gt=joints_from_features(model.flow.codec.decode(endpoint));recovered=joints_from_features(model.flow.codec.decode(raw))
    rel=(gt-gt[:,:,:1])-(recovered-recovered[:,:,:1])
    info.update(normalized_rms=norm(replay-normalized),normalized_max=maxabs(replay-normalized),
                native_raw_rms=norm(raw-endpoint),native_noncontacts_max=maxabs(raw[...,:135]-endpoint[...,:135]),
                decoded_contacts_max=maxabs(model.flow.codec.decode(raw)[...,135:]-model.flow.codec.decode(endpoint)[...,135:]),
                fk_relative_rms_m=norm(rel),fk_world_rms_m=norm(recovered-gt))
    info["pass"]=info["normalized_rms"]<=3e-5 and info["normalized_max"]<=1e-3 and info["fk_relative_rms_m"]<=1e-5
    if not info["pass"]:info["failed_trace"]=trace
    return source,info


def unpack_audio(ctx,state):
    # Use exactly the fine audio frames consumed by this flow. Undo the
    # checkpoint's fixed affine normalization to recover input features.
    means=np.r_[state["audio_normalizers"]["mean"],state["extra_normalizers"]["mean"][:1044]].astype("f")
    stds=np.r_[state["audio_normalizers"]["std"],state["extra_normalizers"]["std"][:1044]].astype("f")
    x=ctx["fine"][0,:,:1136]*stds+means
    if not np.isfinite(x).all() or np.min(x[:,1132])< -1e-5:
        raise ValueError("Invalid native physical descriptors")
    return x


def power_db(rms, axis):
    return (10*np.log10(np.maximum(np.mean(np.square(rms.astype(float)),axis=axis),1e-12))).astype("f")


@torch.inference_mode()
def process(spec):
    folder=STATE["out"]/spec["id"]
    folder.mkdir(exist_ok=False)
    ctx,human,binding,ready=full_context(spec,STATE["config"],STATE["state"],STATE["actors"])
    original=STATE["actors"][ready["key"]]
    base_timeline=pin(original["timeline"],original["timeline_sha256"])
    with np.load(base_timeline) as z:beats=z["beats"]
    if len(beats)<2 or np.any(np.diff(beats)<=0):raise ValueError("Missing observed beat clock")
    bpm=np.float32(60/np.median(np.diff(beats)))
    features=unpack_audio(ctx,STATE["state"])
    gmean=features.mean(0,dtype=np.float64).astype("f")
    gdb=power_db(features[:,1132],axis=0)
    cpath=STATE["tmpfs"]/(spec["id"]+".npz")
    save_arrays(cpath,ctx,compress=False)
    identity={**spec,"key":ready["key"],"conditioning_path":str(cpath),"conditioning_sha256":sha(cpath),
              "conditioning_array_shas":{k:array_sha(v) for k,v in ctx.items()},"timeline":str(base_timeline),
              "timeline_sha256":original["timeline_sha256"],"base_sha256":ready["cache_sha256"],
              "stereo_context_sha256":binding["context_sha256"],"wav_sha256":ready["wav_sha256"],
              "human_139_sha256":ready["sha256"],"native_frames":len(features)}
    model=STATE["model"]; output=[]
    for number,start in enumerate(spec["starts"]):
        frames=spec["frames"]; tag=f"w{number}_{start:05d}";meta={**identity,"window_id":f"{spec['id']}/{tag}","start_frame":start,"frames":frames}
        if frames!=360 or start%15 or start<0 or start+frames>len(features) or start+frames>8320:
            raise ValueError("Invalid authenticated common noise/actor window")
        args,kw=forward_inputs(meta,ctx);step=EulerWindow(model,args,kw)
        noise=STATE["noise"][:,start:start+frames].contiguous()
        pre=step.forward(noise)*model.flow.std+model.flow.mean
        stock=model.generate(*args,noise,**kw)[0]
        stock_error=maxabs(model.flow.codec.decode(pre)-stock)
        xh=human[:,start:start+frames].contiguous()
        h=canon(xh);g=canon(pre)
        ih,ig=invariance(h,xh),invariance(g,pre)
        record={"stock_forward_max":stock_error,"stock_forward_pass":stock_error<=4e-6,
                "observed_gauge":ih,"generated_gauge":ig}
        arrays={"time":np.arange(start,start+frames)/30,"noise":noise[0].numpy(),"actor_native":h[0].numpy(),
                "canonical_native":g[0].numpy(),"baseline_native":pre[0].numpy(),
                "audio_sections_raw":features[start:start+frames].reshape(6,60,1136).mean(1,dtype=np.float64).astype("f"),
                "audio_global_raw":gmean,"section_rms_db":power_db(features[start:start+frames,1132].reshape(6,60),axis=1),
                "global_rms_db":gdb,"bpm":bpm}
        if record["stock_forward_pass"] and ih["pass"] and ig["pass"]:
            for role,tgt in (("actor",h),("canonical",g)):
                src,rec=invert(step,tgt,model)
                arrays[role+"_source"]=src[0].numpy()
                record[role+"_roundtrip"]=rec
        ok=bool(record["stock_forward_pass"] and ih["pass"] and ig["pass"] and all(
            record.get(k+"_roundtrip",{}).get("pass",False) for k in ("actor","canonical")))
        path=folder/(tag+".npz")
        save_arrays(path,arrays,compress=True)
        output.append({**meta,"accepted":ok,"path":str(path.resolve()),"sha256":sha(path),"noise_sha256":array_sha(noise.numpy()),"checks":record})
    rec=folder/"SOURCE.json";atomic_json(rec,{"id":spec["id"],"entries":output})
    return str(rec),sha(rec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("protocol","cohort","out","scratch"):parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--protocol-sha256",required=True);parser.add_argument("--cohort-sha256",required=True)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    checked_proto=pin(args.protocol,args.protocol_sha256); cohort=pin(args.cohort,args.cohort_sha256)
    specs=json.loads(cohort.read_text())["rows"]
    if len({r['group'] for r in specs})!=44 or len(specs)!=44 or Counter(r['partition'] for r in specs)!={'fit':32,'heldout':12}:
        raise ValueError("Expected 44 distinct frozen TRAIN groups")
    committed={r["group"] for r in json.loads((Path("/root/lightsem/runs/20261127_native_inverse")/"PROTOCOL.json").read_text())["cohort"]}
    if not committed <= {r["group"] for r in specs if r['partition']=='fit'}:
        raise ValueError("Previously inverse-opened groups must remain in fitting partition")
    for style in ("Classic","Folk","Mix","Street"):
        if Counter(r["partition"] for r in specs if r["style"]==style)!={'fit':8,'heldout':3}:
            raise ValueError("Frozen style support mismatch")
    if not args.scratch.resolve().is_relative_to("/dev/shm") or not 1<=args.workers<=4:
        raise ValueError("Expected dedicated small CPU job and tmpfs cache")
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False);args.scratch.mkdir(mode=0o700,parents=True,exist_ok=False)
    pins={"protocol":str(checked_proto.resolve()),"protocol_sha256":sha(checked_proto),"cohort":str(cohort.resolve()),"cohort_sha256":sha(cohort),
          "code_sha256":sha(__file__),"baseline_checkpoint_sha256":BASELINE,"actor_manifest_sha256":ACTORS,
          "solver_source_sha256":sha(Path(__file__).with_name("audit_native_discrete_inverse.py")),
          "gauge_source_sha256":sha(Path(__file__).with_name("audit_native_inverse_gauge.py")),
          "seed":7001,"noise_reference_frames":8320,"cpu_workers":args.workers,"scratch":str(args.scratch.resolve())}
    atomic_json(args.out/"FREEZE.json",pins)
    header=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize,initargs=(args.out.resolve(),args.scratch.resolve())) as pool:
        jobs={pool.submit(process,spec):spec["id"] for spec in specs}
        for f in concurrent.futures.as_completed(jobs):
            result,digest=f.result();header.append((result,digest))
            print(f"{len(header)}/{len(specs)} {jobs[f]} verified source receipt",flush=True)
    entries=[];by_id={}
    for result,digest in header:
        src=json.loads(pin(result,digest).read_text());by_id[src["id"]]=src["entries"]
    for s in specs:entries.extend(by_id[s["id"]])
    passed=sum(r["accepted"] for r in entries)
    out={"schema":"native.discrete.window.sources.v1",**pins,"entries":entries,"group_receipts":[{"path":p,"sha256":h} for p,h in sorted(header)],
         "counts":{"groups":len(by_id),"windows":len(entries),"roundtrip_passed":passed},
         "status":"complete" if passed==len(entries) else "incomplete_inverse_roundtrips",
         "source_layout":"float32 T,139 initial normalized Euler source for two endpoints of the same frozen condition. Source roots and contacts unedited. actor_native actual observed endpoint canonical local 6D; canonical_native stock generated endpoint re-embedded into canonical local 6D preserving root, predecode contacts and FK; baseline_native original predecode stock output. Crop uses local fine context + full planner context, original absolute idx and stationary 7001 draw.",
         "audio_layout":"audio_sections_raw [6,1136], audio_global_raw [1136]: recovered from exact fine input by undoing fixed native affine scale; raw Base92[0:92], MuQ frozen L9[92:1116], 16 source + 4 physical mixture fields. section/global RMS dB = 10log10(mean(linear mixture RMS squared)), real beat BPM."}
    atomic_json(args.out/"MANIFEST.json",out)
    print(json.dumps(out["counts"]),flush=True)
    if passed!=len(entries):raise SystemExit(2)


if __name__=="__main__":main()
