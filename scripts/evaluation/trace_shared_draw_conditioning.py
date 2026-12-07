"""Factor authentic fine-audio, fine-stereo and pre-flow planner state on two song excerpts."""
import itertools
import json
import math
import argparse
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_model, load_config, checked_asset, sha
from lightsem.dance.pipeline import sha_array, write_json
from lightsem.eval.causal_attribution import paired_raw_safety_gate
from lightsem.eval.training_health import motion_metrics
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from lightsem.experiments.native_repair.assessment import raw_metrics
from scripts.evaluation.audit_cross_song_flow_noise import read_inputs, velocity


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--reference",type=Path,required=True)
    args=ap.parse_args()
    out=args.root/"forward"
    out.mkdir(parents=True,exist_ok=False)
    conf,_=load_config()
    model,_,identity=load_model(conf,"cpu")
    state=torch.load(checked_asset(conf["checkpoint"]),map_location="cpu",weights_only=False)
    n=1800
    nb=n//15
    noise=cpu_noise(model.flow,conf["noise_reference_frames"],conf["draw_seed"])[:,:n].contiguous()
    items=[]
    worlds={}
    raw={}
    pins={}
    plan_records={}
    with torch.inference_mode():
        for s in ("shpongle","cure_for_me"):
            src=args.source/(s+".json")
            receipt=json.loads(src.read_text())
            pos,kw=read_inputs(receipt,state,conf)
            fine,coarse,valid,clock=pos
            valid[:,nb:]=False
            coarse[:,nb:]=0
            kw["coarse_stereo"][:,nb:]=0
            kw["stereo_context"]=kw["stereo_context"][:,:n]
            pos=(fine[:,:n],coarse,valid,clock[:,:n])
            _,plan=model.condition(*pos,**kw)
            plan_path=out/(s+"_planner.npz")
            np.savez_compressed(plan_path,conditioning=plan["conditioning"][0,:nb].numpy())
            plan_records[s]={"path":str(plan_path.resolve()),"sha256":sha(plan_path)}
            items.append((pos,kw,plan["conditioning"]))
            pins[s]={"source":sha(src),"original_audio":receipt["inputs"]["audio_sha256"]}

        def forward(key,f,st,p,control=None):
            fine=items[f][0][0]
            _,coarse,valid,clock=items[p][0]
            kw={"stereo_context":items[st][1]["stereo_context"],"coarse_stereo":items[p][1]["coarse_stereo"]}
            donor=items[p][2].clone()
            if control=="shift":
                donor[:,:nb]=donor[:,:nb].roll(20,dims=1)
            elif control=="random":
                order=np.random.default_rng(7001).permutation(nb)
                donor[:,:nb]=donor[:,order].clone()
            native,_=model.generate(fine,coarse,valid,clock,noise,plan_override=donor,**kw)
            path=out/(key+".npz")
            w=joints_from_features(native)[0].numpy()
            np.savez_compressed(path,time=np.arange(n)/30,native=native[0].numpy(),world=w)
            with np.load(path) as z:
                w=z["world"]
            worlds[key]=w
            raw[key]={"path":str(path.resolve()),"sha256":sha(path),"raw_health":motion_metrics(w),
                      "kinematics":raw_metrics(w),"planner_valid_prefix_sha256":sha_array(donor[0,:nb].numpy()),
                      "duplicate_joint_streams":22-len(np.unique(w.transpose(1,0,2),axis=0)),
                      "fine_song":f,"stereo_song":st,"planner_song":p,"planner_control":control}
        for f,st,p in itertools.product(range(2),repeat=3):
            forward(f"{f}{st}{p}",f,st,p)
        for host in (0,1):
            for control in ("shift","random"):
                forward(f"host{host}_{control}",host,host,1-host,control)
    old=json.loads((args.reference/"REPORT.json").read_text())
    diffs={}
    for name,key in (("shpongle","000"),("cure_for_me","111")):
        with np.load(checked_asset(old["bodies"][name+"_offset0"])) as z:
            diffs[name]=float(np.max(abs(z["world"]-worlds[key])))
        if diffs[name]>=1e-4:
            raise ValueError(f"Independent factual run differs on {name}: {diffs[name]}")
    def vel(w):
        v=velocity(w)
        return v-v.mean(0)
    y0=vel(worlds["000"])
    delta=vel(worlds["111"])-y0
    norm=np.vdot(delta,delta)
    proj={}
    for key,w in worlds.items():
        v=vel(w)-y0
        h=raw[key]["fine_song"]
        proj[key]=float(np.vdot(delta,v)/norm)
        raw[key]["gate_vs_own_fine_song"]=paired_raw_safety_gate(raw[key]["raw_health"],raw[str(h)*3]["raw_health"])
        raw[key]["motion_projection"]=proj[key]
    shares={}
    for i,name in enumerate(("fine_audio","fine_stereo","planner_state")):
        total=0.
        for bits in itertools.product(range(2),repeat=3):
            if bits[i]:
                continue
            alt=list(bits);alt[i]=1;k=sum(bits)
            a="".join(map(str,bits));b="".join(map(str,alt))
            total+=math.factorial(k)*math.factorial(2-k)/6*(proj[b]-proj[a])
        shares[name]=total
    report={"protocol_sha256":sha(args.root/"PROTOCOL.json"),"clarification_sha256":sha(args.root/"INPUT_CLARIFICATION.md"),
            "source_sha256":sha(__file__),"sources":pins,"planner_states":plan_records,"model":identity,
            "noise_sha256":sha_array(noise.numpy()),"reference_max_abs_m":diffs,"coordinate":"0 Shpongle, 1 Cure",
            "signed_velocity_shares":shares,"fine_share":shares["fine_audio"]+shares["fine_stereo"],
            "all_cube_raw_pass":all(raw[k]["gate_vs_own_fine_song"]["status"]=="pass" for k in raw if len(k)==3),
            "raw":raw,"precision":"CPU float32 native, float64 contrasts; original central 56 seconds"}
    write_json(out/"REPORT.json",report)
    print(shares,report["all_cube_raw_pass"],flush=True)


if __name__=="__main__":
    main()
