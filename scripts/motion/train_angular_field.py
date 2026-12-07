"""Constrained training of a music-conditioned angular field inside native flow."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.angular_field import AngularField
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.motion.train_articulation_field import (
    direction_loss, field_inputs, frozen_velocity, load_row, model_inputs, relative_world, write,
)


REGIONS = ((20,21),(18,19),(4,5),(7,8))
FEET = (7,8,10,11)


def effort(world):
    rel = world-world[:,:,:1]
    speed2 = torch.diff(rel,dim=1).square().sum(-1)
    per_region = torch.stack([speed2[:,:,list(ids)].mean(-1) for ids in REGIONS],-1)
    bins = F.avg_pool1d(per_region.transpose(1,2),15,stride=15)
    return bins.clamp_min(1e-10).log() * .5


def similarity(a, b):
    x,y=effort(a),effort(b)
    return F.cosine_similarity(x-x.mean(-1,keepdim=True),y-y.mean(-1,keepdim=True),dim=-1).mean(1)


def angular(field, flow, prepared, state, t):
    return field(prepared[-1],t,state,flow.mean,flow.std)


def integrate(flow, head, prepared, noise, *, grad):
    # Backpropagating through every step is essential: a local angular
    # correction can affect the frozen field's root derivative later in time.
    state=noise
    for i in range(32):
        t=noise.new_full((len(noise),),i/32)
        def advance(x,clock,embedded):
            v=frozen_velocity(flow,prepared,x,clock)
            if head is not None:
                v=v+head(embedded,clock,x,flow.mean,flow.std)
            return x+v/32
        if grad:
            state=checkpoint(advance,state,t,prepared[-1],use_reentrant=False)
        else:
            with torch.no_grad():state=advance(state,t,prepared[-1])
    return flow.codec.decode(state*flow.std+flow.mean)


def gaussian_residual(x):
    k=torch.arange(-6,7,device=x.device,dtype=x.dtype)
    weights=torch.softmax(-.5*(k/1.5)**2,0).view(1,1,-1)
    original=x.flatten(2).transpose(1,2)
    values=original.reshape(-1,1,original.shape[-1])
    padded=torch.cat((values[:,:,:1].expand(-1,-1,6),values,values[:,:,-1:].expand(-1,-1,6)),-1)
    lo=F.conv1d(padded,weights)
    return (values-lo).reshape_as(original)


def rms(x):
    return x.flatten(1).square().mean(-1).clamp_min(1e-14).sqrt()


def physics(world, floor):
    rel=world-world[:,:,:1]
    vel=torch.diff(rel,dim=1)*30
    jerk=torch.diff(vel,n=2,dim=1)*900
    tail=torch.quantile(jerk.square().sum(-1).mean(-1).clamp_min(1e-16).sqrt(),.95,dim=1)
    foot=world[:,:,FEET]
    foot_v=torch.gradient(foot,spacing=1/30,dim=1)[0]
    support=(foot[...,1]<=floor[:,None,None]+.05)&(foot_v[...,1].abs()<=.20)
    horizontal=foot_v[...,[0,2]].norm(dim=-1)
    slides=[]
    for v,mask in zip(horizontal,support):
        # Penalize a loss of contact entirely. The strict evaluation independently
        # rejects undefined slide, and the continuous baseline-foot term below
        # still supplies gradients on potentially lost contacts.
        slides.append(torch.quantile(v[mask],.95) if mask.any() else v.amax())
    return torch.stack((tail,rms(gaussian_residual(rel)),rms(gaussian_residual(world[:,:,0,1:2])),
                        torch.stack(slides),vel.norm(dim=-1).mean((1,2))),dim=-1),support,horizontal


def physical_constraint(world, reference, opts, dual):
    floor=torch.quantile(reference[:,:,FEET,1].flatten(1),.02,dim=1)
    a,_,slide=physics(world,floor)
    b,support,old_slide=physics(reference,floor)
    ratios=a / b.clamp_min(1e-7)
    # Constrain acceleration of the feet that were really supporting the
    # frozen body too: erasing that support must not bypass the slide loss.
    old_contact=F.relu(slide-old_slide)*support
    support_penalty=old_contact.sum()/support.sum().clamp_min(1)
    bounds=opts["train_safety_ratio"]
    upper=[bounds[k] for k in ("jerk_max","hf_max","root_max","foot_slide_max","speed_max")]
    signed=torch.cat((ratios.clamp_min(1e-9).log()-ratios.new_tensor(upper).log(),
                      (ratios.new_tensor(bounds["speed_min"]).log()-ratios[:,-1:].clamp_min(1e-9).log())),1)
    violation=F.relu(signed)
    penalty=(violation*dual).sum(-1).mean()+8*violation.square().sum(-1).mean()+support_penalty
    return penalty,signed.detach().mean(0)


def paired_objective(own,wrong,truth):
    own_direction=1-direction_loss(own-own[:,:,:1],truth-truth[:,:,:1])
    wrong_direction=1-direction_loss(wrong-wrong[:,:,:1],truth-truth[:,:,:1])
    own_effort,wrong_effort=similarity(own,truth),similarity(wrong,truth)
    ranking=(F.relu(.03-own_direction+wrong_direction)+F.relu(.06-own_effort+wrong_effort)).mean()
    return .35*(1-own_direction.mean())+.65*(1-own_effort.mean())+.5*ranking


def step_loss(parent,head,records,indices,rng,step,opts,dual):
    n=opts["window_frames"]; device=parent.flow.mean.device
    starts=[int(rng.integers(0,len(records[i]["target"])-n+1)) for i in indices]
    cond=torch.stack([records[i]["condition"][s:s+n] for i,s in zip(indices,starts)]).to(device)
    targets=torch.as_tensor(np.stack([records[i]["target"][s:s+n] for i,s in zip(indices,starts)]),device=device)
    noise=cpu_noise(parent.flow,n,int(rng.integers(0,2**31)),len(indices)).to(device)
    t=torch.as_tensor(rng.uniform(.05,.95,len(indices)),device=device,dtype=torch.float32)
    flow=parent.flow; y=(targets-flow.mean)/flow.std; state=noise.lerp(y,t[:,None,None])
    both=field_inputs(flow,cond,head)
    def shifted(parts):
        base,bias,ctx,ctrl=parts
        return (base.roll(1,0),bias.roll(1,0),tuple(v.roll(1,0) if torch.is_tensor(v) and v.ndim and v.shape[0]==len(indices) else v for v in ctx),ctrl.roll(1,0))
    other=shifted(both)
    truth=joints_from_features(targets)
    def approximate(p):
        with torch.no_grad(): old=frozen_velocity(flow,p,state,t)
        residual=angular(head,flow,p,state,t)
        velocity=old+residual
        pose=(state+(1-t[:,None,None])*velocity)*flow.std+flow.mean
        return velocity,joints_from_features(pose)
    own_velocity,own=approximate(both); _,wrong=approximate(other)
    cfm=F.mse_loss(own_velocity[...,9:135],(y-noise)[...,9:135])
    loss=cfm+.4*paired_objective(own,wrong,truth)
    constraints=None
    if step % opts["rollout_interval"]==0:
        # Pair the first two target windows with different real TRAIN inputs.
        # Both conditions see the identical draw for a given target.
        def subset(p):
            base,bias,ctx,ctrl=p
            return base[:2],bias[:2],tuple(v[:2] if torch.is_tensor(v) and v.ndim and v.shape[0]==len(indices) else v for v in ctx),ctrl[:2]
        own_p,wrong_p=subset(both),subset(other)
        actual=integrate(flow,head,own_p,noise[:2],grad=True)
        wrong_pose=integrate(flow,head,wrong_p,noise[:2],grad=True)
        own_w,wrong_w=joints_from_features(actual),joints_from_features(wrong_pose)
        fixed=joints_from_features(integrate(flow,None,own_p,noise[:2],grad=False))
        fixed_wrong=joints_from_features(integrate(flow,None,wrong_p,noise[:2],grad=False))
        own_guard,g1=physical_constraint(own_w,fixed,opts,dual)
        other_guard,g2=physical_constraint(wrong_w,fixed_wrong,opts,dual)
        constraints=(g1+g2)/2
        loss=loss+paired_objective(own_w,wrong_w,truth[:2])+(own_guard+other_guard)/2
    return loss,constraints


def pair_scores(world,truth):
    if len(world)!=len(truth):raise ValueError("Unequal real and generated clocks")
    a,b=[torch.from_numpy(x)[None].float() for x in (world,truth)]
    return {"effort":float(similarity(a,b)),"direction":float(1-direction_loss(a-a[:,:,:1],b-b[:,:,:1]))}


def select_donors(records):
    bpm=[]
    for r in records:
        period=r['audio'][0][:,91]
        good=period[np.isfinite(period)&(period>.15)&(period<3)]
        if not len(good):raise ValueError(f"Unknown tempo {r['id']}")
        bpm.append(60/np.median(good))
    return [min((j for j in range(len(records)) if i!=j),key=lambda j:(abs(np.log(bpm[j]/bpm[i])),records[j]['id'])) for i in range(len(records))]


def generate(model,norms,audio):
    args,kw=model_inputs(audio,norms)
    n=len(audio[0]);noise=cpu_noise(model.flow,max(8320,n),7001)[:,:n].contiguous().to(model.flow.mean.device)
    with torch.inference_mode():
        native,_=model.generate(*args,noise,**kw)
        return native[0].cpu().numpy(),joints_from_features(native)[0].cpu().numpy()


def held_windows(records, train):
    donors=select_donors(records)
    for i,row in enumerate(records):
        donor=records[donors[i]]
        n=min(len(row['target']),len(donor['target']))
        if train:
            n=min(n,360); start=(len(row['target'])-n)//2; ds=(len(donor['target'])-n)//2
        else:
            start=0;ds=0
        def part(r,s):return tuple(a[s:s+n] for a in r['audio'])
        own,wrong=part(row,start),part(donor,ds)
        yield row,donor,own,wrong,row['target'][start:start+n]


def score(records, parent, candidate, norms, out, train, baseline_cache):
    out.mkdir(parents=True,exist_ok=False); decision=[]
    for row,donor,own,wrong,target in held_windows(records,train):
        folder=out/row["id"];folder.mkdir()
        modes={"own":own,"donor":wrong}
        if not train:modes["shift"]=tuple(np.roll(x,len(target)//3,axis=0) for x in own)
        truth=joints_from_features(torch.from_numpy(target)[None])[0].numpy()
        gates={};scores={};deltas={}
        if not train and len(target)<len(row["target"]):
            # Additionally score full-length own and shift raw safety, retaining
            # common-prefix own/donor scores on an identical physical interval.
            modes["full_own"]=row["audio"];modes["full_shift"]=tuple(np.roll(a,len(a)//3,axis=0) for a in row["audio"])
        paths={}
        for kind,audio in modes.items():
            key=(row["id"],kind,train)
            if key not in baseline_cache:
                directory=out.parent/"reference"/row["id"];directory.mkdir(parents=True,exist_ok=True)
                ref_path=directory/(kind+".npz")
                if ref_path.is_file():raise FileExistsError(ref_path)
                native,w=generate(parent,norms,audio)
                np.savez_compressed(ref_path,native=native,world=w,time=np.arange(len(w))/30)
                baseline_cache[key]=(ref_path,sha(ref_path))
            ref,reference_hash=baseline_cache[key]
            with np.load(ref) as f:base=f["world"]
            native,w=generate(candidate,norms,audio)
            path=folder/(kind+".npz")
            np.savez_compressed(path,native=native,world=w,time=np.arange(len(w))/30)
            paths[kind]={"candidate":[str(path.resolve()),sha(path)],"reference":[str(ref.resolve()),reference_hash]}
            with np.load(path) as f:body=f["world"]
            gates[kind]=raw_gate(body,base)
            if len(body)==len(truth):
                scores[kind]={role:pair_scores(result,truth) for role,result in (("baseline",base),("candidate",body))}
            q=body-body[:,:1]-(base-base[:,:1])
            deltas[kind]=float(np.sqrt(np.square(q).mean()))
        gains={};advantage={}
        for metric in ("effort","direction"):
            av={role:scores['own'][role][metric]-scores['donor'][role][metric] for role in ("baseline","candidate")}
            gains[metric]=av['candidate']-av['baseline'];advantage[metric]=av
        decision.append({"id":row["id"],"donor_id":donor["id"],"input":row["receipt"],"donor_input":donor["receipt"],
                         "frames":len(truth),"raw":gates,"scores":scores,"advantage":advantage,"gains":gains,
                         "change_m":deltas,"artifacts":paths})
    raw=all(g['status']=="pass" for r in decision for g in r['raw'].values())
    med={metric:float(np.median([r["gains"][metric] for r in decision])) for metric in ("effort","direction")}
    pos={metric:int(sum(r["gains"][metric]>0 for r in decision)) for metric in med}
    changed=all(r["change_m"]["own"]>0 for r in decision)
    report={"scope":"TRAIN control selection" if train else "fresh FD repair-held-out validation","rows":decision,
            "raw_all":raw,"all_changed":changed,"median_gains":med,"positive_groups":pos}
    report['selection_score']=sum(med.values())/2
    report['pass']=raw and changed and (train or (med['effort']>=.01 and med['direction']>=0 and min(pos.values())>=4))
    write(out/"REPORT.json",report)
    return report


def snapshot(parent_file, cfg, opts, protocol, out, step, head):
    out.mkdir(parents=True,exist_ok=False)
    state=torch.load(parent_file,map_location="cpu",weights_only=False)
    state["config"]["angular_field"]=True
    for k,w in head.state_dict().items():state["model"]["flow.articulation_field."+k]=w.detach().cpu()
    state["identity"]=dict(state["identity"],parent_sha256=opts["parent_sha256"],protocol_sha256=sha(protocol),repair_step=step,
                           repair="constrained_spline_angular_velocity_field")
    ckpt=out/"weights.pt";torch.save(state,ckpt)
    cfg=copy.deepcopy(cfg);cfg.update(id="native-constrained-angular-field-diagnostic",status="diagnostic_only",
        qualification={"status":"diagnostic_only","scope":"Requires group-held-out physical and musical gates"},active_promotion=None)
    cfg["checkpoint"]={"path":str(ckpt.resolve()),"sha256":sha(ckpt)}
    write(out/"candidate.json",cfg)
    return cfg


def load_part(opts, split):
    records=[]
    for k,bound in enumerate(opts["cohorts"]):
        if split=="dev" and k==0:continue
        manifest=Path(bound["path"])
        if sha(manifest)!=bound["sha256"]:raise ValueError("Cohort pin mismatch")
        for row in json.loads(manifest.read_text())["rows"]:
            if row["split"]==split: records.append(load_row(row,manifest.parent))
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--protocol",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",default="cuda");args=ap.parse_args()
    opts=json.loads(args.protocol.read_text());rng=np.random.default_rng(opts["fit_seed"]);torch.manual_seed(opts["fit_seed"])
    cfg,_=load_config()
    if cfg["checkpoint"]["sha256"]!=opts["parent_sha256"]:raise ValueError("Parent checkpoint drift")
    parent,norms,_=load_model(cfg,device=args.device);flow=parent.flow;device=flow.mean.device
    train=load_part(opts,"train")
    if len(train)!=40 or len({r["id"] for r in train})!=40:raise ValueError("Incomplete distinct training cohort")
    with torch.no_grad():
        for row in train:
            fine,kw=model_inputs(row["audio"],norms)
            row["condition"]=parent.condition(*fine,**kw)[0][0].cpu()
    head=AngularField(flow.audio_projection.out_features,32).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=opts["learning_rate"],weight_decay=opts["weight_decay"])
    dual=torch.ones(6,device=device)*opts["dual_init"]
    args.out.mkdir(parents=True,exist_ok=False)
    schedule=[]
    while len(schedule)<opts["steps"]*opts["batch"]:schedule.extend(rng.permutation(len(train)).tolist())
    snapshots=[];baseline_cache={};loss_trace=[];started=time.monotonic()
    for step in range(1,opts["steps"]+1):
        start=(step-1)*opts["batch"]
        opt.zero_grad(set_to_none=True)
        loss,cons=step_loss(parent,head,train,schedule[start:start+opts["batch"]],rng,step,opts,dual)
        if not torch.isfinite(loss):raise ValueError(f"Nonfinite objective {step}")
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),opts["clip"],error_if_nonfinite=True);opt.step()
        if cons is not None:dual=(dual+opts["dual_lr"]*cons).clamp(.25,200)
        loss_trace.append(float(loss.detach()))
        if step%40==0:print("step",step,"mean objective",round(np.mean(loss_trace[-40:]),5),"seconds",round(time.monotonic()-started,1),flush=True)
        if step in opts["train_checkpoints"]:
            directory=args.out/f"step{step}"
            candidate_cfg=snapshot(cfg["checkpoint"]["path"],cfg,opts,args.protocol,directory,step,head)
            candidate,_,_=load_model(candidate_cfg,device=args.device)
            report=score(train,parent,candidate,norms,args.out/"train"/f"step{step}",True,baseline_cache)
            snapshots.append({"step":step,"path":str((directory/"candidate.json").resolve()),"raw_all":report["raw_all"],
                              "eligible":report['pass'],"score":report["selection_score"],"median":report["median_gains"]})
            print("train selection",snapshots[-1],flush=True)
            del candidate
    eligible=[s for s in snapshots if s['eligible']]
    chosen=max(eligible,key=lambda x:(x['score'],-x['step'])) if eligible else None
    write(args.out/"FIT.json",{"loss":loss_trace,"snapshots":snapshots,"selection":chosen,"protocol_sha256":sha(args.protocol),
                              "train_bindings":{r["id"]:r["receipt"] for r in train},"elapsed_s":time.monotonic()-started})
    if not chosen:
        print("No eligible scheduled TRAIN iterate; dev withheld.",flush=True);return
    dev=load_part(opts,"dev")
    if len(dev)!=6:raise ValueError("Fresh dev cohort incomplete")
    cand,_,_=load_model(json.loads(Path(chosen['path']).read_text()),device=args.device)
    report=score(dev,parent,cand,norms,args.out/"dev"/"fresh",False,{})
    print("fresh dev",report["raw_all"],report["median_gains"],report["positive_groups"],report["pass"],flush=True)


if __name__=="__main__":main()
