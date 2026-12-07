"""Train the native conditional rotation field on paired FineDance records."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.articulation_field import ArticulationField
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from lightsem.experiments.native_dynamics.local_audio_fusion import masked_energy_quantile
from lightsem.experiments.native_dynamics.model import CONDITION_DIM
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def load_row(original, root):
    ready = root / "ready" / (original["id"] + ".json")
    row = json.loads(ready.read_text())
    if any(row.get(k) != v for k, v in original.items()):
        raise ValueError(f"Frozen input changed: {original['id']}")
    for path, digest in (("path","sha256"), ("cache_path","cache_sha256"), ("wav_path","wav_sha256"),
                         ("stereo_context","stereo_context_sha256"), ("stereo_manifest","stereo_manifest_sha256")):
        if sha(row[path]) != row[digest]:
            raise ValueError(f"{row['id']} checksum failure: {path}")
    stereo_manifest = json.loads(Path(row["stereo_manifest"]).read_text())
    pins = [r for r in stereo_manifest["rows"] if r["audio_sha256"] == row["wav_sha256"]
            and r["context_sha256"] == row["stereo_context_sha256"]]
    if len(pins) != 1 or stereo_manifest["schema"] != "spain_obsrnn_concat128_v2":
        raise ValueError("Wrong stereo binding")
    if row["clock_check"]["winning_lag_frames"] or row["clock_check"]["source_wav_time_zero_corr"] < .99:
        raise ValueError("Failed clock check")
    with np.load(row["path"]) as motion, np.load(row["cache_path"]) as cache, np.load(row["stereo_context"]) as ctx:
        target = motion["features"].astype(np.float32)
        base, extra = (cache[k].astype(np.float32) for k in ("x", "extra"))
        clock = np.arange(len(target)) / 30
        if len(base) != len(clock) or len(extra) != len(clock):
            raise ValueError("Native target and feature clocks differ")
        if ctx["time30"][0] > .1 or clock[-1] > ctx["time30"][-1] + .1:
            raise ValueError("Stereo target clock exceeds source coverage")
        stereo = np.stack([np.interp(clock, ctx["time30"], ch) for ch in ctx["fused30"].T], -1).astype(np.float32)
    if not all(np.isfinite(a).all() for a in (target, base, extra, stereo)):
        raise ValueError("Nonfinite native training payload")
    return dict(id=row["id"], target=target, audio=(base, extra, stereo), receipt=sha(ready))


def pool_15(a):
    n = len(a)
    pooled = np.pad(a, ((0,(-n)%15),(0,0))).reshape(-1,15,a.shape[-1]).sum(1)
    return (pooled / np.minimum(15,n-np.arange(len(pooled))*15)[:,None]).astype(np.float32)


def model_inputs(audio, norms, shift=0):
    base, extra, stereo = (np.roll(a, shift, axis=0) if shift else a for a in audio)
    device = norms[0][0].device
    def norm(a, k):
        return (torch.as_tensor(a, device=device) - norms[k][0]) / norms[k][1]
    n = len(base)
    p_extra, p_stereo = pool_15(extra), pool_15(stereo)
    nb = len(p_extra)
    bins = max(1024, nb)
    coarse = F.pad(norm(p_extra,1), (0,0,0,bins-nb))[None]
    coarse_stereo = F.pad(norm(p_stereo,2), (0,0,0,bins-nb))[None]
    fine = torch.cat((norm(base,0),norm(extra,1)),-1)[None]
    stereo_fine = norm(stereo,2)[None]
    if not all(torch.isfinite(x).all() for x in (fine,coarse,stereo_fine,coarse_stereo)):
        raise ValueError("Nonfinite normalized native condition")
    return (fine, coarse, (torch.arange(bins,device=device)<nb)[None],
            torch.arange(n,device=device)[None]), {"stereo_context":stereo_fine,"coarse_stereo":coarse_stereo}


def time_context(flow, conditioning):
    ref = None
    if flow.native_config.audio_energy_relative:
        energy = conditioning[...,92+1040]
        ref = masked_energy_quantile(energy,torch.ones_like(energy,dtype=torch.bool),flow.native_config.audio_energy_quantile)
    return flow.prepare_audio_context(conditioning,energy_reference=ref)


def field_inputs(flow, conditioning, head):
    with torch.no_grad():
        base,biases = flow.prepare_conditioning(conditioning)
        context = time_context(flow,conditioning)
        boundary = 92+flow.native_config.extra_dim
        projected = F.silu(flow.audio_projection(conditioning[...,92:boundary]))
        plan = F.silu(flow.native_projection(conditioning[...,boundary:boundary+CONDITION_DIM]))
    return base, biases, context, head.prepare(base,projected,plan)


def frozen_velocity(flow, prepared, x, tau):
    base, biases, context, _ = prepared
    return flow.prepared_vector_field(base,biases,x,tau,audio_context=context)


def relative_world(native):
    body = joints_from_features(native)
    return body - body[:,:,:1]


def band_motion(world):
    # Signed slopes at 7/15 frames retain opposing directions of limb motion.
    return [world[:,s:]-world[:,:-s] for s in (7,15)]


def direction_loss(estimate, reference):
    losses = []
    for a,b in zip(band_motion(estimate),band_motion(reference)):
        losses.append(1 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1, eps=1e-7))
    return torch.stack(losses).mean(0)


def generation(flow, head, prepared, noise, *, train):
    state = noise
    for i in range(32):
        with torch.set_grad_enabled(train and i >= 28):
            t = noise.new_full((len(noise),), i/32)
            v = frozen_velocity(flow,prepared,state,t)
            if head is not None:
                v = v + head(prepared[-1], t)
            state = state + v / 32
    return flow.codec.decode(state*flow.std+flow.mean)


def rollout_loss(flow, head, prepared, noise, real):
    candidate = generation(flow, head, prepared, noise, train=True)
    incumbent = generation(flow, None, prepared, noise, train=False)
    world = joints_from_features(candidate)
    base_world = joints_from_features(incumbent)
    velocity = torch.diff(world-world[:,:,:1],dim=1)
    old_velocity = torch.diff(base_world-base_world[:,:,:1],dim=1)
    def rms(x):
        return x.square().mean(dim=tuple(range(1,x.ndim))).clamp_min(1e-12).sqrt()
    def log_ratio(x,y):
        return (rms(x)/rms(y)).log().square().mean()
    speed = log_ratio(velocity,old_velocity)
    # Second differences constrain high-frequency acceleration without modifying motion.
    high = log_ratio(torch.diff(velocity,dim=1),torch.diff(old_velocity,dim=1))
    feet = [7,8,10,11]
    support = incumbent[:,:-1,135:].detach()
    foot_v = torch.diff(world[:,:,feet],dim=1)*30
    base_v = torch.diff(base_world[:,:,feet],dim=1)*30
    support_excess = (F.relu(foot_v.norm(dim=-1)-base_v.norm(dim=-1))*support).sum()/support.sum().clamp_min(1)
    directional = direction_loss(world-world[:,:,:1],relative_world(real)).mean()
    return directional + speed + high + support_excess


def train_step(model, head, records, group_indices, rng, step, protocol):
    flow = model.flow
    n = protocol["window_frames"]
    own, wrong, labels = [], [], []
    for idx in group_indices:
        record = records[idx]
        size = len(record["target"])
        start = int(rng.integers(0,size-n+1))
        offset = max(n, size//3)
        shifted = (start+offset) % (size-n+1)
        own.append(record["condition"][start:start+n])
        wrong.append(record["condition"][shifted:shifted+n])
        labels.append(record["target"][start:start+n])
    device = flow.mean.device
    target = torch.as_tensor(np.stack(labels),device=device)
    normalized = (target-flow.mean)/flow.std
    noise = cpu_noise(flow,n,int(rng.integers(0,2**31)),len(own)).to(device)
    tau = torch.tensor(rng.uniform(.05,.95,len(own)),device=device,dtype=torch.float32)
    state = noise.lerp(normalized,tau[:,None,None])
    want = (normalized-noise)[...,9:135]
    truth = relative_world(target)
    prepared = field_inputs(flow,torch.stack(own).to(device),head)
    wrong_inputs = field_inputs(flow,torch.stack(wrong).to(device),head)
    def predict(inp):
        with torch.no_grad():
            velocity = frozen_velocity(flow,inp,state,tau)
        correction = head(inp[-1],tau)
        total = velocity + correction
        endpoint = (state + (1-tau[:,None,None])*total)*flow.std+flow.mean
        return total, correction, direction_loss(relative_world(endpoint),truth)
    v, correction, own_loss = predict(prepared)
    _, _, wrong_loss = predict(wrong_inputs)
    cfm = F.mse_loss(v[...,9:135],want)
    ranking = F.relu(.03+own_loss-wrong_loss).mean()
    loss = cfm + .5*own_loss.mean() + ranking + .05*correction.square().mean()
    if step % protocol["rollout_interval"] == 0:
        loss = loss + .5*rollout_loss(flow,head,prepared,noise,target)
    return loss


def audit_dev(records, parent, candidate, norms, device, out):
    results = []
    for row in records:
        n = len(row["target"])
        noise = cpu_noise(parent.flow,max(8320,n),7001)[:,:n].contiguous().to(device)
        target = relative_world(torch.as_tensor(row["target"],device=device)[None])
        shifts = (0, n//3)
        outputs, direction, pins = {}, {}, {}
        song_dir = out / row["id"]
        song_dir.mkdir(parents=True, exist_ok=False)
        with torch.no_grad():
            for shift in shifts:
                args, kw = model_inputs(row["audio"],norms,shift=shift)
                for role,model in (("baseline",parent),("candidate",candidate)):
                    native,_ = model.generate(*args,noise,**kw)
                    w = joints_from_features(native)
                    arm = f"{role}_{shift}"
                    path = song_dir / (arm + ".npz")
                    np.savez_compressed(path, native=native[0].cpu().numpy(), world=w[0].cpu().numpy(),
                                        time=np.arange(n) / 30)
                    pins[arm] = {"path": str(path.resolve()), "sha256": sha(path)}
                    with np.load(path) as saved:
                        outputs[(role,shift)] = saved["world"]
                    motion = torch.from_numpy(outputs[(role,shift)]).to(device)[None]
                    direction[(role,shift)] = float(1-direction_loss(motion-motion[:,:,:1],target))
        baseline,cand = outputs["baseline",0],outputs["candidate",0]
        advantage = {role: direction[role,0]-direction[role,shifts[1]] for role in ("baseline","candidate")}
        gates = {str(s):raw_gate(outputs["candidate",s],outputs["baseline",s]) for s in shifts}
        results.append({"id":row["id"],"inputs_sha256":row["receipt"],"shift_frames":shifts[1],"raw_artifacts":pins,
                        "raw":gates,"direction_cosine":{f"{r}_{s}":v for (r,s),v in direction.items()},
                        "advantage":advantage,"gain":advantage["candidate"]-advantage["baseline"],
                        "articulation_delta_m":float(np.sqrt(np.mean(((cand-cand[:,:1])-(baseline-baseline[:,:1]))**2)))})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    opts=json.loads(args.protocol.read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    cohort=Path(opts["cohort"])
    if sha(cohort)!=opts["cohort_sha256"]:raise ValueError("Cohort changed")
    config,_=load_config()
    if config["checkpoint"]["sha256"]!=opts["parent_sha256"]:raise ValueError("Parent changed")
    torch.manual_seed(opts["fit_seed"])
    rng=np.random.default_rng(opts["fit_seed"])
    model,norms,_=load_model(config,device=args.device)
    device=model.flow.mean.device
    pool=json.loads(cohort.read_text())["rows"]
    if {r["group"] for r in pool if r["split"]=="train"} & {r["group"] for r in pool if r["split"]!="train"}:
        raise ValueError("Duplicate group across partitions")
    names={r["split"] for r in pool}
    if names!={"train","dev"}:raise ValueError(f"Unexpected split labels: {names}")
    train=[load_row(r,cohort.parent) for r in pool if r["split"]=="train"]
    with torch.no_grad():
        for row in train:
            fine,kw=model_inputs(row.pop("audio"),norms)
            row["condition"]=model.condition(*fine,**kw)[0][0].cpu()
    head=ArticulationField(model.flow.audio_projection.out_features,32).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=opts["learning_rate"],weight_decay=opts["weight_decay"])
    batch=opts["batch"]; schedule=[]
    while len(schedule)<opts["steps"]*batch:
        schedule.extend(rng.permutation(len(train)).tolist())
    started=time.monotonic(); trace=[]
    for i in range(opts["steps"]):
        opt.zero_grad(set_to_none=True)
        loss=train_step(model,head,train,schedule[i*batch:(i+1)*batch],rng,i+1,opts)
        if not torch.isfinite(loss):raise ValueError(f"Nonfinite training loss at {i+1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),opts["clip"],error_if_nonfinite=True)
        opt.step()
        trace.append(float(loss.detach()))
        if (i+1)%32==0:print(i+1,float(np.mean(trace[-32:])),round(time.monotonic()-started,1),flush=True)
    saved=torch.load(config["checkpoint"]["path"],map_location="cpu",weights_only=False)
    for k,w in model.state_dict().items():
        if not torch.equal(w.cpu(),saved["model"][k]):raise ValueError("Frozen parent changed")
    saved["config"]["articulation_field"]=True
    for k,v in head.state_dict().items():saved["model"]["flow.articulation_field."+k]=v.detach().cpu()
    saved["identity"]=dict(saved["identity"], parent_sha256=opts["parent_sha256"], protocol_sha256=sha(args.protocol),
                           training_cohort_sha256=sha(cohort), repair="paired_native_articulation_field")
    ckpt=args.out/"final.pt";torch.save(saved,ckpt)
    cfg=copy.deepcopy(config);cfg.update(id="native-articulation-field-diagnostic",status="diagnostic_only",
        qualification={"status":"diagnostic_only","scope":"Candidate pending independent raw, timing, phrase and endpoint gates"},
        active_promotion=None)
    cfg["checkpoint"]={"path":str(ckpt.resolve()),"sha256":sha(ckpt)}
    write(args.out/"candidate.json",cfg)
    write(args.out/"FIT.json",{"seed":opts["fit_seed"],"steps":len(trace),"loss":trace,"parent":opts["parent_sha256"],
                               "protocol_sha256":sha(args.protocol),"candidate":cfg["checkpoint"],"elapsed_s":time.monotonic()-started,
                               "train_inputs":{r["id"]:r["receipt"] for r in train}})
    candidate,_,_=load_model(cfg,device=args.device)
    dev=[load_row(r,cohort.parent) for r in pool if r["split"]=="dev"]
    rows=audit_dev(dev,model,candidate,norms,device,args.out/"dev")
    safe=all(g["status"]=="pass" for row in rows for g in row["raw"].values())
    positive=sum(row["gain"]>0 for row in rows)
    own_positive=sum(row["advantage"]["candidate"]>0 for row in rows)
    median=float(np.median([row["gain"] for row in rows]))
    passed=safe and positive>=4 and own_positive>=4 and median>0
    write(args.out/"DEV.json",{"rows":rows,"raw_pass":safe,"positive_gain_groups":positive,"positive_own_groups":own_positive,
                              "median_gain":median,"passed":passed,"scope":"repair-held-out group validation"})
    print(f"Development passed={passed}, raw={safe}, positive gains={positive}/{len(rows)}, median={median:.5f}",flush=True)


if __name__=="__main__":
    main()
