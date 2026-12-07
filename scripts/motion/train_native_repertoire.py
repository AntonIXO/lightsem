"""Train and select the acoustic repertoire field using original TRAIN only."""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.experiments.motion_study.geometry import joints_from_features, rotation_6d_to_matrix
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from lightsem.experiments.native_dynamics.model import CONDITION_DIM
from lightsem.experiments.native_dynamics.repertoire_field import RepertoireField
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.motion.train_angular_field import integrate, physical_constraint, similarity
from scripts.motion.train_articulation_field import frozen_velocity, time_context, write


CLASSES = ("Classic", "Folk", "Mix", "Street")
# Terminal rotations cannot alter the observable fixed-bone skeleton.
MOVING_JOINTS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 16, 17, 18, 19)


def read(path):
    return json.loads(Path(path).read_text())


def angular_signature(native):
    """Energy-normalized covariance of signed local rotation excursions."""
    r = rotation_6d_to_matrix(native[..., 3:135].unflatten(-1, (22, 6)))[:, :, MOVING_JOINTS]
    descriptors = []
    for lag in (3, 12):
        # Vee of the antisymmetric part of the relative rotation matrix.
        q = r[:, :-lag].transpose(-1, -2) @ r[:, lag:]
        change = torch.stack((q[..., 2, 1] - q[..., 1, 2],
                              q[..., 0, 2] - q[..., 2, 0],
                              q[..., 1, 0] - q[..., 0, 1]), dim=-1).flatten(2) * .5
        change = change - change.mean(1, keepdim=True)
        change = change / change.square().mean((1, 2), keepdim=True).clamp_min(1e-7).sqrt()
        gram = change.transpose(1, 2).bmm(change) / change.shape[1]
        upper = torch.triu_indices(gram.size(-1), gram.size(-1), device=gram.device)
        descriptors.append(gram[:, upper[0], upper[1]])
    return torch.cat(descriptors, dim=-1)


def initialize_head(parent, norms, opts):
    head = RepertoireField(parent.flow.audio_projection.out_features, 32).to(parent.flow.mean.device)
    with np.load(opts["audio_style_readout"], allow_pickle=False) as archive:
        head.style_posterior.load_readout(archive, *norms[1])
    return head


def open_record(row):
    for key in ("condition", "target"):
        if sha(row[key]) != row[key + "_sha256"]:
            raise ValueError(f"Changed prepared {key} for {row['id']}")
    x, y = (np.load(row[k], mmap_mode="r", allow_pickle=False) for k in ("condition", "target"))
    if len(x) != len(y) or x.shape[1] != 92 + 1061 + CONDITION_DIM + 128 or y.shape[1] != 139:
        raise ValueError(f"Unexpected native input shape: {row['id']}")
    if x.dtype != np.float32 or y.dtype != np.float32 or len(y) < 300:
        raise ValueError(f"Invalid native precision or frame count: {row['id']}")
    return dict(id=row["id"], group=row["group"], style=CLASSES.index(row["style"]),
                condition=x, target=y, style_prob=np.asarray(row["raw25_posterior"], np.float32))


def validate_manifest(manifest, protocol_path, opts, smoke):
    if manifest["protocol_sha256"] != sha(protocol_path):
        raise ValueError("Prepared raw25 corpus and training protocol do not match")
    approved = {r["id"]:r for r in read(opts["frozen"])["rows"] if r["split"] == "train"}
    observed = [r["id"] for r in manifest["rows"]]
    if len(observed) != len(set(observed)) or not set(observed) <= set(approved):
        raise ValueError("Duplicated or unregistered training recording")
    if not smoke and set(approved) != set(observed):
        raise ValueError("Training selection differs from the frozen complete cohort")
    for row in manifest["rows"]:
        original = approved[row["id"]]
        if (original["group"] != row["group"] or original["label"]["style1"] != row["style"]
                or original["wav_sha256"] != row["waveform_sha256"] or
                original["frames"] != row["frames"] or sha(row["source_ready"]) != row["source_ready_sha256"]
                or sha(row["timeline"]) != row["timeline_sha256"] or
                sha(row["timeline_metadata"]) != row["timeline_metadata_sha256"]):
            raise ValueError(f"V13 source identity changed: {row['id']}")


def prototypes(records, device):
    signatures = []
    with torch.no_grad():
        for r in records:
            y = torch.tensor(np.asarray(r["target"]), device=device)[None]
            signatures.append(angular_signature(y)[0])
    signatures = torch.stack(signatures)
    labels = torch.tensor([r["style"] for r in records], device=device)
    centroids = torch.stack([signatures[labels == k].mean(0) for k in range(4)])
    dispersion = signatures.std(0, unbiased=False).clamp_min(.12)
    return centroids, dispersion


def distances(d, centroids, dispersion):
    diff = (d[:, None] - centroids[None]) / dispersion
    return F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1).mean(-1)


def targets_loss(native, real_signature, labels, centroids, dispersion):
    sig = angular_signature(native)
    d = distances(sig, centroids, dispersion)
    correct = d.gather(1, labels[:, None])[:, 0]
    wrong = d.masked_fill(F.one_hot(labels, 4).bool(), torch.inf).amin(-1)
    record = F.smooth_l1_loss((sig-real_signature)/dispersion, torch.zeros_like(sig),
                               reduction="none", beta=1).mean(-1)
    return (.5*correct + .5*record + F.relu(.05+correct-wrong)).mean(), correct


def inputs(flow, head, condition, style):
    with torch.no_grad():
        base, biases = flow.prepare_conditioning(condition)
        context = time_context(flow, condition)
        lo = 92 + flow.native_config.extra_dim
        music = F.silu(flow.audio_projection(condition[..., 92:lo]))
        plan = F.silu(flow.native_projection(condition[..., lo:lo + CONDITION_DIM]))
    return base, biases, context, head.prepare(base, music, plan, style=style)


def subset(prepared, count):
    base, biases, ctx, control = prepared
    return (base[:count], biases[:count],
            tuple(x[:count] if torch.is_tensor(x) and x.ndim and x.size(0) == base.size(0) else x for x in ctx),
            control[:count])


def set_style(prepared, p):
    base, biases, ctx, control = prepared
    return base, biases, ctx, torch.cat((p[:, None].expand(-1,control.size(1),-1), control[...,4:]), -1)


def step_loss(parent, head, recs, selected, rng, step, opts, dual, prototypes_, sd):
    flow = parent.flow
    device = flow.mean.device
    n = opts["frames"]
    starts = [int(rng.integers(0, len(recs[i]["target"]) - n + 1)) for i in selected]
    def batched(key):
        return torch.as_tensor(np.stack([recs[i][key][s:s+n] for i,s in zip(selected,starts)]), device=device)
    cond, real = batched("condition"), batched("target")
    style = torch.as_tensor(np.stack([recs[i]["style_prob"] for i in selected]), device=device)
    labels = torch.tensor([recs[i]["style"] for i in selected], device=device)
    # A batch always contains all four classes, so a rolled posterior is a true
    # wrong-style condition. The fine music, actor target and noise stay fixed.
    wrong_style = style.roll(1, 0)
    prepared = inputs(flow, head, cond, style)
    wrong = set_style(prepared, wrong_style)
    noise = cpu_noise(flow, n, int(rng.integers(0, 2**31-1)), batch=len(selected)).to(device)
    tau = torch.as_tensor(rng.uniform(.1, .9, size=len(selected)), dtype=torch.float32, device=device)
    y = (real-flow.mean)/flow.std
    state = torch.lerp(noise, y, tau[:, None, None])
    with torch.no_grad():
        old = frozen_velocity(flow, prepared, state, tau)
        rs = angular_signature(real)
        rw = joints_from_features(real)
    def one(p):
        field = head(p[-1], tau, state, flow.mean, flow.std)
        v = old + field
        guess = flow.codec.decode((state+(1-tau[:,None,None])*v)*flow.std+flow.mean)
        return v, guess
    v, own_guess = one(prepared)
    _, wrong_guess = one(wrong)
    cfm = F.mse_loss(v[...,9:135], (y-noise)[...,9:135])
    own_fit, own_distance = targets_loss(own_guess,rs,labels,prototypes_,sd)
    _, wrong_distance = targets_loss(wrong_guess,rs,labels,prototypes_,sd)
    loss = cfm + .25*own_fit + .125*F.relu(.03+own_distance-wrong_distance).mean()
    constraint = None
    if step % opts["rollout_interval"] == 0:
        actual = subset(prepared, 2)
        cf = subset(wrong, 2)
        body = integrate(flow, head, actual, noise[:2], grad=True)
        altered = integrate(flow, head, cf, noise[:2], grad=True)
        reference = integrate(flow, None, actual, noise[:2], grad=False)
        wp, wd, wb = (joints_from_features(x) for x in (body, altered, reference))
        f, d = targets_loss(body,rs[:2],labels[:2],prototypes_,sd)
        _, dd = targets_loss(altered,rs[:2],labels[:2],prototypes_,sd)
        # The counterfactual arm is supervised toward the donor *distribution*
        # rather than toward any particular stored donor movement.
        donor_labels = labels.roll(1,0)[:2]
        donor_d = distances(angular_signature(altered),prototypes_,sd).gather(1,donor_labels[:,None]).mean()
        physics_own, violation = physical_constraint(wp,wb,opts,dual)
        physics_wrong, violation_cf = physical_constraint(wd,wb,opts,dual)
        # Local timing is measured on the actor's own clock. The same local
        # target is appropriate after a global palette-of-movement intervention.
        timing = .5*(similarity(wp,rw[:2]).mean()+similarity(wd,rw[:2]).mean())
        loss = loss + 2*f + .75*donor_d + .75*F.relu(.06+d-dd).mean() + .65*(1-timing)
        loss = loss + .5*(physics_own+physics_wrong)
        constraint = .5*(violation+violation_cf)
    return loss, constraint


class BalancedSampler:
    def __init__(self, records, rng):
        self.classes = defaultdict(list)
        for i, record in enumerate(records):
            self.classes[record["style"]].append(i)
        self.queues = {i:[] for i in range(4)}
        self.rng = rng
        self.exposure = np.zeros(len(records), dtype=int)

    def next(self):
        result = []
        for cls in self.rng.permutation(4):
            if not self.queues[cls]:
                self.queues[cls] = self.rng.permutation(self.classes[cls]).tolist()
            i = self.queues[cls].pop()
            self.exposure[i] += 1
            result.append(i)
        return result


def save_candidate(head, config, opts, protocol, directory, step):
    directory.mkdir(exist_ok=False)
    weights = directory / "weights.pt"
    state = torch.load(config["checkpoint"]["path"], map_location="cpu", weights_only=False)
    state["config"] = {**state["config"], "repertoire_field": True}
    state["model"].update({"flow.repertoire_field."+k: v.detach().cpu() for k,v in head.state_dict().items()})
    state["identity"] = dict(state["identity"], protocol_sha256=sha(protocol), parent_sha256=opts["parent_sha256"],
                             repair="audio_gated_native_angular_coordination", repair_step=step)
    torch.save(state, weights)
    candidate = dict(copy.deepcopy(config), id="native-acoustic-repertoire-v13",
                     status="research_candidate", active_promotion=None,
                     selection_scope="Separate native-branch experiment on FineDance original TRAIN only",
                     qualification={"status":"diagnostic_only","scope":"Requires paired raw, independent choreography and transfer gates."},
                     checkpoint={"path":str(weights.resolve()),"sha256":sha(weights)})
    write(directory/"candidate.json",candidate)
    return candidate


def wrapped_model(parent, head, cfg):
    """In-memory model using exactly the checkpoint reconstruction path."""
    from dataclasses import replace
    from lightsem.experiments.native_dynamics.model import NativeDynamicsModel
    from lightsem.experiments.motion_study.music_model import MusicConfig
    data = torch.load(cfg["checkpoint"]["path"],map_location="cpu",weights_only=False)
    model = NativeDynamicsModel(MusicConfig(**data["base_config"]), data["normalizers"],
                                replace(parent.config,repertoire_field=True))
    state = dict(data["model"])
    state.update({"flow.repertoire_field."+k:v.detach().cpu() for k,v in head.state_dict().items()})
    model.load_state_dict(state,strict=True)
    return model.to(parent.flow.mean.device).eval().requires_grad_(False)


def native_from_condition(model, cond, noise, style):
    # cond and posterior are already authenticated on the full-recording clock.
    flow = model.flow
    field = flow.repertoire_field
    base, biases = flow.prepare_conditioning(cond, repertoire_control=style if field is not None else None)
    ctx = time_context(flow,cond)
    state = noise
    for k in range(32):
        tau = noise.new_full((len(noise),),k/32)
        pieces=[]
        for start in range(0,cond.size(1),960):
            end=min(cond.size(1),start+960); lo=max(0,start-flow.halo); hi=min(cond.size(1),end+flow.halo)
            slice_ctx = tuple(x[:,lo:hi] if torch.is_tensor(x) else x for x in ctx)
            out=flow.prepared_vector_field(base[:,lo:hi],biases[:,:,:,lo:hi],state[:,lo:hi],tau,audio_context=slice_ctx)
            pieces.append(out[:,start-lo:end-lo])
        state = state + torch.cat(pieces,1)/32
    return flow.codec.decode(state*flow.std+flow.mean)


@torch.no_grad()
def calibration(parent, candidate, subset_, centroids, dispersion, cache, full=False, evidence=None):
    results=[]
    dev = parent.flow.mean.device
    for r in subset_:
        count = len(r["target"]) if full else min(360,len(r["target"]))
        start=(len(r["target"])-count)//2
        cond=torch.tensor(r["condition"][start:start+count],device=dev)[None]
        p=torch.tensor(r["style_prob"],device=dev)[None]
        noise=cpu_noise(parent.flow,max(8320,count),7001)[:,:count].contiguous().to(dev)
        real_native=torch.tensor(r["target"][start:start+count],device=dev)[None]
        truth=joints_from_features(real_native)
        key=(r["id"],count)
        if key not in cache:
            native = native_from_condition(parent,cond,noise,p)
            world = joints_from_features(native)
            cache[key] = (world[0].cpu().numpy(),float(distances(angular_signature(native),centroids,dispersion)[0,r["style"]]),
                          float(similarity(world,truth)[0]))
        ref_world, base_error, base_timing=cache[key]
        actual = native_from_condition(candidate,cond,noise,p)
        world = joints_from_features(actual)
        error=float(distances(angular_signature(actual),centroids,dispersion)[0,r["style"]])
        now=world[0].cpu().numpy()
        if evidence is not None:
            path=evidence/(r["id"]+".npz")
            np.savez_compressed(path, time=np.arange(count)/30, world=now, native=actual[0].cpu().numpy())
            with np.load(path) as z:
                now=z["world"]
        checks = raw_gate(now,ref_world)
        motion = float(np.sqrt(np.mean(np.square((now-now[:,:1]) - (ref_world-ref_world[:,:1])))))
        row=dict(id=r["id"],group=r["group"],style=CLASSES[r["style"]],frames=count,start=start,
                 raw=checks,prototype_error_before=base_error,prototype_error_after=error,
                 relative_gain=(base_error-error)/max(base_error,1e-8),
                 timing_gain=float(similarity(world,truth)[0])-base_timing,articulation_rms_m=motion)
        if evidence is not None: row["raw_body"]={"path":str(path.resolve()),"sha256":sha(path)}
        results.append(row)
    return dict(rows=results,raw_all=all(r["raw"]["status"]=="pass" for r in results),
                mean_gain=float(np.mean([r["relative_gain"] for r in results])),
                median_gain=float(np.median([r["relative_gain"] for r in results])),
                mean_timing_gain=float(np.mean([r["timing_gain"] for r in results])),
                all_change=all(r["articulation_rms_m"]>1e-6 for r in results))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",choices=["cpu","cuda"],required=True)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    opts=read(args.protocol)
    for k,d in opts["input_hashes"].items():
        if sha(opts[k]) != d: raise ValueError(f"Frozen source changed: {k}")
    torch.manual_seed(opts["fit_seed"]); rng=np.random.default_rng(opts["fit_seed"])
    cfg,_=load_config()
    if sha(cfg["checkpoint"]["path"])!=opts["parent_sha256"]:raise ValueError("Frozen parent changed")
    args.out.mkdir(parents=True,exist_ok=False)
    from contextlib import nullcontext
    with accelerator_lock() if args.device=="cuda" else nullcontext():
        parent,norms,_=load_model(cfg,device=args.device)
        head=initialize_head(parent,norms,opts).train()
        manifest=read(args.manifest)
        validate_manifest(manifest, args.protocol, opts, args.smoke)
        rows=manifest["rows"]
        if not args.smoke and (len(rows)!=109 or len({r["group"] for r in rows})!=109):
            raise ValueError("Training requires the complete 109-group frozen cohort")
        recs=[open_record(r) for r in rows]
        centroids,sd=prototypes(recs,parent.flow.mean.device); sampler=BalancedSampler(recs,rng)
        nsteps=2 if args.smoke else opts["steps"]
        if args.smoke: opts={**opts,"rollout_interval":1,"frames":90}
        optimizer=torch.optim.AdamW(head.parameters(),lr=opts["learning_rate"],weight_decay=opts["weight_decay"])
        dual=torch.full((6,),opts["dual_init"],device=args.device)
        logs=[]; snapshots=[]; cache={}; engineering={}
        if args.smoke:
            first=recs[0]
            c=torch.tensor(first["condition"][:120],device=args.device)[None]
            p=torch.tensor(first["style_prob"],device=args.device)[None]
            z=cpu_noise(parent.flow,8320,7001)[:,:len(c[0])].contiguous().to(args.device)
            initial=wrapped_model(parent,head,cfg)
            with torch.inference_mode():
                ref=native_from_condition(parent,c,z,p)
                untrained=native_from_condition(initial,c,z,p)
                if not torch.equal(untrained,ref):
                    raise AssertionError("Initial native checkpoint changed the frozen parent")
            engineering["zero_init_exact"] = True
            del initial
        selection=[r for cls in range(4) for r in sorted((r for r in recs if r["style"]==cls),key=lambda v:v["group"])[:6]]
        started=time.monotonic()
        for step in range(1,nsteps+1):
            selected=sampler.next()
            optimizer.zero_grad(set_to_none=True)
            loss,violation=step_loss(parent,head,recs,selected,rng,step,opts,dual,centroids,sd)
            if not torch.isfinite(loss): raise FloatingPointError(f"Nonfinite loss at {step}")
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(head.parameters(),opts["clip"],error_if_nonfinite=True)
            if args.smoke and (not gn.isfinite() or gn.item()<=0):
                raise AssertionError("Native repertoire field has no gradient")
            optimizer.step()
            if violation is not None:dual=(dual+2*violation).clamp(1.,200.)
            logs.append(float(loss.detach()))
            if step%32==0 or args.smoke:print(f"{step}/{nsteps} loss={np.mean(logs[-32:]):.5f} elapsed={time.monotonic()-started:.1f}s",flush=True)
            if not args.smoke and step in opts["train_checkpoints"]:
                folder=args.out/f"step_{step}";folder.mkdir(exist_ok=False)
                hp=folder/"head.pt";torch.save(head.state_dict(),hp)
                cand=wrapped_model(parent,head,cfg)
                saved=folder/"calibration_raw";saved.mkdir()
                scored=calibration(parent,cand,selection,centroids,sd,cache,evidence=saved)
                write(folder/"TRAIN_CALIBRATION.json",scored)
                summary={k:v for k,v in scored.items() if k!="rows"}
                summary.update(step=step,head=str(hp.resolve()),sha256=sha(hp))
                snapshots.append(summary)
                print("selection",summary,flush=True)
                del cand
        chosen=None
        if not args.smoke:
            eligible=[r for r in snapshots if r["raw_all"] and r["all_change"] and r["mean_gain"]>0]
            if eligible:
                chosen=max(eligible,key=lambda r:(r["median_gain"],-r["step"]))
                head.load_state_dict(torch.load(chosen["head"],map_location=args.device,weights_only=True),strict=True)
                cand=wrapped_model(parent,head,cfg)
                full=[r for cls in range(4) for r in [x for x in selection if x["style"]==cls][:2]]
                raw_dir=args.out/"full_train_raw";raw_dir.mkdir()
                checked=calibration(parent,cand,full,centroids,sd,{},full=True,evidence=raw_dir)
                write(args.out/"FULL_TRAIN_CALIBRATION.json",checked)
                if checked["raw_all"] and checked["all_change"]:
                    candidate=save_candidate(head,cfg,opts,args.protocol,args.out/"selected",chosen["step"])
                    chosen={**chosen,"checkpoint":candidate["checkpoint"]}
                else:chosen={**chosen,"quarantined_full_train":True}
        if args.smoke:
            smoke_cfg=save_candidate(head,cfg,opts,args.protocol,args.out/"after_two_steps",nsteps)
            loaded,_,_=load_model(smoke_cfg,device=args.device)
            with torch.inference_mode():
                with_style=native_from_condition(loaded,c,z,p)
                with_donor=native_from_condition(loaded,c,z,p.roll(1,1))
                factual_change=float((with_style-ref).square().mean().sqrt())
                donor_change=float((with_donor-with_style).square().mean().sqrt())
            if min(factual_change, donor_change)<=0 or not np.isfinite([factual_change,donor_change]).all():
                raise AssertionError("Reloaded trained native style field failed the intervention smoke")
            engineering.update(reload_checkpoint=smoke_cfg["checkpoint"],native139_rms=factual_change,
                               wrong_style_native139_rms=donor_change)
        receipt=dict(protocol_sha256=sha(args.protocol),source_sha256=sha(__file__),
                     manifest_sha256=sha(args.manifest),parent_checkpoint_sha256=opts["parent_sha256"],
                     smoke=args.smoke,engineering=engineering,elapsed_s=time.monotonic()-started,actual_steps=nsteps,
                     exposure={r["group"]:int(sampler.exposure[i]) for i,r in enumerate(recs)},
                     losses=logs,scheduled_snapshots=snapshots,chosen=chosen)
        write(args.out/"FIT.json",receipt)
        print("smoke" if args.smoke else "selection",chosen,flush=True)


if __name__=="__main__":
    main()
