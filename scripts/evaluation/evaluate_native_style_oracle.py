"""Paired forced-control audit for two identically trained, differently labeled experts.

At fixed music and latent innovation, demand every semantic category. Score saved
native outputs with readouts fitted exclusively on the inner-fit actor groups.
The ordinary end-to-end route obtains the category from the frozen acoustic head.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import sha_array
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.audit_annotated_dance_style import CentroidClassifier, balanced, movement_features, unit
from scripts.evaluation.evaluate_native_style_repertoire import pin, read, write
from scripts.evaluation.evaluate_repertoire_excursions import excursion_signature
from scripts.evaluation.freeze_native_style_oracle import CLASSES
from scripts.motion.train_native_repertoire import native_from_condition as reference_forward


ARMS = ("true", "permuted")


def truth_window(r, full=False):
    target = np.load(pin(r["target"],r["target_sha256"]),mmap_mode="r",allow_pickle=False)
    if target.shape!=(r["full_frames"],139) or r["start"]!=(len(target)-r["count"])//2:
        raise ValueError("Corrupt or changed native label clock")
    y = target if full else target[r["start"]:r["start"]+r["count"]]
    w = joints_from_features(torch.from_numpy(y.copy())[None])[0].numpy()
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite actor target")
    return w


class ActorMeasures:
    def __init__(self, split):
        dynamic, excursion, labels = [], [], []
        for song in split["fit_ids"]:
            r = split["rows"][song]
            if r["split"]!="pilot_fit":
                raise ValueError("Readout fit saw an escrow song")
            w = truth_window(r)
            dynamic.append(movement_features(w)[0])
            excursion.append(excursion_signature(w))
            labels.append(r["true"])
        self.classes = np.array(CLASSES)
        self.reader = CentroidClassifier(np.stack(dynamic),np.array(labels),self.classes)
        self.exc_sd = np.maximum(np.stack(excursion).std(0),1e-6)

    def scores(self, world):
        x = movement_features(world)[0]
        return unit(self.reader.project(x)) @ self.reader.centroids.T


def centered_velocity(world):
    q=world[:,1:].astype(np.float64)-world[:,:1]
    v=np.diff(q,axis=0)*30
    return v-v.mean(0)


def measure(world, scores, expected_score, actor_features, readout):
    # The second endpoint is excluded from both V18 training objectives.
    return {"class_scores": scores.tolist(), "prediction":CLASSES[int(np.argmax(scores))],
            "true_margin":float(scores[expected_score]-np.max(np.delete(scores,expected_score))),
            "excursion_error":float(np.sqrt(np.mean(((excursion_signature(world)-actor_features)/readout.exc_sd)**2)))}


def sample(model, cond, noise, acoustic, forced, new_head, temp, root, reference, *, retain=False):
    if new_head:
        from scripts.motion.train_native_style_experts import forward_conditioned
        native = forward_conditioned(model,cond,noise,acoustic,expert_control=forced)
    else:
        native = reference_forward(model,cond,noise,acoustic)
    if not torch.is_tensor(native) or native.shape!=(1,len(cond[0]),139):
        raise ValueError("Expected actual clean native139 from the 32-step solver")
    y=native[0].cpu().numpy()
    w=joints_from_features(native)[0].cpu().numpy()
    raw_path=temp/"raw.npz"
    np.savez(raw_path,time=np.arange(len(w))/30,native=y,world=w)
    with np.load(raw_path,allow_pickle=False) as z:
        saved=z["world"]; saved_y=z["native"]
    # There is no latent-head claim in this oracle. Score its actual native and
    # FK arrays; the saved full conditioning is already independently hash-bound.
    if np.isfinite(saved).all() and np.isfinite(saved_y).all():
        from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
        raw=raw_gate(saved, saved if reference is None else reference)
    else:
        raw={"status":"rejected_raw_safety","reason":"nonfinite_native_or_world"}
    item={"raw_status":raw["status"],"world_sha256":sha_array(saved),"native_sha256":sha_array(saved_y),
          "raw":raw}
    if raw["status"]!="pass" or retain:
        root.parent.mkdir(parents=True,exist_ok=True)
        with root.open("xb") as f: np.savez_compressed(f,time=np.arange(len(w))/30,world=saved,native=saved_y)
        item["artifact"]={"path":str(root.resolve()),"sha256":sha(root)}
    return saved,item


def demand_statistics(cases, true_label, velocities, reference_velocity):
    """One row per independent carrier/draw; four demands are a repeated measure."""
    mat=np.array([cases[c]["class_scores"] for c in CLASSES])
    correctness=(mat.argmax(1)==np.arange(4))
    discrimination=float((np.trace(mat)-(mat.sum()-np.trace(mat))/3)/4)
    errors=np.array([cases[c]["excursion_error"] for c in CLASSES])
    target=CLASSES.index(true_label)
    wrong=np.delete(errors,target).mean()
    diff=velocities-reference_velocity[None]
    varying=np.mean((diff-diff.mean(0))**2); total=np.mean(diff**2)
    return {"accuracy":float(correctness.mean()),"correctness":correctness.tolist(),
            "true_vs_other_demand_score":discrimination,"actor_error_true":float(errors[target]),
            "actor_error_wrong_mean":float(wrong),"actor_error_true_gain_vs_wrong":float((wrong-errors[target])/max(wrong,1e-12)),
            "differential_velocity_energy_fraction":float(varying/total) if total>1e-15 else None,
            "differential_velocity_rms_m_s":float(np.sqrt(varying))}


def summarize(by_song, human_classification, full_safe):
    ids=sorted(by_song)
    labels=[by_song[k]["true_label"] for k in ids]
    if len(ids)!=20 or sorted(labels)!=sorted(list(CLASSES)*5):
        raise ValueError("Missing or duplicate escrow carriers")
    population={};positive_control_count=0
    all_raw=True
    for arm in ARMS:
        cases=[]; corr=[]; comparison=[]; actor_gain=[]; occ=set()
        for k in ids:
            offsets=by_song[k]["offsets"]
            if set(offsets)!={"0","900"}:raise ValueError("Missing one offset")
            pair=[offsets[o][arm] for o in ("0","900")]
            all_raw &= all(q["all_raw_safe"] and q["normal_replays_argmax"] for q in pair)
            stats=[q.get("statistics") for q in pair]
            if any(x is None for x in stats) or any("excursion_error" not in q["normal"] for q in pair):
                return {"status":"failed_oracle","all_crop_raw":False,"full_raw":full_safe,
                        "reason":"unscoreable_nonfinite_or_missing_response"}
            cases.append([np.mean([s[m] for s in stats]) for m in
                          ("accuracy","true_vs_other_demand_score","actor_error_true_gain_vs_wrong","actor_error_true")])
            corr.append(np.mean([s["correctness"] for s in stats],0))
            for q in pair:occ.update(v["prediction"] for v in q["demands"].values())
            comparison.append(np.mean([q["normal"]["excursion_error"] for q in pair]))
            actor_gain.append(np.mean([(o["baseline"]["excursion_error"]-o[arm]["statistics"]["actor_error_true"])/
                                      max(o["baseline"]["excursion_error"],1e-12) for o in offsets.values()]))
        a=np.array(cases)
        population[arm]={"by_carrier":a,"class_recalls":np.mean(corr,0),"predicted_styles":sorted(occ),
                         "normal_actor_error":comparison,"gain_vs_parent":np.asarray(actor_gain)}
    true=population["true"]["by_carrier"]; placebo=population["permuted"]["by_carrier"]
    d=true-placebo
    groups=[np.flatnonzero(np.array(labels)==s) for s in CLASSES]
    rng=np.random.default_rng(0)
    boot=[]
    for _ in range(2000):
        t=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        boot.append(d[t].mean(0))
    ci=np.quantile(boot,[.025,.975],axis=0)
    sens=population["true"]["class_recalls"]
    human_bacc=float(np.mean([np.mean([int(human_classification[k]==style) for k in ids if by_song[k]["true_label"]==style]) for style in CLASSES]))
    gates={"real_actor_positive_control":human_bacc>=.60,
           "all_crop_and_full_raw":bool(all_raw and full_safe),
           "demand_accuracy":bool(true[:,0].mean()>=.50 and d[:,0].mean()>=.10 and ci[0,0]>0),
           "range_across_categories":bool(len(population["true"]["predicted_styles"])>=3 and
                                          sens[CLASSES.index("Classic")]>=.25 and sens[CLASSES.index("Folk")]>=.25),
           "readout_score_magnitude":bool(d[:,1].mean()>=.05 and ci[0,1]>0),
           "independent_actor_shape":bool(np.median(true[:,2])>=.05 and sum(true[:,2]>0)>len(true)/2 and
                                           np.median(placebo[:,3]-true[:,3])>0)}
    out={"gates":gates,"oracle_pass":all(gates.values()),"actor_bacc":human_bacc,
         "legitimate_pilot_only":"Oracle labels are not available on target music at deployment.",
         "paired_bacc_gain":float(d[:,0].mean()),"paired_bacc_gain_ci95":ci[:,0].tolist(),
         "paired_style_selectivity_gain":float(d[:,1].mean()),"paired_selectivity_gain_ci95":ci[:,1].tolist(),
         "unit":"A bootstrap unit is one canonical composition (mean over both noise offsets and all four demanded labels)."}
    for arm,m in population.items():
        a=m["by_carrier"]
        out[arm]={"demand_bacc":a[:,0].mean(),"demand_style_recalls":dict(zip(CLASSES,m["class_recalls"])),
                  "demand_selectivity":a[:,1].mean(),"correct_actor_error_gain_vs_wrong_median":np.median(a[:,2]),
                  "correct_actor_error_gain_vs_parent_median":np.median(m["gain_vs_parent"]),
                  "correct_actor_error_gain_vs_wrong_positive":int(sum(a[:,2]>0)),
                  "normal_actor_error_median":np.median(m["normal_actor_error"]),"predicted_styles":m["predicted_styles"]}
    return out


def run(args):
    # Scientific run must bind both training outputs to the same frozen fit
    # cohort, optimizer exposure and initial parent. The arm manifests name the
    # true and pseudo assignments; neither candidate's file name is trusted.
    lock=read(pin(args.lock,args.lock_sha256)); split=read(pin(lock["split"]["path"],lock["split"]["sha256"]))
    cfg,_=load_config()
    if cfg["checkpoint"]["sha256"]!=lock["baseline_checkpoint_sha256"]:
        raise ValueError("Stationary parent differs from the lock")
    if set(lock["arms"])!=set(ARMS) or len(split["fit_ids"])!=89 or len(split["escrow_ids"])!=20:
        raise ValueError("Oracle needs a paired pair of models and an untouched 89/20 split")
    cfgs={}
    for arm in ARMS:
        info=lock["arms"][arm]; c=read(pin(info["config_path"],info["config_sha256"]))
        pin(c["checkpoint"]["path"],c["checkpoint"]["sha256"])
        fit=read(pin(info["fit_receipt"],info["fit_receipt_sha256"]))
        field = "true" if arm=="true" else "pseudo"
        assignments = [[k,split["rows"][k][field]] for k in sorted(split["fit_ids"])]
        map_sha = hashlib.sha256(json.dumps(assignments,separators=(",",":")).encode()).hexdigest()
        if (sorted(fit["train_ids"])!=sorted(split["fit_ids"]) or fit["assigned_label_field"]!=
                ("true" if arm=="true" else "pseudo") or fit["exposure_sha256"]!=lock["exposure_sha256"] or
                fit["initial_frozen_parent_sha256"]!=lock["initial_frozen_parent_sha256"] or
                fit["split_sha256"]!=lock["split"]["sha256"] or fit["initial_head_sha256"]!=lock["initial_head_sha256"]
                or fit["assigned_group_map_sha256"]!=map_sha or fit["actual_steps"]!=lock["steps"] or
                fit["fit_seed"]!=0 or fit["checkpoint_sha256"]!=c["checkpoint"]["sha256"]):
            raise ValueError("Training receipt does not establish the paired oracle arm")
        cfgs[arm]=c
    if cfgs["true"]["checkpoint"]["sha256"]==cfgs["permuted"]["checkpoint"]["sha256"]:
        raise ValueError("The two trained treatment checkpoints are identical")
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    audits={}; human={}; full_safe=True
    with torch.inference_mode(), TemporaryDirectory(dir=args.scratch) as tmp:
        tmp=Path(tmp); tools=ActorMeasures(split)
        parent,_,_=load_model(cfg,device="cpu")
        models={a:load_model(c,device="cpu")[0] for a,c in cfgs.items()}
        if models["true"].config != models["permuted"].config:
            raise ValueError("Paired arms use different native architectures")
        eye=torch.eye(4)
        for k in split["escrow_ids"]:
            r=split["rows"][k]; label=CLASSES.index(r["true"])
            # Ordinary inference must replace this prepared value using its own
            # pinned MuQ; the acoustic tag is never used as an actor target label.
            acoustic=torch.tensor(r["raw25_posterior"],dtype=torch.float32)[None]
            base_cond=np.load(pin(r["condition"],r["condition_sha256"]),mmap_mode="r",allow_pickle=False)
            truth=truth_window(r); actor_feature=excursion_signature(truth)
            prev=tools.scores(truth)
            human[k]=CLASSES[int(np.argmax(prev))]
            row={"group":r["group"],"true_label":r["true"],"acoustic_class":CLASSES[int(acoustic.argmax())],
                 "actor_score":prev.tolist(),"offsets":{}}
            n=r["count"]; cond=torch.from_numpy(base_cond[r["start"]:r["start"]+n].copy())[None]
            draw=cpu_noise(parent.flow,8320,7001)
            for offset in split["draw_offsets"]:
                noise=draw[:,offset:offset+n].contiguous()
                bw, bi=sample(parent,cond,noise,acoustic,None,False,tmp,out/k/str(offset)/"baseline.npz",None)
                bs=tools.scores(bw) if bi["raw_status"]=="pass" else None
                if bs is None:raise ValueError(f"Bad incumbent reference on {k}")
                record={"noise_sha256":sha_array(noise.numpy()),"baseline":{**bi,**measure(bw,bs,label,actor_feature,tools)}}
                for arm,model in models.items():
                    q={"demands":{}}; velocities=[]; label_status=[]
                    for i,c in enumerate(CLASSES):
                        ww,item=sample(model,cond,noise,acoustic,eye[i:i+1],True,tmp,
                                       out/k/str(offset)/arm/(c+".npz"),bw)
                        label_status.append(item["raw_status"]=="pass")
                        if np.isfinite(ww).all():
                            item.update(measure(ww,tools.scores(ww),label,actor_feature,tools));velocities.append(centered_velocity(ww))
                        q["demands"][c]=item
                    normal,info=sample(model,cond,noise,acoustic,None,True,tmp,out/k/str(offset)/arm/"normal.npz",bw)
                    ai=int(acoustic.argmax())
                    q["normal_replays_argmax"]=info["native_sha256"]==q["demands"][CLASSES[ai]]["native_sha256"]
                    q["all_raw_safe"]=all(label_status) and info["raw_status"]=="pass"
                    if np.isfinite(normal).all():
                        info.update(measure(normal,tools.scores(normal),label,actor_feature,tools))
                    q["normal"]=info
                    if len(velocities)==4:
                        q["statistics"]=demand_statistics(q["demands"],r["true"],np.stack(velocities),centered_velocity(bw))
                    record[arm]=q
                row["offsets"][str(offset)]=record
            if k in split["full_sentinel_ids"]:
                f=len(base_cond); fc=torch.from_numpy(base_cond.copy())[None]
                fn=cpu_noise(parent.flow,max(8320,f),7001)[:,:f].contiguous()
                base,ref=sample(parent,fc,fn,acoustic,None,False,tmp,out/k/"full"/"base.npz",None)
                full={"noise_sha256":sha_array(fn.numpy()),"baseline":ref}
                full_safe &= ref["raw_status"]=="pass"
                for arm,model in models.items():
                    full[arm]={}
                    for name,control in (("oracle_true",eye[label:label+1]),("ordinary",None)):
                        _,finfo=sample(model,fc,fn,acoustic,control,True,tmp,out/k/"full"/arm/(name+".npz"),base)
                        full[arm][name]=finfo;full_safe &= finfo["raw_status"]=="pass"
                row["full_sentinel"]=full
            audits[k]=row
            print(k,"paired four-way oracle and controls completed",flush=True)
    write(out/"ORACLE_GATE.json",{"split_sha256":lock["split"]["sha256"],"lock_sha256":sha(args.lock),
           "scorer_sha256":sha(__file__),"rows":audits,"summary":summarize(audits,human,full_safe),
           "scope":"Pilot expert-only capacity, ordinary acoustic MAP and independent movement readouts. No DEV, TEST, AIST or showcases."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--lock-sha256",required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scratch",type=Path,default=Path("/dev/shm"));args=p.parse_args()
    run(args)
