"""Decompose selection-time repertoire gains on the exact shared-draw TRAIN windows."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import sha_array
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.evaluate_native_style_repertoire import StyleReadout, pin, write
from scripts.motion.train_angular_field import similarity
from scripts.motion.train_native_repertoire import (
    CLASSES, angular_signature, distances, native_from_condition, open_record, prototypes, read,
)


def velocity(world):
    rel = world[:,1:].astype(np.float64) - world[:,:1]
    v = np.diff(rel, axis=0) * 30
    return v - v.mean(0)


def anova(change, labels):
    grand = change.mean(0)
    centers = np.stack([change[labels == c].mean(0) for c in range(len(CLASSES))])
    total = np.mean(change**2)
    if total <= 1e-18:
        return {"status": "unchanged"}
    fractions = {"shared_mean": np.mean(grand**2)/total,
                 "between_style": np.mean((centers[labels] - grand)**2)/total,
                 "within_style": np.mean((change - centers[labels])**2)/total}
    assert np.isclose(sum(fractions.values()), 1, rtol=0, atol=1e-9)
    return {"mean_square": total, "fractions": fractions}


def cross_cos(v, labels):
    x = v.reshape(len(v),-1)
    n = np.linalg.norm(x,axis=1)
    if np.any(n <= 1e-14):
        raise ValueError("Inactive velocity field; cannot score cosine")
    u = x/n[:,None]
    gram = u@u.T
    i,j = np.triu_indices(len(v),k=1)
    pairs = {}
    for name,mask in (("all",np.ones(len(i),dtype=bool)), ("same_style",labels[i] == labels[j]),
                      ("different_style",labels[i] != labels[j])):
        vals=gram[i[mask],j[mask]]
        pairs[name] = {"count":len(vals), "mean":float(vals.mean()), "median":float(np.median(vals))}
    return pairs


def loss_columns(native, truth, label, centers, scale):
    signature = angular_signature(native)
    cs=distances(signature,centers,scale)[0].cpu().numpy()
    generic=float(distances(signature,centers.mean(0,keepdim=True),scale)[0,0])
    own_window=float(distances(signature,truth,scale)[0,0])
    own=cs[label]; other=np.delete(cs,label)
    return {"true":float(own), "wrong_mean":float(other.mean()), "nearest_wrong": float(other.min()),
            "generic":generic, "own_window":own_window, "by_class":dict(zip(CLASSES,cs.tolist())),
            "wrong_minus_true":float(other.mean()-own), "nearest_wrong_minus_true":float(other.min()-own)}


def primary_summary(rows, role, labels):
    result={}
    for name in ("true","wrong_mean","nearest_wrong","generic","own_window"):
        gain=np.array([r["baseline"]["angular"][name]-r[role]["angular"][name] for r in rows])
        prop=np.array([v/max(r["baseline"]["angular"][name],1e-12) for v,r in zip(gain,rows)])
        result[name]={"mean_before":np.mean([r["baseline"]["angular"][name] for r in rows]),
                      "mean_after":np.mean([r[role]["angular"][name] for r in rows]),
                      "mean_drop":gain.mean(),"median_drop":np.median(gain),
                      "mean_relative_drop":prop.mean(),"median_relative_drop":np.median(prop),
                      "positive":int((gain>0).sum())}
    for name in ("wrong_minus_true","nearest_wrong_minus_true"):
        change=np.array([r[role]["angular"][name]-r["baseline"]["angular"][name] for r in rows])
        result[name]={"mean_margin_gain":change.mean(),"median_margin_gain":np.median(change),
                      "positive":int((change>0).sum()),
                      "class_means":{c:change[labels==i].mean() for i,c in enumerate(CLASSES)}}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--readout",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    fit_path=args.run/"fit_v2/FIT.json"
    fit=read(fit_path)
    man_path=pin(args.run/"TRAIN_INPUTS_RAW25.json",fit["manifest_sha256"])
    manifest=read(man_path)
    data={r["id"]:r for r in manifest["rows"]}
    calib={n:read(args.run/f"fit_v2/step_{n}/TRAIN_CALIBRATION.json") for n in (384,768,1152,1536)}
    schedule=calib[1536]["rows"]
    for rd in calib.values():
        if [(r["id"],r["start"],r["frames"]) for r in rd["rows"]] != [(r["id"],r["start"],r["frames"]) for r in schedule]:
            raise ValueError("Calibration windows changed across snapshots")
    cfg,_=load_config()
    if cfg["checkpoint"]["sha256"]!=fit["parent_checkpoint_sha256"] or len(data)!=109:
        raise ValueError("Wrong checkpoint or TRAIN cohort")
    motion_readout = StyleReadout(args.readout,"motion")
    recs={k:open_record(r) for k,r in data.items()}
    model,_,_=load_model(cfg,device="cpu")
    torch.set_num_threads(3)
    rows=[]; banks=defaultdict(list); worlds=defaultdict(list)
    discrepancies=defaultdict(list)
    labels=np.array([CLASSES.index(r["style"]) for r in schedule])
    if not np.array_equal(np.bincount(labels,minlength=4),[6]*4):
        raise ValueError("Expected exactly six frozen TRAIN cases per class")
    periods={}
    for r in schedule:
        dr=data[r["id"]]
        with np.load(pin(dr["timeline"],dr["timeline_sha256"])) as z:
            beats=z["beats"]
        periods[r["id"]]=np.median(np.diff(beats))
    noise_sha=None
    with torch.inference_mode():
        centers,scale=prototypes(list(recs.values()),"cpu")
        for i,r in enumerate(schedule):
            k=r["id"]; rec=recs[k]; start,count=r["start"],r["frames"]
            if count != 360 or start != (len(rec["target"])-count)//2:
                raise ValueError("Frozen calibration crop mismatch")
            cond=torch.from_numpy(rec["condition"][start:start+count].copy())[None]
            truth=torch.from_numpy(rec["target"][start:start+count].copy())[None]
            style=torch.from_numpy(rec["style_prob"].copy())[None]
            noise=cpu_noise(model.flow,8320,7001)[:,:count].contiguous()
            h=sha_array(noise.numpy())
            if noise_sha is not None and h!=noise_sha:
                raise ValueError("Underlying TRAIN calibration draw varies")
            noise_sha=h
            base=native_from_condition(model,cond,noise,style)
            signature=angular_signature(truth)
            row={"id":k,"group":r["group"],"style":r["style"],"start":start,"frames":count,
                 "tempo_bpm":60/periods[k],"condition_window_sha256":sha_array(cond.numpy()),
                 "real_window_sha256":sha_array(truth.numpy())}
            for role in ("actor","baseline",*calib):
                if role=="actor": native=truth; world=joints_from_features(native)[0].numpy()
                elif role=="baseline": native=base; world=joints_from_features(native)[0].numpy()
                else:
                    bound=calib[role]["rows"][i]["raw_body"]
                    with np.load(pin(bound["path"],bound["sha256"])) as z:
                        native=torch.from_numpy(z["native"])[None]
                        world=z["world"]
                    if not np.allclose(joints_from_features(native)[0].numpy()-world,0,atol=2e-5,rtol=0):
                        raise ValueError(f"Saved/native FK mismatch on {role}/{k}")
                angular=loss_columns(native,signature,rec["style"],centers,scale)
                row[str(role)]={"angular":angular,"body_style":motion_readout(world,r["style"])}
                banks[str(role)].append(velocity(world));worlds[str(role)].append(world)
                if role in calib:
                    sealed=calib[role]["rows"][i]
                    for endpoint, measured, expected in (
                        ("before",row["baseline"]["angular"]["true"],sealed["prototype_error_before"]),
                        ("after",angular["true"],sealed["prototype_error_after"]),
                        ("articulation_rms_m",float(np.sqrt(np.mean(((world-world[:,:1])-
                             (worlds["baseline"][-1]-worlds["baseline"][-1][:,:1]))**2))),sealed["articulation_rms_m"])):
                        discrepancies[endpoint].append(abs(measured-expected))
                        if not np.isclose(measured,expected,rtol=5e-4,atol=3e-5):
                            raise ValueError(f"Cannot reproduce {endpoint} on {role}/{k}: {measured} vs {expected}")
            rows.append(row)
        by_id={r["id"]:i for i,r in enumerate(rows)}
        for i,r in enumerate(rows):
            candidates=[k for k in by_id if recs[k]["group"]!=r["group"]]
            donor=min(candidates,key=lambda k:(abs(np.log(periods[k]/periods[r["id"]])),k))
            r["timing_donor"]=donor
            for role,bank in worlds.items():
                t=torch.from_numpy(bank[i])[None]
                def sim(j):
                    return float(similarity(t,torch.from_numpy(worlds["actor"][j])[None])[0])
                own,other=sim(i),sim(by_id[donor])
                r[role]["timing"]={"own":own,"donor":other,"margin":own-other}
            for step in calib:
                gain=r[str(step)]["timing"]["own"]-r["baseline"]["timing"]["own"]
                discrepancies["timing_gain"].append(abs(gain-calib[step]["rows"][i]["timing_gain"]))
                if not np.isclose(gain,calib[step]["rows"][i]["timing_gain"],atol=5e-5,rtol=5e-4):
                    raise ValueError(f"Frozen timing discrepancy on {step}/{r['id']}")
    summary={}
    for role,bank in banks.items():
        motions=np.stack(bank);pred=np.array([r[role]["body_style"]["prediction"] for r in rows])
        bacc=np.mean([np.mean(pred[labels==i]==c) for i,c in enumerate(CLASSES)])
        margins=np.array([r[role]["body_style"]["true_style_margin"] for r in rows])
        summary[role]={"centered_velocity_cross_song_cosine":cross_cos(motions,labels),
                       "fk_style_bacc":float(bacc),"fk_style_margin_mean":margins.mean(),
                       "fk_style_margin_positive":int((margins>0).sum()),
                       "fk_style_counts":{c:int((pred==c).sum()) for c in CLASSES},
                       "median_actor_timing_margin":np.median([r[role]["timing"]["margin"] for r in rows])}
        if role.isdigit():
            delta=motions-np.stack(banks["baseline"])
            tm=np.array([r[role]["timing"]["margin"]-r["baseline"]["timing"]["margin"] for r in rows])
            summary[role].update(angular_loss_decomposition=primary_summary(rows,role,labels),
                                 velocity_correction_decomposition=anova(delta,labels),
                                 median_actor_timing_margin_gain=np.median(tm),positive_actor_timing_margin_gain=int((tm>0).sum()))
    write(args.out,{"scope":"Post-selection learning-seam diagnostic on the already used 24 frozen TRAIN windows only; independent raw readout was fitted to TRAIN, therefore descriptive. Timing donor = different composition nearest median tempo; both songs use their own frozen centered calibration window. Human trajectories are naturally unmatched realization pairs.",
                    "manifest_sha256":sha(man_path),"fit_sha256":sha(fit_path),"readout_sha256":sha(args.readout),
                    "calibration_sha256":{str(k):sha(args.run/f"fit_v2/step_{k}/TRAIN_CALIBRATION.json") for k in calib},
                    "code_sha256":sha(__file__),"draw_seed":7001,"noise_sha256":noise_sha,
                    "maximum_abs_replay_discrepancy":{k:max(v) for k,v in discrepancies.items()},
                    "anova_definition":"Temporal-center 30Hz nonroot pelvis-relative XYZ velocities separately per coordinate per clip. Delta = candidate minus same-noise baseline. Shared/between/within energy components are the orthogonal balanced 24-song × 359-frame decomposition, retaining all individual time samples.",
                    "summary":summary,"rows":rows})
    print("TRAIN authentication and all four recorded snapshots completed",flush=True)


if __name__=="__main__":
    main()
