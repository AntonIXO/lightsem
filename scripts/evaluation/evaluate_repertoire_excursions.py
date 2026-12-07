"""Compare raw actor and generated joint-distance and angle excursions on identical clocks."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from lightsem.dance.baseline import checked_asset, sha
from lightsem.dance.pipeline import write_json
from scripts.evaluation.audit_annotated_dance_style import CentroidClassifier, balanced, movement_features, unit


# The first family measures opening/reaching across the whole body. The second
# measures internal relative joint angles, in radians; both ignore global pose.
PAIRS = ((20,21),(20,0),(21,0),(20,15),(21,15),(20,5),(21,4),(20,8),
         (21,7),(18,19),(4,5),(7,8),(10,11),(18,5),(19,4),(16,20),(17,21))
ANGLES = ((16,18,20),(17,19,21),(1,4,7),(2,5,8),(18,16,1),(19,17,2),
          (16,1,4),(17,2,5),(4,7,10),(5,8,11))


def excursion_signature(world):
    world = np.asarray(world, dtype=np.float64)
    if world.ndim != 3 or world.shape[1:] != (22,3) or not np.isfinite(world).all():
        raise ValueError("Expected a finite 22-joint native sequence")
    torso = np.median(np.linalg.norm(world[:,12] - world[:,0], axis=1))
    if torso <= 0:
        raise ValueError("Zero torso length")
    distances = np.stack([np.linalg.norm(world[:,i] - world[:,j], axis=1)/torso for i,j in PAIRS], axis=1)
    angles = []
    for i,j,k in ANGLES:
        dot = np.sum(unit(world[:,i]-world[:,j]) * unit(world[:,k]-world[:,j]), axis=1)
        angles.append(np.arccos(np.clip(dot,-1,1)))
    count = len(world)//120
    if count < 1:
        raise ValueError("Four seconds of motion required")
    rows = []
    for signal in (distances, np.stack(angles,axis=1)):
        seq = signal[:count*120].reshape(count,120,-1)
        q10,q90 = np.quantile(seq,[.1,.9],axis=1)
        excursion = q90-q10
        increment = seq[:,8:]-seq[:,:-8]
        rate = np.mean(np.abs(increment),axis=1)
        # Per-window family normalization retains relative articulation. Both
        # sustained reversals and quiet intervals are measured on raw samples.
        turn_fraction = np.mean((increment[:,8:] * increment[:,:-8]) < 0, axis=1)
        hold_fraction = np.mean(np.abs(increment) <= .10*np.maximum(rate[:,None,:],1e-8),axis=1)
        rows.extend((excursion / np.maximum(excursion.mean(1,keepdims=True),1e-8),
                     rate / np.maximum(rate.mean(1,keepdims=True),1e-8),turn_fraction,hold_fraction))
    features = np.median(np.concatenate(rows,axis=1),axis=0)
    return features, count


def learn(args):
    args.out.mkdir(parents=True,exist_ok=False)
    manifest = json.loads(args.actors.read_text())
    grouped = defaultdict(list)
    truth, partition = defaultdict(set), {}
    for r in manifest["entries"]:
        if r["partition"] not in ("train","val") or not r["audio_eligible"] or r["excluded"]:
            continue
        group = r["canonical_id"]
        if partition.setdefault(group,r["partition"]) != r["partition"]:
            raise ValueError("Split overlap")
        p = checked_asset({"path": r["path"], "sha256": r["sha256"]})
        with np.load(p) as z:
            grouped[group].append(excursion_signature(z["joints"])[0])
        truth[group].add(r["label"]["style1"])
    groups = sorted(k for k,v in truth.items() if len(v)==1)
    x = np.stack([np.mean(grouped[k],axis=0) for k in groups])
    y = np.array([next(iter(truth[k])) for k in groups])
    train = np.array([partition[k]=="train" for k in groups])
    classes = np.unique(y[train])
    clf = CentroidClassifier(x[train],y[train],classes)
    pred = clf.predict(x[~train])
    p = args.out/"parameters.npz"
    np.savez_compressed(p, classes=classes, mean=clf.mean, std=clf.std, center=clf.center,
                        basis=clf.basis, centroids=clf.centroids)
    report = {"protocol_sha256":sha(args.protocol), "script_sha256":sha(__file__),
              "manifest_sha256":sha(args.actors), "parameters_sha256":sha(p),
              "families":["distance/torso","three-joint angle"],
              "window_statistics":["relative excursion q90-q10","relative 8-frame absolute increment",
                                   "8-frame sign-change fraction","8-frame relative hold fraction"],
              "num_features":x.shape[1],"train_groups":int(train.sum()),"dev_groups":int((~train).sum()),
              "real_dev_bacc":balanced(y[~train],pred,classes),
              "num_dev_by_class":{cls:int(sum(y[~train]==cls)) for cls in classes}}
    write_json(args.out/"CALIBRATION.json",report)


def readouts(path, prefix=""):
    with np.load(path) as z:
        return {k: z[prefix + k] for k in ("mean","std","center","basis","centroids")} | {"classes":z["classes"]}


def scores(feat, params):
    z = (np.clip((feat-params["mean"])/params["std"],-5,5)-params["center"]) @ params["basis"]
    return unit(z) @ params["centroids"].T


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rows = json.loads(args.pairs.read_text())
    par = readouts(args.calibration/"parameters.npz")
    qual = json.loads((args.calibration/"CALIBRATION.json").read_text())
    if qual["parameters_sha256"] != sha(args.calibration/"parameters.npz"):
        raise ValueError("Independent readout changed")
    prim = readouts(args.primary,"motion_")
    results = []
    for r in rows:
        actor = checked_asset(r["actor"])
        worlds = {}
        for role in ("baseline","candidate"):
            if role not in r:
                continue
            path = checked_asset(r[role])
            with np.load(path) as z:
                worlds[role] = z["world"]
                clock = np.arange(len(worlds[role]))/30
                if not np.allclose(z["time"],clock,atol=1e-5,rtol=1e-6):
                    raise ValueError("Non-native comparison clock")
        n = len(worlds["baseline"])
        if any(len(v)!=n for v in worlds.values()):
            raise ValueError("Different arm lengths")
        with np.load(actor) as z:
            if len(z["joints"]) < n:
                raise ValueError("Native generation exceeds the authenticated actor clock")
            worlds["actor"] = z["joints"][:n]
        feats = {k:excursion_signature(w)[0] for k,w in worlds.items()}
        row = {k:r[k] for k in ("id","group","style","ambiguous","bpm")}
        row["frames"] = n
        for role,w in worlds.items():
            dyn = movement_features(w)[0]
            ps = scores(dyn,prim)
            ss = scores(feats[role],par)
            row[role] = {"primary_prediction":str(prim["classes"][ps.argmax()]),
                         "independent_prediction":str(par["classes"][ss.argmax()]),
                         "independent_rms_to_actor":float(np.sqrt(np.mean(((feats[role]-feats["actor"])/par["std"])**2))),
                         "independent_feature":feats[role].tolist()}
        results.append(row)
    eligible = [r for r in results if not r["ambiguous"]]
    tags = sorted(set(r["style"] for r in eligible))
    cells = {}
    for role in worlds:
        cells[role] = {key:{
                "observed_accuracy_by_style":{t:float(np.mean([r[role][key]==t for r in eligible if r["style"]==t])) for t in tags},
                "prediction_counts":{t:sum(r[role][key]==t for r in eligible) for t in par["classes"]}}
                for key in ("primary_prediction","independent_prediction")}
    if "candidate" in worlds:
        gains = [(r["baseline"]["independent_rms_to_actor"]-r["candidate"]["independent_rms_to_actor"]) /
                 max(r["baseline"]["independent_rms_to_actor"],1e-8) for r in eligible]
        donors = []
        for r in eligible:
            peer = min((p for p in eligible if p["group"]!=r["group"] and p["style"]!=r["style"]),
                       key=lambda p:(abs(np.log(p["bpm"]/r["bpm"])),p["id"]))
            d = np.array(peer["actor"]["independent_feature"])
            donor_error = {a:float(np.sqrt(np.mean(((np.array(r[a]["independent_feature"])-d)/par["std"])**2)))
                           for a in ("baseline","candidate")}
            donors.append({"id":r["id"], "peer":peer["id"], "bpm_gap":abs(peer["bpm"]-r["bpm"]),
                           "candidate":donor_error["candidate"]-r["candidate"]["independent_rms_to_actor"],
                           "baseline":donor_error["baseline"]-r["baseline"]["independent_rms_to_actor"]})
        rng = np.random.default_rng(0)
        buckets = [np.array([g for r,g in zip(eligible,gains) if r["style"]==t]) for t in tags]
        boot = [np.mean([np.mean(rng.choice(b,len(b),replace=True)) for b in buckets]) for _ in range(2000)]
        delta = {"median_relative_error_reduction":float(np.median(gains)),
                 "positive_groups":sum(k>0 for k in gains),"num_groups":len(gains),
                 "balanced_mean":float(np.mean([b.mean() for b in buckets])),
                 "balanced_mean_ci95":np.quantile(boot,[.025,.975]).tolist(),"wrong_actor":donors,
                 "primary_pass":bool(len({r['group'] for r in eligible})==len(gains)==30 and
                                     np.median(gains)>=.05 and sum(k>0 for k in gains)>len(gains)/2)}
    else:
        delta = None
    write_json(args.out/"REPORT.json",{"source_pairs":str(args.pairs.resolve()),"pair_sha256":sha(args.pairs),
               "protocol_sha256":sha(args.protocol),"primary_readout_sha256":sha(args.primary),
               "parameters_sha256":qual["parameters_sha256"],"real_actor_calibration_bacc":qual["real_dev_bacc"],
               "script_sha256":sha(__file__),"classes_present":tags,"num_eligible":len(eligible),
               "rows":results,"observed_classes":cells,"paired_independent":delta})


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["calibrate","paired"])
    ap.add_argument("--actors",type=Path)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--primary",type=Path)
    ap.add_argument("--calibration",type=Path)
    ap.add_argument("--pairs",type=Path)
    args=ap.parse_args()
    if args.stage=="calibrate":
        learn(args)
    else:
        run(args)
