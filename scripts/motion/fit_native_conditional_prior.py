"""Fit the optional native initial distribution on group-weighted FineDance TRAIN."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config
from lightsem.experiments.motion_study.geometry import rotation_6d_to_matrix
from lightsem.experiments.native_dynamics.conditional_prior import ConditionalArticulationPrior


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def normalized(values, state):
    return (values - torch.tensor(state["mean"])) / torch.tensor(state["std"])


def read_record(row, state, head):
    for path_key, hash_key in (("cache_path", "cache_sha256"), ("audio_path", "audio_sha256"), ("path", "sha256")):
        if sha(row[path_key]) != row[hash_key]:
            raise ValueError(f"Corrupt cache for {row['key']}: {path_key}")
    with np.load(row["audio_path"]) as f, np.load(row["cache_path"]) as g, np.load(row["path"]) as b:
        base = normalized(torch.from_numpy(f["x"]), state["audio_normalizers"])
        extra = normalized(torch.from_numpy(g["extra"]), state["extra_normalizers"])
        pose = torch.from_numpy(b["features"])
    if len(base) != len(extra) or len(base) != len(pose) or len(pose) != row["n_frames"]:
        raise ValueError(f"Unpaired frame clocks in {row['key']}")
    audio = head.pool(torch.cat((base, extra), -1)[None])[0]
    angles = pose[:, head.rotation_channels]
    rotation = rotation_6d_to_matrix(angles.reshape(-1, 19, 6))
    # Frobenius distance between adjacent SO(3) rotations is proportional to chordal angular speed.
    chord_square = torch.diff(rotation, dim=0).square().sum((-1,-2)) * (30**2 / 2)
    speed_squared = torch.cat((chord_square, chord_square[-1:]), 0)
    log_effort = 0.5 * torch.log(head.pool(speed_squared[None])[0].clamp_min(1e-4))
    pose_scale = torch.tensor(state["normalizers"]["std"])[head.rotation_channels]
    targets = torch.cat((head.pool((angles / pose_scale)[None])[0], log_effort), -1)
    if not torch.isfinite(audio).all() or not torch.isfinite(targets).all():
        raise ValueError(f"Nonfinite cache for {row['key']}")
    return audio, targets


def correlations(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a*b).sum(0) / (a.norm(dim=0)*b.norm(dim=0)).clamp_min(1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config, _ = load_config()
    checkpoint = Path(config["checkpoint"]["path"])
    if sha(checkpoint) != json.loads(args.protocol.read_text())["baseline"]:
        raise ValueError("Incumbent checkpoint drift")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    head = ConditionalArticulationPrior()
    manifest = json.loads(args.manifest.read_text())
    rows = {split:[r for r in manifest["entries"] if r["partition"] == split and r["audio_eligible"] and not r["excluded"]]
            for split in ("train", "val")}
    groups = {s:Counter(r["canonical_id"] for r in entries) for s, entries in rows.items()}
    if len(groups["train"]) != 109 or len(groups["val"]) != 31 or set(groups["train"]) & set(groups["val"]):
        raise ValueError("Fit/validation group contract mismatch")
    train = [read_record(r, state, head) for r in rows["train"]]
    w = torch.cat([torch.full((len(x),), 1 / (len(x)*groups["train"][r["canonical_id"]]*len(groups["train"])), dtype=torch.float64)
                   for r,(x,_) in zip(rows["train"],train)])
    muq = torch.cat([x[:,92:1116] for x,_ in train]).double()
    muq -= (w @ muq)[None]
    _, vectors = torch.linalg.eigh(muq.T @ (muq * w[:,None]))
    head.muq_projection.copy_(vectors[:,-32:].float())
    x = torch.cat([head.design(a[None])[0] for a,_ in train]).double()
    y = torch.cat([y for _, y in train]).double()
    center = w @ x
    spread = (w @ (x - center).square()).sqrt().clamp_min(1e-4)
    x = ((x - center) / spread).clamp(-5, 5)
    target_center = w @ y
    y -= target_center[None]
    reg = torch.eye(x.size(1),dtype=x.dtype) * 0.5
    head.weight.copy_(torch.linalg.solve(x.T @ (x*w[:,None]) + reg, x.T @ (y*w[:,None])).float())
    head.center.copy_(center); head.spread.copy_(spread)
    # Weighted TRAIN quantiles, retaining equal total influence per canonical group.
    order = y.argsort(0)
    wc = w[order].cumsum(0)
    def quantile(q):
        idx = (wc < q).sum(0).clamp_max(y.size(0)-1)
        return y.gather(0, order.gather(0, idx[None]))[0]
    head.lower.copy_(quantile(.1)); head.upper.copy_(quantile(.9))
    state["config"] = {**state["config"], "conditional_articulation_prior": True}
    state["model"] = {**state["model"], **{f"articulation_prior.{k}":v for k,v in head.state_dict().items()}}
    bindings = {"training_manifest":str(args.manifest), "training_manifest_sha256":sha(args.manifest),
                "protocol":str(args.protocol.resolve()),"protocol_sha256":sha(args.protocol),"fit_seed":0,
                "parent_weights":str(checkpoint),"parent_sha256":sha(checkpoint)}
    state["identity"] = {**state["identity"], "conditional_initial_distribution":bindings}
    weights = args.out/"candidate.pt"
    torch.save(state,weights)
    config.update(id="native-conditional-initial-distribution-20261127-v1", status="research_candidate",
                  selection_scope="TRAIN-fitted conditional initial distribution, independently evaluated.",
                  checkpoint={"path":str(weights.resolve()),"sha256":sha(weights)})
    write(args.out/"candidate.json",config)
    dev = []
    for row in rows["val"]:
        a, t = read_record(row, state, head)
        pred = head.predict_bins(a[None])[0]
        shift = pred.roll(len(pred)//4,0)
        aligned, shifted = correlations(pred,t), correlations(shift,t)
        dev.append({"id":row["key"],"group":row["canonical_id"],"seconds":row["n_frames"]/30,
                    "timing":float(aligned[114:].mean()), "shifted_timing":float(shifted[114:].mean()),
                    "pose":float(aligned[:114].mean()), "shifted_pose":float(shifted[:114].mean())})
    group_scores = {}
    for group in groups["val"]:
        matching = [r for r in dev if r["group"] == group]
        group_scores[group] = {name:float(np.mean([r[name] - r["shifted_"+name] for r in matching])) for name in ("timing","pose")}
    summary = {name:{"median":float(np.median([r[name] for r in group_scores.values()])),
                     "positive_groups":sum(r[name]>0 for r in group_scores.values())} for name in ("timing","pose")}
    write(args.out/"FIT.json",{**bindings,"candidate":str(weights.resolve()),"candidate_sha256":sha(weights),
          "record_counts":{k:len(v) for k,v in rows.items()},"canonical_groups":{k:sorted(v) for k,v in groups.items()},
          "validation_scope":"New head only; FineDance previously used by native trunk.",
          "validation":dev,"group_margins":group_scores,"summary":summary})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
