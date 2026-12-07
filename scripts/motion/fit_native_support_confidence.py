"""Predict left/right foot support occupancy from native audio conditioning."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from lightsem.experiments.motion_study.geometry import FEET
from lightsem.experiments.native_dynamics.conditional_prior import ConditionalArticulationPrior
from scripts.motion.fit_native_conditional_prior import correlations, read_record, sha, write


def example(row, state, head):
    pooled, _ = read_record(row, state, head)
    design = ((head.design(pooled[None])[0] - head.center) / head.spread).clamp(-5, 5)
    with np.load(row["path"], allow_pickle=False) as body:
        contacts = torch.from_numpy(body["contacts"]).float()
    if FEET != (7, 8, 10, 11) or contacts.shape != (row["n_frames"], 4):
        raise ValueError(f"Foot contact schema error in {row['key']}")
    if not torch.all((contacts == 0) | (contacts == 1)):
        raise ValueError(f"Expected binary observed contact in {row['key']}")
    events = torch.maximum(contacts[:, :2], contacts[:, 2:])
    starts = torch.arange(0, len(events), head.binsize)
    ends = (starts + head.binsize).clamp_max(len(events))
    counts = ends - starts
    total = torch.cat((torch.zeros_like(events[:1]), events.cumsum(0)))
    occupancy = (total[ends] - total[starts]) / counts[:, None]
    if len(design) != len(occupancy):
        raise ValueError(f"Audio and support clocks disagree in {row['key']}")
    return design, occupancy, counts


def brier(p, y, counts):
    # Score against frame-level binary contacts. This retains the irreducible
    # within-bin variance which squared error against the occupancy alone omits.
    error = y * (1 - p).square() + (1 - y) * p.square()
    return (error * counts[:, None]).sum(0) / counts.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", required=True, type=Path, help="Frozen V1 feature basis")
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    protocol_hash = sha(args.protocol)
    fit = json.loads((args.fit / "FIT.json").read_text())
    checkpoint = json.loads((args.fit / "candidate.json").read_text())["checkpoint"]["path"]
    manifest = Path(fit["training_manifest"])
    if sha(checkpoint) != fit["candidate_sha256"] or sha(manifest) != fit["training_manifest_sha256"]:
        raise ValueError("V1 source model or TRAIN data manifest drift")
    args.out.mkdir(parents=True, exist_ok=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    head = ConditionalArticulationPrior()
    for name in ("muq_projection", "center", "spread"):
        getattr(head, name).copy_(state["model"]["articulation_prior." + name])
    entries = json.loads(manifest.read_text())["entries"]
    rows = {s: [r for r in entries if r["partition"] == s and r["audio_eligible"] and not r["excluded"]]
            for s in ("train", "val")}
    groups = {s: Counter(r["canonical_id"] for r in recs) for s, recs in rows.items()}
    if len(groups["train"]) != 109 or len(groups["val"]) != 31 or set(groups["train"]) & set(groups["val"]):
        raise ValueError("Train/validation group contract mismatch")
    dim = head.input_width
    gram = torch.zeros((dim, dim), dtype=torch.float64)
    cross = torch.zeros((dim, 2), dtype=torch.float64)
    x_mean = torch.zeros(dim, dtype=torch.float64)
    intercept = torch.zeros(2, dtype=torch.float64)
    for row in rows["train"]:
        design, occupancy, _ = example(row, state, head)
        x, y = design.double(), occupancy.double()
        rw = 1 / (len(groups["train"]) * groups["train"][row["canonical_id"]])
        gram.addmm_(x.T, x, alpha=rw / len(x))
        cross.addmm_(x.T, y, alpha=rw / len(x))
        x_mean += rw * x.mean(0)
        intercept += rw * y.mean(0)
    weight = torch.linalg.solve(gram + 0.5 * torch.eye(dim, dtype=torch.float64), cross - torch.outer(x_mean, intercept))
    params = args.out / "support.npz"
    np.savez_compressed(params, weight=weight.float().numpy(), intercept=intercept.float().numpy())
    with np.load(params, allow_pickle=False) as z:
        beta, avg = torch.from_numpy(z["weight"]), torch.from_numpy(z["intercept"])
    measurements = []
    for row in rows["val"]:
        x, y, counts = example(row, state, head)
        raw = x @ beta + avg
        p = raw.clamp(0, 1)
        shifted = p.roll(len(p) // 4, 0)
        factual_r, shifted_r = correlations(p, y), correlations(shifted, y)
        factual_b, shifted_b, const_b = (brier(pred, y, counts) for pred in (p, shifted, avg))
        measurements.append({"id": row["key"], "group": row["canonical_id"], "bins":len(p),
            "aligned_r": factual_r.tolist(), "shifted_r": shifted_r.tolist(),
            "r_margin": (factual_r-shifted_r).tolist(), "aligned_brier":factual_b.tolist(),
            "shifted_brier": shifted_b.tolist(), "constant_brier":const_b.tolist(),
            "brier_gain_vs_constant": (const_b-factual_b).tolist(), "brier_gain_vs_shift":(shifted_b-factual_b).tolist(),
            "clipped_fraction": ((raw < 0) | (raw > 1)).float().mean(0).tolist()})
    metric_names = [k for k in measurements[0] if k not in ("id", "group", "bins")]
    scores = {}
    for group in sorted(groups["val"]):
        group_records = [r for r in measurements if r["group"] == group]
        scores[group] = {m:np.mean([record[m] for record in group_records], axis=0).tolist() for m in metric_names}
    summary = {}
    for metric in ("aligned_r", "shifted_r", "r_margin", "aligned_brier", "constant_brier", "shifted_brier",
                   "brier_gain_vs_constant", "brier_gain_vs_shift"):
        data = np.array([v[metric] for v in scores.values()])
        summary[metric] = {"median_over_groups_LR":np.median(data, axis=0).tolist(),
                           "median_group_bilateral_mean":float(np.median(data.mean(axis=1)))}
        if metric in ("r_margin", "brier_gain_vs_shift", "brier_gain_vs_constant"):
            summary[metric]["positive_groups_bilateral_mean"] = int((data.mean(1) > 0).sum())
    write(args.out / "FIT.json", {"protocol":str(args.protocol.resolve()),"protocol_sha256":protocol_hash,
          "code_sha256":sha(__file__), "params":str(params.resolve()), "params_sha256":sha(params),
          "fit_seed":0, "ridge":0.5, "train_mean_left_right":avg.tolist(), "training_manifest":str(manifest),
          "training_manifest_sha256":fit["training_manifest_sha256"], "design_checkpoint_sha256":fit["candidate_sha256"],
          "source_contact_joint_ids": list(FEET), "validation":measurements, "group_scores":scores, "summary":summary,
          "group_counts": {s:len(g) for s,g in groups.items()}, "record_counts":{s:len(v) for s,v in rows.items()},
          "scope":"Source-label prediction on validation groups held out from the new head. Physical support of generated feet requires a separate raw forward gate."})
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
