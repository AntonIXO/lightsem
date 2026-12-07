"""Estimate short-timescale local rotation effort from TRAIN music."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.nn import functional as F

from lightsem.experiments.motion_study.geometry import matrix_to_rotation_6d, rotation_6d_to_matrix
from lightsem.experiments.native_dynamics.conditional_prior import ConditionalArticulationPrior
from scripts.motion.fit_native_conditional_prior import correlations, read_record, sha, write


class SixHzDesign(ConditionalArticulationPrior):
    binsize = 5


UPPER_JOINTS = (3, 6, 9, 12, 13, 14, 16, 17, 18, 19)
UPPER_COLUMNS = [j - 1 for j in UPPER_JOINTS]


def read_example(row, state, head):
    audio, _ = read_record(row, state, head)
    x = head.design(audio[None])[0]
    with np.load(row["path"], allow_pickle=False) as body:
        local = torch.from_numpy(body["features"][:, head.rotation_channels]).reshape(-1, 19, 6)
    # Use unit directions in the local joint frame; checkpoint coordinate scales
    # would change the physical meaning of the derivative's squared norm.
    directions = matrix_to_rotation_6d(rotation_6d_to_matrix(local)).numpy()
    high = directions - gaussian_filter1d(directions, sigma=3.0, radius=12, axis=0, mode="reflect")
    delta = np.diff(high, axis=0) * 30.0
    energy = torch.from_numpy(np.mean(delta * delta, axis=2))
    energy = torch.cat((energy, energy[-1:]))
    bins = head.pool(energy[None]).transpose(1, 2)
    power = F.avg_pool1d(F.pad(bins, (1, 1), mode="replicate"), kernel_size=3, stride=1)
    y = 0.5 * torch.log(power[0].T.clamp_min(1e-8))
    if x.shape[0] != y.shape[0] or not torch.isfinite(y).all():
        raise ValueError(f"Invalid high-band observation: {row['key']}")
    return x, y


def limits(y, weights):
    order = y.argsort(dim=0)
    cumulative = weights[order].cumsum(0)
    def q(fraction):
        index = (cumulative < fraction).sum(0).clamp_max(len(y) - 1)
        return y.gather(0, order.gather(0, index[None]))[0]
    return q(0.1), q(0.9)


def solve_ridge(x, y, w):
    w = w / w.sum()
    y_mean = w @ y
    target = y - y_mean
    weight = torch.linalg.solve(x.T @ (x * w[:, None]) + 0.5 * torch.eye(x.shape[1], dtype=x.dtype),
                                x.T @ (target * w[:, None]))
    low, high = limits(target, w)
    return weight, y_mean, low, high


def slope(cross, square):
    return (cross / square.clamp_min(1e-12)).clamp(0, 1)


def calibrate(pred, target, segments, group_counts):
    cross = torch.zeros(19, dtype=pred.dtype)
    square = torch.zeros_like(cross)
    by_group = {}
    for group, segment in segments:
        p, y = pred[segment], target[segment]
        pm, ym = p.mean(0), y.mean(0)
        by_group.setdefault(group, []).append(torch.stack((pm, ym)))
        weight = 1 / (len(group_counts) * group_counts[group])
        cross += weight * ((p - pm) * (y - ym)).mean(0)
        square += weight * (p - pm).square().mean(0)
    means = torch.stack([torch.stack(v).mean(0) for v in by_group.values()])
    p, y = (means - means.mean(0)).unbind(1)
    return slope(cross, square), slope((p*y).mean(0), p.square().mean(0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, required=True, help="V1 fit providing the frozen TRAIN MuQ projection")
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    fit = json.loads((args.fit / "FIT.json").read_text())
    checkpoint = json.loads((args.fit / "candidate.json").read_text())["checkpoint"]["path"]
    manifest_path = Path(fit["training_manifest"])
    if sha(checkpoint) != fit["candidate_sha256"] or sha(manifest_path) != fit["training_manifest_sha256"]:
        raise ValueError("V1 checkpoint or training manifest drift")
    args.out.mkdir(parents=True, exist_ok=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    head = SixHzDesign()
    head.muq_projection.copy_(state["model"]["articulation_prior.muq_projection"])
    manifest = json.loads(manifest_path.read_text())
    rows = {s: [r for r in manifest["entries"] if r["partition"] == s and r["audio_eligible"] and not r["excluded"]]
            for s in ("train", "val")}
    groups = {s: Counter(r["canonical_id"] for r in recs) for s, recs in rows.items()}
    if len(groups["train"]) != 109 or len(groups["val"]) != 31 or set(groups["train"]) & set(groups["val"]):
        raise ValueError("Fit and validation canonical group contract mismatch")
    designs, targets, weights, folds, segments = [], [], [], [], []
    offset = 0
    for row in rows["train"]:
        x, y = read_example(row, state, head)
        group = row["canonical_id"]
        designs.append(x); targets.append(y)
        weight = 1 / (len(x) * groups["train"][group] * len(groups["train"]))
        weights.append(torch.full((len(x),), weight, dtype=torch.float64))
        fold = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5
        folds.append(torch.full((len(x),), fold))
        segments.append((group, slice(offset, offset + len(x))))
        offset += len(x)
    x, y, w, fold = (torch.cat(items).double() for items in (designs, targets, weights, folds))
    del designs, targets, weights, folds
    center = w @ x
    spread = (w @ (x - center).square()).sqrt().clamp_min(1e-4)
    x = ((x - center) / spread).clamp(-5, 5)
    cross_pred = torch.empty_like(y)
    for k in range(5):
        keep = fold != k
        beta, ym, lo, hi = solve_ridge(x[keep], y[keep], w[keep])
        cross_pred[~keep] = (x[~keep] @ beta).clamp(lo, hi) + ym
    within, between = calibrate(cross_pred, y, segments, groups["train"])
    beta, ym, lo, hi = solve_ridge(x, y, w)
    params = args.out / "weights.npz"
    np.savez_compressed(params, **{key: tensor.float().numpy() for key, tensor in
                        {"weight": beta, "center": center, "spread": spread, "low": lo, "high": hi,
                         "slope_within": within, "slope_between": between, "target_mean": ym}.items()})
    report = []
    clip_means = {}
    for row in rows["val"]:
        xv, yv = read_example(row, state, head)
        p = (((xv - center.float()) / spread.float()).clamp(-5, 5) @ beta.float()).clamp(lo.float(), hi.float())
        pred = (p - p.mean(0)) * within.float() + p.mean(0) * between.float() + ym.float()
        shifted = pred.roll(len(pred) // 4, 0)
        factual = correlations(pred, yv)
        shifted_r = correlations(shifted, yv)
        clip_means.setdefault(row["canonical_id"], []).append(torch.stack((pred.mean(0), yv.mean(0))))
        report.append({"id": row["key"], "group": row["canonical_id"], "bins": len(p),
                       "aligned_r": factual.tolist(), "shifted_r": shifted_r.tolist(),
                       "upper_margin": float((factual - shifted_r)[UPPER_COLUMNS].mean()),
                       "all_margin": float((factual - shifted_r).mean()),
                       "upper_model_mse": float((pred[:, UPPER_COLUMNS]-yv[:, UPPER_COLUMNS]).square().mean()),
                       "upper_constant_mse": float((ym.float()[UPPER_COLUMNS]-yv[:, UPPER_COLUMNS]).square().mean())})
    group_scores = {}
    for group in groups["val"]:
        recs = [r for r in report if r["group"] == group]
        group_scores[group] = {n: float(np.mean([r[n] for r in recs])) for n in
                               ("upper_margin", "all_margin", "upper_model_mse", "upper_constant_mse")}
    means = torch.stack([torch.stack(v).mean(0) for v in clip_means.values()])
    between_r = correlations(*means.unbind(1))
    upper_margins = [g["upper_margin"] for g in group_scores.values()]
    summary = {"median_upper_timing_margin": float(np.median(upper_margins)),
               "positive_upper_timing_groups": int(np.count_nonzero(np.asarray(upper_margins) > 0)),
               "upper_beats_constant_mse_groups": sum(g["upper_model_mse"] < g["upper_constant_mse"] for g in group_scores.values()),
               "mean_between_group_upper_correlation": float(between_r[UPPER_COLUMNS].mean()),
               "per_joint_between_group_correlations": between_r.tolist()}
    write(args.out / "FIT.json", {"params": str(params.resolve()), "params_sha256": sha(params),
          "protocol": str(args.protocol.resolve()), "protocol_sha256": sha(args.protocol), "fit_code_sha256": sha(__file__),
          "source_checkpoint_sha256": fit["candidate_sha256"], "manifest": str(manifest_path),
          "manifest_sha256": sha(manifest_path), "fit_seed": 0, "folds": 5, "ridge": 0.5,
          "target": "6D local rotation, subtract Gaussian(3 frames, radius 12), forward velocity at 30 Hz, squared across 6 coordinates, centered 3-bin RMS at 6 Hz, then log",
          "joint_ids": list(range(1, 20)), "upper_joint_ids": UPPER_JOINTS,
          "training_groups": len(groups["train"]), "validation_groups":len(groups["val"]),
          "record_counts": {s: len(v) for s,v in rows.items()}, "validation": report,
          "group_scores": group_scores, "summary": summary,
          "scope": "New predictor on previously exposed FineDance development music. No generation."})
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
