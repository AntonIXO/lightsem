"""Learn conditional second moments of FineDance local rotation velocities."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from lightsem.experiments.native_dynamics.conditional_prior import ConditionalArticulationPrior
from scripts.motion.fit_native_conditional_prior import correlations, read_record, sha, write


COMPONENTS = 24
BINSIZE = 15
RIDGE = 0.5


def read_example(row, state, head, rotation_std):
    pooled, _ = read_record(row, state, head)
    design = ((head.design(pooled[None])[0] - head.center) / head.spread).clamp(-5, 5)
    with np.load(row["path"], allow_pickle=False) as body:
        rotation = body["features"][:, head.rotation_channels] / rotation_std
    # Smooth only the recorded training/evaluation target. No model output enters here.
    slow = gaussian_filter1d(rotation, sigma=3.0, axis=0, radius=12, mode="reflect")
    delta = np.diff(slow, axis=0) * 30.0
    velocity = torch.from_numpy(np.concatenate((delta, delta[-1:]), axis=0))
    if not torch.isfinite(velocity).all() or not torch.isfinite(design).all():
        raise ValueError(f"Nonfinite input for {row['key']}")
    return design, velocity


def train_basis(records, group_weights):
    second = torch.zeros(114, 114, dtype=torch.float64)
    mean = torch.zeros(114, dtype=torch.float64)
    for (_, velocity), weight in zip(records, group_weights, strict=True):
        v = velocity.double()
        mean += weight * v.mean(0)
        second.addmm_(v.T, v, alpha=weight / len(v))
    eig, vec = torch.linalg.eigh(second - torch.outer(mean, mean))
    if not torch.all(eig[-COMPONENTS:] > 1e-12):
        raise ValueError("PCA rank cannot support the frozen number of components")
    basis = vec[:, -COMPONENTS:].flip((1,)).contiguous()
    sd = eig[-COMPONENTS:].flip((0,)).sqrt()
    return basis, sd, mean, float(sd.square().sum() / eig.sum())


def moment_bins(velocity, basis, sd, mean, upper):
    # Global centering and whitening preserve within-interval signed coordination.
    # Each bin estimates E[d_i * d_j]; there is no within-bin mean subtraction.
    z = ((velocity.double() - mean) @ basis) / sd
    products = z[:, upper[0]] * z[:, upper[1]]
    starts = torch.arange(0, len(z), BINSIZE)
    ends = (starts + BINSIZE).clamp_max(len(z))
    total = torch.cat((torch.zeros_like(products[:1]), products.cumsum(0)), 0)
    return (total[ends] - total[starts]) / (ends - starts)[:, None]


def fit_covariance(records, group_weights, basis, sd, mean, upper):
    dim = records[0][0].shape[-1]
    xtx = torch.zeros(dim, dim, dtype=torch.float64)
    xty = torch.zeros(dim, len(upper[0]), dtype=torch.float64)
    x_mean = torch.zeros(dim, dtype=torch.float64)
    y_mean = torch.zeros(len(upper[0]), dtype=torch.float64)
    for (design, velocity), weight in zip(records, group_weights, strict=True):
        y = moment_bins(velocity, basis, sd, mean, upper)
        x = design.double()
        if len(x) != len(y):
            raise ValueError("Covariance and audio bins have different clocks")
        alpha = weight / len(x)
        xtx.addmm_(x.T, x, alpha=alpha)
        xty.addmm_(x.T, y, alpha=alpha)
        x_mean += weight * x.mean(0)
        y_mean += weight * y.mean(0)
    # Use exactly the V1 standardized, clipped covariates. Fit the measured
    # weighted TRAIN target center independently of those covariates.
    reg = RIDGE * torch.eye(dim, dtype=torch.float64)
    weight = torch.linalg.solve(xtx + reg, xty - torch.outer(x_mean, y_mean))
    return weight, y_mean


def score(pred, target, identity, upper):
    shift = pred.roll(len(pred) // 4, dims=0)
    diag = upper[0] == upper[1]
    aligned_r = correlations(pred, target)
    shifted_r = correlations(shift, target)
    result = {}
    for name, subset in (("all", torch.ones_like(diag)), ("diagonal", diag), ("off_diagonal", ~diag)):
        aligned = float(aligned_r[subset].mean())
        shifted = float(shifted_r[subset].mean())
        aligned_mse = float((pred[:, subset] - target[:, subset]).square().mean())
        shifted_mse = float((shift[:, subset] - target[:, subset]).square().mean())
        constant_mse = float((identity[subset] - target[:, subset]).square().mean())
        result[name] = {"aligned_r": aligned, "shifted_r": shifted, "correlation_margin": aligned - shifted,
                        "aligned_mse": aligned_mse, "shifted_mse": shifted_mse, "identity_mse": constant_mse}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True, help="Frozen V1 fit directory")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    fit = json.loads((args.fit / "FIT.json").read_text())
    cfg = json.loads((args.fit / "candidate.json").read_text())
    checkpoint = cfg["checkpoint"]["path"]
    manifest_path = Path(fit["training_manifest"])
    if sha(checkpoint) != fit["candidate_sha256"] or sha(manifest_path) != fit["training_manifest_sha256"]:
        raise ValueError("V1 checkpoint or training manifest drift")
    args.out.mkdir(parents=True, exist_ok=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    head = ConditionalArticulationPrior()
    prefix = "articulation_prior."
    head.load_state_dict({k[len(prefix):]: v for k, v in state["model"].items() if k.startswith(prefix)})
    rotation_std = np.asarray(state["normalizers"]["std"], dtype=np.float32)[head.rotation_channels]
    if rotation_std.shape != (114,) or not np.all(rotation_std > 0):
        raise ValueError("Missing rotation normalization")
    manifest = json.loads(manifest_path.read_text())
    rows = {s: [r for r in manifest["entries"] if r["partition"] == s and r["audio_eligible"] and not r["excluded"]]
            for s in ("train", "val")}
    groups = {s: Counter(r["canonical_id"] for r in recs) for s, recs in rows.items()}
    if len(groups["train"]) != 109 or len(groups["val"]) != 31 or set(groups["train"]) & set(groups["val"]):
        raise ValueError("Train/validation group contract mismatch")
    group_weights = [1 / (len(groups["train"]) * groups["train"][r["canonical_id"]]) for r in rows["train"]]
    train = [read_example(r, state, head, rotation_std) for r in rows["train"]]
    basis, sd, mean, captured = train_basis(train, group_weights)
    upper = np.triu_indices(COMPONENTS)
    triangle = torch.tensor(np.stack(upper))
    weight, center = fit_covariance(train, group_weights, basis, sd, mean, triangle)
    del train
    identity = (triangle[0] == triangle[1]).double()
    params = args.out / "covariance.npz"
    np.savez_compressed(params, basis=basis.float().numpy(), covariance_weight=weight.float().numpy(),
                        covariance_center=(center - identity).float().numpy(),
                        velocity_mean=mean.float().numpy(), velocity_sd=sd.float().numpy())
    # Score exactly the serialized float32 coefficients as used by the sampler.
    with np.load(params) as saved:
        fitted_weight = torch.from_numpy(saved["covariance_weight"])
        offset = torch.from_numpy(saved["covariance_center"])
    dev = []
    for row in rows["val"]:
        x, velocity = read_example(row, state, head, rotation_std)
        y = moment_bins(velocity, basis, sd, mean, triangle)
        pred = identity + (x @ fitted_weight + offset).double()
        dev.append({"id": row["key"], "group": row["canonical_id"], "bins": len(pred),
                    "metrics": score(pred, y, identity, triangle)})
    metrics = tuple(dev[0]["metrics"])
    grouped = {}
    for group in sorted(groups["val"]):
        records = [r["metrics"] for r in dev if r["group"] == group]
        grouped[group] = {name: {k: float(np.mean([r[name][k] for r in records])) for k in records[0][name]}
                          for name in metrics}
    summary = {}
    for name in metrics:
        values = [g[name] for g in grouped.values()]
        summary[name] = {f"median_{key}": float(np.median([v[key] for v in values])) for key in values[0]}
        summary[name]["positive_groups"] = sum(v["correlation_margin"] > 0 for v in values)
        summary[name]["beats_identity_mse_groups"] = sum(v["aligned_mse"] < v["identity_mse"] for v in values)
    write(args.out / "FIT.json", {"protocol": str(args.protocol.resolve()), "protocol_sha256": sha(args.protocol),
          "source_fit_sha256": sha(args.fit / "FIT.json"), "source_checkpoint_sha256": sha(checkpoint),
          "training_manifest": str(manifest_path), "training_manifest_sha256": sha(manifest_path),
          "fit_code_sha256": sha(__file__), "fit_seed": 0, "group_counts": {s: len(g) for s,g in groups.items()},
          "record_counts": {s: len(v) for s,v in rows.items()}, "train_pca_variance_fraction": captured,
          "max_abs_center_minus_identity": float((center - identity).abs().max()),
          "ridge": RIDGE, "params": str(params.resolve()), "params_sha256": sha(params),
          "prediction": "I + covariance_center + standardized_V1_design @ covariance_weight, triu row order",
          "validation": dev, "group_scores": grouped, "summary": summary,
          "scope": "Native motion training label prediction; previously exposed FineDance validation. No rollout."})
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
