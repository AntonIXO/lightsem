"""Check if annotated FineDance repertoire is recoverable from music and dynamic movement."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch

from lightsem.dance.baseline import checked_asset, load_config, sha
from lightsem.dance.pipeline import write_json
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def movement_features(world):
    w = np.asarray(world, dtype=np.float64)
    if w.ndim != 3 or w.shape[1:] != (22, 3) or len(w) < 31 or not np.isfinite(w).all():
        raise ValueError("Expected a finite native 30 Hz joint sequence")
    # An anatomical horizontal basis removes capture heading. Keep genuine
    # turning velocity by differencing before the change of basis.
    side = w[:, 2] - w[:, 1]
    side[:, 1] = 0
    side = unit(side[:-1] + side[1:])
    up = np.broadcast_to([0., 1., 0.], side.shape)
    axes = np.stack((side, up, np.cross(side, up)), axis=1)
    velocity = np.einsum("tja,tca->tjc", 30 * np.diff(w[:, 1:] - w[:, :1], axis=0), axes)
    torso = np.median(np.linalg.norm(w[:, 12] - w[:, 0], axis=-1))
    speed = np.linalg.norm(velocity, axis=-1).mean(1) / max(torso, 1e-10)
    controls = [speed.mean(), speed.std(), np.quantile(speed, .90)]
    velocity /= max(np.sqrt(np.mean(velocity ** 2)), 1e-10)
    v = velocity.reshape(len(velocity), -1)
    v -= v.mean(0)
    cov = v.T @ v / len(v)
    sd = np.maximum(np.diag(cov), 1e-10) ** .5
    corr = cov / np.outer(sd, sd)
    dynamic = [sd, corr[np.triu_indices(len(sd), 1)]]
    for lag in (1, 3, 8, 15):
        dynamic.append(np.mean(v[:-lag] * v[lag:], 0) / sd**2)
    freq, power = welch(v, fs=30, nperseg=min(240, len(v)), axis=0)
    for lo, hi in ((0,.5),(.5,1),(1,2),(2,4),(4,8),(8,16)):
        dynamic.append(power[(freq >= lo) & (freq < hi)].sum(0) / np.maximum(power.sum(0), 1e-12))
    return np.concatenate(dynamic), np.asarray(controls)


def audio_features(path, wave_hash, pin):
    m = MusicTimeline.load(path)
    meta = m.metadata
    muq = meta["muq"]
    receipt = muq["model_receipt"]
    if (meta["input_sha256"] != wave_hash or meta.get("intervention") is not None or
            muq["layer"] != pin["layer"] or receipt["revision"] != pin["revision"] or
            receipt["model_id"] != pin["model_id"] or
            receipt["artifacts"]["model.safetensors"]["sha256"] != pin["weights_sha256"]):
        raise ValueError(f"MusicTimeline identity mismatch: {path}")
    x = m.muq.astype(np.float64)
    return np.concatenate((x.mean(0), x.std(0))), 60 / np.median(np.diff(m.beats))


class CentroidClassifier:
    def __init__(self, features, labels, classes):
        self.mean = features.mean(0)
        self.std = np.maximum(features.std(0), 1e-6)
        train = self.standardize(features)
        self.center = train.mean(0)
        _, _, vh = np.linalg.svd(train - self.center, full_matrices=False)
        self.basis = vh[:min(16, len(train)-1)].T
        self.classes = classes
        self.train = self.project(features)
        self.centroids = unit(np.stack([unit(self.train[labels == cls]).mean(0) for cls in classes]))
        dist = np.linalg.norm(self.train[:, None] - self.train[None, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        self.radius = float(np.quantile(dist.min(1), .95))

    def standardize(self, x):
        return np.clip((np.asarray(x) - self.mean) / self.std, -5, 5)

    def project(self, x):
        return (self.standardize(x) - self.center) @ self.basis

    def predict(self, x):
        return self.classes[np.argmax(unit(self.project(x)) @ self.centroids.T, axis=-1)]

    def describe(self, x):
        projected = self.project(x)
        scores = unit(projected) @ self.centroids.T
        order = np.argsort(scores)
        distance = float(np.linalg.norm(projected - self.train, axis=1).min())
        return {"prediction": self.classes[order[-1]], "cosine_margin": float(scores[order[-1]]-scores[order[-2]]),
                "train_neighbor_distance": distance, "train_loo_q95": self.radius,
                "within_train_neighbor_q95": distance <= self.radius}


def balanced(truth, predictions, classes):
    return float(np.mean([np.mean(predictions[truth == k] == k) for k in classes]))


def load_groups(data_manifest, actor_manifest, config):
    records = json.loads(data_manifest.read_text())["entries"]
    valid = [r for r in records if r["partition"] in {"train", "val"} and r["audio_eligible"] and not r["excluded"]]
    actor_rows = json.loads(actor_manifest.read_text())["entries"]
    timelines = {r["key"]: r for r in actor_rows if r["domain"] == "fd"}
    samples, labels, parts = defaultdict(list), defaultdict(set), {}
    checked = {}
    for r in valid:
        group = r["canonical_id"]
        if parts.setdefault(group, r["partition"]) != r["partition"]:
            raise ValueError(f"Composition leaked between splits: {group}")
        row = timelines[r["key"]]
        if row["wav_sha256"] != r["wav_sha256"] or row["partition"] != r["partition"]:
            raise ValueError(f"Actor/music source mismatch: {r['key']}")
        motion = checked_asset({"path": r["path"], "sha256": r["sha256"]})
        base = checked_asset({"path": r["audio_path"], "sha256": r["audio_sha256"]})
        music = checked_asset({"path": row["timeline"], "sha256": row["timeline_sha256"]})
        with np.load(motion) as z:
            mf, mc = movement_features(z["joints"])
        af, bpm = audio_features(music, row["wav_sha256"], config["muq"])
        with np.load(base) as z:
            onset = z["x"][:,77].astype(np.float64)
        ac = np.asarray([bpm, onset.mean(), onset.std(), np.quantile(onset, .90)])
        samples[group].append(dict(motion=mf, audio=af, audio_nuisance=ac, motion_nuisance=np.r_[bpm, mc]))
        labels[group].add(r["label"]["style1"])
        checked[r["key"]] = [r["sha256"], r["audio_sha256"], row["timeline_sha256"], row["wav_sha256"]]
    return samples, labels, parts, checked


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config, _ = load_config()
    samples, labels, parts, checked = load_groups(args.data, args.actors, config)
    groups = sorted(k for k in samples if len(labels[k]) == 1)
    y = np.asarray([next(iter(labels[k])) for k in groups])
    train = np.array([parts[k] == "train" for k in groups])
    classes = np.unique(y[train])
    if set(np.unique(y[~train])) != set(classes) or len(classes) != 4:
        raise ValueError("Development must represent all four training classes")
    results, estimators = {}, {}
    for name in ("audio", "audio_nuisance", "motion", "motion_nuisance"):
        x = np.stack([np.stack([r[name] for r in samples[k]]).mean(0) for k in groups])
        clf = CentroidClassifier(x[train], y[train], classes)
        preds = clf.predict(x[~train])
        truth = y[~train]
        score = balanced(truth, preds, classes)
        rng = np.random.default_rng(0)
        null = [balanced(rng.permutation(truth), preds, classes) for _ in range(2000)]
        results[name] = {"bacc": score, "shuffled_mean_bacc": float(np.mean(null)),
                         "permutation_p": float((1+np.sum(np.asarray(null)>=score))/2001),
                         "by_class": {cls: {"n": int(sum(truth==cls)), "accuracy": float(np.mean(preds[truth==cls]==cls))}
                                      for cls in classes},
                         "heldout": {g: {"truth": str(t), "pred": str(v)}
                                     for g,t,v in zip(np.array(groups)[~train], truth,preds)}}
        estimators[name] = clf
    showcase = {}
    for song, rec in config["cached_tracks"].items():
        audio, _ = audio_features(checked_asset(rec["timeline"]), rec["audio_sha256"], config["muq"])
        showcase[song] = estimators["audio"].describe(audio)
    gate = all(results[k]["bacc"] >= .50 and results[k]["permutation_p"] <= .025 and
               results[k]["bacc"] - results[k+"_nuisance"]["bacc"] >= .10 for k in ("motion","audio"))
    report = {"protocol_sha256": sha(args.protocol), "script_sha256": sha(__file__),
              "data_manifest": str(args.data), "data_manifest_sha256": sha(args.data),
              "actor_manifest_sha256": sha(args.actors), "source_hashes": checked,
              "excluded_groups_with_conflicting_labels": {k:sorted(v) for k,v in labels.items() if len(v)>1},
              "n_groups": {"train": int(train.sum()), "dev": int((~train).sum())},
              "results": results, "showcase_audio": showcase, "actor_gate_pass": bool(gate)}
    write_json(out/"REPORT.json", report)
    np.savez_compressed(out/"readouts.npz", classes=classes, **{
        f"{name}_{key}": getattr(clf,key) for name,clf in estimators.items()
        for key in ("mean","std","basis","center","centroids","train")})
    print({k:round(v["bacc"],3) for k,v in results.items()}, "gate",gate,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--actors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
