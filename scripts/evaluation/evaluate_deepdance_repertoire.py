"""Held-person repertoire agreement across five recorded free-improvisation stimuli.

Only reads compact, provenance-pinned human landmark measurements. The test has
no audio time input; independent takes are not assumed to be choreographically
or temporally aligned.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL_SHA = "9bb7e53e10b2b8cd59b6839db6b42cea1355d17e0a27070c42e56ea15bd07721"
N_PERM = 9999
SUBJECTS = ("15", "20", "5", "16", "17", "24")
SONGS = ("a", "b", "c", "d", "f")
LANDMARKS = (
    "Lhip", "Lshoulder", "Lelbow", "Lwrist", "Lknee", "Lankle",
    "Rhip", "Rshoulder", "Relbow", "Rwrist", "Rknee", "Rankle",
)
EPS = 1e-12


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unit(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), EPS)


def take_features(xyz, observed, times):
    """Trace-normalized Gram of observed, torso-local articulation velocities."""
    xyz = np.asarray(xyz, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    t = np.asarray(times, dtype=np.float64)
    if xyz.shape != (len(t), 12, 3) or mask.shape != xyz.shape[:2] or len(t) < 3:
        raise ValueError("Expected compact positions in T x 12 x 3, with corresponding markers and clock")
    dt = np.diff(t)
    if not np.isfinite(t).all() or not np.allclose(dt, 1.0/30.0, atol=1e-8, rtol=1e-5):
        raise ValueError("Expected a contiguous, regular physical 30 Hz measurement clock")
    if not np.isfinite(xyz[mask]).all():
        raise ValueError("A marker labelled observed has nonfinite coordinates")

    valid = mask.all(axis=1)
    q = np.zeros((len(t), 8, 3), dtype=np.float64)
    if valid.any():
        body = xyz[valid]
        vertical = (body[:, 1] + body[:, 7] - body[:, 0] - body[:, 6]) / 2
        shoulder_line = body[:, 1] - body[:, 7]
        torso_length = float(np.median(np.linalg.norm(vertical, axis=-1)))
        side = unit(shoulder_line)
        up_part = vertical - side * np.sum(side * vertical, axis=-1, keepdims=True)
        basis_valid = (np.linalg.norm(shoulder_line, axis=-1) > 1e-6 * torso_length) & (
            np.linalg.norm(up_part, axis=-1) > 1e-6 * torso_length
        )
        if torso_length <= EPS:
            basis_valid[:] = False
        up = unit(up_part)
        axes = np.stack((side, up, np.cross(side, up)), axis=1)
        local = body[:, [2, 8, 3, 9, 4, 10, 5, 11]] - body[:, [1, 7, 1, 7, 0, 6, 0, 6]]
        velocities_input = np.einsum("tjc,tac->tja", local, axes) / max(torso_length, EPS)
        velocities_input[:, 1::2, 0] *= -1.0
        q[valid] = velocities_input
        valid[np.flatnonzero(valid)] = basis_valid
    edges = valid[:-1] & valid[1:]
    coverage = float(np.mean(edges))
    metadata = {
        "samples": len(t), "duration_s": float(t[-1] - t[0]),
        "usable_edges": int(edges.sum()), "total_edges": len(edges), "coverage": coverage,
    }
    if coverage < .90:
        return None, None, dict(metadata, reason="insufficient_observed_edges")

    v = np.diff(q, axis=0)[edges] / dt[edges, None, None]
    rms = float(np.sqrt(np.mean(np.sum(v**2, axis=2))))
    centered = v - v.mean(axis=0)
    gram = np.einsum("tjc,tic->ji", centered, centered) / len(v)
    total = float(np.trace(gram))
    if total <= EPS or rms <= EPS:
        return None, None, dict(metadata, reason="undefined_articulation")
    return (gram / total).reshape(-1), float(np.log(rms)), dict(metadata, rms_torso_per_s=rms)


def cell_average(a):
    n = np.isfinite(a[..., 0]).sum(axis=2, keepdims=True)
    if not np.all(n > 0):
        raise ValueError("Empty stimulus cell")
    return np.nansum(a, axis=2) / n


def within_person_slope(a, effort, held):
    """OLS nuisance association fitted to centered measurements of donor people only."""
    use = np.arange(len(a)) != held
    y, x = a[use], effort[use]
    mx, my = cell_average(x).mean(axis=1), cell_average(y).mean(axis=1)
    xc = x - mx[:, None, None, :]
    yc = y - my[:, None, None, :]
    present = np.isfinite(x[..., 0])
    # Summing normalized repeats gives equal participant-by-stimulus weights.
    weights = present / present.sum(axis=2, keepdims=True)
    numerator = np.nansum(weights[..., None] * xc * yc, axis=(0, 1, 2))
    denominator = float(np.nansum(weights[..., None] * xc**2))
    if denominator <= EPS:
        return np.zeros(a.shape[-1], dtype=float)
    return numerator / denominator


def _wins(distance):
    """True song errors sit on the diagonal: true query x candidate song."""
    count = distance.shape[-1]
    ids = np.arange(count)[:, None]
    true = distance[ids[:, 0], :, ids[:, 0]]
    # Elementwise tolerance also makes identical/constant prototypes tie exactly.
    delta = distance - true[:, :, None]
    scale = np.maximum(1.0, np.abs(distance))
    tied = np.abs(delta) <= EPS * scale
    won = (delta > EPS * scale) + .5 * tied
    wrong = ~np.eye(count, dtype=bool)[:, None, :]
    pair = np.sum(np.where(wrong, won, 0.), axis=-1) / (count - 1)
    is_best = np.all((delta >= -EPS * scale), axis=-1)
    top = is_best.astype(float) / np.maximum(tied.sum(axis=-1), 1)
    return pair, top


def fold_components(a, effort, residualize):
    """Build label-independent LOSO folds and self-repeat controls."""
    participants, songs, repeats, dim = a.shape
    cells = np.empty((participants, participants, songs, dim))
    mean_query = np.empty((participants, songs, dim))
    mse0 = np.empty((participants, songs))
    mse = np.empty_like(mse0)
    wins = np.empty_like(mse0)
    top = np.empty_like(mse0)
    repeat_wins = np.empty_like(mse0)
    slope_norm = []
    for p in range(participants):
        b = a
        if residualize:
            slope = within_person_slope(a, effort, p)
            slope_norm.append(float(np.linalg.norm(slope)))
            b = a - effort * slope
        cell = cell_average(b)
        centered = cell - cell.mean(axis=1, keepdims=True)
        cells[p] = centered
        predicted = np.mean(centered[np.arange(participants) != p], axis=0)
        # The held dancer's other-repeat generic is estimated without that
        # repeat ID in any condition. Missing takes are not zeros.
        ref = np.empty((songs, repeats, dim))
        for j in range(repeats):
            ref[:, j] = cell_average(b[p:p+1, :, np.arange(repeats) != j, :])[0]
        query = b[p] - ref.mean(axis=0, keepdims=True)
        valid = np.isfinite(query[..., 0])
        mean_query[p] = np.nansum(query, axis=1) / valid.sum(axis=1, keepdims=True)
        d0 = np.sum(query**2, axis=-1)
        d = np.sum((query[:, :, None, :] - predicted[None, None])**2, axis=-1)
        self_d = np.sum((b[p, :, :, None, :] - ref.transpose(1, 0, 2)[None])**2, axis=-1)
        pair, first = _wins(d)
        self_pair, _ = _wins(self_d)
        true = d[np.arange(songs), :, np.arange(songs)]
        def per_cell(values):
            return np.sum(np.where(valid, values, 0.), axis=1) / valid.sum(axis=1)
        mse0[p], mse[p] = per_cell(d0), per_cell(true)
        wins[p], top[p], repeat_wins[p] = per_cell(pair), per_cell(first), per_cell(self_pair)
    return {
        "donor_shapes": cells, "mean_query": mean_query, "generic_error": mse0, "true_error": mse,
        "pair": wins, "top": top, "repeat": repeat_wins, "slope_frobenius": slope_norm,
    }


def r2_value(baseline_error, correct_error):
    baseline = np.mean(baseline_error)
    if baseline <= EPS:
        return None
    return float(1 - np.mean(correct_error)/baseline)


def fold_summary(comp, people, songs):
    b, c = comp["generic_error"], comp["true_error"]
    def summarize(index):
        return {
            "r2": r2_value(b[index], c[index]),
            "pairwise": float(comp["pair"][index].mean()),
            "top1": float(comp["top"][index].mean()),
            "repeat_pairwise": float(comp["repeat"][index].mean()),
        }
    return {
        **summarize(np.s_[:, :]), "generic_mse": float(b.mean()), "prototype_mse": float(c.mean()),
        "by_person": {p: summarize(np.s_[i, :]) for i, p in enumerate(people)},
        "by_song": {s: summarize(np.s_[:, j]) for j, s in enumerate(songs)},
        "nuisance_slope_norm_by_held_person": comp["slope_frobenius"],
    }


def permutation_r2(comp, nperm=N_PERM, seed=0):
    """Randomize each person's entire repeat-set per stimulus (never individual frames)."""
    target, model = comp["mean_query"], comp["donor_shapes"]
    people, songs, dim = target.shape
    base = float(np.sum(comp["generic_error"]))
    if base <= EPS * people * songs:
        return None
    actual = r2_value(comp["generic_error"], comp["true_error"])
    rng = np.random.default_rng(seed)
    null = np.empty(nperm)
    for start in range(0, nperm, 64):
        n = min(64, nperm - start)
        order = np.argsort(rng.random((n, people, songs)), axis=-1)
        gain = np.zeros(n)
        for p in range(people):
            others = np.flatnonzero(np.arange(people) != p)
            pm = model[p, others[None, :, None], order[:, others]].mean(axis=1)
            held = target[p, order[:, p]]
            gain += (2 * np.sum(held*pm, axis=(1, 2)) - np.sum(pm**2, axis=(1, 2))) / base
        null[start:start+n] = gain
    return {
        "draws": nperm, "seed": seed, "p": float((1 + np.sum(null >= actual - EPS))/(nperm+1)),
        "mean_null_r2": float(null.mean()), "null_quantiles": dict(zip(("0.025","0.5","0.975"),np.quantile(null, [.025,.5,.975]).tolist())),
    }


def evaluate_tensor(a, effort, residualize, people, songs, *, primary=False):
    folds = fold_components(a, effort, residualize)
    report = fold_summary(folds, people, songs)
    report["permutation"] = permutation_r2(folds)
    report["delete_one_person_r2"] = {}
    report["delete_one_song_r2"] = {}
    for axis, labels, key in ((0,people,"delete_one_person_r2"), (1,songs,"delete_one_song_r2")):
        for i,label in enumerate(labels):
            x, e = np.delete(a,i,axis), np.delete(effort,i,axis)
            f = fold_components(x,e,residualize)
            report[key][label] = r2_value(f["generic_error"],f["true_error"])
    for name, omit in (("without_b", {"b"}), ("d_vs_f", {"a","b","c"})):
        keep = [i for i, label in enumerate(songs) if label not in omit]
        f = fold_components(a[:,keep],effort[:,keep],residualize)
        report[name] = fold_summary(f, people, [songs[i] for i in keep])
    pval = report["permutation"]["p"] if report["permutation"] else 1.
    score = report["r2"]
    if primary:
        report["passes_registered_shape_gates"] = bool(
            score is not None and score >= .05 and report["pairwise"] >= .60 and report["repeat_pairwise"] >= .60
            and sum((s["r2"] or 0) > 0 for s in report["by_person"].values()) >= 4
            and sum((s["r2"] or 0) > 0 for s in report["by_song"].values()) >= 4 and pval <= .05
        )
    elif residualize:
        report["passes_beyond_linear_effort_gates"] = bool(score is not None and score > 0 and pval <= .05)
    return report


def compact_path(name, manifest):
    path = Path(name)
    return path if path.is_absolute() else manifest.parent / path


def load_cohort(path):
    manifest = json.loads(path.read_text())
    if manifest.get("source_qa_complete") is not True:
        raise ValueError("Acquisition and source duplicate QA have not completed")
    by_id = {}
    for row in manifest["rows"]:
        if row["role"] == "duplicate_reference":
            if row["accepted"] is not False:
                raise ValueError("A replacement reference is labelled accepted")
            continue
        if row["role"] != "study":
            raise ValueError("Unexpected source role")
        key = (str(row["subject"]), str(row["song"]), int(row["take"]))
        if key in by_id:
            raise ValueError(f"Duplicate source identity {key}")
        by_id[key] = row
    keys = {(p,s,r) for p in SUBJECTS for s in SONGS for r in (1,2,3)}
    if set(by_id) != keys:
        raise ValueError(f"Source population differs: missing {keys-set(by_id)}, extra {set(by_id)-keys}")
    tensors = {}
    for name in ("header_hz", "nominal240"):
        tensors[name] = (np.full((6,5,3,64), np.nan), np.full((6,5,3,1), np.nan))
    records = []
    for i,p in enumerate(SUBJECTS):
        for j,s in enumerate(SONGS):
            for k in range(3):
                row = by_id[(p,s,k+1)]
                if not isinstance(row.get("accepted"),bool):
                    raise ValueError("Missing explicit per-take eligibility")
                stat = {"subject":p, "song":s, "take":k+1, "source_sha256":row["source_sha256"],
                        "source_accepted":row["accepted"], "exclusion_reasons":row["exclusion_reasons"]}
                records.append(stat)
                if not row["accepted"]:
                    continue
                if row["exclusion_reasons"]:
                    raise ValueError("Accepted source has exclusion reasons")
                compact = compact_path(row["compact_path"], path)
                if digest(compact) != row["compact_sha256"]:
                    raise ValueError(f"Compact body digest mismatch: {p} {s} {k+1}")
                stat["compact_sha256"] = row["compact_sha256"]
                with np.load(compact,allow_pickle=False) as data:
                    if tuple(data["joint_names"].tolist()) != LANDMARKS:
                        raise ValueError(f"Unexpected joint order in {compact}")
                    hz, frames = float(data["source_hz"]), int(data["source_frames"])
                    if float(row["source_hz"]) != hz or int(row["source_frames"]) != frames:
                        raise ValueError("Source and compact clock metadata differ")
                    stat.update(source_hz=hz, source_frames=frames)
                    for mode,suffix in (("header_hz",""), ("nominal240","_nominal240")):
                        xyz = data["xyz"+suffix]
                        mask = data["observed"+suffix]
                        t = data["time30"+suffix]
                        span = (frames-1) / (hz if mode=="header_hz" else 240.0)
                        if len(t) == 0 or abs(float(t[0]))>1e-7 or float(t[-1]) > span+1e-6 or span - float(t[-1]) >= 1/30+1e-6:
                            raise ValueError("Compact time falls outside the registered source support")
                        feature,effort,info = take_features(xyz,mask,t)
                        stat[mode] = info
                        if feature is not None:
                            tensors[mode][0][i,j,k] = feature
                            tensors[mode][1][i,j,k,0] = effort
                            info["gram_upper"] = feature.reshape(8,8)[np.triu_indices(8)].tolist()
    return tensors,records


def score_mode(shape, effort):
    counts = np.isfinite(shape[...,0]).sum(axis=2)
    idx = np.flatnonzero(np.all(counts>=2,axis=1))
    names = [SUBJECTS[i] for i in idx]
    complete = len(names)==len(SUBJECTS)
    result = {
        "credit_counts": {p: dict(zip(SONGS,row.tolist())) for p,row in zip(SUBJECTS,counts)},
        "balanced_rectangle": complete, "eligible_people_all_five_songs": names,
        "missing_cells": [f"{SUBJECTS[p]}/{SONGS[s]}" for p,s in np.argwhere(counts<2)],
    }
    if len(names)<3:
        return dict(result, status="insufficient_balanced_participants")
    a, e = shape[idx],effort[idx]
    result["shape"] = evaluate_tensor(a,e,False,names,SONGS,primary=True)
    result["gross_effort"] = evaluate_tensor(e,e,False,names,SONGS)
    result["shape_after_linear_effort"] = evaluate_tensor(a,e,True,names,SONGS)
    result["shape_support"] = complete and result["shape"]["passes_registered_shape_gates"]
    result["beyond_linear_effort"] = result["shape_support"] and result["shape_after_linear_effort"]["passes_beyond_linear_effort_gates"]
    return dict(result,status="measured" if complete else "incomplete_descriptive_rectangle")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True,help="Hash supplied by the completed acquisition stage.")
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="New JSON report path; existing reports are sealed.")
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if digest(args.protocol) != PROTOCOL_SHA or digest(args.manifest) != args.manifest_sha256:
        raise ValueError("The frozen protocol or delivered cohort digest differs")
    schema = json.loads(args.protocol.read_text())
    if tuple(schema["subjects"]) != SUBJECTS or tuple(schema["songs"]) != SONGS or schema["repeats"] != [1,2,3]:
        raise ValueError("The scientific and source population do not agree")
    data,records=load_cohort(args.manifest)
    clocks = {name:score_mode(*values) for name,values in data.items()}
    report = {
        "protocol":str(args.protocol.resolve()), "protocol_sha256":PROTOCOL_SHA,
        "manifest":str(args.manifest.resolve()), "manifest_sha256":args.manifest_sha256,
        "code_sha256":digest(__file__), "population":{"participants":list(SUBJECTS),"stimuli":list(SONGS),"three_takes_per_cell":True},
        "articulation_gram_order":["Lelbow","Relbow","Lwrist","Rwrist","Lknee","Rknee","Lankle","Rankle"],
        "articulation_gram_values":"upper triangle, row-major; symmetric and trace one",
        "take_measurements":records,"clocks":clocks,
        "rate_robust_shape_support":all(c.get("shape_support",False) for c in clocks.values()),
        "rate_robust_shape_beyond_linear_effort":all(c.get("beyond_linear_effort",False) for c in clocks.values()),
        "interpretation_scope":"Five fixed stimuli; human movement distributions, measured independently of within-song time. No musical timestamp lag or audio-to-motion feature mapping was estimated.",
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
