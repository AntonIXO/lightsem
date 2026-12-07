"""Held-out native repertoire evaluation on original FineDance development compositions.

The freeze command reads the dataset metadata and music clocks only. Evaluation
requires a separately locked candidate. It preserves every full factual body and
planner, and keeps a compressed quarantine copy of any rejected control.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.stats import binomtest

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, sha_array
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.eval.music_motion import latent_metrics
from lightsem.eval.training_health import _json_value
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.audit_annotated_dance_style import balanced, movement_features, unit
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.motion.select_native_covariance import timing
from scripts.motion.select_native_upper_band import phrase
from scripts.motion.train_articulation_field import load_row, model_inputs


SEED = 7001
PREFIX = 1200
ROLES = ("baseline", "candidate")
ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FULL = RUNS / "20261127_fd_stereo_full/FROZEN.json"
ACTORS = RUNS / "20261127_motion_repair/v8_actor_corpus/MANIFEST.json"
READOUT = RUNS / "20261127_style_seam/actor/readouts.npz"


def read(path):
    return json.loads(Path(path).read_text())


def pin(path, digest):
    return checked_asset(dict(path=str(path), sha256=digest))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(_json_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(args):
    paths = [args.cohort, args.actors, args.readout]
    plan = read(args.cohort)
    actors = {r["key"]: r for r in read(args.actors)["entries"] if r["domain"] == "fd"}
    rows = {r["id"]: r for r in plan["rows"] if r["source_partition"] == "val"}
    groups = {r["group"] for r in rows.values()}
    if len(groups) != 31 or len(rows) != 32:
        raise ValueError("Expected 32 releases from all 31 original development groups")
    if groups & {r["group"] for r in plan["rows"] if r["split"] == "train"}:
        raise ValueError("Composition is present in both partitions")
    meta = {}
    for key, row in sorted(rows.items()):
        orig = actors[row["key"]]
        if (orig["partition"] != "val" or orig["group"] != row["group"]
                or orig["wav_sha256"] != row["wav_sha256"]):
            raise ValueError(f"Original native/audio binding mismatch on {key}")
        tl_path = pin(orig["timeline"], orig["timeline_sha256"])
        with np.load(tl_path, allow_pickle=False) as z:
            beats = z["beats"]
            mixture_rms = z["mixture"][:, 0].astype(np.float64)
            if len(beats) < 3 or not np.all(np.diff(beats) > 0):
                raise ValueError(f"Missing reference tempo for {key}")
            bpm = 60 / np.median(np.diff(beats))
            db = 10 * np.log10(max(np.mean(mixture_rms**2), 1e-12))
        meta[key] = {"group": row["group"], "wave": row["wav_sha256"],
                     "style": row["label"]["style1"], "eligible": row["include_in_style_selection"],
                     "timeline": str(tl_path), "timeline_sha256": orig["timeline_sha256"],
                     "frames": row["frames"], "bpm": bpm, "rms_db": db}
    primary = [k for k, r in meta.items() if r["eligible"]]
    if len(primary) != 30 or len({meta[k]["group"] for k in primary}) != 30:
        raise ValueError("Expected 30 distinctly labeled compositions")
    for k, m in meta.items():
        choices = [j for j in primary if meta[j]["group"] != m["group"] and meta[j]["wave"] != m["wave"]]
        def dist(j):
            return abs(np.log(meta[j]["bpm"] / m["bpm"])), abs(meta[j]["rms_db"] - m["rms_db"]), j
        m["donor"] = min(choices, key=dist)
        m["style_donor"] = min((j for j in choices if meta[j]["style"] != m["style"]), key=dist)
        m["n"] = min(PREFIX, m["frames"], meta[m["donor"]]["frames"], meta[m["style_donor"]]["frames"])
    selected = [min(k for k in primary if meta[k]["style"] == c) for c in sorted({meta[k]["style"] for k in primary})]
    cfg, cfg_path = load_config()
    previous = read(args.previous_freeze) if args.previous_freeze else None
    if previous and (previous["rows"] != _json_value(meta) or previous["primary_ids"] != primary
                     or previous["repeat_ids"] != selected):
        raise ValueError("Global-posterior binding correction changed a frozen donor, cohort or repeat")
    write(args.out, {"schema": "lightsem.native-style-dev-freeze.v2",
                     "cohort": str(args.cohort.resolve()), "actor_manifest": str(args.actors.resolve()),
                     "style_readout": str(args.readout.resolve()), "baseline_config": str(cfg_path),
                     "inputs": {str(p.resolve()): sha(p) for p in [*paths, cfg_path]},
                     "baseline_checkpoint": cfg["checkpoint"], "draw_seed": SEED, "prefix_frames": PREFIX,
                     "rows": meta, "primary_ids": primary, "repeat_ids": selected,
                     "timeline_metadata_sha256": {k:actors[r["key"]]["timeline_metadata_sha256"] for k,r in rows.items()},
                     "global_style_input": "Compute exact complete original 25 Hz MuQ mean and SD through the trained checkpoint's production prepare_native_repertoire. Verify class identity against the frozen independent audio readout. Supply full-recording posterior via the explicit model.generate repertoire_control argument for all prefixes and interventions.",
                     "previous_freeze_sha256": sha(args.previous_freeze) if previous else None,
                     "donor_rule": "Nearest tempo then global RMS dB then lexicographic ID among unambiguous distinct development compositions. Whole-audio donor is class blind. Style-posterior donor must have a different published label. Both natural recording clocks are retained.",
                     "arms": "Full factual on its original clock plus the first min(1200,full) raw safety slice. At n=min(1200,own,donor,style donor) run own, quarter circular shift of the entire local audio input, matched full-audio donor, style-only donor with factual fine/coarse/stereo and noise. All cropped arms hold their source's full-recording style posterior fixed; quarter shift changes local audio only. Repeat the candidate factual prefix on the first eligible ID per style.",
                     "report": "Original actor style readout on full generated bodies, one vote per unambiguous group, paired balanced accuracy and class-balanced signed correct-vs-best-other margins. Report donor attrition/changes and all individual raw gates; no selection or tuning on development. Causal swap is diagnostic, not an artistic verdict. Root independent evaluator scores geometry separately."})


class StyleReadout:
    def __init__(self, archive, modality):
        with np.load(archive, allow_pickle=False) as z:
            self.classes = z["classes"]
            self.mean, self.std, self.center, self.basis, self.centroids = (
                z[f"{modality}_{field}"] for field in ("mean","std","center","basis","centroids"))

    def scores(self, x):
        standardized = np.clip((x - self.mean) / self.std, -5, 5)
        return unit((standardized - self.center) @ self.basis) @ self.centroids.T

    def __call__(self, world, label):
        x, _ = movement_features(world)
        scores = self.scores(x)
        where = self.classes == label
        if where.sum() != 1:
            raise ValueError(f"Unexpected style label {label}")
        return {"prediction": str(self.classes[np.argmax(scores)]), "true_style_margin":
                float(scores[where][0] - scores[~where].max()), "class_scores": dict(zip(self.classes.tolist(), scores.tolist()))}


def gather(design, frozen, root, model, expected_teachers):
    """Authenticate each release and cache CPU audio arrays for the two donor interventions."""
    records = {}
    hashes = {}
    audio_readout = StyleReadout(design["style_readout"],"audio") if model is not None else None
    for song, m in design["rows"].items():
        row = frozen[song]
        ready = root / "ready" / (song + ".json")
        ready_info = read(ready)
        authoritative = load_row(row, root)
        if authoritative["id"] != song or row["group"] != m["group"] or row["wav_sha256"] != m["wave"]:
            raise ValueError(f"Source identity changed on {song}")
        ctx_manifest = read(ready_info["stereo_manifest"])
        if ([ctx_manifest.get("spain_checkpoint_sha256"), ctx_manifest.get("obsrnn_checkpoint_sha256")]
                != expected_teachers):
            raise ValueError(f"Unpinned stereo teacher on {song}")
        if row["fps"] != 30 or row["audio_offset_s"] != 0:
            raise ValueError(f"Invalid native clock on {song}")
        values = authoritative["audio"]
        n = len(values[0])
        if n != row["frames"] or values[1].shape != (n,1061) or values[2].shape != (n,128):
            raise ValueError(f"Incomplete source arrays on {song}")
        posterior = None
        raw25_scores = None
        timeline_path = pin(m["timeline"], m["timeline_sha256"])
        if model is not None:
            from lightsem.dance.pipeline import prepare_native_repertoire
            pin(timeline_path.with_suffix(".json"), design["timeline_metadata_sha256"][song])
            song_music = MusicTimeline.load(timeline_path)
            posterior, binding = prepare_native_repertoire(model, song_music, base_waveform_sha256=m["wave"])
            posterior = posterior.detach()
            if (binding["source_waveform_sha256"] != m["wave"]
                    or binding["classes"] != audio_readout.classes.tolist()
                    or binding["control_sha256"] != sha_array(posterior.cpu().numpy())):
                raise ValueError(f"Unbound raw25 style control on {song}")
            if (posterior.shape != (1,4) or not torch.isfinite(posterior).all() or (posterior < 0).any()
                    or not torch.allclose(posterior.sum(-1), torch.ones_like(posterior[:,0]),atol=1e-5,rtol=0)):
                raise ValueError(f"Invalid whole-recording repertoire conditioning for {song}")
            raw25 = song_music.muq.astype(np.float64)
            raw25_scores = audio_readout.scores(np.concatenate((raw25.mean(0),raw25.std(0))))
            if int(posterior.argmax()) != int(raw25_scores.argmax()):
                raise ValueError(f"Native 25 Hz style head disagrees with the frozen audio readout for {song}")
        with np.load(timeline_path, allow_pickle=False) as z:
            beats = z["beats"]
        with np.load(pin(row["path"], row["sha256"]), allow_pickle=False) as z:
            truth = z["joints"].astype(np.float32)
        if truth.shape != (n,22,3) or not np.isfinite(truth).all():
            raise ValueError(f"Missing paired FineDance reference on {song}")
        records[song] = {"audio": values, "posterior": posterior, "truth": truth, "beats": beats}
        hashes[song] = {"ready_sha256": sha(ready), "source_wave": m["wave"], "native_sha256": row["sha256"],
                        "packed_audio_sha256": row["cache_sha256"], "teacher_context_sha256": ready_info["stereo_context_sha256"],
                        "teacher_manifest_sha256": ready_info["stereo_manifest_sha256"]}
        if posterior is not None:
            hashes[song].update(posterior=posterior.cpu().numpy().tolist()[0],
                                posterior_sha256=sha_array(posterior.cpu().numpy()),raw25_scores=raw25_scores.tolist())
    return records, hashes


def forward(model, norms, source, noise, n, shift=0, *, control=None):
    values = [np.roll(a[:n], shift, axis=0) if shift else a[:n] for a in source["audio"]]
    inputs, kwargs = model_inputs(values, norms)
    if control is not None:
        kwargs["repertoire_control"] = control
    native, plan = model.generate(*inputs, noise.to(inputs[0].device), **kwargs)
    world = joints_from_features(native)[0].cpu().numpy()
    conditioning = plan["conditioning"][0,: (n+14)//15].cpu().numpy()
    if native.shape != (1,n,139) or world.shape != (n,22,3) or conditioning.shape != ((n+14)//15,80):
        raise ValueError("Unexpected native output dimensions")
    result = {"time": np.arange(n, dtype=np.float64)/30, "native": native[0].cpu().numpy(),
              "world": world, "conditioning": conditioning}
    return result


def safety(world, reference, native, planner):
    if not all(np.isfinite(x).all() for x in (world, reference, native, planner)):
        return {"status": "rejected_raw_safety", "reason": "nonfinite_raw_native_planner_or_reference"}
    return raw_gate(world, reference)


def movement_change(world, comparison):
    a, b = (x[:,1:].astype(np.float64)-x[:,:1] for x in (world,comparison))
    delta = a - b
    total = np.mean(delta**2)
    va, vb = (np.diff(x, axis=0) for x in (a,b))
    va -= va.mean(0)
    vb -= vb.mean(0)
    norm = np.linalg.norm(va)*np.linalg.norm(vb)
    return {"rms_m_per_coordinate": float(np.sqrt(total)),
            "squared_difference_in_temporal_mean_fraction": float(np.mean(delta.mean(0)**2)/total) if total > 0 else None,
            "centered_nonroot_velocity_cosine": float(np.vdot(va,vb)/norm) if norm > 0 else None}


def measure(arrays, reference, m, record, readout, scratch, destination, *, retain, prefix=False):
    # Always compute raw gates on arrays read back from disk before style scoring
    # or any destructive operation. Only successful transient controls expire.
    scratch_file = scratch / "raw.npz"
    np.savez(scratch_file, **arrays)
    with np.load(scratch_file, allow_pickle=False) as z:
        saved = {k:z[k] for k in z.files}
    full_reference = saved["world"] if reference is None else reference
    gate = safety(saved["world"], full_reference, saved["native"], saved["conditioning"])
    summary = {"frames": len(saved["time"]), "raw_safety": gate, "hashes": {k: sha_array(v) for k,v in saved.items()}}
    if prefix:
        n = min(PREFIX, len(saved["time"]))
        summary["first_1200_raw_safety"] = safety(saved["world"][:n], full_reference[:n], saved["native"][:n],
                                                   saved["conditioning"][:(n+14)//15])
    safe = gate["status"] == "pass" and summary.get("first_1200_raw_safety", gate)["status"] == "pass"
    if retain or not safe:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as target:
            np.savez_compressed(target, **saved)
        with np.load(destination, allow_pickle=False) as z:
            if not all(sha_array(z[k]) == summary["hashes"][k] for k in saved):
                raise ValueError("Recompressed raw artifact changed")
        summary["arrays"] = {"path": str(destination.resolve()), "sha256": sha(destination)}
    if np.isfinite(saved["world"]).all():
        summary["style"] = readout(saved["world"], m["style"])
        n = len(saved["world"])
        series = {"time": saved["time"], "onset": record["audio"][0][:n,77],
                  "beats": record["beats"][(record["beats"]>=0) & (record["beats"]<n/30)]}
        summary["phrase_against_factual_music"] = phrase(saved["world"], series)
        try:
            summary["timing_against_factual_actor"] = timing(saved["world"],record["truth"][:n])
        except ValueError as error:
            if not str(error).startswith("Undefined calibration correlation"):
                raise
            summary["timing_against_factual_actor"] = {"status":"unqualified_constant_region","reason":str(error)}
        if reference is not None and np.isfinite(reference).all():
            summary["change_from_matched_baseline"] = movement_change(saved["world"],reference)
    if retain:
        summary["planner_geometry"] = latent_metrics(saved["conditioning"])
    return summary, saved["world"]


def assess_track(k, meta, tracks, models, readout, out, scratch, repeat, cached):
    own = tracks[k]
    m = meta[k]
    n = m["n"]
    whole = m["frames"]
    donor = tracks[m["donor"]]
    style_donor = tracks[m["style_donor"]]
    result = {"id":k, "group":m["group"], "truth":m["style"], "eligible":m["eligible"],
              "full":{}, "controls":{}, "donor":m["donor"], "style_donor":m["style_donor"],
              "common_frames":n, "recorded_actor_style":readout(own["truth"],m["style"])}
    noises = {}
    for role,(model, _) in models.items():
        noises[role] = cpu_noise(model.flow, max(8320, whole), SEED)[:,:whole].contiguous()
    if not torch.equal(noises["baseline"], noises["candidate"]):
        raise ValueError("The two checkpoints did not receive the same stationary native draw")
    result["noise_hashes"] = {str(whole):sha_array(noises["baseline"].numpy()),str(n):sha_array(noises["baseline"][:,:n].numpy())}
    ref = {}
    for role in ROLES:
        model,norms = models[role]
        noise = noises[role]
        reuse = role == "baseline" and cached is not None
        if reuse:
            artifact = cached["arrays"]
            with np.load(pin(artifact["path"],artifact["sha256"]), allow_pickle=False) as z:
                arrays = {a:z[a] for a in z.files}
            if cached["noise_sha256"] != result["noise_hashes"][str(whole)]:
                raise ValueError(f"Reference noise mismatched on {k}")
        else:
            arrays = forward(model, norms, own, noise, whole, control=own["posterior"] if role=="candidate" else None)
        summary, world = measure(arrays, ref.get("full"), m, own, readout, scratch, out/k/role/"full.npz",
                                 retain=not reuse, prefix=True)
        if reuse:
            summary["arrays"] = artifact
            summary["planner_geometry"] = latent_metrics(arrays["conditioning"])
            if summary["hashes"] != cached["hashes"]:
                raise ValueError(f"Saved reference tensor mismatch on {k}")
        if role == "baseline":
            ref["full"] = world
        result["full"][role] = summary
        arms = [("own",own,0,own["posterior"]),("quarter",own,n//4,own["posterior"]),
                ("donor",donor,0,donor["posterior"])]
        if role == "candidate":
            arms.append(("style_swap",own,0,style_donor["posterior"]))
            if repeat:
                arms.append(("repeat",own,0,own["posterior"]))
        result["controls"][role] = {}
        own_world = None
        for arm, source, shift, posterior in arms:
            arrays = forward(model, norms, source, noise[:,:n].contiguous(), n, shift,
                             control=posterior if role == "candidate" else None)
            compared_arm = "own" if arm in ("style_swap", "repeat") else arm
            info, world = measure(arrays, ref.get(compared_arm), m, own, readout, scratch, out/k/role/(arm+".npz"),
                                  retain=False)
            if role == "baseline":
                ref[arm] = world
            if arm == "own":
                own_world = world
            if arm == "repeat":
                info["bit_exact_own_repeat"] = np.array_equal(world, own_world)
                if not info["bit_exact_own_repeat"]:
                    raise ValueError(f"Draw reproducibility failed: {k}")
            if role == "candidate":
                info["posterior_from_full_source"] = source["posterior"].cpu().numpy().tolist()[0]
                info["posterior_applied"] = posterior.cpu().numpy().tolist()[0]
            rel = world - world[:,:1]
            own_rel = own_world - own_world[:,:1]
            info["root_relative_m_rms_vs_own"] = float(np.sqrt(np.mean(np.square(rel-own_rel))))
            result["controls"][role][arm] = info
    return result


def style_summary(rows, primary, classes):
    y = np.asarray([rows[k]["truth"] for k in primary])
    if any("style" not in rows[k]["full"][r] for k in primary for r in ROLES):
        return {"status":"unqualified_missing_finite_style_score"}
    pred = {r:np.array([rows[k]["full"][r]["style"]["prediction"] for k in primary]) for r in ROLES}
    accuracy = {r:balanced(y, pred[r], classes) for r in ROLES}
    margins = np.asarray([[rows[k]["full"][r]["style"]["true_style_margin"] for k in primary] for r in ROLES])
    changes = margins[1]-margins[0]
    # Stratify bootstrap by original annotated class; one vote per composition.
    rng = np.random.default_rng(0)
    idx = [np.flatnonzero(y == c) for c in classes]
    boot = []
    for _ in range(2000):
        samples = [rng.choice(i, len(i)) for i in idx]
        boot.append(np.mean([changes[s].mean() for s in samples]))
    class_gains = {c:float(changes[i].mean()) for c,i in zip(classes,idx)}
    gain = accuracy["candidate"] - accuracy["baseline"]
    macro_margin = float(np.mean(list(class_gains.values())))
    confidence = np.quantile(boot,[.025,.975]).tolist()
    positive_classes = sum(v > 0 for v in class_gains.values())
    return {"balanced_accuracy":accuracy, "balanced_accuracy_gain":accuracy["candidate"]-accuracy["baseline"],
            "class_counts": dict(Counter(y.tolist())), "predicted_counts":{r: dict(Counter(p.tolist())) for r,p in pred.items()},
            "mean_margin_gain_per_composition":float(changes.mean()), "mean_margin_gain_per_class":class_gains,
            "positive_class_count":positive_classes, "margin_gain_class_balanced":macro_margin,
            "margin_gain_ci95":confidence, "positive_margin_gains":int(sum(changes>0)),
            "primary_style_gate":bool(gain >= .10 and macro_margin >= .05 and positive_classes >= 3 and confidence[0] > 0),
            "margin_gain_one_sided_sign_p":float(binomtest(int(sum(changes>0)),len(changes),.5,alternative="greater").pvalue)}


def swap_summary(rows, primary, classes):
    # Use the posterior vector, rather than insisting the acoustic classifier
    # must have assigned the published category on every donor. A positive dot
    # product is a movement-score shift in the direction of the acoustic swap.
    values = {}
    for k in primary:
        candidate = rows[k]["controls"]["candidate"]
        own, swapped = candidate["own"], candidate["style_swap"]
        if "style" not in own or "style" not in swapped:
            continue
        dp = np.asarray(swapped["posterior_applied"]) - own["posterior_applied"]
        ds = np.array([swapped["style"]["class_scores"][c] - own["style"]["class_scores"][c] for c in classes])
        length = float(np.linalg.norm(dp))
        if length > 1e-10:
            values[k] = float(dp @ ds / length)
    a = np.asarray(list(values.values()))
    return {"changed_nonzero_posterior_count":len(values),"directional_score_change_by_song":values,
            "median_score_along_unit_posterior_change":float(np.median(a)) if len(a) else None,
            "positive_count":int(sum(a>0)), "scope":"Diagnostic: only the four full-track style probabilities changed."}


def sources(args):
    design = read(args.freeze)
    for path, digest in design["inputs"].items():
        pin(path,digest)
    cfg, cfg_path = load_config()
    if cfg["checkpoint"] != design["baseline_checkpoint"] or cfg["body_fps"]!=30 or cfg["draw_seed"]!=SEED or cfg["noise_reference_frames"]!=8320:
        raise ValueError("Baseline or stationary noise schedule drifted after freeze")
    full = Path(design["cohort"])
    raw_rows = {r["id"]:r for r in read(full)["rows"] if r["source_partition"]=="val"}
    if set(raw_rows) != set(design["rows"]):
        raise ValueError("Held-out cohort differs from preregistration")
    ensemble_manifest = checked_asset({"path": cfg["stereo_conditioning"]["context_manifest"],
                                      "sha256": cfg["stereo_conditioning"]["context_manifest_sha256"]})
    expected_teachers = read(ensemble_manifest)["method_checkpoint_sha256"]
    return design, cfg, cfg_path, full, raw_rows, expected_teachers


def reference(args):
    design, cfg, cfg_path, cohort, raw_rows, teachers = sources(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < int(1.8*1024**3) + sum(900*m["frames"] for m in design["rows"].values()):
        raise OSError("Insufficient space for full factual reference bodies")
    results = {}
    with torch.inference_mode():
        model, norms, _ = load_model(cfg, device="cpu")
        tracks, identities = gather(design, raw_rows, cohort.parent, None, teachers)
        for k,r in tracks.items():
            n = design["rows"][k]["frames"]
            noise = cpu_noise(model.flow,max(8320,n),SEED)[:,:n].contiguous()
            arrays = forward(model,norms,r,noise,n)
            path = out/k/"full.npz"
            path.parent.mkdir()
            with path.open("xb") as f:
                np.savez_compressed(f,**arrays)
            with np.load(path,allow_pickle=False) as z:
                saved = {name:z[name] for name in z.files}
            raw = safety(saved["world"],saved["world"],saved["native"],saved["conditioning"])
            results[k] = {"arrays":{"path":str(path),"sha256":sha(path)},"inputs":identities[k],
                          "hashes":{name:sha_array(value) for name,value in saved.items()},
                          "noise_sha256":sha_array(noise.numpy()),"world_raw":raw}
            print(k,raw["status"],flush=True)
    write(out/"REPORT.json",{"scope":"Factual incumbent only; no candidate or development selection.",
          "device":"cpu","threads":torch.get_num_threads(),"torch_version":str(torch.__version__),
          "checkpoint":cfg["checkpoint"],"config_sha256":sha(cfg_path),"freeze_sha256":sha(args.freeze),
          "draw_seed":SEED,"procedure_sha256":sha(__file__),"rows":results})


def evaluate(args):
    design, cfg, cfg_path, full, raw_rows, expected_teachers = sources(args)
    pin(args.candidate, args.candidate_sha256)
    cand = read(args.candidate)
    for key in ("muq","cached_tracks","stereo_conditioning","body_fps","draw_seed","solver_steps","training_seed","noise_reference_frames","addons"):
        if cfg[key] != cand[key]:
            raise ValueError(f"Unexpected change in non-treatment config field: {key}")
    pin(cand["checkpoint"]["path"],cand["checkpoint"]["sha256"])
    refs = None
    if args.reference_report is not None:
        cache = read(args.reference_report)
        if (cache["device"]!=args.device or cache["threads"]!=torch.get_num_threads()
                or cache["torch_version"]!=str(torch.__version__) or cache["checkpoint"]!=cfg["checkpoint"]
                or cache["config_sha256"]!=sha(cfg_path)
                or cache["freeze_sha256"] not in {sha(args.freeze),design.get("previous_freeze_sha256")}
                or cache["draw_seed"]!=SEED or set(cache["rows"])!=set(raw_rows)):
            raise ValueError("Cached reference is not matched to this comparison")
        refs = cache["rows"]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Even if every control fails, quarantine can retain all native arrays
    # without using the protected free space on the data mount.
    worst_bytes = sum((2*r["frames"] + 10*r["n"])*900 for r in design["rows"].values())
    if shutil.disk_usage(out).free < int(1.8*1024**3) + worst_bytes:
        raise OSError("Insufficient space to preserve every raw body in the worst case")
    if design["schema"] != "lightsem.native-style-dev-freeze.v2":
        raise ValueError("The style intervention requires the complete 25 Hz input contract")
    readout = StyleReadout(design["style_readout"], "motion")
    with accelerator_lock() if args.device == "cuda" else nullcontext(), torch.inference_mode():
        models = {k:load_model(c, device=args.device)[:2] for k,c in zip(ROLES,(cfg,cand))}
        field = models["candidate"][0].flow.repertoire_field
        if field is None:
            raise ValueError("Candidate does not expose the trained repertoire field")
        records, identities = gather(design, raw_rows, full.parent, models["candidate"][0], expected_teachers)
        journal = out/"ROWS.jsonl"
        rows = {}
        with journal.open("x") as log, TemporaryDirectory(dir=args.scratch) as temp:
            for k in sorted(records):
                previous = refs[k] if refs is not None else None
                if previous and any(identities[k].get(key)!=v for key,v in previous["inputs"].items()):
                    raise ValueError(f"Reference music or motion inputs changed on {k}")
                if previous and k in design["repeat_ids"]:
                    n = design["rows"][k]["frames"]
                    base_model, base_norms = models["baseline"]
                    noise = cpu_noise(base_model.flow,max(8320,n),SEED)[:,:n].contiguous()
                    replay = forward(base_model,base_norms,records[k],noise,n)
                    if any(sha_array(a)!=previous["hashes"][name] for name,a in replay.items()):
                        raise ValueError(f"Current native implementation failed to replay the reference: {k}")
                row = assess_track(k, design["rows"], records, models, readout, out, Path(temp), k in design["repeat_ids"], previous)
                row["inputs"] = identities[k]
                rows[k] = row
                log.write(json.dumps(_json_value(row), allow_nan=False, separators=(",", ":"))+"\n")
                log.flush()
                os.fsync(log.fileno())
                print(f"{k}: both full bodies and matched interventions audited",flush=True)
    raw_safe = all(r["full"][role][gate]["status"]=="pass" for r in rows.values() for role in ROLES
                   for gate in ("raw_safety","first_1200_raw_safety"))
    controls_safe = all(arm["raw_safety"]["status"]=="pass" for r in rows.values()
                        for role in ROLES for arm in r["controls"][role].values())
    write(out/"REPORT.json", {"schema":"lightsem.native-style-dev.v1","freeze":str(args.freeze.resolve()),
         "freeze_sha256":sha(args.freeze),"baseline_config_sha256":sha(cfg_path),"candidate_config_sha256":sha(args.candidate),
         "candidate_checkpoint":cand["checkpoint"],"baseline_checkpoint":cfg["checkpoint"],
         "code_sha256":sha(__file__),"draw_seed":SEED,"classes":readout.classes.tolist(),"raw_safe_full_and_prefix":raw_safe,
         "reference_cache_sha256":sha(args.reference_report) if args.reference_report else None,
         "all_controls_raw_safe":controls_safe,"all_eligible_style":style_summary(rows,design["primary_ids"],readout.classes),
         "isolated_style_swap":swap_summary(rows,design["primary_ids"],readout.classes),
         "row_journal":{"path":str(journal),"sha256":sha(journal)},
         "rows":{k:{"group":r["group"],"truth":r["truth"],"eligible":r["eligible"],
                    "full":{role:{"arrays":r["full"][role]["arrays"],"safety":r["full"][role]["raw_safety"]["status"]}
                            for role in ROLES}} for k,r in rows.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--cohort", type=Path, default=FULL)
    p.add_argument("--actors", type=Path, default=ACTORS)
    p.add_argument("--readout", type=Path, default=READOUT)
    p.add_argument("--previous-freeze", type=Path)
    p.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("reference",help="Cache the CPU incumbent factual only; no candidate or classifier scoring")
    b.add_argument("--freeze",type=Path,required=True)
    b.add_argument("--out",type=Path,required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--freeze",type=Path, required=True)
    e.add_argument("--candidate",type=Path,required=True)
    e.add_argument("--candidate-sha256",required=True,help="Digest from TRAIN-only candidate lock")
    e.add_argument("--out",type=Path,required=True)
    e.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    e.add_argument("--scratch",type=Path,default=Path("/dev/shm"))
    e.add_argument("--reference-report",type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
    else:
        torch.set_num_threads(4)
        if args.command == "reference":
            reference(args)
        else:
            evaluate(args)


if __name__ == "__main__":
    main()
