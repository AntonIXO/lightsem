"""Align authenticated FineDance and masked Just Dance observations to measured beats."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


EXPERIMENTS = Path("/mnt/lightsem-data/experiments/lightsem")
SMPL = [15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
TARGET_NAMES = ("log_upper_speed", "log_lower_speed", "left_wrist_out_vel", "left_wrist_up_vel",
                "right_wrist_out_vel", "right_wrist_up_vel", "left_ankle_out_vel", "left_ankle_up_vel",
                "right_ankle_out_vel", "right_ankle_up_vel")
MUQ_REVISION = "0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
MUQ_WEIGHTS = "273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"
BEAT_WEIGHTS = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input hash mismatch: {path}")
    return Path(path)


def beat_grid(beats):
    b = np.asarray(beats, dtype=np.float64)
    if b.ndim != 1 or len(b) < 2 or not np.isfinite(b).all() or np.any(np.diff(b) <= 0):
        raise ValueError("At least two chronological measured beat events required")
    idx = np.repeat(np.arange(len(b) - 1, dtype=np.int32), 4)
    phase = np.tile(np.arange(4, dtype=np.int8), len(b) - 1)
    dt = (b[idx + 1] - b[idx]) / 4
    start = b[idx] + phase * dt
    end = b[idx] + (phase + 1) * dt
    return {"start": start, "end": end, "time": (start + end) / 2,
            "beat_index": idx, "bar_index": idx // 4, "phase": phase, "bar_phase": ((idx % 4) * 4 + phase).astype(np.int8)}


def mean_audio(time, values, start, end):
    t = np.asarray(time, np.float64)
    v = np.asarray(values).reshape(len(t), -1)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or not np.isfinite(v).all():
        raise ValueError("Audio requires finite features on an increasing clock")
    lo, hi = np.searchsorted(t, start), np.searchsorted(t, end)
    sums = np.concatenate((np.zeros((1, v.shape[1]), np.float64), v.cumsum(axis=0, dtype=np.float64)))
    out = (sums[hi] - sums[lo]) / np.maximum(hi - lo, 1)[:, None]
    empty = hi == lo
    if empty.any():
        mid = ((start + end) / 2)[empty]
        right = np.searchsorted(t, mid).clip(0, len(t)-1)
        left = (right - 1).clip(0)
        idx = np.where(np.abs(t[left] - mid) <= np.abs(t[right] - mid), left, right)
        out[empty] = v[idx]
    return out.astype(np.float32), empty


def bin_audio(base92, base_time, muq, muq_time, sources, mixture, timeline_time, start, end):
    physical = np.column_stack((np.asarray(sources).reshape(len(timeline_time), -1), mixture))
    parts = [mean_audio(clock, array, start, end) for clock, array in
             ((base_time, base92), (muq_time, muq), (timeline_time, physical))]
    if [a.shape[1] for a,_ in parts] != [92, 1024, 20]:
        raise ValueError("Expected native Base92 + MuQ1024 + 16 source and 4 mixture channels")
    return np.column_stack([a for a,_ in parts]), np.column_stack([e for _,e in parts])


def project_world(world):
    w = np.asarray(world)
    if w.ndim != 3 or w.shape[1:] != (22, 3):
        raise ValueError("Expected native world[T,22,3]")
    return w[:, SMPL, :2] - w[:, [1, 2], :2].mean(1, keepdims=True)


def integral_on_bins(time, values, start, end):
    """Integrate piecewise-constant edge data over exact overlaps with each interval."""
    dt = np.diff(time)
    table = np.concatenate((np.zeros_like(values[:1]), np.cumsum(values * dt[:, None], axis=0)))
    def at(query):
        q = np.clip(query, time[0], time[-1])
        i = (np.searchsorted(time, q, side="right") - 1).clip(0, len(dt)-1)
        return table[i] + (q - time[i])[:, None] * values[i]
    return at(end) - at(start)


def actor_targets(time, xy, observed, start, end):
    """Compute masked torso-local speed and signed distal velocities on a shared beat grid."""
    t = np.asarray(time, np.float64)
    xy = np.asarray(xy, np.float64)
    observed = np.asarray(observed, bool)
    if xy.shape != (len(t), 13, 2) or observed.shape != xy.shape[:2] or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected chronological COCO13 2D actor observations")
    observed = observed & np.isfinite(xy).all(-1)
    xy = np.where(observed[..., None], xy, 0.)
    anchors = observed[:, [1, 2, 7, 8]].all(1)
    shoulders = xy[:, 1] - xy[:, 2]
    vertical = (xy[:, 1] + xy[:, 2] - xy[:, 7] - xy[:, 8]) / 2
    torso = np.linalg.norm(vertical, axis=1)
    if not np.any(anchors & (torso > 1e-6)):
        raise ValueError("No observed nondegenerate torso")
    scale = np.median(torso[anchors & (torso > 1e-6)])
    width = np.linalg.norm(shoulders, axis=1)
    left = shoulders / np.maximum(width[:, None], 1e-12)
    orth = vertical - left * np.sum(left * vertical, axis=1, keepdims=True)
    height = np.linalg.norm(orth, axis=1)
    up = orth / np.maximum(height[:, None], 1e-12)
    frame = anchors & (width >= .2 * scale) & (height >= .2 * scale)
    # Ordered L/R wrist, L/R ankle, L/R elbow, L/R knee. Origin is the
    # ipsilateral shoulder for arms and hip for legs. No root drift contributes.
    ids = [5, 6, 11, 12, 3, 4, 9, 10]
    roots = [1, 2, 7, 8, 1, 2, 7, 8]
    displacement = (xy[:, ids] - xy[:, roots]) / scale
    outward_sign = np.array([1., -1.] * 4)
    q = np.stack((np.einsum("tjc,tc->tj", displacement, left) * outward_sign[None],
                  np.einsum("tjc,tc->tj", displacement, up)), -1)
    point_mask = frame[:, None] & observed[:, ids] & observed[:, roots]
    dt = np.diff(t)
    # A flip of an ambiguous 2D axis, dropped native samples, and missing
    # observations each break the measurement edge.
    consistent = ((left[1:]*left[:-1]).sum(-1) >= .5) & ((up[1:]*up[:-1]).sum(-1) >= .5)
    edge_mask = point_mask[1:] & point_mask[:-1] & consistent[:, None] & (dt[:, None] <= .05)
    vel = np.diff(q, axis=0) / dt[:, None, None]
    regions = ([0, 1, 4, 5], [2, 3, 6, 7])
    powers = [np.square(vel[:, reg]).sum(-1).mean(-1) for reg in regions]
    edge_values = np.column_stack((*powers, vel[:, :4].reshape(len(dt), 8)))
    masks = np.column_stack((*(edge_mask[:, reg].all(-1) for reg in regions), edge_mask[:, :4].repeat(2, 1)))
    duration = integral_on_bins(t, masks.astype(np.float64), start, end)
    total = integral_on_bins(t, np.where(masks, edge_values, 0.), start, end)
    coverage = (duration / (end - start)[:, None]).clip(0, 1)
    valid = coverage >= .70
    y = total / np.maximum(duration, 1e-12)
    y[:, :2] = np.log(np.maximum(1e-3, np.sqrt(np.maximum(y[:, :2], 0))))
    def position(query):
        i = (np.searchsorted(t, query, side="right") - 1).clip(0, len(dt)-1)
        weight = ((query - t[i]) / dt[i]).clip(0, 1)
        vals = q[i, :4] * (1-weight[:, None, None]) + q[i+1, :4] * weight[:, None, None]
        mm = edge_mask[i, :4].copy()
        at_lo = np.isclose(query, t[i], atol=1e-8, rtol=0)
        at_hi = np.isclose(query, t[i+1], atol=1e-8, rtol=0)
        mm[at_lo] = point_mask[i[at_lo], :4]
        mm[at_hi] = point_mask[i[at_hi]+1, :4]
        mm &= ((query >= t[0]) & (query <= t[-1]))[:, None]
        return np.where(mm[...,None], vals, 0.).astype(np.float32), np.repeat(mm[..., None], 2, axis=2)
    qs, ms = position(start); qe, me = position(end)
    return {"target": np.where(valid, y, 0.).astype(np.float32), "valid": valid,
            "coverage": coverage.astype(np.float32), "position_start": qs, "position_end": qe,
            "position_start_valid": ms, "position_end_valid": me, "position_valid": ms & me}


def verify_timeline(path, meta, wav_hash):
    m = meta["metadata"]
    muq = m["muq"]
    model = muq["model_receipt"]
    if (meta["npz_sha256"] != sha(path) or m["input_sha256"] != wav_hash or m["intervention"] is not None
        or m["base92"]["original_waveform_sha256"] != wav_hash or muq["layer"] != 9
        or model["revision"] != MUQ_REVISION or model["artifacts"]["model.safetensors"]["sha256"] != MUQ_WEIGHTS
        or m["beat_this"]["checkpoint_sha256"] != BEAT_WEIGHTS):
        raise ValueError(f"Wrong audio features for {path}")


def build_row(row, out):
    bpath = checked(row["base"], row["base_sha256"])
    ppath = checked(row["pose"], row["pose_sha256"])
    tl = checked(row["timeline"], row["timeline_sha256"])
    meta = read_json(tl.with_suffix(".json"))
    verify_timeline(tl, meta, row["wav_sha256"])
    bmeta_sha = None
    with np.load(bpath) as base, np.load(ppath) as pose, np.load(tl) as music:
        if row["domain"] == "fd":
            xy = project_world(pose["joints"])
            obs = np.isfinite(xy).all(-1)
            clock = np.arange(len(xy), dtype=np.float64) / 30
            base92, bt = base["x"], clock
        else:
            xy, obs, clock = pose["pose"], pose["mask"], pose["time"]
            base92, bt = base["x30"], base["time30"]
            bmeta_path = bpath.with_suffix(".json")
            bmeta_sha = sha(bmeta_path)
            bmeta = read_json(bmeta_path)
            if (bmeta["analyzed_waveform_sha256"] != meta["metadata"]["analyzed_waveform_sha256"]
                or bmeta["npz_sha256"] != row["base_sha256"] or bmeta["input_sha256"] != row["wav_sha256"]):
                raise ValueError(f"Unmatched Base92/MuQ for {row['key']}")
            if not np.allclose(bt, clock, rtol=0, atol=1e-5):
                raise ValueError(f"Unpaired audio/pose clocks for {row['key']}")
        if len(base92) != len(clock):
            raise ValueError("Base and pose clocks differ")
        beats, downbeats = music["beats"], music["downbeats"]
        grid = beat_grid(beats)
        audio, fallback = bin_audio(base92, bt, music["muq"], music["muq_time"], music["sources"],
                                    music["mixture"], music["time"], grid["start"], grid["end"])
    motion = actor_targets(clock, xy, obs, grid["start"], grid["end"])
    path = out / row["domain"] / f"{row['key']}.npz"
    # Retain original mean precision on disk; source MuQ themselves were stored
    # as float16 upstream. All other derived floating arrays retain float32/64.
    with path.open("xb") as handle:
        np.savez_compressed(handle, **grid, audio=audio, audio_nearest_fallback=fallback,
                            beats=beats, downbeats=downbeats, **motion, target_names=np.array(TARGET_NAMES))
    return {**row, "timeline_metadata_sha256":sha(tl.with_suffix(".json")), "base_metadata_sha256":bmeta_sha,
            "path":str(path.resolve()), "sha256":sha(path), "bins":len(audio), "beats":len(beats),
            "valid_target_bins":motion["valid"].sum(0).tolist(), "fallback_bins":fallback.sum(0).tolist()}


def normalized_title(x):
    return "".join(re.findall(r"[^\W_]+", str(x).casefold()))


def discover():
    fd = EXPERIMENTS / "dynamic_dance_20261005_v1"
    jd = EXPERIMENTS / "native_dynamics_full_20261007"
    package = EXPERIMENTS / "native_admission_package_20261007_v2"
    paths = {"fd":fd/"learning/cache/manifest.json","jd":jd/"data/MANIFEST.json",
             "jd_features":jd/"features/COMPLETE_FULL_20261007_REUSE6.json",
             "identities":package/"RECORDING_IDENTITY.json","allowed":package/"max_masked_window_train_manifest.json",
             "protected":package/"protected_val_test_manifest.json"}
    data = {k:read_json(v) for k,v in paths.items()}
    frows = [r for r in data["fd"]["entries"] if r["partition"] in ("train","val") and r["audio_eligible"] and not r["excluded"]]
    protected = {r["canonical_id"] for r in data["protected"]["entries"]}
    allowed = {(r["recording_id"], r["coach_index"]) for r in data["allowed"]["entries"]}
    feature = {r["key"]:r for r in data["jd_features"]["entries"]}
    identity = {r["recording_id"]:r for r in data["identities"]["rows"]}
    fdtitles = {normalized_title(r["label"]["name"]) for r in frows}
    fdwaves = {r["wav_sha256"] for r in frows}
    banned = {}
    for raw in data["identities"]["rows"]:
        title = normalized_title(raw["title_normalized"])
        if raw["cross_corpus_links"] or title in fdtitles:
            banned[raw["canonical_id"]] = "canonical cross-corpus link or same normalized FineDance title"
        if "cureforme" in title or "shpongle" in title:
            banned[raw["canonical_id"]] = "showcase composition"
    for r in data["jd"]["entries"]:
        if r["wav_sha256"] in fdwaves:
            banned[identity[r["key"]]["canonical_id"]] = "identical FineDance waveform"
    result = []
    for row in frows:
        k=row["key"]; timeline = fd/"features/timelines"/(k+".npz")
        if any(s in normalized_title(row["label"]["name"]) for s in ("cureforme","shpongle")):
            raise ValueError("Showcase contamination in FineDance source")
        result.append({"domain":"fd","key":k,"group":row["canonical_id"],"partition":row["partition"],
                       "pose":row["path"],"pose_sha256":row["sha256"],"base":row["audio_path"],"base_sha256":row["audio_sha256"],
                       "timeline":str(timeline),"timeline_sha256":row["inputs"][str(timeline)],"wav_sha256":row["wav_sha256"]})
    for row in data["jd"]["entries"]:
        k=row["key"]; ident=identity[k]; group=ident["canonical_id"]; split=row["partition"]
        if ident["identity_status"] != "verified" or group in banned:
            continue
        if split == "train" and (group in protected or (k,row["coach_index"]) not in allowed):
            continue
        if split == "val" and group not in protected:
            raise ValueError("Unexpected unprotected Just Dance validation group")
        if split not in ("train","val"):
            continue
        f = feature[k]
        result.append({"domain":"jd","key":k,"group":group,"partition":split,"coach_index":row["coach_index"],
                       "pose":row["pose_cache"],"pose_sha256":row["pose_cache_sha256"],"base":f["base92_path"],
                       "base_sha256":f["base92_sha256"],"timeline":f["timeline_path"],"timeline_sha256":f["timeline_sha256"],
                       "wav_sha256":row["wav_sha256"]})
    by_split = {s:{r["group"] for r in result if r["partition"] == s} for s in ("train", "val")}
    if by_split["train"] & by_split["val"]:
        raise ValueError("Canonical group crosses partitions")
    return result, {k:{"path":str(v),"sha256":sha(v)} for k,v in paths.items()}, banned


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for domain in ("fd","jd"):
        (args.out/domain).mkdir()
    source, pins, excluded = discover()
    rows = [build_row(r,args.out) for r in source]
    group_count = {f"{d}_{s}":len({r["group"] for r in rows if r["domain"] == d and r["partition"] == s})
                   for d in ("fd","jd") for s in ("train","val")}
    report = {"schema":"native.measured-beat-actor.v1","code_sha256":sha(__file__),"inputs":pins,"entries":rows,
              "group_counts":group_count,"record_counts":dict(Counter(r["domain"]+"_"+r["partition"] for r in rows)),
              "canonical_jd_quarantine":excluded,"test_access":False,"target_names":TARGET_NAMES,
              "audio_layout":"[raw Base92, raw MuQ L9, source[4,4] flattened row-major, mixture[4]]; float32 means of native samples in [start,end); midpoint nearest fallback flagged per stream",
              "beat_grid":"Four equal quarters of every measured adjacent BeatThis event interval. Chronological bars start at first measured beat and group every four beats. True detector downbeats are retained separately.",
              "target_geometry":"Frontal native XY for FineDance; annotated 13-point hip-centered, Y-up camera projection for Just Dance. Recording-median shoulder-to-hip length is one unit. Left axis points right shoulder to left shoulder; up is pelvis-to-shoulders orthogonal to left. Right limb outward flips left axis. Wrist/elbow positions relative to own shoulder; ankle/knee relative to own hip.",
              "target_clock":"Duration-weighted 30 Hz contiguous edge derivatives in changing torso coordinates, valid on both adjacent endpoints incl anchors. Require shoulder width and projected torso height >=0.20 fixed torso units, aligned consecutive axes with dot>=0.5 and edge duration <=50 ms. Regional upper=both elbows+wrists, lower=both knees+ankles, require all assigned edges; log(max(0.001,regional RMS speed)). Each target mask independently needs >=70% bin duration covered. Missing values zero only when mask false; no bridging. Endpoint positions linearly interpolate only a valid bracketing edge or exact valid sample.",
              "qualification":"Multi-corpus observation data for new head fitting and group-heldout validation. Historical native backbone exposure includes prior FineDance/Just Dance partitions."}
    manifest = args.out / "MANIFEST.json"
    with manifest.open("x") as handle:
        json.dump(report,handle,indent=2,allow_nan=False);handle.write("\n")
    print(json.dumps({"groups":group_count,"records":len(rows),"manifest_sha256":sha(manifest)}))


if __name__ == "__main__":
    main()
