"""Audit two saved native generations on equal clocks, with a tempo-matched donor for each."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import write_json
from lightsem.eval.music_motion import synchrony_report
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from scripts.evaluation.audit_cross_song_flow_noise import read_inputs
from scripts.evaluation.audit_music_motion import _jsonable, build_report

DATA = Path("/mnt/lightsem-data/experiments/lightsem")
SONGS = ("shpongle", "cure_for_me")
FRAMES = 6048  # The actual historical cross-song comparison interval at 30 Hz.


def crop_audio(source, n):
    return {"time": source["time"][:n], "onset": source["onset"][:n],
            "beats": source["beats"][source["beats"] < n / 30], "beats_per_bar": 4}


def donor_audio(own, rows):
    bpm = 60 / np.median(np.diff(own["beats"]))
    eligible = [r for r in rows if r["partition"] == "train" and not r["excluded"]
                and r["audio_eligible"] and r["audio_duration_s"] >= 60 and r.get("tempo_bpm")]
    row = min(eligible, key=lambda r: (abs(np.log(r["tempo_bpm"] / bpm)), r["key"]))
    folder = DATA / "dynamic_dance_20261005_v1/features/timelines"
    path = folder / (row["key"] + ".npz")
    timeline = MusicTimeline.load(path)
    if timeline.metadata["input_sha256"] != row["wav_sha256"] or sha(row["wav_path"]) != row["wav_sha256"]:
        raise ValueError("Tempo-matched donor waveform differs from its timeline")
    audio = checked_asset({"path": row["audio_path"], "sha256": row["audio_sha256"]})
    with np.load(audio) as z:
        onset = z["x"][:, 77]
    if min(len(timeline.time), len(onset)) < 1800:
        raise ValueError("Selected donor has less than 60 seconds on the native clock")
    clock = np.arange(len(onset)) / 30
    if not np.allclose(timeline.time[:1800], clock[:1800], atol=.001, rtol=0):
        raise ValueError("Donor Base92 and timeline clocks differ")
    bpm_actual = 60 / np.median(np.diff(timeline.beats))
    if abs(bpm_actual / bpm - 1) > .03:
        raise ValueError("Frozen donor differs in median tempo by more than 3%")
    return {"time": clock, "onset": onset, "beats": timeline.beats}, {
        "key": row["key"], "track": row["label"]["name"], "sha256": row["wav_sha256"],
        "timeline_sha256": sha(path), "base92_sha256": sha(audio), "median_bpm": bpm_actual,
        "target_median_bpm": bpm}


def evidence(world, audio):
    s = synchrony_report(world, audio, n_null=50, seed=7001)
    return {"BAS": s["beat_alignment"]["bas"], "beat_bins": s["beat_bins"]["audio_motion_rank_correlation"],
            "bar_rank": s["bar_structure"]["rank_correlation_mean"],
            "bar_cosine": s["bar_structure"]["cosine_mean"],
            "phrase_recurrence": s["phrase_structure"]["recurrence_correlation"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--showcase", type=Path, required=True)
    p.add_argument("--arm", choices=("baseline", "candidate"), required=True)
    p.add_argument("--candidate-config", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config, cfg_path = load_config()
    if args.arm == "candidate":
        if args.candidate_config is None:
            raise ValueError("Candidate checkpoint configuration is required")
        config = {**config, "checkpoint": json.loads(args.candidate_config.read_text())["checkpoint"]}
    model, _, ident = load_model(config, device="cpu")
    state = torch.load(checked_asset(config["checkpoint"]), weights_only=False, map_location="cpu")
    donor_manifest = DATA / "dynamic_dance_20261005_v1/learning/cache/manifest.json"
    donors = json.loads(donor_manifest.read_text())["entries"]
    pairs = {}
    controls = {}
    for song in SONGS:
        gen = args.showcase / song / args.arm / "GENERATION.json"
        rec = json.loads(gen.read_text())
        if rec["checkpoint"]["sha256"] != ident["sha256"] or rec["raw_safety_gate"]["status"] != "pass":
            raise ValueError(f"Missing raw-safe generation for {song}")
        source_body = checked_asset({"path": rec["body"], "sha256": rec["body_sha256"]})
        with np.load(source_body) as z:
            if len(z["world"]) < FRAMES or not np.allclose(z["time"][:FRAMES], np.arange(FRAMES)/30):
                raise ValueError("Body does not cover the common clock at 30 Hz")
            world = z["world"][:FRAMES]
        native_src = DATA / f"native_full_native_repair_20261018_v2/paired_audit/full_native/{song}.json"
        binding = json.loads(native_src.read_text())
        pos, kw = read_inputs(binding, state, config)
        with torch.inference_mode():
            _, plan = model.condition(*pos, **kw)
        latent = plan["conditioning"][0, : (FRAMES + 14)//15].numpy()
        body_p, latent_p, audio_p = (out / f"{song}_{k}.npz" for k in ("body", "planner", "audio"))
        np.savez_compressed(body_p, body=world)
        np.savez_compressed(latent_p, latent=latent)
        own_path = DATA / f"paper_causal_audit_20261027_v1/audio_metrics/{song}.npz"
        with np.load(own_path) as z:
            own = {k:z[k] for k in ("time","onset","beats")}
        np.savez_compressed(audio_p, **crop_audio(own, FRAMES))
        pairs[song] = {"body": str(body_p), "latent": str(latent_p), "audio": str(audio_p),
                       "generation_sha256": sha(gen), "source_body_sha256": sha(source_body),
                       "source_audio_arrays_sha256": sha(own_path), "conditioning_source_sha256": sha(native_src),
                       "body_sha256": sha(body_p), "latent_sha256": sha(latent_p), "audio_sha256": sha(audio_p)}
        donor, row = donor_audio(own, donors)
        controls[song] = {"donor": row, "own": evidence(world[:1800], crop_audio(own, 1800)),
                          "wrong": evidence(world[:1800], crop_audio(donor, 1800))}
    manifest = {"schema": "lightsem.music_motion.manifest.v1", "pairs": pairs, "fps": 30, "n_null": 100,
                "seed": 7001, "common_frames": FRAMES, "tempo_donor_frames": 1800,
                "base_config_sha256": sha(cfg_path), "checkpoint": ident, "donor_manifest_sha256": sha(donor_manifest),
                "latent_scope": "Full-song native planner conditioning, cropped to the first 201.6s"}
    manifest_path = out / "MANIFEST.json"
    write_json(manifest_path, manifest)
    result = build_report(manifest_path)
    result["same_bpm_controls"] = controls
    result["code_sha256"] = sha(__file__)
    write_json(out / "REPORT.json", _jsonable(result))
    print(result["classification"]["status"], flush=True)


if __name__ == "__main__":
    main()
