"""Cross each own-song audio with two offsets in the same native flow draw."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import write_json
from lightsem.eval.causal_attribution import paired_raw_safety_gate
from lightsem.eval.training_health import motion_metrics
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise, setup
from lightsem.experiments.native_repair.assessment import raw_metrics
from scripts.motion.audit_native_pairing import array_sha, canonical_inputs


def read_inputs(receipt, state, config):
    binding = receipt["inputs"]
    stereo_binding = binding["stereo_conditioning"]
    if binding["audio_sha256"] != stereo_binding["audio_sha256"]:
        raise ValueError("Different waveform identities for native and stereo features")
    for record, keys in ((binding, ("timeline", "base92")), (stereo_binding, ("manifest", "context"))):
        for key in keys:
            if sha(record[key]) != record[key + "_sha256"]:
                raise ValueError(f"Source changed: {record[key]}")
    timeline = MusicTimeline.load(binding["timeline"])
    with np.load(binding["base92"]) as z:
        base = z["x30"]
    with np.load(stereo_binding["context"]) as z:
        stereo = np.stack([np.interp(timeline.time, z["time30"], col) for col in z["fused30"].T], 1)
    args, kwargs = canonical_inputs(timeline, base, stereo.astype(np.float32), state, config, "cpu")
    for tensor, name in ((args[0], "fine"), (args[1], "coarse"), (kwargs["stereo_context"], "stereo")):
        if array_sha(tensor) != binding["normalized_" + name + "_sha256"]:
            raise ValueError(f"Normalized {name} no longer matches original generation")
    return args, kwargs


def velocity(world):
    relative = world[60:-60, 1:].astype(np.float64) - world[60:-60, :1]
    return np.diff(relative, axis=0) * 30


def compare(left, right):
    a, b = velocity(left), velocity(right)
    diff = float(np.sqrt(np.mean((a - b) ** 2)))
    a -= a.mean(0)
    b -= b.mean(0)
    return {"velocity_cosine": float(np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
            "velocity_rms_difference_m_s_per_coordinate": diff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-source", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, help="Use the candidate weights with the same reference inputs")
    parser.add_argument("--reference-run", type=Path, help="Raw factual bodies from the baseline audit")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=False)
    setup()
    config, config_path = load_config()
    if opts.candidate_config:
        if not opts.reference_run:
            raise ValueError("A candidate must be compared to reference bodies on the same clock")
        candidate = json.loads(opts.candidate_config.read_text())
        if candidate["status"] not in {"research_candidate", "diagnostic_only"}:
            raise ValueError("Expected an experimental checkpoint")
        config = {**config, "checkpoint": candidate["checkpoint"]}
    model, _, identity = load_model(config, "cpu")
    state = torch.load(checked_asset(config["checkpoint"]), weights_only=False, map_location="cpu")
    full_noise = cpu_noise(model.flow, config["noise_reference_frames"], config["draw_seed"])
    songs = ("shpongle", "cure_for_me")
    offsets = (0, 900)
    length = 1800
    worlds = {}
    report = {"schema": "lightsem.crossed_flow_noise.v1", "training_seed": identity["training_seed"],
              "draw_seed": config["draw_seed"], "checkpoint": identity, "config_sha256": sha(config_path),
              "noise_sha256": array_sha(full_noise), "noise_offsets": offsets, "source": {},
              "input_frames": length, "comparison_frames": [60, length-60], "bodies": {}}
    if opts.candidate_config:
        report["candidate_config_sha256"] = sha(opts.candidate_config)
        report["reference_report_sha256"] = sha(opts.reference_run / "REPORT.json")
        previous = json.loads((opts.reference_run / "REPORT.json").read_text())
    with torch.inference_mode():
        for song in songs:
            src = opts.paired_source / f"{song}.json"
            rec = json.loads(src.read_text())
            args, kwargs = read_inputs(rec, state, config)
            if array_sha(full_noise[:, :args[0].shape[1]]) != rec["noise_sha256"]:
                raise ValueError("Draw differs from original generation")
            fine, coarse, valid, clock = args
            valid[:, length // 15:] = False
            coarse[:, length // 15:] = 0
            kwargs["coarse_stereo"][:, length // 15:] = 0
            kwargs["stereo_context"] = kwargs["stereo_context"][:, :length]
            report["source"][song] = {"path": str(src.resolve()), "sha256": sha(src),
                                      "audio_sha256": rec["inputs"]["audio_sha256"]}
            if getattr(model, "section_effort_prior", None) is not None:
                from lightsem.dance.pipeline import prepare_native_section_effort
                source = rec["inputs"]
                timeline = MusicTimeline.load(source["timeline"])
                with np.load(source["base92"]) as z:
                    audio = z["x30"].astype(np.float32)
                control, control_info = prepare_native_section_effort(
                    model, timeline, audio, base_waveform_sha256=source["audio_sha256"])
                kwargs["effort_control"] = control[:, :length]
                report["source"][song]["effort"] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in control_info.items()}
            if getattr(model.config, "repertoire_field", False):
                from lightsem.dance.pipeline import prepare_native_repertoire
                source = rec["inputs"]
                timeline = MusicTimeline.load(source["timeline"])
                control, binding = prepare_native_repertoire(model, timeline, base_waveform_sha256=source["audio_sha256"])
                kwargs["repertoire_control"] = control
                report["source"][song]["repertoire"] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in binding.items()}
            for offset in offsets:
                noise = full_noise[:, offset:offset + length].contiguous()
                native, _ = model.generate(fine[:, :length], coarse, valid, clock[:, :length], noise, **kwargs)
                world = joints_from_features(native)[0].numpy()
                name = f"{song}_offset{offset}"
                path = opts.out / f"{name}.npz"
                np.savez_compressed(path, time=np.arange(length) / 30, world=world, native=native[0].numpy())
                with np.load(path, allow_pickle=False) as saved:
                    world = saved["world"]
                worlds[song, offset] = world
                factual = worlds[song, 0]
                metrics = motion_metrics(world)
                report["bodies"][name] = {
                    "path": str(path.resolve()), "sha256": sha(path), "noise_sha256": array_sha(noise),
                    "raw": raw_metrics(world, factual), "inactive": metrics["inactive_frame_fraction"],
                    "exact_duplicate_joint_tracks": 22 - len(np.unique(world.transpose(1, 0, 2), axis=0)),
                    "paired_gate": paired_raw_safety_gate(metrics, motion_metrics(factual))}
                if opts.candidate_config:
                    ref_path = checked_asset(previous["bodies"][name])
                    with np.load(ref_path) as ref:
                        reference_body = ref["world"]
                    report["bodies"][name]["against_reference"] = {
                        "raw_gate": paired_raw_safety_gate(metrics, motion_metrics(reference_body)),
                        "velocity_change": compare(reference_body, world)}
                print(name, flush=True)
    pairs = {f"{i}_{j}": compare(worlds[songs[0], i], worlds[songs[1], j]) for i in offsets for j in offsets}
    report["cross_song"] = pairs
    report["within_song_noise_effect"] = {song: compare(worlds[song, 0], worlds[song, 900]) for song in songs}
    matched = [pairs[f"{i}_{i}"]["velocity_cosine"] for i in offsets]
    crossed = [pairs[f"{i}_{j}"]["velocity_cosine"] for i, j in ((0, 900), (900, 0))]
    report["matched_minus_crossed_cosine"] = float(np.mean(matched) - np.mean(crossed))
    report["gates"] = {"drop": report["matched_minus_crossed_cosine"] >= .3,
                       "replicate": min(matched) > max(crossed) and all(
                            row["paired_gate"]["status"] == "pass" for row in report["bodies"].values())}
    report["implementation_sha256"] = sha(__file__)
    write_json(opts.out / "REPORT.json", report)


if __name__ == "__main__":
    main()
