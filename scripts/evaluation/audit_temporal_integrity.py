"""Audit audio → 30/40 Hz body → intent → decoded DMX on sealed song-only runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lightsem.conductor.body_transfer import decode
from lightsem.conductor.body_transfer_v2 import make_outputs
from lightsem.dance.baseline import checked_asset, load_config, sha, validate_music
from lightsem.dance.lighting import _resample_body_full_interval, prepare_colors
from lightsem.dance.pipeline import load_stereo_context, validate_base92_clock
from lightsem.dance.raw_safety import raw_gate
from lightsem.eval.music_motion import latent_metrics
from lightsem.eval.temporal_integrity import (
    body_speed, check_matcher, match, novelty, peaks, rates, rms_by_time, score,
    summarize, within,
)
from lightsem.eval.training_health import collapse_metrics, motion_metrics, stream_metrics
from lightsem.experiments.beat_conditioned.beat_conditioned_render import _angles
from lightsem.experiments.dynamic_dance.contracts import DanceResult, MusicTimeline
from lightsem.experiments.dynamic_dance_combo.brightness import load_verified_loudness
from lightsem.experiments.dynamic_dance_combo.campaign import compile_world


REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "docs/research/2026-12-03-temporal-integrity/PROTOCOL.md"
DELAY_PROTOCOL = PROTOCOL.with_name("FEATURE_DELAY.md")
SONGS = ("shpongle", "cure-for-me", "good-mistake")
TOLERANCE = {"onset": .125, "beat": .1, "downbeat": .15, "section": 1.}
CORE_WINDOWS = ((30., 42.), (90., 102.), (150., 162.))


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def arrays(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def verify(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return digest


def inputs(root, song):
    run = root / "smoke_media" / f"{song}_run"
    gen, light = (read(run / f"{kind}.json") for kind in ("GENERATION", "LIGHTING"))
    delivery = read(root / "demos" / f"{song}-full.json")
    config_path = Path(gen["baseline_config"])
    config, _ = load_config(config_path)
    checkpoint = checked_asset(config["checkpoint"])
    audio = Path(delivery["source_wav"])
    binding = gen["audio"]
    timeline_path = Path(binding["timeline"])
    raw_path, ref_path = run / "source/body.npz", run / "reference/body.npz"
    lights_path, patch_path = run / "lights.npz", run / "patch.json"
    provenance = {
        "config": verify(config_path, gen["baseline_config_sha256"]),
        "checkpoint": verify(checkpoint, gen["checkpoint"]["sha256"]),
        "audio": verify(audio, binding["audio_sha256"]),
        "timeline": verify(timeline_path, binding["timeline_sha256"]),
        "base92": verify(Path(binding["base92"]), binding["base92_sha256"]),
        "stereo": verify(Path(binding["stereo_conditioning"]["context"]), binding["stereo_conditioning"]["context_sha256"]),
        "raw": verify(raw_path, gen["source_body_sha256"]),
        "reference": verify(ref_path, gen["raw_safety"]["reference"]["sha256"]),
        "lighting_body": verify(run / "body.npz", light["body_sha256"]),
        "lights": verify(lights_path, light["lights_sha256"]),
        "patch": verify(patch_path, light["patch_sha256"]),
        "generation_receipt": verify(run / "GENERATION.json", delivery["generation_sha256"]),
        "lighting_receipt": verify(run / "LIGHTING.json", delivery["lighting_sha256"]),
        "plan": sha(run / "plan.npz"),
    }
    if (config["motion_generator"] != "song_only" or gen["d4max"] or gen["d6"] or
            light["ssl_light"] is not None or light["fixture_motion_limits"] or
            gen["raw_safety"]["status"] != "pass" or
            delivery["waveform_sha256"] != provenance["audio"] or
            delivery["dmx_sha256"] != provenance["lights"] or
            provenance["raw"] != provenance["lighting_body"]):
        raise ValueError(f"{song}: sealed recipe or admission mismatch")
    raw, reference = DanceResult.load(raw_path), DanceResult.load(ref_path)
    if (not raw.metadata["deterministic_audio_only"] or raw.metadata["noise_sha256"] is not None or
            not np.array_equal(raw.time, reference.time)):
        raise ValueError(f"{song}: expected RNG-free motion on paired clock")
    safety = raw_gate(raw.world, reference.world, check_peaks=True)
    if safety["status"] != "pass":
        raise ValueError(f"{song}: raw safety recheck failed")
    music = MusicTimeline.load(timeline_path)
    validate_music(music, audio, config)
    if not np.array_equal(raw.time, music.time):
        raise ValueError(f"{song}: mismatched audio/body clocks")
    base = arrays(Path(binding["base92"]), "x30", "time30")
    validate_base92_clock(base["x30"], base["time30"], music.time)
    stereo, stereo_binding = load_stereo_context(
        audio, music, config, automatic_manifest=binding["stereo_conditioning"].get("manifest"))
    if stereo_binding["context_sha256"] != provenance["stereo"]:
        raise ValueError(f"{song}: stereo source binding changed")
    levels, _ = load_verified_loudness(light["loudness"]["receipt"], audio)
    left, right, _, color = prepare_colors(audio, run, config, color_path=light["color"]["path"])
    provenance["p2"] = verify(Path(color["path"]), light["color"]["sha256"])
    saved = arrays(lights_path, "time", "body", "universes", "targets", "fixture_rgb_experiment")
    patch = read(patch_path)
    if not np.array_equal(saved["time"], np.arange(len(saved["time"])) / 40):
        raise ValueError(f"{song}: unexpected lighting timebase")
    resampled = _resample_body_full_interval(raw.world, raw.time, saved["time"])
    if not np.array_equal(saved["body"], resampled):
        raise ValueError(f"{song}: sealed body resampling changed")
    return {
        "run": run, "raw": raw, "reference": reference, "safety": safety, "music": music,
        "config": config, "checkpoint": checkpoint,
        "base92": base["x30"], "stereo": stereo, "left": left, "right": right, "levels": levels,
        "provenance": provenance, "saved": saved, "patch": patch,
    }


def emit(data, world40, counts=None, *, use_saved_rgb=False):
    cfg = data["config"]["lighting"]
    outputs = make_outputs(**(cfg["counts"] if counts is None else counts))
    saved = data["saved"]
    rgb = saved["fixture_rgb_experiment"] if use_saved_rgb else None
    dmx, patch, intent, _, _ = compile_world(world40, saved["time"], outputs,
                                             data["left"], data["right"], data["levels"],
                                             cfg["transfer"], mapper_id=cfg["mapper"], fixture_rgb=rgb)
    return dmx, patch, intent


def angular_traces(time, patch, targets, controls):
    moving = np.array([fixture["kind"] != "bulb" for fixture in patch])
    fixtures = [fixture for fixture, capable in zip(patch, moving) if capable]
    offsets = targets[:, moving] - np.array([f["position"] for f in fixtures])
    desired = np.stack(_angles(offsets), axis=-1)
    actual = controls["angles_deg"][:, moving]
    ranges = np.array([[f["pan_range_deg"], f["tilt_range_deg"]] for f in fixtures])
    encoded = np.clip(np.rint((.5 + desired / ranges) * 65535), 0, 65535)
    reconstructed = (encoded / 65535 - .5) * ranges
    delta = actual - desired
    execution = {
        "moving_fixtures": len(fixtures),
        "same_frame_fraction": float(np.mean(actual == reconstructed)),
        "clipped_angle_sample_count": int(np.count_nonzero(np.abs(desired) > ranges / 2)),
        "max_absolute_angle_error_deg": float(np.max(np.abs(delta))),
        "max_angular_speed_deg_s": float(rates(time, actual)[1].max()),
        "distinct_motor_streams": len({np.ascontiguousarray(actual[:, i]).tobytes() for i in range(len(fixtures))}),
    }
    mt, requested_rates = rates(time, desired)
    _, decoded_rates = rates(time, actual)
    return (mt, rms_by_time(requested_rates)), (mt, rms_by_time(decoded_rates)), decoded_rates, execution


def stage_peaks(trace, bounds, section=False):
    transformed = novelty(*trace) if section else trace
    return peaks(*transformed, bounds, 4. if section else .18)


def timeline_events(music, bounds):
    starts = np.array([sec["start"] for sec in music.sections[1:]], dtype=float)
    refs = dict(onset=peaks(music.time, music.mixture[:, 1], bounds, .18),
                beat=music.beats, downbeat=music.downbeats, section=starts)
    return {name: values[within(values, bounds)] for name, values in refs.items()}


def alignment(refs, traces, bounds, song, writer, peak_writer):
    results, seams = {}, {}
    stage_names = ("body30", "body40", "intent", "decoded")
    for kind, labels in refs.items():
        tolerance = TOLERANCE[kind]
        section = kind == "section"
        edges = np.array(bounds) if section else np.r_[bounds[0], refs["section"], bounds[1]]
        event_times = {name: stage_peaks(trace, bounds, section) for name, trace in traces.items()}
        if not section:
            event_times["beat_trigger"] = refs["beat"]
        metrics, direct = {}, {}
        for name, observed in event_times.items():
            peak_writer.writerows((song, kind, name, index, ts) for index, ts in enumerate(observed))
            summary, pairs = score(labels, observed, tolerance, edges)
            metrics[name] = summary
            direct[name] = dict(pairs.tolist())
        seam_pairs, seam_metrics = {}, {}
        for a, b, collar in zip(stage_names, stage_names[1:], (.075, .125, .025)):
            ta, tb = event_times[a], event_times[b]
            pairs = match(ta, tb, tolerance if section else collar)
            seam_metrics[f"{a}_to_{b}"] = summarize(ta, tb, pairs)
            seam_pairs[b] = dict(pairs.tolist())

        complete = 0
        for index, timestamp in enumerate(labels):
            row = {"song": song, "event_class": kind, "event_id": index, "music_s": timestamp}
            for name in event_times:
                j = direct[name].get(index)
                t = event_times[name][j] if j is not None else None
                row[f"{name}_s"] = t
                row[f"{name}_lag_ms"] = 1000 * (t - timestamp) if t is not None else None
            previous = timestamp
            j = direct["body30"].get(index)
            for name in stage_names:
                if name != "body30":
                    j = seam_pairs[name].get(j)
                t = event_times[name][j] if j is not None else None
                row[f"chain_{name}_s"] = t
                row[f"chain_{name}_step_ms"] = 1000 * (t - previous) if t is not None else None
                previous = t
            complete += int(j is not None)
            writer.writerow(row)
        metrics["complete_motion_chains"] = complete
        results[kind] = metrics
        seams[kind] = seam_metrics
    return results, seams


def fixture_sync(refs, time, fixture_rates, bounds):
    result = {}
    for kind, labels in refs.items():
        per_event = [[] for _ in labels]
        for rate in fixture_rates.T:
            times = stage_peaks((time, rate), bounds, kind == "section")
            for i, j in match(labels, times, TOLERANCE[kind]):
                per_event[i].append(times[j])
        spans = [1000 * np.ptp(row) for row in per_event if len(row) >= 2]
        result[kind] = {
            "mean_matched_motor_fraction": float(np.mean([len(row) / fixture_rates.shape[1] for row in per_event]))
            if per_event else None,
            "events_with_two_or_more_motors": len(spans),
            "interfixture_span_p90_ms": float(np.quantile(spans, .9)) if spans else None,
        }
    return result


def audit_song(data, song, writer, peak_writer):
    saved = data["saved"]
    time, world40, patch = saved["time"], saved["body"], data["patch"]
    bounds = (2., float(time[-1] - 2))
    raw, reference = data["raw"], data["reference"]
    refs = timeline_events(data["music"], bounds)
    controls = decode(saved["universes"], patch)
    intent, decoded, fixture_rates, execution = angular_traces(time, patch, saved["targets"], controls)
    replay, replay_patch, _ = emit(data, world40, use_saved_rgb=True)
    if not np.array_equal(replay, saved["universes"]) or replay_patch != patch:
        raise ValueError(f"{song}: mapper reproduction changed sealed DMX")
    candidate_events = stage_peaks(decoded, bounds)
    cross_checks = {"sealed_dmx_exact_replay": True}
    for name, count, world in (
        ("frozen", None, np.broadcast_to(world40[:1], world40.shape)),
        ("expanded", {"beams": 16, "lasers": 10, "bulbs": 100}, world40),
        ("matched_c", None, _resample_body_full_interval(reference.world, reference.time, time)),
    ):
        dmx, control_patch, targets = emit(data, world, count)
        out = decode(dmx, control_patch)
        _, trace, _, control_execution = angular_traces(time, control_patch, targets["targets"], out)
        times = stage_peaks(trace, bounds)
        cross_checks[name] = {
            **control_execution,
            "peak_timing_vs_original": summarize(candidate_events, times, match(candidate_events, times, .075)),
        }
        if name == "matched_c":
            reference_traces = {"reference_c_angular": trace, "reference_c_body": body_speed(reference.time, reference.world)}
    traces = {
        "body30": body_speed(raw.time, raw.world),
        "body40": body_speed(time, world40),
        "intent": intent,
        "decoded": decoded,
        "rgb": (decoded[0], rms_by_time(rates(time, controls["rgb"])[1])),
        "dimmer": (decoded[0], rms_by_time(rates(time, controls["dimmer"][..., None])[1])),
        **reference_traces,
    }
    results, seams = alignment(refs, traces, bounds, song, writer, peak_writer)
    latent = arrays(data["run"] / "plan.npz", "diagnostic__native_planner_conditioning")
    health = stream_metrics(np.concatenate((controls["angles_deg"], controls["rgb"], controls["dimmer"][..., None]), axis=2),
                            rgb_channels=[2, 3, 4], brightness_channels=[5])
    return {
        "bounds_s": bounds, "provenance_sha256": data["provenance"],
        "raw_safety": data["safety"], "raw_motion": motion_metrics(raw.world, fps=30),
        "latent": latent_metrics(latent["diagnostic__native_planner_conditioning"]),
        "decoded_health": health, "execution": execution, "controls": cross_checks,
        "alignment": results, "seams": seams, "synchrony": fixture_sync(refs, decoded[0], fixture_rates, bounds),
    }


def delay_inputs(audio, time):
    shift = np.zeros_like(time)
    for start, end in CORE_WINDOWS:
        progress = np.clip(np.minimum((time - start + 4) / 4, (end + 4 - time) / 4), 0, 1)
        shift += .25 * (1 - np.cos(np.pi * progress))
    active = shift > 0
    source = np.flatnonzero(active) - shift[active] * 30
    left = np.floor(source).astype(int).clip(0, len(time) - 1)
    right = np.minimum(left + 1, len(time) - 1)
    weight = (source - left).clip(0, 1).astype(audio.dtype)
    delayed = audio.copy()
    delayed[active] = audio[left] + weight[:, None] * (audio[right] - audio[left])
    return delayed


def in_cores(timestamps, *, reference=False):
    return np.concatenate([
        timestamps[within(timestamps, (start + .5, end - (1. if reference else .5)))]
        for start, end in CORE_WINDOWS
    ])


def label_preference(initial, observed):
    return {
        name: summarize(ref, observed, match(ref, observed, TOLERANCE["onset"]))
        for name, ref in (("original_labels", initial), ("delayed_labels", initial + .5))
    }


def delay_song(data, output, song):
    import torch

    from lightsem.dance.song_only import load_song_only
    from lightsem.experiments.dynamic_dance.audio import model_features
    from lightsem.experiments.motion_study.geometry import joints_from_features

    raw, music = data["raw"], data["music"]
    t = raw.time
    features, _ = model_features(music, t)
    original = np.concatenate((data["base92"], features, data["stereo"]), axis=1)
    model, _ = load_song_only(data["checkpoint"])

    def forward(values):
        with torch.inference_mode():
            native, latent = model(torch.from_numpy(np.ascontiguousarray(values))[None], return_latent=True)
            world = joints_from_features(native)
        return world[0].numpy(), native[0].numpy(), latent[0].numpy()

    sham, _, _ = forward(original)
    replay_error = float(np.max(np.abs(sham - raw.world)))
    if replay_error > .0001:
        return {"status": "ineligible_cpu_replay", "max_coordinate_error_m": replay_error,
                "provenance_sha256": data["provenance"]}
    delayed = delay_inputs(original, t)
    edited = np.any(original != delayed, axis=1)
    within_tapers = np.logical_or.reduce([within(t, (start - 4, end + 4)) for start, end in CORE_WINDOWS])
    if np.any(edited & ~within_tapers):
        raise ValueError(f"{song}: feature delay edited rows outside the predefined windows")
    altered, native, latent = forward(delayed)
    path = output / f"{song}-delay.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, time=t, world=altered, native=native, latent=latent)
    gate = raw_gate(altered, data["reference"].world, check_peaks=True)
    result = {"status": gate["status"], "raw_safety": gate, "max_coordinate_error_m": replay_error,
              "counterfactual_npz": str(path), "sha256": sha(path),
              "provenance_sha256": data["provenance"], "edited_feature_frames": int(edited.sum())}
    if gate["status"] != "pass":
        return result

    time = data["saved"]["time"]
    bounds = (2., float(time[-1] - 2))
    labels = in_cores(timeline_events(music, bounds)["onset"], reference=True)
    events = {}
    for role, values in (("sham", sham), ("delayed", altered)):
        dmx, patch, intent = emit(data, _resample_body_full_interval(values, t, time), use_saved_rgb=True)
        _, angular, _, _ = angular_traces(time, patch, intent["targets"], decode(dmx, patch))
        events[role] = {}
        result[role] = {}
        if role == "delayed":
            stream_path = output / f"{song}-delay-dmx.npz"
            with stream_path.open("xb") as handle:
                np.savez_compressed(handle, time=time, universes=dmx, patch_json=json.dumps(patch))
            result.update(counterfactual_dmx_npz=str(stream_path), dmx_sha256=sha(stream_path))
        for stage, trace in (("body", body_speed(t, values)), ("angular", angular)):
            events[role][stage] = stage_peaks(trace, bounds)
            result[role][stage] = label_preference(labels, in_cores(events[role][stage]))
    for stage in ("body", "angular"):
        contrast = [result[role][stage]["delayed_labels"]["f1"] -
                    result[role][stage]["original_labels"]["f1"] for role in ("sham", "delayed")]
        result[f"{stage}_difference_in_differences_f1"] = contrast[1] - contrast[0]
        result[f"{stage}_against_sham_peaks"] = label_preference(
            in_cores(events["sham"][stage], reference=True), in_cores(events["delayed"][stage]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-delay", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha(PROTOCOL), "runner_sha256": sha(Path(__file__)),
              "metrics_sha256": sha(REPO / "lightsem/eval/temporal_integrity.py"), "source": str(args.source),
              "matcher_control": check_matcher(), "songs": {}}
    if args.feature_delay:
        import torch
        torch.set_num_threads(4)
        report["feature_delay_protocol_sha256"] = sha(DELAY_PROTOCOL)
        for song in SONGS:
            report["songs"][song] = delay_song(inputs(args.source, song), args.output, song)
            print(song, report["songs"][song]["status"], flush=True)
        passed = [row for row in report["songs"].values() if row["status"] == "pass"]
        effect = float(np.mean([row["angular_difference_in_differences_f1"] for row in passed])) if passed else None
        report.update(mean_angular_difference_in_differences_f1=effect,
                      feature_delay_gate_pass=len(passed) == len(SONGS) and effect >= .05)
        write(args.output / "FEATURE_DELAY.json", report)
        return

    streams = ("body30", "body40", "intent", "decoded", "rgb", "dimmer",
               "reference_c_angular", "reference_c_body", "beat_trigger")
    headers = ["song", "event_class", "event_id", "music_s"]
    headers += [f"{name}_{suffix}" for name in streams for suffix in ("s", "lag_ms")]
    headers += [f"chain_{name}_{suffix}" for name in streams[:4] for suffix in ("s", "step_ms")]
    bodies = {}
    with ((args.output / "EVENTS.csv").open("x", newline="") as events_file,
          (args.output / "PEAKS.csv").open("x", newline="") as peaks_file):
        writer = csv.DictWriter(events_file, fieldnames=headers)
        writer.writeheader()
        peak_writer = csv.writer(peaks_file)
        peak_writer.writerow(("song", "event_class", "stage", "peak_index", "time_s"))
        for song in SONGS:
            data = inputs(args.source, song)
            report["songs"][song] = audit_song(data, song, writer, peak_writer)
            bodies[song] = data["raw"].world
            print(song, "measured", flush=True)
    common_frames = min(len(world) for world in bodies.values())
    report["body_sample_diversity"] = collapse_metrics([
        world[:common_frames, 1:] - world[:common_frames, :1] for world in bodies.values()
    ])
    report["body_sample_diversity"].update(song_order=list(bodies), common_30hz_frames=common_frames)
    rows = list(report["songs"].values())
    onsets = [row["alignment"]["onset"]["decoded"] for row in rows]
    mean_excess = float(np.mean([row["f1_excess"] for row in onsets]))
    report["gates"] = {
        "own_onset_superiority": mean_excess >= .05
        and sum(r["f1_excess"] > 0 and r["f1"] > r["null_f1_p95"] for r in onsets) >= 2,
        "exact_same_frame_encoding": all(row["execution"]["same_frame_fraction"] == 1 for row in rows),
        "intent_decoded_timing": all(row["seams"]["onset"]["intent_to_decoded"]["recall"] >= .95
                                     and row["seams"]["onset"]["intent_to_decoded"]["median_signed_ms"] == 0 for row in rows),
        "full_clock_frozen_motors": all(row["controls"]["frozen"]["max_angular_speed_deg_s"] == 0 for row in rows),
        "expanded_fixture_timing": all(row["controls"]["expanded"]["peak_timing_vs_original"]["f1"] >= .8 for row in rows),
    }
    report["macro_decoded_onset_f1_excess"] = mean_excess
    report["events_csv_sha256"] = sha(args.output / "EVENTS.csv")
    report["peaks_csv_sha256"] = sha(args.output / "PEAKS.csv")
    write(args.output / "REPORT.json", report)


if __name__ == "__main__":
    main()
