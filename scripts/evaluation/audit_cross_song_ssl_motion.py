"""Re-audit the original SSL cross-song render at its source clocks (CPU only)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lightsem.conductor.body_transfer import decode
from lightsem.conductor.body_transfer_v2.skeleton import NAMES
from lightsem.eval.training_health import motion_metrics
from lightsem.experiments.beat_conditioned.beat_conditioned_render import _angles
from lightsem.experiments.native_repair.assessment import raw_metrics


SONGS = ("shpongle", "cure_for_me")
SHIFTS_S = (2, 8, 16, 32)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path, expected=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    result = h.hexdigest()
    if expected and expected != result:
        raise ValueError(f"Hash mismatch for {path}")
    return result


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def centered(a):
    return a - a.mean(axis=0, keepdims=True)


def correlation(a, b):
    a, b = centered(a), centered(b)
    denominator = rms(a) * rms(b)
    return float(np.mean(a * b) / denominator) if denominator > 1e-15 else None


def check_clock(time, fps):
    np.testing.assert_allclose(time, np.arange(len(time)) / fps, atol=2e-5, rtol=0)


def dynamic_summary(a, b):
    """One mean per coordinate across time; no static pose contributes."""
    a, b = centered(a), centered(b)
    one, two = rms(a), rms(b)
    return {
        "correlation": correlation(a, b),
        "centered_rms_per_song": [one, two],
        "centered_difference_rms": rms(a - b),
        "difference_to_quadrature_rms": rms(a - b) / np.hypot(one, two),
    }


def health(world, reference, contacts):
    measured = motion_metrics(world)
    incumbent = motion_metrics(reference)
    keys = [("speed", "speed_p95"), ("acceleration", "acceleration_raw"), ("jerk", "jerk_raw")]
    ratios = {}
    for metric, key in keys:
        a, b = measured[key], incumbent[key]
        if isinstance(a, dict):
            a, b = a["p95"], b["p95"]
        ratios[metric] = a / b
    limits = dict(speed=1.5, acceleration=2.0, jerk=2.0)
    return {
        "raw_geometry": raw_metrics(world, world),
        "frame_mean_speed_p95_m_s": measured["speed_p95"],
        "acceleration_joint_p95_m_s2": measured["acceleration_raw"]["p95"],
        "jerk_joint_p95_m_s3": measured["jerk_raw"]["p95"],
        "inactive_frames_fraction_at_1e-5_m_s": measured["inactive_frame_fraction"],
        "identical_consecutive_body_frames": int((np.diff(world, axis=0) == 0).all(axis=(1, 2)).sum()),
        "duplicate_joint_trajectory_pairs": [[NAMES[i], NAMES[j]] for i in range(len(NAMES))
                                             for j in range(i) if np.array_equal(world[:, i], world[:, j])],
        "contacts_finite": bool(np.isfinite(contacts).all()),
        "paired_ratios": ratios, "limits": limits,
        "status": "pass" if measured["all_finite"] and not measured["constant_body"]
        and np.isfinite(contacts).all() and all(ratios[k] <= v for k, v in limits.items()) else "failed_safety",
    }


def shifted(velocity, fps):
    a, b = velocity
    edge = max(SHIFTS_S) * fps
    end = len(a) - edge
    if end <= edge:
        raise ValueError("Need more than 64 seconds for the fixed lag control")
    same = a[edge:end]
    return {
        "scope": "Common interior anchor frames, shift Cure output in either direction, no wrap.",
        "start_s": edge / fps, "end_s": end / fps,
        "same_clock": correlation(same, b[edge:end]),
        "lag_s_correlation": {str(s): correlation(same, b[edge + s * fps:end + s * fps])
                              for s in sorted([-n for n in SHIFTS_S] + list(SHIFTS_S))},
    }


def body_summary(world):
    a, b = world
    ra, rb = a - a[:, :1], b - b[:, :1]
    va, vb = np.diff(ra, axis=0) * 30, np.diff(rb, axis=0) * 30
    delta = a - b
    centroid = delta.mean(axis=1, keepdims=True)
    pelvis = delta[:, :1]
    art = ra - rb
    mse = np.mean(delta ** 2)
    rows = {}
    for i in range(1, len(NAMES)):
        rows[NAMES[i]] = {
            "xyz_component_rms_m": rms(art[:, i]),
            "euclidean_rms_separation_m": rms(np.linalg.norm(art[:, i], axis=-1)),
            "temporal_position": dynamic_summary(ra[:, i], rb[:, i]),
            "temporal_velocity": dynamic_summary(va[:, i], vb[:, i]),
            "speed_magnitude_correlation": correlation(np.linalg.norm(va[:, i], axis=-1),
                                                      np.linalg.norm(vb[:, i], axis=-1)),
        }
    return {
        "common_frames": len(a),
        "xyz_component_rms_m": {"world": rms(delta), "pelvis_translation": rms(pelvis),
                                "pelvis_relative": rms(art), "centroid_relative": rms(delta-centroid)},
        "world_mse_decomposition": {
            "centroid_translation_fraction": float(np.mean(centroid ** 2) / mse),
            "centroid_relative_fraction": float(np.mean((delta-centroid)**2) / mse),
            "pelvis_translation_fraction_nonorthogonal": float(np.mean(pelvis**2) / mse),
            "pelvis_relative_fraction_nonorthogonal": float(np.mean(art**2) / mse),
            "pelvis_cross_term_fraction": float(2 * np.mean(pelvis * art) / mse),
        },
        "nonroot_joint_position": dynamic_summary(ra[:, 1:], rb[:, 1:]),
        "nonroot_joint_velocity": dynamic_summary(va[:, 1:], vb[:, 1:]),
        "median_joint_temporal_position_correlation": float(np.median([r["temporal_position"]["correlation"] for r in rows.values()])),
        "median_joint_temporal_velocity_correlation": float(np.median([r["temporal_velocity"]["correlation"] for r in rows.values()])),
        "velocity_lag_control": shifted((va[:, 1:], vb[:, 1:]), 30), "joints": rows,
    }, [np.linalg.norm(v[:, 1:], axis=-1).mean(axis=1) for v in (va, vb)]


def angular_summary(a, b):
    delta = np.abs(a - b)
    return {
        "axis_samples": delta.size, "rms_deg": rms(delta),
        "fraction_le_0p1_deg": float((delta <= 0.1).mean()),
        "fraction_le_1_deg": float((delta <= 1).mean()),
        "fraction_gt_5_deg": float((delta > 5).mean()),
        "absolute_difference_percentiles_deg": dict(zip(["p50", "p90", "p99", "max"],
                                                       np.percentile(delta, [50, 90, 99, 100]).tolist())),
        "temporal_position": dynamic_summary(a, b),
        "temporal_velocity": dynamic_summary(np.diff(a, axis=0)*40, np.diff(b, axis=0)*40),
    }


def load_and_check(song, prov, original, movers, patch, duration):
    p = prov["songs"][song]
    path = Path(p["body_path"])
    gen = read(path.parent / "GENERATION.json")
    source_gen_path = Path(gen["candidate_source_body"]).parent / "GENERATION.json"
    source_gen = read(source_gen_path)
    gate_path = Path(source_gen["raw_safety_gate"]["receipt"])
    origin = read(gate_path)
    base_path = Path(origin["baseline_body"])
    integration = Path(prov["ssl_integration_root"]) / song / "REPORT.json"
    ssl = read(integration)
    feature_path = Path(origin["inputs"]["timeline"])
    hashes = {}
    for f, expected in [(path, p["body_sha256"]), (p["ssl_lights_path"], p["ssl_lights_sha256"]),
                        (p["baseline_lights_path"], p["baseline_lights_sha256"]),
                        (gate_path, source_gen["raw_safety_gate"]["receipt_sha256"]),
                        (base_path, origin["baseline_body_sha256"]),
                        (origin["body_path"], origin["body_sha256"]),
                        (feature_path, origin["inputs"]["timeline_sha256"]),
                        (path.parent / "patch.json", prov["patch_sha256"]), (integration, None),
                        (source_gen_path, None)]:
        hashes[str(f)] = sha(f, expected)
    with np.load(path) as z, np.load(origin["body_path"]) as raw, np.load(base_path) as zbase:
        world, time = z["world"].astype(np.float64), z["time"]
        check_clock(time, 30)
        np.testing.assert_array_equal(world, raw["body"])
        np.testing.assert_array_equal(time, zbase["time"])
        h = health(world, zbase["body"], z["contacts"])
        for metric, value in origin["raw_safety"].items():
            np.testing.assert_allclose(h["paired_ratios"][metric], value, rtol=1e-6)
    if h["status"] != "pass":
        raise ValueError(f"{song} original failed its paired raw gate")
    with np.load(p["baseline_lights_path"]) as z, np.load(p["ssl_lights_path"]) as zs:
        check_clock(z["time"], 40)
        np.testing.assert_array_equal(z["time"], zs["time"])
        n40 = round(duration*40)
        before = decode(z["dmx"][:n40], patch)
        after = decode(zs["dmx"][:n40], patch)
        desired = np.stack([np.stack(_angles(z["targets"][:n40, i] - patch[i]["position"]), axis=-1)
                            for i in movers], axis=1)
    verify = {
        "base_geometry_to_decoded": {
            "requested_minus_emitted_max_abs_deg": float(np.max(np.abs(desired-before["angles_deg"][:, movers]))),
            "requested_minus_emitted_rms_deg": rms(desired-before["angles_deg"][:, movers]),
        },
        "ssl_reuses_baseline_rgb_exact": np.array_equal(before["rgb"], after["rgb"]),
        "ssl_reuses_baseline_dimmer_exact": np.array_equal(before["dimmer"], after["dimmer"]),
        "fixture_indexes_changed_by_ssl": np.flatnonzero(np.any(before["angles_deg"] != after["angles_deg"], axis=(0, 2))).tolist(),
        "after_exact_duplicate_moving_angle_stream_pairs": [
            [patch[i]["name"], patch[j]["name"]] for k, i in enumerate(movers)
            for j in movers[:k] if np.array_equal(after["angles_deg"][:, i], after["angles_deg"][:, j])],
        "ssl_observed_max_abs_deg_vs_base": float(np.max(np.abs(after["angles_deg"]-before["angles_deg"]))),
        "ssl_declared_max_residual_deg": ssl["max_residual_deg"],
    }
    feature_json = feature_path.with_suffix(".json")
    hashes[str(feature_json)] = sha(feature_json)
    with np.load(feature_path) as z:
        beats, downbeats = z["beats"], z["downbeats"]
    return {
        "world": world[:round(duration*30)], "base": before["angles_deg"], "ssl": after["angles_deg"],
        "request": desired, "beats": beats, "downbeats": downbeats,
        "sections": read(feature_json)["sections"],
        "receipt": {"pins": hashes, "raw_health_full_track": h, "endpoint_checks_common_window": verify,
                    "native_checkpoint": origin["checkpoint_sha256"], "ssl_checkpoint": ssl["checkpoint_sha256"],
                    "noise_sha256_full_output_length": origin["noise_sha256"],
                    "noise_reference_frames": origin["noise_reference_frames"],
                    "source_waveform_generation": origin["inputs"]["audio_sha256"],
                    "lighting": read(path.parent / "LIGHTING.json")["mapper"],
                    "body_generation_changed_in_ssl": ssl["body_generation_changed"]},
    }


def rhythm(speed, songs, duration):
    n = len(speed[0])
    time = (np.arange(n) + .5) / 30
    out = {"same_clock_speed_profile_correlation": correlation(*speed), "by_song": {}}
    for marker in ("beats", "downbeats"):
        marks = [s[marker][(s[marker] >= time[0]) & (s[marker] <= time[-1])] for s in songs]
        cycles = min(map(len, marks)) - 1
        grid = np.arange(cycles*8) / 8.
        # Re-expression in each song's beat phase for analysis only.
        samples = [np.interp(np.interp(grid, np.arange(len(m)), m), time, v) for m, v in zip(marks, speed)]
        per_beat = [s.reshape(cycles, 8).mean(axis=1) for s in samples]
        out[marker] = {"matched_intervals": cycles, "samples_per_interval": 8,
                       "correlation_equal_index_and_phase": correlation(*samples),
                       "correlation_interval_mean_speed": correlation(*per_beat),
                       "first_marker_s_by_song": [float(m[0]) for m in marks],
                       "median_interval_s_by_song": [float(np.median(np.diff(m))) for m in marks]}
    for i, song in enumerate(SONGS):
        sections = []
        for s in songs[i]["sections"]:
            mask = (time >= s["start"]) & (time < s["end"])
            if mask.any():
                sections.append(dict(start_s=s["start"], end_s=min(duration, s["end"]), label=s["label"],
                                     own_m_s=float(speed[i][mask].mean()), swapped_m_s=float(speed[1-i][mask].mean())))
        out["by_song"][song] = {"own_music_sections_applied_to_both_bodies": sections}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    p = read(args.provenance)
    patch = read(p["patch_path"])
    sha(p["patch_path"], p["patch_sha256"])
    moving = [i for i, f in enumerate(patch) if f["kind"] in ("beam", "laser")]
    duration = float(p["common_transfer_duration_s"])
    songs = [load_and_check(s, p, args.provenance, moving, patch, duration) for s in SONGS]
    bodies, speed = body_summary([s["world"] for s in songs])
    ssl = [s["ssl"] for s in songs]
    fixed = [i for i in range(len(patch)) if i not in moving]
    result = {
        "protocol": "Historical SSL row comparison on the original shared wall clock; full-track raw safety.",
        "song_order": SONGS, "exclusive_end_s": duration, "raw_body_fps": 30, "fixture_fps": 40,
        "provenance": {str(args.provenance): sha(args.provenance), "audit_script_sha256": sha(__file__)},
        "songs": {k:s["receipt"] for k,s in zip(SONGS, songs)}, "body": bodies, "timing": rhythm(speed,songs,duration),
        "endpoints": {
            "motorized_fixtures": [patch[i]["name"] for i in moving],
            "fixed_fixture_count": len(fixed),
            "all_output_fraction_le_0p1_includes_synthetic_zero_angles": float((np.abs(ssl[0]-ssl[1]) <= 0.1).mean()),
            "all_output_fraction_le_1_includes_synthetic_zero_angles": float((np.abs(ssl[0]-ssl[1]) <= 1).mean()),
            "mapper_requested": angular_summary(*[s["request"] for s in songs]),
            "mapper_decoded": angular_summary(*[s["base"][:,moving] for s in songs]),
            "ssl_decoded": angular_summary(*[s[:,moving] for s in ssl]),
            "ssl_by_kind": {kind: angular_summary(*[s[:,[i for i in moving if patch[i]["kind"]==kind]] for s in ssl])
                            for kind in ("beam", "laser")},
            "ssl_per_fixture": {patch[i]["name"]: angular_summary(*[s[:,i] for s in ssl]) for i in moving},
        },
        "interpretation_scope": [
            "Coordinate correlation centers each per-song channel over time; a common static skeleton cannot inflate it.",
            "Same-clock and shifted output comparisons describe the pair. Changing the song and its duration together does not isolate any internal mechanism.",
            "Root translation removal is translational only; global heading can still influence pelvis-relative measurements.",
            "Beat and section measurements use each track's cached musical markers. The phase alignment changes the analysis clock only.",
            "No new training, latent diversity test, hidden state intervention or held-out group evaluation is part of this descriptive receipt.",
        ],
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
