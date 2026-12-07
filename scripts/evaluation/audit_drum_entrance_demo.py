"""Measure and emit a drum-entrance dimmer cue on sealed RNG-free DFG runs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from lightsem.conductor.body_transfer import decode
from lightsem.dance.baseline import sha
from lightsem.eval.temporal_integrity import body_speed, rates, rms_by_time
from lightsem.experiments.dynamic_dance.audio import AudioAnalyzer, load_waveform, physical_observations
from scripts.evaluation.audit_temporal_integrity import inputs, read, write


REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "docs/research/2026-12-03-drum-entrance/PROTOCOL.md"
RELEASE_PROTOCOL = PROTOCOL.with_name("QUIET_RELEASE.md")
SONGS = ("shpongle", "cure-for-me")
SAMPLE_RATE = 44100


def drum_entrance(time, drum, centers, radius, thresholds):
    rms, onset = drum[:, :2].T
    quiet_limit, sustain_limit, prominence = thresholds
    peaks = find_peaks(onset, distance=4, prominence=max(prominence, 1e-12))[0]
    candidates = []
    for index in peaks:
        if index < 21 or index + 15 > len(time) or np.min(np.abs(centers - time[index])) > radius:
            continue
        pre, post = rms[index-21:index-3], rms[index:index+15]
        ratio = float(post.mean() / (pre.mean() + .003))
        if np.quantile(pre, .8) <= quiet_limit and post.mean() >= sustain_limit and ratio >= 8:
            candidates.append({"time_s": float(time[index]), "contrast": ratio,
                               "quiet_rms": float(pre.mean()), "first_half_second_rms": float(post.mean()),
                               "rms_peak_delta": float(onset[index])})
    return max(candidates, key=lambda event: (event["contrast"], -event["time_s"]), default=None)


def original_entrance(music):
    drum = music.sources[:, 0]
    thresholds = (np.quantile(drum[:, 0], .55), np.quantile(drum[:, 0], .70), np.quantile(drum[:, 1], .75))
    centers = np.array([s["start"] for s in music.sections[1:] if s["label"] == "chorus"])
    if not len(centers):
        raise ValueError("Song has no candidate chorus boundary")
    event = drum_entrance(music.time, drum, centers, .15, thresholds)
    if event is None:
        raise ValueError("No drum entrance passed the fixed source screen")
    event["section_start_s"] = float(centers[np.argmin(np.abs(centers - event["time_s"]))])
    return event, thresholds


def intensity_weight(time, source_time, drum, entrance):
    if entrance is None:
        return np.zeros_like(time)
    age = time - entrance["time_s"]
    level = np.interp(time, source_time, drum[:, 0])
    strength = np.clip((level - entrance["quiet_rms"]) / entrance["first_half_second_rms"], 0, 1)
    return strength * np.where(age >= -1e-12, np.maximum(0, 1 - age / .6), 0.)


def allocate(ticks, capacity):
    """Integer largest remainder allocates exactly the available transfer."""
    if not ticks:
        return np.zeros_like(capacity)
    ideal = ticks * capacity / capacity.sum()
    result = np.floor(ideal).astype(int)
    index = np.argsort(result - ideal, kind="stable")[:ticks - int(result.sum())]
    result[index] += 1
    return result


def emit_cue(time, patch, original, source_time, drums, entrance):
    beams = sorted((i for i, p in enumerate(patch) if p["kind"] == "beam"),
                   key=lambda i: abs(patch[i]["position"][0]))
    if len(beams) != 8:
        raise ValueError("This review is pinned to eight beams")
    universe = [patch[i]["universe"] for i in beams]
    address = [patch[i]["address"] - 1 + patch[i]["channels"].index("dimmer") for i in beams]
    old = original[:, universe, address].astype(int)
    new = old.copy()
    weight = intensity_weight(time, source_time, drums, entrance)
    for tick in np.flatnonzero(weight):
        room = 255 - old[tick, :4]
        donor = old[tick, 4:]
        ticks = round(weight[tick] * min(int(room.sum()), int(donor.sum())))
        new[tick, :4] += allocate(ticks, room)
        new[tick, 4:] -= allocate(ticks, donor)
    variant = original.copy()
    variant[:, universe, address] = new.astype(np.uint8)
    changed = np.flatnonzero(np.any(old != new, axis=1))
    delta = (new[:, :4] - old[:, :4]).mean(axis=1) / 255
    peak = int(np.argmax(delta))
    invariants = bool(np.array_equal(new.sum(axis=1), old.sum(axis=1)) and new.min() >= 0 and new.max() <= 255)
    return variant, {
        "center_beams": [patch[i]["name"] for i in beams[:4]],
        "changed_ticks": changed.tolist(), "first_changed_s": float(time[changed[0]]) if len(changed) else None,
        "peak_s": float(time[peak]) if len(changed) else None,
        "peak_center_difference": float(delta[peak]),
        "center_original_at_peak": float(old[peak, :4].mean() / 255),
        "center_cue_at_peak": float(new[peak, :4].mean() / 255),
        "beam_sum_and_bounds_exact": invariants,
    }


def emit_quiet_release(time, patch, original, source_time, drums, entrance):
    """Take the main beams out during the observed drum rest, then restore them."""
    beams = [p for p in patch if p["kind"] == "beam"]
    universe = [p["universe"] for p in beams]
    address = [p["address"] - 1 + p["channels"].index("dimmer") for p in beams]
    result = {"beam_group": [p["name"] for p in beams], "changed_ticks": [],
              "first_changed_s": None, "release_s": None, "quiet_s": None}
    if entrance is None:
        return original, result
    boundary = entrance["time_s"]
    quiet_limit = .1 * entrance["first_half_second_rms"]
    prior = np.flatnonzero((source_time < boundary - 1e-9) & (drums[:, 0] > quiet_limit))
    start = float(source_time[prior[-1] + 1] if len(prior) else source_time[0])
    if boundary - start < .6:
        return original, result
    quiet = np.flatnonzero((time >= start - 1e-9) & (time < boundary - 1e-9))
    released = np.searchsorted(time, boundary - 1e-9)
    if not len(quiet) or released == len(time):
        return original, result
    variant = original.copy()
    before = original[:, universe, address]
    variant[quiet[:, None], universe, address] = 0
    after = variant[:, universe, address]
    changed = np.flatnonzero(np.any(after != before, axis=1))
    if not len(changed):
        return original, result
    result.update(changed_ticks=changed.tolist(), first_changed_s=float(time[changed[0]]),
                  release_s=float(time[released]), quiet_start_s=start, quiet_s=boundary-start,
                  peak_dimmer_reduction=float(np.max((before.astype(int) - after).mean(1))/255),
                  no_brighter_than_baseline=bool(np.all(after <= before)),
                  all_beams_dark_during_rest=bool(not np.any(after[quiet])),
                  post_release_equal=bool(np.array_equal(variant[released:], original[released:])))
    return variant, result


def describe_original_motion(raw, dmx_time, angles, event):
    body_trace = body_speed(raw.time, raw.world)
    moto_time, fixture_rates = rates(dmx_time, angles)
    result = {}
    for name, (time, value) in (("body", body_trace), ("motor", (moto_time, rms_by_time(fixture_rates)))):
        target = event["time_s"]
        close = np.flatnonzero(np.abs(time-target) <= .125)
        index = close[np.argmax(value[close])]
        local = value[np.abs(time-target) <= 4]
        result[name] = {"peak_in_125ms_time_s": float(time[index]), "peak": float(value[index]),
                        "local_percentile": float(100 * np.mean(local <= value[index])),
                        "p90_accent": bool(value[index] >= np.quantile(local, .9))}
    return result


def stem_controls(analyzer, audio, event, thresholds, time, patch, universes, emitter):
    wave = load_waveform(audio, SAMPLE_RATE)
    start = int(event["time_s"]) - 8
    block = wave[:, start * SAMPLE_RATE:(start + 18) * SAMPLE_RATE]
    fresh = analyzer.separate(block)[0]
    source_time = start + np.arange(18 * 30) / 30
    shifted = np.zeros_like(fresh)
    shift = SAMPLE_RATE // 2
    shifted[:, shift:] = fresh[:, :-shift]
    control = {}
    for name, stem in (("original", fresh), ("delayed", shifted), ("muted", np.zeros_like(fresh))):
        obs = physical_observations(stem, SAMPLE_RATE, source_time - start)
        target = drum_entrance(source_time, obs, np.array([event["section_start_s"]]), .85, thresholds)
        _, emitted = emitter(time, patch, universes, source_time, obs, target)
        control[name] = {"entrance": target, "first_changed_s": emitted["first_changed_s"]}
        if "release_s" in emitted:
            control[name]["release_s"] = emitted["release_s"]
    return control


def audit(source, output, song, analyzer, *, quiet_release=False):
    data = inputs(source, song)
    package = data["saved"]
    time, baseline, patch = package["time"], package["universes"], data["patch"]
    audio = Path(read(source / "demos" / f"{song}-full.json")["source_wav"])
    event, thresholds = original_entrance(data["music"])
    print(song, "drum entrance", event["time_s"], flush=True)
    emitter = emit_quiet_release if quiet_release else emit_cue
    variant, main = emitter(time, patch, baseline, data["music"].time, data["music"].sources[:, 0], event)
    original, edited = decode(baseline, patch), decode(variant, patch)
    not_beam = [i for i, fixture in enumerate(patch) if fixture["kind"] != "beam"]
    unchanged = all(np.array_equal(original[key], edited[key]) for key in ("angles_deg", "rgb"))
    unchanged &= np.array_equal(original["dimmer"][:, not_beam], edited["dimmer"][:, not_beam])
    main["exact_rgb_angles_and_non_beam_dmx"] = bool(unchanged)
    edge = "release_s" if quiet_release else "first_changed_s"
    main["onset_to_emission_ms"] = 1000 * (main[edge] - event["time_s"]) if main["changed_ticks"] else None
    motion = describe_original_motion(data["raw"], time, original["angles_deg"][:, :13], event)

    path = output / f"{song}-dmx.npz"
    with path.open("xb") as handle:
        np.savez_compressed(handle, time=time, universes=variant)
    controls = stem_controls(analyzer, audio, event, thresholds, time, patch, baseline, emitter)
    changed = controls["original"][edge]
    shifted = controls["delayed"][edge]
    shift = float(shifted - changed) if changed is not None and shifted is not None else None
    gates = {
        "raw": data["safety"]["status"] == "pass",
        "timing": main["onset_to_emission_ms"] is not None and -.001 <= main["onset_to_emission_ms"] <= 25.001,
        "stem_ablation": controls["muted"]["first_changed_s"] is None,
        "stem_shift": shift is not None and abs(shift - .5) <= .050001,
        "fresh_stem_match": changed is not None and main[edge] is not None and abs(changed - main[edge]) <= .050001,
    }
    if quiet_release:
        gates.update(invariants=unchanged and all(main.get(key, False) for key in
                     ("no_brighter_than_baseline", "all_beams_dark_during_rest", "post_release_equal")),
                     quiet_rest=main["quiet_s"] is not None and main["quiet_s"] >= .6)
    else:
        gates.update(invariants=main["beam_sum_and_bounds_exact"] and unchanged,
                     amplitude=main["peak_center_difference"] >= .12)
    return {"event": event, "audio": str(audio), "input_sha256": data["provenance"],
            "main": main, "source_motion": motion, "stem_controls": controls, "stem_delay_s": shift,
            "gates": gates, "pass": all(gates.values()), "emitted": str(path), "emitted_sha256": sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quiet-release", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    analyzer = AudioAnalyzer(device="cpu")
    protocol = RELEASE_PROTOCOL if args.quiet_release else PROTOCOL
    report = {"source": str(args.source), "protocol_sha256": sha(protocol), "script_sha256": sha(Path(__file__)),
              "quiet_release": args.quiet_release,
              "songs": {name: audit(args.source, args.output, name, analyzer, quiet_release=args.quiet_release)
                        for name in SONGS}}
    write(args.output / "DMX.json", report)
    print({name: row["gates"] for name, row in report["songs"].items()}, flush=True)


if __name__ == "__main__":
    main()
