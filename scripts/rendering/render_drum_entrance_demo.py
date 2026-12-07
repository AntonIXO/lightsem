"""Render matched A/B previews of the actual drum-entrance DMX universes."""

import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import soundfile as sf

from lightsem.conductor.body_transfer import decode
from lightsem.dance.baseline import sha
from lightsem.dance.pipeline import accelerator_lock
from lightsem.eval.temporal_integrity import body_speed, rates, rms_by_time
from lightsem.sim.lit_body_renderer import LitBodyStageRenderer
from lightsem.sim.renderer import RenderConfig
from scripts.evaluation.audit_temporal_integrity import arrays, inputs, read, verify, write
from scripts.rendering.native_repair_traces import pixel_envelope


LABELS = {"shpongle": "Shpongle · When Shall I Be Free", "cure-for-me": "AURORA · Cure For Me"}
WIDTH, STAGE_HEIGHT = 1280, 560
STAGE_TOP, STAGE_BOTTOM = 96, 454
HEIGHT = 76 + STAGE_BOTTOM - STAGE_TOP + 194
FPS = 30
BEFORE, AFTER = 4, 7
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BG = "#101722"
FG = "#e7edf5"
REFERENCE = "#9cacc1"
ACCENT = "#ffb36b"


def font(size):
    return ImageFont.truetype(FONT, size)


def comparison_strip(traces, start, event, *, quiet_release):
    """Use one scale per row for reference and candidate, keeping raw peaks."""
    image = Image.new("RGB", (WIDTH, 194), BG)
    draw = ImageDraw.Draw(image)
    left, right = 200, 1253
    x_event = round(left + (event - start) / (BEFORE + AFTER) * (right - left))
    rows = (
        ("Ударные · RMS", "drums", ((0, "#56c8de"),)),
        ("Яркость головок" if quiet_release else "Яркость центра", "center", ((0, REFERENCE), (1, ACCENT))),
        ("Разница яркости", "delta", ((0, ACCENT),)),
        ("Скорость тела", "body", ((0, "#94b6ff"),)),
        ("Скорость моторов", "motors", ((0, "#bca4eb"),)),
    )
    end = start + BEFORE + AFTER
    for i, (label, key, series) in enumerate(rows):
        y = 16 + 34 * i
        draw.text((18, y + 3), label, font=font(14), fill=FG)
        time, values = traces[key]
        in_window = (time >= start) & (time <= end)
        lo_value = -1. if key == "delta" and quiet_release else 0.
        hi_value = 1. if key == "center" or (key == "delta" and not quiet_release) else (
            0. if key == "delta" else max(1e-8, float(values[in_window].max())))
        scale = hi_value - lo_value
        zero = y + 28 + 25 * lo_value / scale
        draw.line((left, zero, right, zero), fill="#263346")
        for index, color in series:
            lo, hi = pixel_envelope(time, values[:, index], left=start, right=end, pixels=right-left+1)
            for x in np.flatnonzero(np.isfinite(lo)):
                h0 = y + 28 - 25 * (lo[x] - lo_value) / scale
                h1 = y + 28 - 25 * (hi[x] - lo_value) / scale
                draw.line((left + int(x), h0, left + int(x), h1), fill=color)
    for y in range(13, 184, 7):
        draw.line((x_event, y, x_event, y + 3), fill=ACCENT)
    draw.text((x_event+6, 174), "Вход ударных", font=font(12), fill=ACCENT)
    return image


def frame_traces(data, controls, baseline, row):
    t = data["saved"]["time"]
    patch = data["patch"]
    names = row["main"].get("beam_group", row["main"].get("center_beams"))
    selected = [i for i, fixt in enumerate(patch) if fixt["name"] in names]
    centers = np.column_stack([variant["dimmer"][:, selected].mean(axis=1) for variant in (baseline, controls)])
    body_t, body = body_speed(data["raw"].time, data["raw"].world)
    moving = np.array([fixture["kind"] != "bulb" for fixture in patch])
    motor_t, motors = rates(t, baseline["angles_deg"][:, moving])
    return {"center": (t, centers), "delta": (t, np.diff(centers, axis=1)),
            "drums": (data["music"].time, data["music"].sources[:, 0, :1]),
            "body": (body_t, body[:, None]), "motors": (motor_t, rms_by_time(motors)[:, None])}


def ffmpeg(*args):
    return ["ffmpeg", "-v", "error", "-nostdin", *map(str, args)]


def pcm_digest(path, audio_filter=None):
    options = ["-af", audio_filter] if audio_filter else []
    return subprocess.check_output(ffmpeg("-i", path, "-map", "0:a:0", *options,
                                           "-c:a", "pcm_s16le", "-f", "hash", "-hash", "sha256", "-"),
                                   text=True).strip().split("=", 1)[1]


def verify_media(path, audio, audio_filter, frames):
    subprocess.run(ffmpeg("-xerror", "-hwaccel", "none", "-i", path, "-f", "null", "-"), check=True)
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp:stream=time_base,r_frame_rate", "-show_frames", "-show_streams",
        "-of", "json", str(path),
    ]))
    stream = metadata["streams"][0]
    stamps = [int(f["best_effort_timestamp"]) for f in metadata["frames"]]
    assert len(stamps) == frames and stream["r_frame_rate"] == "30/1"
    timebase = Fraction(stream["time_base"])
    assert all(value * timebase == Fraction(index, FPS) for index, value in enumerate(stamps))
    original = pcm_digest(audio, audio_filter)
    assert original == pcm_digest(path)
    return {"frames": frames, "fps": FPS, "constant_pts": True, "full_software_decode": True,
            "exact_source_pcm": True, "source_pcm_sha256": original}


def render(root, report, song):
    row = report["songs"][song]
    source = Path(report["source"])
    data = inputs(source, song)
    if row["input_sha256"] != data["provenance"] or not row["gates"]["raw"]:
        raise ValueError(f"{song}: body or source seal changed before video")
    patch = data["patch"]
    source_clock = data["saved"]["time"]
    base = decode(data["saved"]["universes"], patch)
    quiet_release = report.get("quiet_release", False)
    path = Path(row["emitted"])
    verify(path, row["emitted_sha256"])
    saved = arrays(path, "time", "universes")
    if not np.array_equal(saved["time"], source_clock):
        raise ValueError("Body and new DMX clocks no longer pair")
    new = decode(saved["universes"], patch)
    event = row["event"]["time_s"]
    start_frame = int(round(event * FPS)) - BEFORE * FPS
    start = start_frame / FPS
    frames = (BEFORE + AFTER) * FPS
    audio = Path(row["audio"])
    sr = sf.info(audio).samplerate
    filter_audio = (f"atrim=start_sample={round(start_frame * sr / FPS)}:"
                    f"end_sample={round((start_frame + frames) * sr / FPS)},asetpts=N/SR/TB")
    out = root / f"{song}.mp4"
    poses = data["raw"].world
    traces = frame_traces(data, new, base, row)
    chart = comparison_strip(traces, start, event, quiet_release=quiet_release)
    with (root / f"{song}-trace.npz").open("xb") as file:
        clipped = {}
        for key, (t, raw) in traces.items():
            mask = (t >= start) & (t <= start + frames / FPS)
            clipped[f"{key}_time"] = t[mask]
            clipped[f"{key}_values"] = raw[mask]
        np.savez_compressed(file, **clipped)

    def shot(renderer, frame, tick, controls, repeat=False):
        pose = poses[frame].copy()
        pose -= pose[:1] * np.array([1., 0., 1.])
        args = tuple(controls[k][tick] for k in ("directions", "rgb", "dimmer")) + (pose,)
        return renderer.render_diagnostics(*args) if repeat else renderer.render_controls(*args)

    cfg = RenderConfig(width=WIDTH//2, height=STAGE_HEIGHT, fps=FPS, cam_orbit=0., haze=.25,
                       intensity_gain=2.4, exposure_profile="fixed", fixed_exposure_scale=.4,
                       fixed_role_gains=(1., .3, .03, .2), beam_edge_profile="angular",
                       beam_edge_softness_deg=.6, beam_flux_reference_deg=14., gpu_device=0,
                       require_gpu=True, cam_pos=(0., 5.2, 8.5), cam_target=(0., 1.6, -2.9), camera_scale=.86)
    with accelerator_lock():
        # Match the production close-camera fill so the body remains readable
        # in the wide comparison. This light exists only in presentation.
        renderer = LitBodyStageRenderer(patch, cfg, body_offset=(0., 0., -3.5), neutral_fill=.50)
        try:
            presentation = renderer.presentation_config()
            changed = row["main"]["changed_ticks"]
            if not changed:
                raise RuntimeError(f"{song}: no quantized cue to review")
            tick_for_frame = np.rint(np.arange(start_frame, start_frame + frames) * (40 / FPS)).astype(int)
            first_frame = int(np.flatnonzero(np.isin(tick_for_frame, changed))[0]) + start_frame
            smoke = {}
            release_frame = None
            if quiet_release:
                release_tick = round(row["main"]["release_s"] * 40)
                release_frame = start_frame + int(np.flatnonzero(tick_for_frame >= release_tick)[0])
                probes = [("rest_start", round(source_clock[changed[0]]*FPS), changed[0]),
                          ("last_dark", round(source_clock[release_tick-1]*FPS), release_tick-1),
                          ("restored", release_frame, int(tick_for_frame[release_frame-start_frame]))]
            else:
                peak_tick = round(row["main"]["peak_s"] * 40)
                probes = [("before", start_frame+60, int(tick_for_frame[60])),
                          ("first_displayed", first_frame, int(tick_for_frame[first_frame-start_frame])),
                          ("peak_dmx", round(source_clock[peak_tick]*FPS), peak_tick),
                          ("after", start_frame+210, int(tick_for_frame[210]))]
            for name, frame, tick in probes:
                old, edited = (shot(renderer, frame, tick, stream, repeat=True) for stream in (base, new))
                a, b = old["actual"], edited["actual"]
                assert min(old["metrics"]["body_visible_pixels"], edited["metrics"]["body_visible_pixels"]) > 0
                assert np.array_equal(a, shot(renderer, frame, tick, base))
                delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
                change = float(np.mean(delta.max(axis=2) > 2))
                strong_change = float(np.mean(delta[STAGE_TOP:STAGE_BOTTOM].max(axis=2) > 10))
                visible_body = old["body_mask"][STAGE_TOP:STAGE_BOTTOM, ..., 0] > 127
                assert visible_body.any()
                visible_fill = float(old["lights_off"][STAGE_TOP:STAGE_BOTTOM][visible_body].mean())
                assert (change > 0) == (tick in changed)
                panel = Image.fromarray(np.concatenate((a, b), axis=1))
                png = root / f"{song}-{name}.png"
                panel.save(png)
                smoke[name] = {"tick": int(tick), "source_s": float(source_clock[tick]),
                               "changed_pixels_fraction_over_2": change, "pixel_mae_255": float(delta.mean()),
                               "changed_pixels_fraction_over_10": strong_change,
                               "body_pixels": int(visible_body.sum()), "neutral_body_mean_255": visible_fill,
                               "sha256": sha(png)}
            write(root / f"{song}-smoke.json", smoke)

            command = ffmpeg("-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", FPS,
                             "-i", "pipe:0", "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                             "-af", filter_audio, "-c:a", "flac", "-strict", "-2", "-c:v", "av1_nvenc",
                             "-preset", "p7", "-b:v", "1100k", "-maxrate", "1200k", "-bufsize", "2000k",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", out)
            scaffold = Image.new("RGB", (WIDTH, HEIGHT), BG)
            draw = ImageDraw.Draw(scaffold)
            draw.text((18, 8), LABELS[song], font=font(24), fill=FG)
            draw.text((18, 48), "Исходный свет", font=font(17), fill=REFERENCE)
            compare_label = "Основные лучи возвращаются с ударными" if quiet_release else "Акцент на вход ударных"
            draw.text((658, 48), compare_label, font=font(17), fill=ACCENT)
            with (root / f"{song}.encode.log").open("xb") as log, subprocess.Popen(
                    command, stdin=subprocess.PIPE, stderr=log) as encoder:
                try:
                    for offset, tick in enumerate(tick_for_frame):
                        frame = start_frame + offset
                        canvas = scaffold.copy()
                        for x, stream in ((0, base), (WIDTH//2, new)):
                            view = shot(renderer, frame, tick, stream)[STAGE_TOP:STAGE_BOTTOM]
                            canvas.paste(Image.fromarray(view), (x, 76))
                        panel = chart.copy()
                        cursor_x = round(200 + offset / frames * (1253 - 200))
                        ImageDraw.Draw(panel).line((cursor_x, 7, cursor_x, 174), fill=FG, width=1)
                        canvas.paste(panel, (0, 76 + STAGE_BOTTOM - STAGE_TOP))
                        ImageDraw.Draw(canvas).text((1140, 14), f"{frame / FPS:.2f} с", font=font(17), fill=FG)
                        encoder.stdin.write(canvas.tobytes())
                    encoder.stdin.close()
                    if encoder.wait() != 0:
                        raise RuntimeError(f"{song}: encode failed")
                except BaseException:
                    encoder.kill()
                    raise
        finally:
            renderer.close()

    media = verify_media(out, audio, filter_audio, frames)
    return {**media, "source_start_s": start, "drum_entry_s": event, "video": str(out), "sha256": sha(out),
            "source_body_sha256": data["provenance"]["raw"], "source_audio_sha256": data["provenance"]["audio"],
            "baseline_dmx_sha256": data["provenance"]["lights"], "candidate_dmx_sha256": row["emitted_sha256"],
            "raw_trace_sha256": sha(root / f"{song}-trace.npz"), "smoke": smoke, "renderer": asdict(cfg),
            "presentation": presentation, "stage_crop_y": [STAGE_TOP, STAGE_BOTTOM],
            "first_displayed_change_s": first_frame / FPS,
            "first_displayed_release_s": release_frame / FPS if release_frame is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = read(args.receipt)
    delivery = {"source_receipt_sha256": sha(args.receipt), "renderer_sha256": sha(Path(__file__)), "videos": {}}
    for name in LABELS:
        delivery["videos"][name] = render(args.output, report, name)
        print(name, "verified", flush=True)
    write(args.output / "DELIVERY.json", delivery)


if __name__ == "__main__":
    main()
