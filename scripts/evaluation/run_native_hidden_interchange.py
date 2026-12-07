#!/usr/bin/env python3
"""Planner-state interchange for the frozen native-C model.

The intervention replaces the planner's 80-D conditioning state before the
native flow while keeping target-song fine audio, stereo context, checkpoint,
noise and clock fixed.  It reports target non-root articulation as ``Cause``
and root motion as off-target ``Isolate``.  This is a real forward
intervention, not a Jacobian or output-hash screen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lightsem.eval.causal_attribution import (
    body_intervention_report,
    interchange_report,
    paired_raw_safety_gate,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pool_extra(extra: np.ndarray) -> np.ndarray:
    bins = (len(extra) + 14) // 15
    padded = np.pad(extra, ((0, bins * 15 - len(extra)), (0, 0)), mode="edge")
    pooled = padded.reshape(bins, 15, extra.shape[1]).mean(1)
    return pooled


def _context(manifest: Path, audio_sha: str, target_time: np.ndarray) -> np.ndarray:
    rows = json.loads(manifest.read_text())["rows"]
    row = next(item for item in rows if item["audio_sha256"] == audio_sha)
    with np.load(row["context_path"], allow_pickle=False) as z:
        source_time = np.asarray(z["time30"], dtype=np.float64)
        source = np.asarray(z["fused30"], dtype=np.float32)
    return np.stack([np.interp(target_time, source_time, source[:, i]) for i in range(source.shape[1])], 1)


def _load_conditioning(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        values = {key: np.asarray(z[key]).copy() for key in z.files}
    required = {"base92_normalized", "extra_normalized", "noise", "planner_conditioning"}
    if not required <= values.keys():
        raise ValueError(f"conditioning missing {sorted(required - values.keys())}: {path}")
    return values


def run(args: argparse.Namespace) -> dict:
    import torch
    from lightsem.dance.baseline import load_config, load_model
    from lightsem.experiments.motion_study.geometry import joints_from_features
    from lightsem.experiments.native_dynamics.dataset import CONTEXT_BINS

    target = _load_conditioning(args.target_conditioning)
    donor = _load_conditioning(args.donor_conditioning)
    n = min(len(target["base92_normalized"]), len(donor["base92_normalized"]))
    n = (n // 15) * 15
    if n < 60:
        raise ValueError("Need at least 60 common native frames")
    bins = n // 15
    target_time = np.arange(n, dtype=np.float64) / 30.0
    target_fine = np.concatenate((target["base92_normalized"][:n], target["extra_normalized"][:n]), axis=1)
    target_coarse_raw = _pool_extra(target["extra_normalized"][:n])
    target_coarse = target_coarse_raw
    planner_bins = max(CONTEXT_BINS, bins)
    target_noise = target["noise"][:, :n]
    donor_plan = donor["planner_conditioning"][:bins]
    if donor_plan.shape[1] != 80:
        raise ValueError(f"Expected planner state width 80, got {donor_plan.shape}")
    # Build a fixed target planner canvas.  The valid prefix is the only part
    # consumed by plan_at_frames; the padded tail remains zero.
    plan_canvas = np.zeros((planner_bins, donor_plan.shape[1]), dtype=np.float32)
    plan_canvas[:bins] = donor_plan
    shift_bins = int(args.shift_bins)
    shifted = np.roll(donor_plan, shift_bins, axis=0)
    random_plan = donor_plan.copy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(random_plan, axis=0)
    shifted_canvas = np.zeros_like(plan_canvas); shifted_canvas[:bins] = shifted
    random_canvas = np.zeros_like(plan_canvas); random_canvas[:bins] = random_plan
    valid = torch.zeros((1, planner_bins), dtype=torch.bool, device="cuda"); valid[:, :bins] = True
    indices = torch.arange(n, device="cuda", dtype=torch.long)[None]
    fine = torch.from_numpy(target_fine).float().cuda()[None]
    coarse = torch.zeros((1, planner_bins, target_coarse.shape[1]), device="cuda")
    coarse[:, :bins] = torch.from_numpy(target_coarse).float().cuda()[None]
    noise = torch.from_numpy(target_noise).float().cuda()
    stereo_raw = _context(args.stereo_manifest, args.target_audio_sha256, target_time)
    config, _ = load_config(args.baseline)
    model, norms, identity = load_model(config, device="cuda", checkpoint=args.checkpoint)
    stereo_mean, stereo_std = (value.detach().cpu().numpy() for value in norms[2])
    stereo = torch.from_numpy(((stereo_raw - stereo_mean) / stereo_std).astype(np.float32)).cuda()[None]
    coarse_stereo_raw = _pool_extra(stereo_raw)
    coarse_stereo = torch.zeros((1, planner_bins, 128), device="cuda")
    coarse_stereo[:, :bins] = torch.from_numpy(((coarse_stereo_raw - stereo_mean) / stereo_std).astype(np.float32)).cuda()[None]
    model = model.eval()
    with torch.inference_mode():
        factual_native, factual_plan = model.generate(fine, coarse, valid, indices, noise,
                                                       stereo_context=stereo, coarse_stereo=coarse_stereo)
        donor_native, _ = model.generate(fine, coarse, valid, indices, noise,
                                         plan_override=torch.from_numpy(plan_canvas).float().cuda()[None],
                                         stereo_context=stereo, coarse_stereo=coarse_stereo)
        shifted_native, _ = model.generate(fine, coarse, valid, indices, noise,
                                           plan_override=torch.from_numpy(shifted_canvas).float().cuda()[None],
                                           stereo_context=stereo, coarse_stereo=coarse_stereo)
        random_native, _ = model.generate(fine, coarse, valid, indices, noise,
                                          plan_override=torch.from_numpy(random_canvas).float().cuda()[None],
                                          stereo_context=stereo, coarse_stereo=coarse_stereo)
    factual_body = joints_from_features(factual_native)[0].detach().cpu().numpy().astype(np.float32)
    outputs = {
        "donor_plan": joints_from_features(donor_native)[0].detach().cpu().numpy().astype(np.float32),
        "time_shift_plan": joints_from_features(shifted_native)[0].detach().cpu().numpy().astype(np.float32),
        "random_location_plan": joints_from_features(random_native)[0].detach().cpu().numpy().astype(np.float32),
    }
    target_mask = np.zeros_like(factual_body, dtype=bool); target_mask[:, 1:, :] = True
    off_target_mask = np.zeros_like(factual_body, dtype=bool); off_target_mask[:, :1, :] = True
    out = args.out
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    rows = {}
    baseline_raw = body_intervention_report(factual_body, factual_body, fps=30.0)["factual_raw"]
    for name, body in outputs.items():
        np.savez_compressed(out / f"{name}.npz", time=target_time, body=body)
        report = body_intervention_report(factual_body, body, fps=30.0)
        report["safety_gate"] = paired_raw_safety_gate(report["candidate_raw"], baseline_raw)
        report["cause_isolate"] = interchange_report(factual_body, body,
                                                       target_mask=target_mask,
                                                       off_target_mask=off_target_mask)
        rows[name] = report
    receipt = {
        "schema": "lightsem.native_hidden_interchange.report.v1",
        "status": "diagnostic_only",
        "intervention": "planner_conditioning_state_swap_before_native_flow",
        "target_conditioning": str(args.target_conditioning),
        "donor_conditioning": str(args.donor_conditioning),
        "target_audio_sha256": args.target_audio_sha256,
        "stereo_manifest": str(args.stereo_manifest),
        "checkpoint": identity,
        "seed": int(args.seed),
        "common_frames": int(n),
        "planner_bins": int(bins),
        "shift_bins": int(shift_bins),
        "target_endpoint": "non-root raw articulation",
        "off_target_endpoint": "root translation",
        "rows": rows,
        "scope": "Actual forward hidden-state interchange; raw body before mapper/DMX/video",
        "promotion": "forbidden",
    }
    (out / "REPORT.json").write_text(json.dumps(_jsonable(receipt), indent=2, sort_keys=True) + "\n")
    return receipt


def _jsonable(value):
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)): return value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-conditioning", type=Path, required=True)
    p.add_argument("--donor-conditioning", type=Path, required=True)
    p.add_argument("--target-audio-sha256", required=True)
    p.add_argument("--stereo-manifest", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shift-bins", type=int, default=8)
    p.add_argument("--seed", type=int, default=7001)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
