#!/usr/bin/env python3
"""Fixed-C feature interventions with deterministic noise repeats.

This runner is deliberately narrower than the native generation CLI.  It
reuses the selected checkpoint, frozen MuQ/Base92 caches, stereo context and
native 32-step solver, but changes only one declared feature family at a time.
It writes a new artifact root and never overwrites an existing receipt.

The output is a mechanism diagnostic.  It stops at the raw 30 Hz body and
does not map, interpolate, render or apply D4/D6.  A downstream raw-health
audit must run before any mapper/DMX use.

The default device is CPU for historical replay.  ``--device cuda`` is an
explicit opt-in for full-song arm matrices; it uses the same fixed seed/noise
and never changes the intervention or downstream safety contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs/dance/fixed_c.json"
DEFAULT_ARMS = ("full", "zero_muq", "zero_base92")
SOURCE_NAMES = ("drums", "bass", "other", "vocals")
SOURCE_FIELDS = ("rms", "onset", "flux", "sustain")
MUQ_DIM = 1024
BASE92_DIM = 92
BASE92_NAMES = (
    *(f"mel_{i}" for i in range(64)),
    "rms", "rms_db", "flux", "flux_lf", "flux_lmid", "flux_mid", "flux_hmid", "flux_hf",
    "energy_lf", "energy_lmid", "energy_mid", "energy_hmid", "energy_hf",
    "onset", "onset_ema", "flux_ema", "flux_lf_ema", "flux_hf_ema",
    "centroid", "flatness", "rolloff", "percussive_ratio", "pulse_clarity",
    "beat_phase_sin", "beat_phase_cos", "beat_accent", "bar_phase", "beat_period_s",
)
if len(BASE92_NAMES) != BASE92_DIM:
    raise RuntimeError(f"Fixed Base92 schema has {len(BASE92_NAMES)} names, expected {BASE92_DIM}")
EXTRA_DIM = 1061
NATIVE_DIM = 139
FPS = 30.0


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _strict_hash(path: Path, expected: str | None, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    if expected is not None and sha(path) != expected:
        raise ValueError(f"{label} SHA256 mismatch: {path}")


def _load_config(path: Path) -> tuple[dict, Path]:
    from lightsem.dance.baseline import load_config

    config, resolved = load_config(path)
    if any(config["addons"][name]["enabled"] for name in ("d4max", "d6")):
        raise ValueError("Causal feature runner requires D4/D6 disabled in the selected config")
    return config, resolved


def _validate_cached_timeline(timeline, config: dict) -> None:
    """Validate the pinned MuQ contract without opening the source waveform."""
    if timeline.metadata.get("intervention") is not None:
        raise ValueError("Cached-only mode refuses an intervention timeline")
    recipe = timeline.metadata.get("recipe")
    expected_recipe = config["muq"]
    if isinstance(recipe, dict) and (
        recipe.get("muq_layer") != expected_recipe["layer"]
        or recipe.get("muq_native_hz") != expected_recipe["native_hz"]
        or recipe.get("muq_chunk_seconds") != expected_recipe["chunk_seconds"]
        or "All-In-One" not in str(recipe.get("structure", ""))
        or "pinned HTDemucs" not in str(recipe.get("separator", ""))
    ):
        raise ValueError("Cached timeline extractor recipe is not the pinned native contract")
    muq = timeline.metadata.get("muq", {})
    receipt = muq.get("model_receipt", {})
    weights = receipt.get("artifacts", {}).get("model.safetensors", {}).get("sha256")
    if (muq.get("representation") != "muq" or muq.get("layer") != expected_recipe["layer"]
            or receipt.get("model_id") != expected_recipe["model_id"]
            or receipt.get("revision") != expected_recipe["revision"]
            or weights != expected_recipe["weights_sha256"]):
        raise ValueError("Cached timeline does not contain the pinned MuQ checkpoint/layer")
    for name in ("input_sha256", "analyzed_waveform_sha256"):
        value = timeline.metadata.get(name)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"Cached-only mode requires timeline metadata {name}")


def _load_cached_stereo_context(timeline, config: dict):
    """Load authenticated stereo context by cached waveform hash only."""
    from lightsem.dance.baseline import sha as baseline_sha
    spec = config.get("stereo_conditioning")
    if not spec or not spec.get("enabled"):
        return None, None
    manifest_path = Path(spec["context_manifest"]).expanduser().resolve()
    if baseline_sha(manifest_path) != spec["context_manifest_sha256"]:
        raise ValueError("Stereo context manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    audio_hash = timeline.metadata["input_sha256"]
    row = next((value for value in manifest.get("rows", [])
                if value.get("audio_sha256") == audio_hash), None)
    if row is None:
        raise FileNotFoundError(f"No authenticated stereo context for cached waveform {audio_hash}")
    context_path = Path(row["context_path"]).expanduser().resolve()
    if baseline_sha(context_path) != row.get("context_sha256"):
        raise ValueError("Stereo context cache hash mismatch")
    with np.load(context_path, allow_pickle=False) as values:
        source_time = np.asarray(values["time30"], dtype=np.float64)
        source = np.asarray(values["fused30"], dtype=np.float32)
    if (source.ndim != 2 or source.shape[1] != int(spec["feature_dim"])
            or len(source_time) != len(source) or not np.isfinite(source).all()
            or not np.isfinite(source_time).all() or np.any(np.diff(source_time) <= 0)):
        raise ValueError("Invalid cached stereo context values/clock")
    target = np.asarray(timeline.time, dtype=np.float64)
    stereo = np.stack([np.interp(target, source_time, source[:, i]) for i in range(source.shape[1])], axis=1).astype(np.float32)
    binding = {"manifest": str(manifest_path), "manifest_sha256": baseline_sha(manifest_path),
               "context": str(context_path), "context_sha256": baseline_sha(context_path),
               "audio_sha256": audio_hash, "schema": manifest.get("schema"),
               "fusion": manifest.get("fusion"), "automatic_for_waveform": bool(manifest.get("automatic_for_waveform")),
               "cached_only": True}
    return stereo, binding


def _load_inputs(audio: Path | None, timeline_path: Path, base92_path: Path, config: dict, *, cached_only: bool = False):
    from lightsem.dance.baseline import validate_music, sha as baseline_sha
    from lightsem.dance.pipeline import validate_base92_clock
    from lightsem.experiments.dynamic_dance.contracts import MusicTimeline

    timeline = MusicTimeline.load(timeline_path)
    if cached_only:
        _validate_cached_timeline(timeline, config)
    else:
        if audio is None:
            raise ValueError("--audio is required unless --cached-only is set")
        validate_music(timeline, audio, config)
    _validate_audio_binding(timeline, base92_path)
    with np.load(base92_path, allow_pickle=False) as values:
        if "x30" not in values or "time30" not in values:
            raise ValueError("Base92 cache must contain x30 and time30")
        base = np.asarray(values["x30"], dtype=np.float32)
        base_time = np.asarray(values["time30"], dtype=np.float64)
    validate_base92_clock(base, base_time, timeline.time)
    audio_hash = timeline.metadata.get("input_sha256") if cached_only else baseline_sha(audio)
    cached = None
    for key, row in config.get("cached_tracks", {}).items():
        if row.get("audio_sha256") == audio_hash:
            cached = row
            break
    if cached is not None:
        _strict_hash(timeline_path, cached["timeline"]["sha256"], "timeline")
        _strict_hash(base92_path, cached["base92"]["sha256"], "Base92")
    return timeline, base, {
        "audio_path": None if cached_only else str(audio),
        "audio_sha256": audio_hash,
        "analyzed_waveform_sha256": timeline.metadata.get("analyzed_waveform_sha256"),
        "raw_waveform_present": bool(audio is not None and Path(audio).is_file()),
        "cached_only": bool(cached_only),
        "timeline_path": str(timeline_path),
        "timeline_sha256": baseline_sha(timeline_path),
        "base92_path": str(base92_path),
        "base92_sha256": baseline_sha(base92_path),
        "cached_track": next((k for k, row in config.get("cached_tracks", {}).items()
                               if row.get("audio_sha256") == audio_hash), None),
    }


def _validate_audio_binding(timeline, base92_path: Path) -> dict:
    """Validate the Base92 receipt without importing the Torch trainer."""
    receipt_path = base92_path.with_suffix(".json")
    digest_path = receipt_path.with_suffix(".json.sha256.json")
    if not receipt_path.is_file() or not digest_path.is_file():
        raise ValueError(f"Authenticated Base92 receipt is missing: {receipt_path}")
    receipt = json.loads(receipt_path.read_text())
    if sha(receipt_path) != json.loads(digest_path.read_text()).get("sha256"):
        raise ValueError("Base92 receipt metadata hash mismatch")
    if receipt.get("kind") != "Base92" or receipt.get("npz_sha256") != sha(base92_path):
        raise ValueError("Unauthenticated or changed Base92 inference features")
    waveform = timeline.metadata.get("analyzed_waveform_sha256")
    if not isinstance(waveform, str) or len(waveform) != 64 or waveform != receipt.get("analyzed_waveform_sha256"):
        raise ValueError("Base92 and MusicTimeline analyze different or unknown waveforms")
    if timeline.metadata.get("intervention") != receipt.get("intervention"):
        raise ValueError("Base92 and MusicTimeline intervention provenance differs")
    declared = timeline.metadata.get("base92", {}).get("npz_sha256", timeline.metadata.get("base92_sha256"))
    if declared is not None and declared != sha(base92_path):
        raise ValueError("Base92 differs from the timeline paired-feature receipt")
    return receipt


def _expected_names() -> list[str]:
    from lightsem.experiments.dynamic_dance.audio import MIXTURE_FIELDS, SECTION_LABELS

    return ([f"muq_{i}" for i in range(MUQ_DIM)]
            + [f"{source}_{field}" for source in SOURCE_NAMES for field in SOURCE_FIELDS]
            + [f"mixture_{name}" for name in MIXTURE_FIELDS]
            + [f"{event}_{side}_s" for event in ("beat", "downbeat", "section")
               for side in ("previous", "next")]
            + [f"section_{label}" for label in SECTION_LABELS])


def _apply_arm(base: np.ndarray, extra: np.ndarray, arm: str,
               base_mean: np.ndarray | None = None,
               extra_mean: np.ndarray | None = None,
               local_seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    base = np.asarray(base, dtype=np.float32).copy()
    extra = np.asarray(extra, dtype=np.float32).copy()
    if base.ndim != 2 or base.shape[1] != BASE92_DIM or extra.ndim != 2 or extra.shape[1] != EXTRA_DIM:
        raise ValueError("Unexpected fixed-C feature dimensions")
    def local(array: np.ndarray, indices: list[int], label: str):
        from lightsem.eval.causal_attribution import support_matched_local_replace
        replaced, replacement = support_matched_local_replace(array, channel_indices=indices, seed=local_seed)
        replacement["changed_groups"] = [label]
        return replaced.astype(np.float32), replacement

    base_groups = {
        "rhythm_phase": [BASE92_NAMES.index(name) for name in
                         ("beat_phase_sin", "beat_phase_cos", "beat_accent", "bar_phase", "beat_period_s")],
        "event": [BASE92_NAMES.index(name) for name in ("onset", "onset_ema", "flux", "flux_ema")],
        "timbre_chroma": [*range(64), *[BASE92_NAMES.index(name) for name in
                         ("centroid", "flatness", "rolloff", "percussive_ratio")]],
    }
    extra_groups = {
        "events": list(range(MUQ_DIM + 16 + 4, MUQ_DIM + 16 + 4 + 6)),
        "style_history": list(range(MUQ_DIM + 16 + 4 + 6, EXTRA_DIM)),
    }
    if arm == "full":
        changed = []
    elif arm == "zero_muq":
        extra[:, :MUQ_DIM] = 0.0
        changed = ["muq_0:1024"]
    elif arm == "zero_base92":
        base[:, :] = 0.0
        changed = ["base92_0:92"]
    elif arm.startswith("zero_base92_"):
        selector = arm[len("zero_base92_"):]
        if selector.isdigit():
            index = int(selector)
            if not 0 <= index < BASE92_DIM:
                raise ValueError(f"Base92 channel index out of range: {index}")
        else:
            if selector not in BASE92_NAMES:
                raise ValueError(f"Unknown Base92 channel: {selector}")
            index = BASE92_NAMES.index(selector)
        base[:, index] = 0.0
        changed = [f"base92_{index}:{BASE92_NAMES[index]}"]
    elif arm.startswith("mean_base92_"):
        selector = arm[len("mean_base92_"):]
        if selector.isdigit():
            index = int(selector)
            if not 0 <= index < BASE92_DIM:
                raise ValueError(f"Base92 channel index out of range: {index}")
        else:
            if selector not in BASE92_NAMES:
                raise ValueError(f"Unknown Base92 channel: {selector}")
            index = BASE92_NAMES.index(selector)
        if base_mean is None or np.asarray(base_mean).shape != (BASE92_DIM,):
            raise ValueError("Mean Base92 replacement requires the checkpoint Base92 normalizer mean")
        base[:, index] = np.asarray(base_mean, dtype=np.float32)[index]
        changed = [f"base92_{index}:{BASE92_NAMES[index]}"]
    elif arm == "mean_muq":
        if extra_mean is None or np.asarray(extra_mean).shape != (EXTRA_DIM,):
            raise ValueError("Mean MuQ replacement requires the checkpoint extra-feature mean")
        extra[:, :MUQ_DIM] = np.asarray(extra_mean, dtype=np.float32)[:MUQ_DIM]
        changed = ["muq_0:1024"]
    elif arm.startswith("local_base92_"):
        selector = arm[len("local_base92_"):]
        if selector in base_groups:
            indices = base_groups[selector]
            label = f"base92_{selector}"
        else:
            if selector.isdigit():
                index = int(selector)
                if not 0 <= index < BASE92_DIM:
                    raise ValueError(f"Base92 channel index out of range: {index}")
            elif selector in BASE92_NAMES:
                index = BASE92_NAMES.index(selector)
            else:
                raise ValueError(f"Unknown local Base92 arm: {arm}")
            indices, label = [index], f"base92_{index}:{BASE92_NAMES[index]}"
        base, replacement = local(base, indices, label)
        changed = replacement["changed_groups"]
    elif arm == "local_muq":
        extra, replacement = local(extra, list(range(MUQ_DIM)), "muq_0:1024")
        changed = replacement["changed_groups"]
    elif arm.startswith("local_extra_"):
        selector = arm[len("local_extra_"):]
        if selector not in extra_groups:
            raise ValueError(f"Unknown local extra arm: {arm}")
        extra, replacement = local(extra, extra_groups[selector], f"extra_{selector}")
        changed = replacement["changed_groups"]
    elif arm == "zero_sources":
        extra[:, MUQ_DIM:MUQ_DIM + 16] = 0.0
        changed = ["drums", "bass", "other", "vocals"]
    elif arm.startswith("zero_source_"):
        source = arm[len("zero_source_"):]
        if source not in SOURCE_NAMES:
            raise ValueError(f"Unknown source arm: {arm}")
        start = MUQ_DIM + SOURCE_NAMES.index(source) * len(SOURCE_FIELDS)
        extra[:, start:start + len(SOURCE_FIELDS)] = 0.0
        changed = [source]
    elif arm == "zero_mixture":
        start = MUQ_DIM + len(SOURCE_NAMES) * len(SOURCE_FIELDS)
        extra[:, start:start + 4] = 0.0
        changed = ["mixture_rms", "mixture_onset", "mixture_centroid", "mixture_flux"]
    elif arm == "zero_events":
        start = MUQ_DIM + len(SOURCE_NAMES) * len(SOURCE_FIELDS) + 4
        extra[:, start:start + 6] = 0.0
        changed = ["beat/downbeat/section previous-next offsets"]
    elif arm == "zero_sections":
        start = MUQ_DIM + len(SOURCE_NAMES) * len(SOURCE_FIELDS) + 4 + 6
        extra[:, start:start + 11] = 0.0
        changed = ["section labels"]
    elif arm == "zero_timing":
        start = MUQ_DIM + len(SOURCE_NAMES) * len(SOURCE_FIELDS)
        extra[:, start:] = 0.0
        changed = ["mixture", "beat/downbeat/section offsets", "section labels"]
    else:
        raise ValueError(f"Unknown arm {arm!r}")
    replacement = "checkpoint TRAIN mean" if arm.startswith("mean_") else (
        "support-matched local" if arm.startswith("local_") else "zero")
    return base, extra, {"arm": arm, "replacement": replacement, "changed_groups": changed}


def _pool_extra(extra: np.ndarray) -> np.ndarray:
    bins = (len(extra) + 14) // 15
    pad = bins * 15 - len(extra)
    padded = np.pad(extra, ((0, pad), (0, 0)))
    counts = np.minimum(15, len(extra) - np.arange(bins) * 15)[:, None]
    return padded.reshape(bins, 15, EXTRA_DIM).sum(1, dtype=np.float32) / counts


def _prepare_generation(model, norms, base: np.ndarray, extra: np.ndarray, stereo: np.ndarray | None,
                        stereo_norms, n: int, noise: Any, *, effort_control=None, repertoire_control=None):
    import torch
    from lightsem.experiments.native_dynamics.dataset import CONTEXT_BINS

    base_mean, base_std = (x.detach().cpu().numpy() for x in norms[0])
    extra_mean, extra_std = (x.detach().cpu().numpy() for x in norms[1])
    device = norms[0][0].device
    base_norm = (base - base_mean) / base_std
    extra_norm = (extra - extra_mean) / extra_std
    bins = (n + 14) // 15
    planner_bins = max(CONTEXT_BINS, bins)
    coarse_raw = _pool_extra(extra)
    coarse_norm = (coarse_raw - extra_mean) / extra_std
    if not np.isfinite(coarse_norm).all():
        raise ValueError("Nonfinite pooled planner input")
    fine = torch.from_numpy(np.concatenate((base_norm, extra_norm), axis=1)).float()[None].to(device)
    coarse = torch.zeros((1, planner_bins, EXTRA_DIM), dtype=torch.float32, device=device)
    coarse[:, :bins] = torch.from_numpy(coarse_norm).float()[None].to(device)
    valid = torch.zeros((1, planner_bins), dtype=torch.bool, device=device)
    valid[:, :bins] = True
    indices = torch.arange(n, dtype=torch.long, device=device)[None]
    noise = noise.to(device)
    stereo_fine = stereo_coarse = stereo_binding = None
    if model.config.stereo_dim:
        if stereo is None or stereo_norms is None:
            raise ValueError("The selected stereo checkpoint requires authenticated stereo context")
        stereo_mean, stereo_std = (x.detach().cpu().numpy() for x in stereo_norms)
        stereo_norm = (stereo - stereo_mean) / stereo_std
        stereo_pool = _pool_extra(stereo) if stereo.shape[1] == EXTRA_DIM else None
        if stereo_pool is None:
            sbins = (len(stereo) + 14) // 15
            spad = np.pad(stereo, ((0, sbins * 15 - len(stereo)), (0, 0)))
            stereo_pool = spad.reshape(sbins, 15, stereo.shape[1]).sum(1) / np.minimum(15, n - np.arange(sbins) * 15)[:, None]
        stereo_coarse_raw = stereo_pool
        stereo_coarse_norm = (stereo_coarse_raw - stereo_mean) / stereo_std
        stereo_fine = torch.from_numpy(stereo_norm).float()[None].to(device)
        stereo_coarse = torch.zeros((1, planner_bins, model.config.stereo_dim), dtype=torch.float32, device=device)
        stereo_coarse[:, :bins] = torch.from_numpy(stereo_coarse_norm).float()[None].to(device)
        stereo_binding = {"stereo_context_sha256": array_sha(stereo), "stereo_dim": int(stereo.shape[1])}
    with torch.inference_mode():
        options = {}
        if effort_control is not None:
            options["effort_control"] = effort_control
        if repertoire_control is not None:
            options["repertoire_control"] = repertoire_control
        native, plan = model.generate(fine, coarse, valid, indices, noise,
                                      stereo_context=stereo_fine, coarse_stereo=stereo_coarse,
                                      **options)
    return native, plan, base_norm, extra_norm, stereo_binding


def _rank(value: np.ndarray) -> int:
    x = np.asarray(value, dtype=np.float64)
    if len(x) > 2048:
        x = x[np.linspace(0, len(x) - 1, 2048).astype(int)]
    x = x - x.mean(0, keepdims=True)
    singular = np.linalg.svd(x, compute_uv=False)
    return int(np.sum(singular > max(float(singular[0]) if len(singular) else 0.0, 1e-12) * 1e-8))


def _body_metrics(world: np.ndarray) -> dict[str, Any]:
    from lightsem.eval.training_health import motion_metrics

    return motion_metrics(world, fps=FPS)


def _effect(full: np.ndarray, candidate: np.ndarray) -> float:
    full_rel = full - full[:, :1]
    cand_rel = candidate - candidate[:, :1]
    return float(np.sqrt(np.mean((cand_rel - full_rel) ** 2)))


def _ratios(candidate: dict, baseline: dict) -> dict[str, float | None]:
    keys = ("speed_p95", "acceleration_raw", "jerk_raw")
    result = {}
    c_speed = candidate.get("speed_p95")
    b_speed = baseline.get("speed_p95")
    result["speed"] = float(c_speed / b_speed) if c_speed is not None and b_speed else None
    for name in ("acceleration", "jerk"):
        c = candidate.get(name + "_raw", {}).get("p95")
        b = baseline.get(name + "_raw", {}).get("p95")
        result[name] = float(c / b) if c is not None and b else None
    return result


def run_song(args, config, config_path):
    import torch
    from lightsem.dance.baseline import load_model, sha as baseline_sha
    from lightsem.experiments.dynamic_dance.audio import model_features
    from lightsem.experiments.dynamic_dance.contracts import DanceResult
    from lightsem.experiments.native_dynamics.evaluation import cpu_noise, setup
    from lightsem.experiments.motion_study.geometry import joints_from_features

    audio = None if args.audio is None else Path(args.audio).expanduser().resolve()
    timeline_path = Path(args.timeline).expanduser().resolve()
    base92_path = Path(args.base92).expanduser().resolve()
    timeline, base, input_identity = _load_inputs(audio, timeline_path, base92_path, config,
                                                  cached_only=args.cached_only)
    n = len(base)
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        n = min(n, int(args.max_frames))
        base = base[:n]
    target_time = np.arange(n, dtype=np.float64) / FPS
    extra, names = model_features(timeline, target_time=target_time)
    if list(names) != _expected_names() or extra.shape != (n, EXTRA_DIM):
        raise ValueError("Native feature schema differs from the fixed 1061-D contract")
    config_path = Path(config_path).resolve()
    model, norms, checkpoint_identity = load_model(config, device=args.device, checkpoint=args.checkpoint)
    if args.cached_only:
        stereo, stereo_identity = _load_cached_stereo_context(timeline, config)
    else:
        from lightsem.dance.pipeline import load_stereo_context
        stereo, stereo_identity = load_stereo_context(audio, timeline, config)
    if stereo is not None and len(stereo) >= n and stereo.shape[1] == model.config.stereo_dim:
        stereo = stereo[:n]
    if stereo is not None and stereo.shape != (n, model.config.stereo_dim):
        raise ValueError("Authenticated stereo context does not match the Base92 clock")
    setup()
    seed = int(args.draw_seed)
    noise = cpu_noise(model.flow, max(int(config["noise_reference_frames"]), n), seed)[:, :n].contiguous()
    noise_np = noise.detach().cpu().numpy().copy()
    arms = tuple(dict.fromkeys(args.arms))
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite output root: {out}")
    out.mkdir(parents=True)
    baseline_world = None
    baseline_motion = None
    arm_receipts = []
    for arm in arms:
        arm_root = out / arm
        arm_root.mkdir()
        base_mean = norms[0][0].detach().cpu().numpy()
        extra_mean = norms[1][0].detach().cpu().numpy()
        arm_base, arm_extra, intervention = _apply_arm(
            base, extra, arm, base_mean=base_mean, extra_mean=extra_mean,
            local_seed=seed)
        native, plan, base_norm, extra_norm, stereo_binding = _prepare_generation(
            model, norms, arm_base, arm_extra, stereo, norms[2] if model.config.stereo_dim else None,
            n, noise)
        native_np = native[0].detach().cpu().numpy().astype(np.float32)
        world_t = joints_from_features(native)[0].detach().cpu().numpy().astype(np.float32)
        contacts = native_np[:, -4:]
        finite = bool(np.isfinite(native_np).all() and np.isfinite(world_t).all())
        motion = _body_metrics(world_t) if finite else {"finite": False}
        if arm == "full":
            baseline_world, baseline_motion = world_t.copy(), motion
        ratios = _ratios(motion, baseline_motion) if baseline_motion is not None else {}
        safety_limits = {"speed": float(args.max_speed_ratio), "acceleration": float(args.max_accel_ratio), "jerk": float(args.max_jerk_ratio)}
        safety_failures = [name for name, ratio in ratios.items()
                           if ratio is not None and ratio > safety_limits[name]]
        if not finite:
            safety_failures.append("nonfinite")
        status = "rejected_raw_safety" if safety_failures else "raw_body_ready"
        repeat_deltas = []
        for repeat in range(max(1, int(args.repeat_count)) - 1):
            repeat_native, _, _, _, _ = _prepare_generation(
                model, norms, arm_base, arm_extra, stereo, norms[2] if model.config.stereo_dim else None,
                n, noise)
            rep = repeat_native[0].detach().cpu().numpy().astype(np.float32)
            repeat_deltas.append({"repeat": repeat + 1,
                                  "max_abs_native": float(np.max(np.abs(rep - native_np))),
                                  "exact_native": bool(np.array_equal(rep, native_np))})
        metadata = {
            "schema_version": 1,
            "kind": "DanceFeatureCausalArm",
            "song_label": args.label,
            "audio": input_identity,
            "baseline_config": str(config_path),
            "baseline_config_sha256": baseline_sha(config_path),
            "checkpoint": checkpoint_identity,
            "draw_seed": seed,
            "noise_sha256": array_sha(noise_np),
            "noise_reference_frames": int(noise_np.shape[1]),
            "feature_schema_sha256": hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest(),
            "feature_names": names,
            "intervention": intervention,
            "stereo": stereo_identity,
            "stereo_binding": stereo_binding,
            "raw_safety": {"status": status, "failures": safety_failures,
                            "ratios_vs_full": ratios, "limits": safety_limits},
            "metrics": {"root_relative_articulation_rms_vs_full": 0.0 if arm == "full" else _effect(baseline_world, world_t),
                        "motion": motion, "native_effective_rank": _rank(native_np)},
            "noise_floor": {"repeat_count": int(args.repeat_count), "repeats": repeat_deltas,
                             "pass": all(row["exact_native"] for row in repeat_deltas)},
            "scope": "Raw native 30 Hz body only; no mapper, interpolation, DMX or video",
            "cached_only": bool(args.cached_only),
            "coverage_frames": int(n),
            "coverage_seconds": float(n / FPS),
        }
        if finite:
            result = DanceResult(time=target_time, world=world_t, contacts=contacts, native=native_np,
                                 metadata=metadata)
            result.save(arm_root / "body.npz")
        else:
            write_npz(arm_root / "raw_output.npz", time=target_time, native=native_np,
                      world=world_t, contacts=contacts)
        write_npz(arm_root / "conditioning.npz", time=target_time, base92=arm_base,
                  extra=arm_extra, base92_normalized=base_norm, extra_normalized=extra_norm,
                  noise=noise_np,
                  planner_conditioning=np.asarray(plan["conditioning"][0, :((n + 14) // 15)].cpu()))
        write_json(arm_root / "RECEIPT.json", metadata)
        arm_receipts.append({"arm": arm, "status": status, "path": str(arm_root),
                             "receipt_sha256": sha(arm_root / "RECEIPT.json"),
                             "body_sha256": sha(arm_root / "body.npz") if (arm_root / "body.npz").exists() else None})
    receipt = {
        "schema_version": 1,
        "protocol": "dance-feature-causal-fixed-c-cpu-20261027-v1",
        "status": "diagnostic_only" if args.cached_only else "complete",
        "qualification_status": "unqualified_missing_raw_waveform" if args.cached_only else "diagnostic_only",
        "song": args.label,
            "device": args.device,
        "arms": arm_receipts,
        "input_identity": input_identity,
        "baseline_config": {"path": str(config_path), "sha256": baseline_sha(config_path)},
        "checkpoint": checkpoint_identity,
        "draw_seed": seed,
        "repeat_count": int(args.repeat_count),
        "max_frames": None if args.max_frames is None else int(args.max_frames),
        "no_gpu": args.device == "cpu",
        "cached_only": bool(args.cached_only),
        "raw_waveform_required_for_own_song_recompute": bool(args.cached_only),
        "downstream": "blocked until raw safety/collapse audit; no mapper/DMX/video",
    }
    write_json(out / "CAUSAL_RECEIPT.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path,
                        help="Original waveform; required unless --cached-only is set")
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--base92", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="song")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                        help="comma-separated arms: full,zero_muq,zero_base92,zero_base92_<name|index>,mean_base92_<name|index>,zero_sources,zero_source_<name>")
    parser.add_argument("--draw-seed", type=int, default=7001)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Native forward device; CPU preserves historical replay, CUDA accelerates full arm matrices")
    parser.add_argument("--repeat-count", type=int, default=2)
    parser.add_argument("--max-frames", type=int, help="optional short cached-window diagnostic")
    parser.add_argument("--max-speed-ratio", type=float, default=1.5)
    parser.add_argument("--max-accel-ratio", type=float, default=2.0)
    parser.add_argument("--max-jerk-ratio", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true", help="validate pinned inputs without loading weights or writing artifacts")
    parser.add_argument("--cached-only", action="store_true",
                        help="Use authenticated timeline/Base92/stereo caches without opening the raw waveform")
    args = parser.parse_args(argv)
    if args.repeat_count < 1 or args.draw_seed < 0:
        raise SystemExit("repeat-count must be >=1 and draw-seed must be nonnegative")
    args.arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    if not args.arms:
        raise SystemExit("at least one arm is required")
    if "full" not in args.arms:
        raise SystemExit("the full arm is required as the matched raw-body reference")
    if args.audio is None and not args.cached_only:
        raise SystemExit("--audio is required unless --cached-only is set")
    config, config_path = _load_config(args.baseline.resolve())
    if args.dry_run:
        _load_inputs(None if args.audio is None else args.audio.resolve(), args.timeline.resolve(),
                     args.base92.resolve(), config, cached_only=args.cached_only)
        print(json.dumps({"status": "validated", "device": "cpu", "arms": args.arms,
                          "cached_only": bool(args.cached_only),
                          "baseline": str(config_path)}, sort_keys=True))
        return
    result = run_song(args, config, config_path)
    print(json.dumps({"status": result["status"], "song": result["song"],
                      "arms": result["arms"], "out": str(Path(args.out).resolve())}, sort_keys=True))


if __name__ == "__main__":
    main()
