"""Paper-derived causal diagnostics for the frozen LightSem pipeline.

The functions in this module are deliberately model agnostic.  They consume
saved factual/counterfactual arrays and return auditable measurements; they do
not generate motion, smooth bodies, retime signals, or infer causality from a
Jacobian/CKA score.  FANS-style neighbourhood sampling and interchange
metrics are screening tools.  Final claims still require the paired forward
intervention and the raw-safety audit.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np

from .music_motion import synchrony_report
from .training_health import motion_metrics, paired_raw_safety_gate

EPS = 1e-12


def _finite(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return array


def _body(value: Any, name: str = "body") -> np.ndarray:
    array = _finite(value, name)
    if array.ndim == 2 and array.shape[-1] == 3:
        array = array[:, None, :]
    if array.ndim != 3 or array.shape[-1] != 3 or array.shape[0] < 4:
        raise ValueError(f"{name} must have shape (T,J,3), T >= 4")
    return array


def rms(value: Any) -> float:
    array = _finite(value, "value")
    return float(np.sqrt(np.mean(array * array)))


def linear_cka(first: Any, second: Any) -> dict[str, Any]:
    """Compute linear CKA as a routing screen, never as a causal verdict."""
    x, y = _finite(first, "first"), _finite(second, "second")
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("CKA inputs must be 2-D with the same non-empty sample axis")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    k, l = x @ x.T, y @ y.T
    hsic = float(np.sum(k * l))
    denom = float(np.sqrt(np.sum(k * k) * np.sum(l * l)))
    return {
        "linear_cka": hsic / max(denom, EPS),
        "finite": True,
        "scope": "routing/similarity screen; matched forward intervention required for causal attribution",
    }


def finite_difference_sensitivity_screen(
    output_before: Any,
    output_after: Any,
    input_before: Any,
    input_after: Any,
) -> dict[str, Any]:
    """Estimate local output/input sensitivity from paired finite differences."""
    y0, y1 = _finite(output_before, "output_before"), _finite(output_after, "output_after")
    x0, x1 = _finite(input_before, "input_before"), _finite(input_after, "input_after")
    if y0.shape != y1.shape or x0.shape != x1.shape:
        raise ValueError("paired finite-difference arrays must have matching shapes")
    input_delta, output_delta = x1 - x0, y1 - y0
    return {
        "input_delta_rms": rms(input_delta),
        "output_delta_rms": rms(output_delta),
        "local_gain": rms(output_delta) / max(rms(input_delta), EPS),
        "scope": "finite-difference Jacobian screen; not a causal verdict",
    }


def conditional_dependence_screen(
    features: Any,
    target: Any,
    condition: Any | None = None,
) -> dict[str, Any]:
    """Residualized correlation proxy for CMI-style feature screening.

    This intentionally avoids naming the result CMI: it is a linear
    conditional-dependence proxy used only to shortlist groups for forward
    intervention.  A zero/low score is not evidence that a feature is unused.
    """
    x, y = _finite(features, "features"), _finite(target, "target").reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("features must be 2-D with the same sample axis as target")
    if condition is None:
        z = np.ones((x.shape[0], 1), dtype=np.float64)
    else:
        z = _finite(condition, "condition")
        if z.ndim == 1:
            z = z[:, None]
        if z.ndim != 2 or z.shape[0] != x.shape[0]:
            raise ValueError("condition must share the feature sample axis")
        z = np.column_stack((np.ones(len(z)), z))
    coef_y, *_ = np.linalg.lstsq(z, y, rcond=None)
    y_res = y - z @ coef_y
    scores = []
    for index in range(x.shape[1]):
        coef_x, *_ = np.linalg.lstsq(z, x[:, index], rcond=None)
        x_res = x[:, index] - z @ coef_x
        den = np.linalg.norm(x_res) * np.linalg.norm(y_res)
        scores.append(float(np.dot(x_res, y_res) / den) if den > EPS else 0.0)
    scores_array = np.asarray(scores, dtype=np.float64)
    return {
        "scores": scores_array,
        "absolute_score_mean": float(np.mean(np.abs(scores_array))),
        "absolute_score_max": float(np.max(np.abs(scores_array))),
        "conditioned": condition is not None,
        "scope": "linear conditional-dependence proxy; not strict CMI and not causal evidence",
    }


def root_relative(body: Any) -> np.ndarray:
    """Return raw root-relative positions without filtering or retiming."""
    array = _body(body)
    return array - array[:, :1, :]


def support_matched_local_replace(
    values: Any,
    *,
    channel_indices: Sequence[int] | None = None,
    window: int = 15,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace selected channels with values from a local temporal support.

    The donor is sampled from the same channel and a bounded neighbourhood,
    excluding the factual frame.  This keeps the intervention closer to the
    observed feature support than zero masking.  The operation is deterministic
    for a fixed seed and never modifies the input array.
    """
    array = _finite(values, "values")
    if array.ndim != 2 or array.shape[0] < 2:
        raise ValueError("values must have shape (T,D), T >= 2")
    if isinstance(window, bool) or int(window) < 1:
        raise ValueError("window must be a positive integer")
    indices = list(range(array.shape[1])) if channel_indices is None else [int(i) for i in channel_indices]
    if any(i < 0 or i >= array.shape[1] for i in indices):
        raise ValueError("channel index outside values")
    result = array.copy()
    rng = np.random.default_rng(seed)
    n = array.shape[0]
    for t in range(n):
        lo, hi = max(0, t - int(window)), min(n, t + int(window) + 1)
        candidates = np.arange(lo, hi, dtype=int)
        candidates = candidates[candidates != t]
        if candidates.size == 0:
            continue
        donor = int(rng.choice(candidates))
        result[t, indices] = array[donor, indices]
    return result, {
        "replacement": "support_matched_local",
        "window_frames": int(window),
        "seed": int(seed),
        "channel_indices": indices,
        "self_donor_forbidden": True,
    }


def mean_replace(values: Any, mean: Any, *, channel_indices: Sequence[int] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace selected channels with a fixed training-support mean."""
    array = _finite(values, "values")
    center = _finite(mean, "mean").reshape(-1)
    if array.ndim != 2 or center.shape != (array.shape[1],):
        raise ValueError("mean must have one value per feature channel")
    indices = list(range(array.shape[1])) if channel_indices is None else [int(i) for i in channel_indices]
    if any(i < 0 or i >= array.shape[1] for i in indices):
        raise ValueError("channel index outside values")
    result = array.copy()
    result[:, indices] = center[indices]
    return result, {
        "replacement": "support_matched_train_mean",
        "channel_indices": indices,
    }


def fans_pns(
    factual_success: Any,
    removed_success: Any,
    retained_success: Any,
) -> dict[str, Any]:
    """Compute a paired FANS-style necessity/sufficiency score.

    Inputs are boolean arrays over matched examples.  ``factual_success`` is
    the target behavior on the factual input, ``removed_success`` is the same
    target after removing the candidate feature, and ``retained_success`` is
    the target after retaining the candidate in a conditional replacement.
    The returned PNS is the fraction that is both necessary and sufficient in
    the paired sample.  It ranks interventions; it is not a standalone causal
    verdict.
    """
    factual = np.asarray(factual_success, dtype=bool)
    removed = np.asarray(removed_success, dtype=bool)
    retained = np.asarray(retained_success, dtype=bool)
    if factual.shape == () or factual.shape != removed.shape or factual.shape != retained.shape:
        raise ValueError("FANS success arrays must have the same non-scalar shape")
    necessity = factual & ~removed
    sufficiency = retained & ~removed
    pns = necessity & sufficiency
    return {
        "count": int(factual.size),
        "necessity_rate": float(np.mean(necessity)),
        "sufficiency_rate": float(np.mean(sufficiency)),
        "pns": float(np.mean(pns)),
        "scope": "paired conditional neighbourhood ranking; forward intervention required for causal claim",
    }


def factorial_effects(
    factual: Any,
    audio_only: Any,
    body_only: Any,
    both: Any,
) -> dict[str, Any]:
    """Decompose fixed-body/audio effects into direct, mediated and interaction terms."""
    f, a, b, ab = (_finite(value, name) for value, name in (
        (factual, "factual"), (audio_only, "audio_only"),
        (body_only, "body_only"), (both, "both")))
    if not (f.shape == a.shape == b.shape == ab.shape):
        raise ValueError("factorial arrays must have identical shapes")
    direct = a - f
    mediated = b - f
    total = ab - f
    interaction = total - direct - mediated
    return {
        "direct": direct,
        "mediated": mediated,
        "total": total,
        "interaction": interaction,
        "direct_rms": rms(direct),
        "mediated_rms": rms(mediated),
        "total_rms": rms(total),
        "interaction_rms": rms(interaction),
        "scope": "computational factorial decomposition; not a natural-effect identification claim",
    }


def interchange_report(
    factual: Any,
    patched: Any,
    *,
    target_mask: Any,
    off_target_mask: Any,
) -> dict[str, Any]:
    """Report target Cause and off-target Isolate for an interchange patch."""
    base, changed = _finite(factual, "factual"), _finite(patched, "patched")
    if base.shape != changed.shape:
        raise ValueError("factual and patched arrays must have identical shapes")
    target = np.asarray(target_mask, dtype=bool)
    off = np.asarray(off_target_mask, dtype=bool)
    if target.shape != base.shape or off.shape != base.shape or not target.any():
        raise ValueError("masks must match arrays and target_mask must be non-empty")
    delta = changed - base
    cause = rms(delta[target])
    isolate_delta = rms(delta[off]) if off.any() else 0.0
    return {
        "cause": cause,
        "isolate_off_target": float(max(0.0, 1.0 - isolate_delta / max(cause, EPS))),
        "off_target_rms": isolate_delta,
        "target_count": int(target.sum()),
        "off_target_count": int(off.sum()),
        "scope": "target-preservation and off-target isolation; random-location controls remain required",
    }


def body_intervention_report(
    factual: Any,
    candidate: Any,
    *,
    fps: float = 30.0,
    audio: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure raw native-body effects and optional musical structure."""
    f, c = _body(factual, "factual_body"), _body(candidate, "candidate_body")
    if f.shape != c.shape:
        raise ValueError("factual and candidate bodies must have identical shapes")
    f_rel, c_rel = root_relative(f), root_relative(c)
    result: dict[str, Any] = {
        "shape": list(f.shape),
        "finite": bool(np.isfinite(f).all() and np.isfinite(c).all()),
        "root_relative_articulation_rms": rms(c_rel - f_rel),
        "factual_raw": motion_metrics(f, fps=fps),
        "candidate_raw": motion_metrics(c, fps=fps),
        "scope": "raw 30-Hz body before mapper/interpolation/DMX/video",
    }
    if audio is not None:
        result["factual_music_motion"] = synchrony_report(f, audio, fps=fps, n_null=50, seed=seed)
        result["candidate_music_motion"] = synchrony_report(c, audio, fps=fps, n_null=50, seed=seed)
        result["phrase_delta"] = {
            "recurrence": (
                result["candidate_music_motion"]["phrase_structure"].get("recurrence_correlation")
                - result["factual_music_motion"]["phrase_structure"].get("recurrence_correlation")
                if result["candidate_music_motion"]["phrase_structure"].get("recurrence_correlation") is not None
                and result["factual_music_motion"]["phrase_structure"].get("recurrence_correlation") is not None
                else None
            ),
            "novelty": (
                result["candidate_music_motion"]["phrase_structure"].get("novelty_correlation")
                - result["factual_music_motion"]["phrase_structure"].get("novelty_correlation")
                if result["candidate_music_motion"]["phrase_structure"].get("novelty_correlation") is not None
                and result["factual_music_motion"]["phrase_structure"].get("novelty_correlation") is not None
                else None
            ),
        }
    return result


def _circular_angle_delta(a: np.ndarray, b: np.ndarray, ranges: tuple[float, float]) -> np.ndarray:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out = np.empty_like(delta)
    for axis, span in enumerate(ranges):
        out[..., axis] = ((delta[..., axis] + span / 2.0) % span) - span / 2.0
    return out


def decoded_dmx_intervention_report(
    factual: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    angle_unit: str = "degrees",
    angle_ranges_deg: tuple[float, float] = (360.0, 180.0),
    exact_streams: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Compare decoded DMX endpoints without using coarse/fine byte deltas."""
    required = ("pan", "tilt", "dimmer")
    if any(key not in factual or key not in candidate for key in required):
        raise ValueError("decoded endpoint maps require pan, tilt and dimmer")
    pan_f, pan_c = _finite(factual["pan"], "factual.pan"), _finite(candidate["pan"], "candidate.pan")
    tilt_f, tilt_c = _finite(factual["tilt"], "factual.tilt"), _finite(candidate["tilt"], "candidate.tilt")
    if not (pan_f.shape == pan_c.shape == tilt_f.shape == tilt_c.shape):
        raise ValueError("decoded pan/tilt arrays must have identical shapes")
    if angle_unit == "normalized":
        pan_f, pan_c = pan_f * angle_ranges_deg[0], pan_c * angle_ranges_deg[0]
        tilt_f, tilt_c = tilt_f * angle_ranges_deg[1], tilt_c * angle_ranges_deg[1]
    elif angle_unit != "degrees":
        raise ValueError("angle_unit must be 'degrees' or 'normalized'")
    delta = _circular_angle_delta(
        np.stack((pan_c, tilt_c), axis=-1),
        np.stack((pan_f, tilt_f), axis=-1),
        angle_ranges_deg,
    )
    angular = np.linalg.norm(delta, axis=-1)
    candidate_dimmer = _finite(candidate["dimmer"], "candidate.dimmer")
    factual_dimmer = _finite(factual["dimmer"], "factual.dimmer")
    if candidate_dimmer.shape != factual_dimmer.shape:
        raise ValueError("factual and candidate dimmer arrays must have identical shapes")
    result: dict[str, Any] = {
        "angular_rms_deg": rms(angular),
        "pan_rms_deg": rms(delta[..., 0]),
        "tilt_rms_deg": rms(delta[..., 1]),
        "brightness_rms": rms(candidate_dimmer - factual_dimmer),
        "finite": bool(np.isfinite(angular).all()),
        "scope": "decoded angular endpoints; no raw DMX coarse/fine byte interpretation",
    }
    if "rgb" in factual and "rgb" in candidate:
        result["rgb_rms"] = rms(_finite(candidate["rgb"], "candidate.rgb") - _finite(factual["rgb"], "factual.rgb"))
    if "luma" in factual and "luma" in candidate:
        result["luma_rms"] = rms(_finite(candidate["luma"], "candidate.luma") - _finite(factual["luma"], "factual.luma"))
    if "events" in factual and "events" in candidate:
        result["event_delta"] = float(np.sum(np.asarray(candidate["events"], dtype=bool)) - np.sum(np.asarray(factual["events"], dtype=bool)))
    if exact_streams is not None:
        f_stream, c_stream = (_finite(value, name) for value, name in zip(exact_streams, ("factual_streams", "candidate_streams")))
        if f_stream.shape != c_stream.shape:
            raise ValueError("factual and candidate streams must have identical shapes")
        hashes = []
        duplicate_groups = []
        for stream in (f_stream, c_stream):
            keys: dict[bytes, list[int]] = {}
            for idx in range(stream.shape[1]):
                key = np.ascontiguousarray(stream[:, idx]).tobytes()
                keys.setdefault(key, []).append(idx)
            duplicate_groups.append([group for group in keys.values() if len(group) > 1])
            hashes.append([
                hashlib.sha256(np.ascontiguousarray(stream[:, idx]).tobytes()).hexdigest()
                for idx in range(stream.shape[1])
            ])
        result["exact_duplicate_groups"] = {"factual": duplicate_groups[0], "candidate": duplicate_groups[1]}
        result["exact_stream_equal"] = bool(np.array_equal(f_stream, c_stream))
        result["stream_hash_count"] = [len(set(row)) for row in hashes]
    return result


@dataclass(frozen=True)
class ProvenanceRequirement:
    """Required hash-bound field for a causal manifest."""

    name: str
    description: str


REQUIRED_PROVENANCE = (
    ProvenanceRequirement("waveform_sha256", "own-song waveform hash"),
    ProvenanceRequirement("feature_sha256", "MuQ/Base92 feature hash"),
    ProvenanceRequirement("checkpoint_sha256", "native checkpoint hash"),
    ProvenanceRequirement("seed", "random seed/noise identity"),
    ProvenanceRequirement("mapper_id", "fixed mapper identity"),
    ProvenanceRequirement("renderer_config_sha256", "renderer/DMX configuration hash"),
)


def validate_provenance(record: Mapping[str, Any], *, allow_missing: bool = False) -> dict[str, Any]:
    """Validate explicit provenance keys and return a machine-readable receipt."""
    missing = [item.name for item in REQUIRED_PROVENANCE if item.name not in record]
    invalid = [item.name for item in REQUIRED_PROVENANCE if item.name in record and record[item.name] in (None, "")]
    if (missing or invalid) and not allow_missing:
        raise ValueError(f"missing/empty causal provenance: {missing + invalid}")
    return {
        "complete": not missing and not invalid,
        "missing": missing,
        "invalid": invalid,
        "required": [item.name for item in REQUIRED_PROVENANCE],
    }
