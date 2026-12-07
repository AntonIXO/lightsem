"""One-to-one timing diagnostics for point events and successive pipeline seams."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def match(reference, observed, tolerance):
    """Maximize cardinality, then minimize total absolute timestamp error."""
    reference, observed = np.asarray(reference), np.asarray(observed)
    if not len(reference) or not len(observed):
        return np.empty((0, 2), dtype=int)
    distances = np.abs(reference[:, None] - observed[None, :])
    # A dummy match must cost more than all admissible timing errors combined.
    penalty = (1 + min(distances.shape)) * (tolerance + 1e-12)
    cost = np.full((len(reference), len(observed) + len(reference)), penalty)
    cost[:, :len(observed)] = np.where(distances <= tolerance + 1e-12, distances, 2 * penalty)
    rows, cols = linear_sum_assignment(cost)
    keep = cols < len(observed)
    return np.column_stack((rows[keep], cols[keep]))


def summarize(reference, observed, pairs):
    """Errors are conditional on matching. Counts and F1 include misses and extras."""
    ref_idx, obs_idx = pairs.T
    lag = observed[obs_idx] - reference[ref_idx]
    adjacent = (np.diff(ref_idx) == 1) & (np.diff(obs_idx) > 0)
    return {
        "reference_count": len(reference),
        "observed_count": len(observed),
        "matches": len(pairs),
        "precision": len(pairs) / len(observed) if len(observed) else None,
        "recall": len(pairs) / len(reference) if len(reference) else None,
        "f1": 2 * len(pairs) / (len(reference) + len(observed))
        if (len(reference) + len(observed)) else None,
        "median_signed_ms": float(1000 * np.median(lag)) if len(lag) else None,
        "mae_ms": float(1000 * np.mean(np.abs(lag))) if len(lag) else None,
        "p90_absolute_ms": float(1000 * np.quantile(np.abs(lag), 0.9)) if len(lag) else None,
        "consecutive_interval_mae_ms": float(1000 * np.mean(np.abs(np.diff(lag)[adjacent])))
        if adjacent.any() else None,
    }


def within(time, bounds):
    return (time >= bounds[0]) & (time < bounds[1])


def peaks(time, values, bounds, separation_s):
    """Detect peaks on the signal clock, without using reference timestamps."""
    keep = within(time, bounds)
    if keep.sum() < 3:
        return np.empty(0)
    fps = 1 / np.median(np.diff(time))
    low, high = np.quantile(values[keep], [0.1, 0.9])
    prominence = 0.25 * (high - low)
    # A sparse impulse train may have P90 == P10. Flat plateaus still yield no peaks.
    idx = find_peaks(values, distance=max(1, int(np.ceil(separation_s * fps - 1e-9))),
                     prominence=max(1e-12, prominence))[0]
    return time[idx[keep[idx]]]


def rates(time, values):
    midpoint = (time[:-1] + time[1:]) / 2
    velocity = np.diff(np.asarray(values, dtype=float), axis=0) / np.diff(time)[:, None, None]
    return midpoint, np.linalg.norm(velocity, axis=-1)


def rms_by_time(values):
    return np.sqrt(np.mean(np.square(values), axis=1))


def body_speed(time, world):
    midpoint, joint_speed = rates(time, world[:, 1:] - world[:, :1])
    return midpoint, rms_by_time(joint_speed)


def novelty(time, values):
    """Contrast the previous and next 1.5 s of an activity envelope."""
    width = int(round(1.5 / np.median(np.diff(time))))
    index = np.arange(width, len(time) - width + 1)
    cumulative = np.r_[0.0, np.cumsum(values)]
    score = np.abs(cumulative[index + width] - 2 * cumulative[index] + cumulative[index - width]) / width
    return (time[index - 1] + time[index]) / 2, score


def phase_nulls(observed, block_edges):
    """Rotate events within blocks, preserving the event count in each block."""
    block = np.searchsorted(block_edges, observed, side="right") - 1
    starts = block_edges[block]
    widths = block_edges[block + 1] - starts
    for fraction in np.linspace(0.07, 0.93, 24):
        yield np.sort(starts + (observed - starts + widths * fraction) % widths)


def score(reference, observed, tolerance, block_edges):
    pairs = match(reference, observed, tolerance)
    out = summarize(reference, observed, pairs)
    denominator = len(reference) + len(observed)
    if denominator:
        null = [2 * len(match(reference, t, tolerance)) / denominator for t in phase_nulls(observed, block_edges)]
        out.update(null_f1_median=float(np.median(null)), null_f1_p95=float(np.quantile(null, 0.95)))
        out["f1_excess"] = out["f1"] - out["null_f1_median"]
    return out, pairs


def check_matcher():
    """Known delayed train, event missing, one unrelated event and a greedy trap."""
    labels = np.array([3., 4., 5., 6.])
    observed = np.array([3.125, 4.125, 6.125, 6.5])
    result = summarize(labels, observed, match(labels, observed, 0.125))
    assert result["matches"] == 3 and result["f1"] == 0.75
    assert result["median_signed_ms"] == 125 and result["mae_ms"] == 125
    assert np.array_equal(match(np.array([1., 1.14]), np.array([0.89, 1.03]), 0.12), [[0, 0], [1, 1]])
    assert not len(match(labels, [], 0.125))
    return result
