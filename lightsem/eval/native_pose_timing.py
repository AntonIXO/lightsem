"""Compare native and AIST++ limb motion on the original song clock, before mapping."""
from __future__ import annotations

import numpy as np


# Each schema is ordered hips, shoulders, wrists, elbows, knees, ankles, left first.
_SMPL = [1, 2, 16, 17, 20, 21, 18, 19, 4, 5, 7, 8]
_COCO = [11, 12, 5, 6, 9, 10, 7, 8, 13, 14, 15, 16]
_REGIONS = ("wrists", "elbows", "knees", "ankles")
_BIN = 0.5
_MIN_BINS = 8


def _check_clock(time, positions, joints):
    time, positions = np.asarray(time, dtype=np.float64), np.asarray(positions, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0) or positions.shape != (len(time), joints, 3)):
        raise ValueError(f"Expected strictly increasing timestamps and a {joints}-joint XYZ array")
    return time, positions


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.full_like(vectors, np.nan), where=length > 1e-12)


def _features(time, positions, schema, edges, hz):
    pose = positions[:, schema]
    pelvis = pose[:, :2].mean(axis=1)
    relative = pose[:, 4:] - pelvis[:, None]
    dt = np.diff(time)
    velocity = np.diff(relative, axis=0) / dt[:, None, None]

    # Integrate each sample interval exactly into the overlapping half-second
    # bins. Missing joints or dropped ticks never get interpreted as movement.
    at = np.clip(np.searchsorted(time, edges, side="right") - 1, 0, len(dt) - 1)
    def bin_average(samples):
        data = samples.reshape(len(dt), -1)
        valid = np.isfinite(data) & (dt[:, None] <= 1.5 / hz)
        def integral(values):
            sums = np.concatenate([np.zeros((1, values.shape[1])),
                                   np.cumsum(values * dt[:, None], axis=0)])
            return sums[at] + values[at] * (edges - time[at])[:, None]
        duration = np.diff(integral(valid), axis=0)
        means = np.diff(integral(np.where(valid, data, 0.)), axis=0) / _BIN
        return np.where(duration >= _BIN - 1e-8, means, np.nan).reshape(len(edges) - 1, *samples.shape[1:])

    # A bilateral region's speed is RMS across both sides and physical time.
    energy = np.sum(velocity**2, axis=-1).reshape(len(dt), 4, 2).mean(axis=-1)
    log_speed = np.log(np.maximum(np.sqrt(np.maximum(bin_average(energy), 0.)), 1e-12))

    # Express each root-relative velocity in the dancer's anatomical basis at
    # the interval midpoint. This permits proper rotations between capture rigs.
    mid = (pose[:-1, :4] + pose[1:, :4]) / 2
    lateral = _unit(mid[:, 0] - mid[:, 1])
    up = mid[:, 2:4].mean(axis=1) - mid[:, :2].mean(axis=1)
    vertical = _unit(up - np.sum(up * lateral, axis=-1, keepdims=True) * lateral)
    basis = np.stack([lateral, vertical, np.cross(lateral, vertical)], axis=1)
    local_velocity = np.einsum("tjc,tac->tja", velocity, basis)
    direction = _unit(bin_average(local_velocity)).reshape(len(edges) - 1, 4, 2, 3)
    return log_speed, direction


def _correlation(a, b):
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _mean(values):
    good = [item for item in values if item is not None]
    return float(np.mean(good)) if good else None


def pose_timing(world30, time30, pose_path, *, offset_s=0.0):
    """Score correct versus quarter-shifted limb timing on the overlap.

    offset_s is the song timestamp for the first observed pose sample.
    Speeds use native 30 Hz and original observed 60 Hz finite differences.
    Constant regions yield a missing Pearson score. The null is a positive
    circular shift by floor(n_bins / 4); aligned and shifted estimates share
    the same valid windows, including when observations have gaps.
    """
    time, world = _check_clock(time30, world30, 22)
    with np.load(pose_path, allow_pickle=False) as data:
        obs_t, obs = _check_clock(data["time60"], data["world_coco17"], 17)
    if not np.isfinite(offset_s):
        raise ValueError("The observed take needs a finite origin in song time")
    obs_t = obs_t - obs_t[0] + offset_s
    # Bins align to integer multiples of 0.5 on the original full-song clock.
    first = int(np.ceil(max(time[0], obs_t[0]) / _BIN - 1e-9))
    last = int(np.floor(min(time[-1], obs_t[-1]) / _BIN + 1e-9))
    count = max(0, last - first)
    out = dict(aligned=None, shifted=None, timing_margin=None, direction_margin=None,
               direction_aligned=None, direction_shifted=None, regions={}, offset_s=float(offset_s),
               bin_seconds=_BIN, complete_bins=count, shift_bins=count // 4,
               interval_s=[first * _BIN, last * _BIN] if count else None, min_paired_bins=_MIN_BINS)
    if count < _MIN_BINS:
        return {**out, "status": "insufficient_overlapping_bins"}
    edges = np.arange(first, last + 1) * _BIN
    native_speed, native_dir = _features(time, world, _SMPL, edges, 30)
    obs_speed, obs_dir = _features(obs_t, obs, _COCO, edges, 60)
    shifted_speed = np.roll(obs_speed, count // 4, axis=0)
    shifted_dir = np.roll(obs_dir, count // 4, axis=0)
    cosine = np.sum(native_dir * obs_dir, axis=-1)
    null_cosine = np.sum(native_dir * shifted_dir, axis=-1)
    for col, name in enumerate(_REGIONS):
        a, b, control = native_speed[:, col], obs_speed[:, col], shifted_speed[:, col]
        mask = np.isfinite(a) & np.isfinite(b) & np.isfinite(control)
        row = dict(speed_bins=int(mask.sum()), aligned=None, shifted=None,
                   direction_aligned=None, direction_shifted=None)
        if mask.sum() >= _MIN_BINS:
            corr, null = _correlation(a[mask], b[mask]), _correlation(a[mask], control[mask])
            if corr is not None and null is not None:
                row.update(aligned=corr, shifted=null)
        # Direction is a bilateral measure too. Exclude bins in which either
        # side has no defined direction in any of the three series.
        valid_dir = (np.isfinite(cosine[:, col]) & np.isfinite(null_cosine[:, col])).all(axis=1)
        row["direction_bins"] = int(valid_dir.sum())
        if valid_dir.sum() >= _MIN_BINS:
            row.update(direction_aligned=float(cosine[valid_dir, col].mean()),
                       direction_shifted=float(null_cosine[valid_dir, col].mean()))
        out["regions"][name] = row
    for name in ("aligned", "shifted", "direction_aligned", "direction_shifted"):
        out[name] = _mean([row[name] for row in out["regions"].values()])
    if out["aligned"] is not None:
        out["timing_margin"] = out["aligned"] - out["shifted"]
    if out["direction_aligned"] is not None:
        out["direction_margin"] = out["direction_aligned"] - out["direction_shifted"]
    return {**out, "status": "measured" if out["timing_margin"] is not None else "insufficient_timing_variation"}
