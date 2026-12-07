"""Frozen V7 TRAIN scoring for the native conditional prior. No fitting or inference."""
from __future__ import annotations

import numpy as np


_UPPER = ('wrists', 'elbows')
_PHYSICAL_MAX = {'raw_relative_jerk_p95_m_s3': 1.25, 'high_frequency_residual_RMS_m': 1.25,
                 'root_vertical_fast_residual_RMS_m': 1.25}
_PHYSICAL_MIN = {'raw_relative_speed_mean_m_s': .8, 'low_frequency_speed_spread_m_s': .8}


def nearest_truth_donors(fd_inputs):
    """Closest whole-song BeatThis BPM from another canonical recording group."""
    bpm = {}
    for song, entry in fd_inputs.items():
        beats = np.asarray(entry['audio']['beats'], dtype=float)
        if beats.ndim != 1 or len(beats) < 2 or not np.isfinite(beats).all() or np.any(np.diff(beats) <= 0):
            raise ValueError(f'{song} lacks a usable whole-song beat series')
        bpm[song] = 60. / float(np.median(np.diff(beats)))
    result = {}
    for song, entry in fd_inputs.items():
        eligible = [other for other, item in fd_inputs.items() if item['group'] != entry['group']]
        if not eligible:
            raise ValueError(f'{song} lacks an independent donor')
        distances = {other: abs(bpm[other] - bpm[song]) for other in eligible}
        nearest = min(distances.values())
        tied = [other for other in eligible if np.isclose(distances[other], nearest, rtol=0., atol=1e-10)]
        result[song] = min(tied, key=lambda other: (fd_inputs[other]['group'], other))
    return result


def selection_measure(world, baseline, truth, donor_truth, audio):
    """V6 raw/timing measures plus aligned own-minus-donor Pearson margins."""
    from scripts.motion.select_native_upper_band import measure, timing

    if (truth is None) != (donor_truth is None):
        raise ValueError('Both native-clock FineDance truth trajectories are required')
    if truth is not None and min(len(world), len(baseline), len(truth), len(donor_truth)) < 1200:
        raise ValueError('Every limb timing comparison needs the same 1200-frame prefix')
    result = measure(world, baseline, truth, audio)
    # The JD control covers its original full 1800-frame sentinel.
    if truth is None or 'timing' not in result:
        return result
    donor = timing(world[:1200], donor_truth[:1200])
    own = result['timing']['regions']
    margins = {name: float(row['aligned'] - donor['regions'][name]['aligned']) for name, row in own.items()}
    result.update(donor_timing=donor, donor_region_margins=margins,
                  donor_margin=float(np.mean(list(margins.values()))),
                  upper_donor_margin=float(np.mean([margins[name] for name in _UPPER])))
    return result


def _headroom(gate):
    """Minimum aligned distance to a continuous raw limit across all active bounds."""
    if gate.get('status') != 'pass':
        return 0.
    physical = gate['raw_physical']
    fractions = []
    def add(value, limit):
        if value is None or not np.isfinite(value):
            fractions.append(0.)
        else:
            # This expression works for lower bounds (limit < 1) too.
            fractions.append(float(np.clip((limit - value) / (limit - 1.), 0., 1.)))
    for name in ('world', 'root_relative'):
        for metric, limit in gate[name]['limits'].items():
            add(gate[name]['ratios'][metric], limit)
    for metric, limit in {**_PHYSICAL_MIN, **_PHYSICAL_MAX}.items():
        add(physical['ratios'][metric], limit)
    ref = physical['continued_A']['geometric_slide_p95_m_s']
    cand = physical['candidate']['geometric_slide_p95_m_s']
    # A degenerate support reference leaves no slack at the bound.
    add(cand/ref if ref is not None and cand is not None and ref > 0 else None, 1.2)
    return min(fractions)


def _terms(arm):
    return (arm.get('timing', {}).get('margin'), arm.get('upper_margin'), arm.get('donor_margin'),
            arm.get('upper_donor_margin'), arm.get('phrase', {}).get('recurrence_correlation'))


def summarize(scored, label, n_fd):
    """Aggregate original FD rows followed by raw-only JD sentinels, without row selection."""
    if not (0 < n_fd <= len(scored)) or len({r['song'] for r in scored}) != len(scored):
        raise ValueError('Invalid FineDance / sentinel cohort')
    names = ('all_quarter', 'upper_quarter', 'all_donor', 'upper_donor', 'phrase')
    gains = {name: [] for name in names}
    headrooms, failed = {}, []
    for idx, record in enumerate(scored):
        reference, candidate = (record['arms'][key] for key in ('baseline', label))
        song = record['song']
        raw_valid = True
        scopes = ('full_raw_safety', 'prefix_raw_safety') if idx < n_fd else ('full_raw_safety',)
        for arm in (reference, candidate):
            raw_valid &= bool(arm.get('raw_pass', False)) and all(
                arm.get(scope, {}).get('status') == 'pass' for scope in scopes)
        if not raw_valid:
            failed.append(song)
        headrooms[song] = min(_headroom(candidate.get(scope, {})) for scope in scopes)
        if idx < n_fd:
            for metric, original, modified in zip(names, _terms(reference), _terms(candidate), strict=True):
                if original is not None and modified is not None and np.isfinite([original, modified]).all():
                    gains[metric].append(float(modified - original))
    means = {k: float(np.mean(v)) if v else None for k, v in gains.items()}
    timing_complete = all(len(gains[key]) == n_fd for key in names[:4])
    phrase_pass = len(gains['phrase']) >= 6 and means['phrase'] is not None and means['phrase'] >= 0.
    timing_objective = float(np.mean([means[key] for key in names[:4]])) if timing_complete else None
    objective = (timing_objective + means['phrase']
                 if timing_objective is not None and means['phrase'] is not None else None)
    h = float(np.percentile(list(headrooms.values()), 10))
    weighted_score = objective * (.5 + .5 * h) if objective is not None else None
    return {'eligible': not failed and phrase_pass and objective is not None and objective > 0.,
            'weighted_score': weighted_score, 'objective': objective, 'timing_objective': timing_objective,
            'mean_gains': means, 'measurable_counts': {k: len(v) for k, v in gains.items()},
            'mean_full_phrase_gain': means['phrase'], 'phrase_gate_pass': phrase_pass,
            'all_raw_pass': not failed, 'failed': failed, 'headroom_p10': h, 'per_recording_min_headroom': headrooms}
