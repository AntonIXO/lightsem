"""Grouped, masked controls for beat-synchronous predictions of measured dancer motion."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


SCOPES = ('absolute', 'within_bar', 'within_beat')
CHANNELS = ('log_upper_speed', 'log_lower_speed',
            'left_wrist_out_vel', 'left_wrist_up_vel', 'right_wrist_out_vel', 'right_wrist_up_vel',
            'left_ankle_out_vel', 'left_ankle_up_vel', 'right_ankle_out_vel', 'right_ankle_up_vel')
FAMILIES = {'effort': (0, 1), 'signed': tuple(range(2, 10)), 'wrists': (2, 3, 4, 5), 'ankles': (6, 7, 8, 9)}
PURE_NULLS = ('phase_only', 'shifted_audio', 'donor_audio')
HISTORY_NULLS = ('history_only', 'shifted_audio', 'donor_audio')


def target_scopes(y, valid, bar_phase):
    """Return finite targets plus masks for raw, bar-centered and beat-centered views.

    Physical groups must contain every chronological quarter at its proper phase.
    A centered target needs at least half of its own channel's bins observed.
    The numerical filler under false masks never enters a mean or correlation.
    """
    y = np.asarray(y, dtype=float)
    valid, phase = np.asarray(valid, dtype=bool), np.asarray(bar_phase)
    if y.ndim != 2 or y.shape[1] != len(CHANNELS) or valid.shape != y.shape or phase.shape != (len(y),):
        raise ValueError('Expected (quarters,10) targets/masks and one integer bar phase per quarter')
    if not np.issubdtype(phase.dtype, np.integer) or np.any((phase < 0) | (phase > 15)):
        raise ValueError('bar_phase must be integer 0..15')
    observed = valid & np.isfinite(y)
    targets = np.zeros((len(SCOPES), *y.shape), dtype=float)
    masks = np.zeros(targets.shape, dtype=bool)
    targets[0] = np.where(observed, y, 0.)
    masks[0] = observed
    for scope, width in ((1, 16), (2, 4)):
        offsets = np.arange(width)
        starts = np.flatnonzero((phase % width == 0) & (np.arange(len(y)) <= len(y)-width))
        if not len(starts):
            continue
        bins = starts[:, None] + offsets
        bins = bins[np.all(phase[bins] % width == offsets, axis=1)]
        good = observed[bins]
        counts = good.sum(axis=1, keepdims=True)
        means = np.where(good, y[bins], 0.).sum(axis=1, keepdims=True) / np.maximum(counts, 1)
        supported = good & (counts >= width // 2)
        targets[scope, bins] = np.where(supported, y[bins] - means, 0.)
        masks[scope, bins] = supported
    return targets, masks


def _tempos(rows):
    tempos = {}
    for row in rows:
        beats = np.asarray(row['beats'], dtype=float)
        if (beats.ndim != 1 or len(beats) < 2 or not np.isfinite(beats).all()
                or np.any(np.diff(beats) <= 0)):
            tempos[row['key']] = None
        else:
            tempos[row['key']] = float(60 / np.median(np.diff(beats)))
    return tempos


def _donor(row, pool, tempos):
    bpm = tempos[row['key']]
    if bpm is None:
        return None
    choices = [(abs(tempos[other['key']] - bpm), other) for other in pool
               if other['group'] != row['group'] and tempos[other['key']] is not None]
    if not choices:
        return None
    nearest = min(dist for dist, _ in choices)
    tied = [other for dist, other in choices if abs(dist - nearest) <= 1e-10]
    return min(tied, key=lambda other: (other['group'], other['key']))


def _paired_scores(y, mask, predictions):
    """All channels score every declared arm on exactly the same valid quarters."""
    common = mask & np.isfinite(y)
    for array in predictions.values():
        common &= np.isfinite(array)
    count = common.sum(0)
    safe_count = np.maximum(count, 1)
    truth = np.where(common, y, 0.)
    centered = np.where(common, truth - truth.sum(0)/safe_count, 0.)
    out = {'count': count.tolist(), 'target_valid_count': mask.sum(0).tolist(), 'arms': {}}
    for name, array in predictions.items():
        pred = np.where(common, array, 0.)
        xy = np.where(common, pred - pred.sum(0)/safe_count, 0.)
        denominator = np.sqrt(np.sum(centered**2, axis=0) * np.sum(xy**2, axis=0))
        corr = np.divide((centered * xy).sum(0), denominator, out=np.full(y.shape[1], np.nan),
                         where=(count >= 2) & (denominator > 1e-12))
        mse = ((pred - truth)**2).sum(0) / safe_count
        out['arms'][name] = {'r': [float(np.clip(v, -1., 1.)) if np.isfinite(v) else None for v in corr],
                             'mse': [float(v) if n else None for v, n in zip(mse, count)]}
    return out


def _record(row, donor, tempos, history_counterfactual):
    header = {'key': row['key'], 'group': row['group'], 'domain': row['domain'],
              'bpm': tempos[row['key']], 'donor': donor['key'] if donor is not None else None}
    if donor is None:
        return {**header, 'status': 'missing_independent_bpm_donor'}
    bars = len(row['target']) // 16
    n = min(bars, len(donor['target']) // 16) * 16
    if bars < 2 or n < 16:
        return {**header, 'status': 'insufficient_complete_bars'}
    own_n = bars * 16
    for item, length in ((row, own_n), (donor, n)):
        phases = np.asarray(item['bar_phase'])[:length]
        if not (np.array_equal(phases, np.arange(length) % 16)
                and np.array_equal(np.asarray(item['phase'])[:length], phases % 4)):
            raise ValueError(f"Unaligned metrical grid in {item['key']}; record bins from a complete downbeat")
    shift = min(bars-1, max(1, int(np.floor(bars / 4 + .5)))) * 16
    y, valid = target_scopes(row['target'], row['valid'], row['bar_phase'])
    y, valid = y[:, :n], valid[:, :n]
    def pred(item, key, length):
        values = np.asarray(item[key], dtype=float)
        if values.shape != (len(SCOPES), len(item['target']), len(CHANNELS)):
            raise ValueError(f"Misaligned {key} in {item['key']}")
        return values[:, :length]
    factual = pred(row, 'pred', own_n)
    # The previous observed beat is scored as a teacher-forced persistence
    # diagnostic. Its first beat is unavailable; there is no wrapping history.
    previous = np.full_like(y, np.nan)
    previous[:, 4:] = np.where(valid[:, :-4], y[:, :-4], np.nan)
    pure = {'factual': factual[:, :n], 'phase_only': pred(row, 'phase_pred', n),
            'shifted_audio': np.roll(factual, shift, axis=1)[:, :n], 'donor_audio': pred(donor, 'pred', n),
            'previous_beat': previous}
    arms = {'pure_audio': pure}
    if history_counterfactual is not None:
        outputs = history_counterfactual(row, donor, shift, n)
        if len(outputs) != 4:
            raise ValueError('Expected history-only, factual, shifted-audio and donor-audio predictions')
        history = dict(zip(('history_only', 'factual', 'shifted_audio', 'donor_audio'), outputs, strict=True))
        arms['history'] = {name: np.asarray(value, dtype=float) for name, value in history.items()}
    result = {**header, 'status': 'measured', 'donor_group': donor['group'], 'donor_bpm': tempos[donor['key']],
              'own_quarters': len(row['target']), 'donor_quarters': len(donor['target']),
              'matched_quarters': n, 'whole_bar_shift_quarters': shift, 'scores': {}}
    for branch, values in arms.items():
        if any(x.shape != y.shape for x in values.values()):
            raise ValueError(f"Wrong {branch} prediction shape for {row['key']}")
        result['scores'][branch] = {}
        for i, scope in enumerate(SCOPES):
            p = {key: value[i] for key, value in values.items()}
            metrics = _paired_scores(y[i], valid[i], p)
            # Differences are per original quarter step, not velocities per
            # second. Both endpoints must be present, even across a beat boundary.
            metrics['first_difference'] = _paired_scores(np.diff(y[i], axis=0), valid[i,1:] & valid[i,:-1],
                                                         {k: np.diff(v, axis=0) for k,v in p.items()})
            result['scores'][branch][scope] = metrics
    return result


def _mean(xs):
    return float(np.mean(xs)) if xs else None


def _group(rows, branch, scope, nulls):
    # Aggregate paired recordings at equal weight, then anatomical coordinates
    # at equal weight. Compare aggregated arms on the same identifiable cells.
    available = [r['scores'][branch][scope] for r in rows if r['status'] == 'measured']
    labels = ('factual', *nulls) + (('previous_beat',) if branch == 'pure_audio' else ())
    def summarize(stats, metric):
        mean_by_channel = {label: [] for label in labels}
        pairs = []
        for j in range(len(CHANNELS)):
            matched = [r for r in stats if all(r['arms'][k][metric][j] is not None for k in ('factual', *nulls))]
            pairs.append(len(matched))
            for key in labels:
                vals = [r['arms'][key][metric][j] for r in matched if r['arms'][key][metric][j] is not None]
                mean_by_channel[key].append(_mean(vals))
        families = {}
        for family, columns in FAMILIES.items():
            scores = {}
            for key in labels:
                vals = [mean_by_channel[key][j] for j in columns]
                scores[key] = _mean(vals) if all(v is not None for v in vals) else None
            # Missing correlations (including constant controls) stay unknown.
            complete = all(scores[k] is not None for k in ('factual', *nulls))
            sign = 1 if metric == 'r' else -1
            gains = {key: sign * (scores['factual'] - scores[key]) if complete else None for key in nulls}
            families[family] = {'arms': scores, 'gains': gains, 'vs_strongest': min(gains.values()) if complete else None}
        return {'channels': mean_by_channel, 'paired_recordings_per_channel': pairs, 'families': families}
    return {'r': summarize(available, 'r'), 'mse': summarize(available, 'mse'),
            'first_difference_r': summarize([r['first_difference'] for r in available], 'r'),
            'first_difference_mse': summarize([r['first_difference'] for r in available], 'mse')}


def _domain_summary(group_results, nulls):
    out = {}
    for metric in ('r', 'mse', 'first_difference_r', 'first_difference_mse'):
        families = {}
        for name in FAMILIES:
            family = [g[metric]['families'][name] for g in group_results]
            gains = {key: [f['gains'][key] for f in family] for key in nulls}
            gains['strongest'] = [f['vs_strongest'] for f in family]
            summary = {}
            for control, values in gains.items():
                finite = [v for v in values if v is not None]
                summary[control] = {'median_gain': float(np.median(finite)) if finite else None,
                                    'positive_groups': sum(x > 0 for x in finite),
                                    'measured_groups': len(finite), 'total_groups': len(values)}
            families[name] = summary
        out[metric] = families
    return out


def evaluate(records, history_counterfactual=None):
    """Evaluate held-out recordings with no fitting. Missing groups count in majority denominators."""
    buckets = defaultdict(list)
    for row in records:
        if row['partition'] in ('val', 'validation', 'dev'):
            if row['domain'] not in ('fd', 'jd'):
                raise ValueError(f"Unexpected actor domain {row['domain']}")
            buckets[row['domain']].append(row)
    branches = {'pure_audio': PURE_NULLS}
    if history_counterfactual is not None:
        branches['history'] = HISTORY_NULLS
    output = {'channels': list(CHANNELS), 'records': {}, 'groups': {}, 'summary': {}, 'gates': {},
              'scope_order': list(SCOPES), 'missing_correlation': 'null for fewer than two pairs or constant series',
              'aggregation': 'equal recordings within canonical group and channel, then equal anatomical channels; '
                             'strongest is maximum required group control Pearson (minimum MSE), previous beat diagnostic only'}
    for domain in ('fd', 'jd'):
        pool = sorted(buckets[domain], key=lambda row: (row['group'], row['key']))
        tempos = _tempos(pool)
        if len(tempos) != len(pool):
            raise ValueError(f'Duplicate {domain} recording key')
        reports = {row['key']: _record(row, _donor(row, pool, tempos), tempos, history_counterfactual) for row in pool}
        output['records'][domain] = reports
        grouped = defaultdict(list)
        for row in reports.values():
            grouped[row['group']].append(row)
        results = {g: {'keys': [r['key'] for r in rows]} for g, rows in grouped.items()}
        output['groups'][domain] = results
        summaries, gates = {}, {}
        for branch, nulls in branches.items():
            summaries[branch] = {}
            for scope in SCOPES:
                for group, rows in grouped.items():
                    results[group].setdefault(branch, {})[scope] = _group(rows, branch, scope, nulls)
                summaries[branch][scope] = _domain_summary([r[branch][scope] for r in results.values()], nulls)
            primary = summaries[branch]['within_bar']['r']
            relevant = {'wrists': .015, **({'effort': .04} if branch == 'pure_audio' else {})}
            gates[branch] = {name: bool((s := primary[name]['strongest'])['median_gain'] is not None
                                        and s['median_gain'] >= floor and s['positive_groups'] > s['total_groups']/2)
                             for name, floor in relevant.items()}
            gates[branch]['pass'] = all(gates[branch].values())
        output['summary'][domain], output['gates'][domain] = summaries, gates
    output['both_domains_pass'] = {b: all(output['gates'][d][b]['pass'] for d in ('fd', 'jd')) for b in branches}
    return output
