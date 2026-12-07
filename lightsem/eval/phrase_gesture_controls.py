"""Held-out phrase-gesture diagnostics on real, nonoverlapping physical windows."""
from __future__ import annotations

from collections import defaultdict
import warnings

import numpy as np
from scipy.stats import binomtest, rankdata

from .beat_actor_controls import _paired_scores


AUDIO_NULLS = ('shift_audio', 'donor_audio', 'simple')
HISTORY_NULLS = ('history_only', 'shift_history', 'donor_history')
ARMS = ('factual', *AUDIO_NULLS, 'previous', 'history_only', 'factual_history', 'shift_history', 'donor_history')
FAMILIES = {'strength': (0,), 'recruitment': (1,), 'holds': (2, 3), 'axis': (4, 5), 'coordination': (6, 7, 8, 9)}
BOOTSTRAP_N = 2000


def _nearest(row, rows, scale):
    def feature(r):
        if not (np.isfinite(r['bpm']) and r['bpm'] > 0 and np.isfinite(r['energy'])):
            return None
        return np.array([np.log(r['bpm']), r['energy']])
    origin = feature(row)
    if origin is None:
        return None, None
    choices = []
    for other in rows:
        point = feature(other)
        if other['group'] != row['group'] and point is not None:
            choices.append((float(np.linalg.norm((point - origin) / scale)), other))
    if not choices:
        return None, None
    nearest = min(dist for dist, _ in choices)
    tied = [other for dist, other in choices if np.isclose(dist, nearest, rtol=0., atol=1e-10)]
    donor = min(tied, key=lambda other: (other['group'], other['key']))
    return donor, nearest


def _arrays(row, k):
    y, valid = np.asarray(row['target'], dtype=float), np.asarray(row['valid'], dtype=bool)
    if y.ndim != 2 or y.shape[1] != k or valid.shape != y.shape:
        raise ValueError(f"Invalid target shape for {row['key']}")
    n = len(y)
    for key in ('pred', 'simple_pred', 'inputs', 'history'):
        value = np.asarray(row[key])
        if value.ndim != 2 or len(value) != n or (key in ('pred', 'simple_pred') and value.shape != y.shape):
            raise ValueError(f"Misaligned {key} for {row['key']}")
    if not isinstance(row['first_window'], (int, np.integer)):
        raise ValueError('Expected absolute integer window index at the declared physical width')
    return y, valid & np.isfinite(y)


def _record(row, rows, k, predict_hist, predict_both, scale):
    y, valid = _arrays(row, k)
    donor, distance = _nearest(row, rows, scale)
    binding = {'key': row['key'], 'group': row['group'], 'windows': len(y), 'bpm': row['bpm'],
               'energy_db': row['energy'], 'donor': None if donor is None else donor['key'],
               'donor_distance': distance}
    if donor is None:
        return {**binding, 'status': 'missing_joint_donor'}
    start = max(int(r['first_window']) for r in (row, donor))
    stop = min(int(r['first_window']) + len(r['target']) for r in (row, donor))
    if stop-start < 2:
        return {**binding, 'status': 'insufficient_overlapping_time'}
    i = np.arange(start-row['first_window'], stop-row['first_window'], dtype=int)
    other = np.arange(start-donor['first_window'], stop-donor['first_window'], dtype=int)
    shift = max(1, int(np.floor(len(y)/4. + .5)))
    rolled = (i-shift) % len(y)
    h = row['history'][i]
    prior = np.full_like(y, np.nan)
    prior[1:] = np.where(valid[:-1], y[:-1], np.nan)
    predictions = {
        'factual': row['pred'][i], 'simple': row['simple_pred'][i],
        'shift_audio': row['pred'][rolled], 'donor_audio': donor['pred'][other],
        'previous': prior[i], 'history_only': predict_hist(h),
        'factual_history': predict_both(row['inputs'][i], h), 'shift_history': predict_both(row['inputs'][rolled], h),
        'donor_history': predict_both(donor['inputs'][other], h),
    }
    pred = {label: np.asarray(values, dtype=float) for label, values in predictions.items()}
    if any(v.shape != y[i].shape for v in pred.values()):
        raise ValueError(f"Wrong prediction dimensions on {row['key']}")
    common = valid[i].copy()
    for p in pred.values():
        common &= np.isfinite(p)
    scores = _paired_scores(y[i], common, pred)
    n = common.sum(0)
    def mean(x):
        return np.divide(np.where(common, x, 0.).sum(0), n, out=np.full(k, np.nan), where=n > 0)
    return {**binding, 'status': 'measured', 'absolute_window_range': [start, stop], 'shift': shift,
            'truth_valid': valid[i].sum(0).tolist(), 'common_count': n.tolist(),
            'scores': scores['arms'], 'window_means': {'truth': mean(y[i]), **{j: mean(p) for j,p in pred.items()}}}


def _mean(value, axis=0):
    value = np.asarray(value, dtype=float)
    n = np.isfinite(value).sum(axis=axis)
    return np.divide(np.nansum(value, axis=axis), n, out=np.full(n.shape, np.nan), where=n > 0)


def _group(rows, k, branches):
    available = [r for r in rows if r['status'] == 'measured']
    def matrix(values):
        return np.asarray(values, dtype=float).reshape(len(available), k)
    result = {'keys': [r['key'] for r in rows], 'measurement_recordings': len(available),
              'common_target_windows': np.sum(matrix([r['common_count'] for r in available]), axis=0).astype(int).tolist(),
              'within': {}, 'between_values': {}, 'contrasts': {}}
    for mode in ('r', 'mse'):
        data = {label: matrix([r['scores'][label][mode] for r in available]) for label in ARMS}
        result['within'][mode] = {label: _mean(a) for label, a in data.items()}
        result['contrasts'][mode] = {}
        for branch, (factual, nulls) in branches.items():
            # Joint support within a branch for the strongest-null comparison.
            # Pairwise advantages remain visible when another null is undefined.
            paired = np.isfinite(data[factual])
            per_control = {}
            sign = 1. if mode == 'r' else -1.
            for c in nulls:
                margin = sign * (data[factual] - data[c])
                per_control[c] = _mean(margin)
                paired &= np.isfinite(data[c])
            diffs = [_mean(np.where(paired, sign*(data[factual]-data[c]), np.nan)) for c in nulls]
            result['contrasts'][mode][branch] = {**per_control, 'strongest': np.min(diffs, axis=0),
                                                 'paired_recordings': paired.sum(0).tolist()}
    for label in ('truth', *ARMS):
        result['between_values'][label] = _mean(matrix([r['window_means'][label] for r in available]))
    return result


def _bootstrap(values, draws):
    """Paired median over canonical groups with 2000 shared group resamplings."""
    scores = np.asarray(values, dtype=float)
    width = scores.shape[1]
    def quantiles(q, axis):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
            return np.nanquantile(q, [.025, .975], axis=axis)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        median = np.nanmedian(scores, axis=0) if len(scores) else np.full(width,np.nan)
        replicates = np.nanmedian(scores[draws], axis=1) if len(scores) else np.full((0,width),np.nan)
    ci = quantiles(replicates, axis=0) if len(scores) else np.full((2,width),np.nan)
    count = np.isfinite(scores).sum(0)
    ci[:, count < 2] = np.nan
    return {'median': median, 'ci95_lo': ci[0], 'ci95_hi': ci[1], 'positive': (scores>0).sum(0),
            'n': count, 'total_groups': len(scores), 'valid_bootstrap_draws': np.isfinite(replicates).sum(0)}


def _between(measured, estimates):
    """Pearson, Spearman and proper squared error across independent group means."""
    k = measured.shape[1]
    result = {key: np.full(k, np.nan) for key in ('pearson','spearman','mse')}
    result['groups'] = np.zeros(k, dtype=int)
    for j in range(k):
        usable = np.isfinite(measured[:,j]) & np.isfinite(estimates[:,j])
        y, p = measured[usable,j], estimates[usable,j]
        result['groups'][j] = len(y)
        if len(y):
            result['mse'][j] = np.mean(np.square(y-p))
        if len(y) >= 2 and np.std(y)>1e-12 and np.std(p)>1e-12:
            result['pearson'][j] = np.corrcoef(y,p)[0,1]
            result['spearman'][j] = np.corrcoef(rankdata(y),rankdata(p))[0,1]
    return result


def _jsonable(x):
    if isinstance(x, dict):
        return {k:_jsonable(v) for k,v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)):
        return _jsonable(x.tolist())
    if isinstance(x, (tuple, list)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _family_screen(group_stats, branch, nulls, draws, k):
    """Equal weight per coordinate and per canonical group, before nonlinear statistics."""
    g = len(group_stats)
    result, admission = {}, {}
    for family, columns in FAMILIES.items():
        scores, controls = {}, {}
        for mode in ('r','mse'):
            scores[mode] = {}
            for control in nulls:
                arr = np.array([r['contrasts'][mode][branch][control] for r in group_stats.values()]).reshape(g,k)
                values = arr[:,columns].mean(axis=1)
                summary = _bootstrap(values[:,None], draws)
                scores[mode][control] = {key: v[0] if isinstance(v,np.ndarray) else v for key,v in summary.items()}
                if mode == 'r':
                    controls[control] = values
        corr = scores['r']
        eligible = {name: np.isfinite(value['median']) and value['median'] >= .05 and value['n'] > 0
                    and value['n'] >= .8*g and value['positive'] >= .6*value['n']
                    and (('shift' not in name and 'donor' not in name) or value['ci95_lo'] > 0)
                    for name,value in corr.items()}
        measurable = [name for name in nulls if np.isfinite(corr[name]['median'])]
        limiting = min(measurable, key=lambda name: corr[name]['median']) if len(measurable)==len(nulls) else None
        values = controls.get(limiting, np.empty(0))
        nonzero = values[np.isfinite(values) & (values != 0)]
        p = float(binomtest(int((nonzero>0).sum()),len(nonzero),.5,alternative='greater').pvalue) if len(nonzero) else None
        result[family] = scores
        admission[family] = {'control_pass':eligible,'limiting_control':limiting,
                            'positive_sign_test_n':len(nonzero),'one_sided_sign_p':p,
                            'holm_p':None,'pass':bool(all(eligible.values()))}
    # The three alternative families form one multiplicity set in each domain
    # for the declared arm. A missing test still consumes its place in that set.
    alternatives = sorted(('axis','holds','coordination'),
                          key=lambda f: admission[f]['one_sided_sign_p'] if admission[f]['one_sided_sign_p'] is not None else 1.)
    maximum = 0.
    for rank, family in enumerate(alternatives):
        value = admission[family]['one_sided_sign_p']
        maximum = max(maximum, min(1., (1. if value is None else value)*(3-rank)))
        admission[family]['holm_p'] = maximum if value is not None else None
        admission[family]['pass'] &= value is not None and maximum <= .05
    return result, admission


def evaluate(records, target_names, predict_hist, predict_both, donor_scale):
    """Evaluate one physical window width. Array-valued metrics follow target_names."""
    k = len(target_names)
    if k != 10 or len(set(target_names)) != k:
        raise ValueError('V9 requires the 10 registered gesture targets')
    scale = np.asarray(donor_scale, dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('Use positive TRAIN scale for log BPM and mixture dB')
    primary_branches = {'pure_audio': ('factual', AUDIO_NULLS), 'history': ('factual_history', HISTORY_NULLS)}
    branches = {**primary_branches,
                'pure_vs_previous_observed': ('factual', ('previous',)),
                'history_vs_simple': ('factual_history', ('simple',))}
    output = {'target_names': list(target_names), 'branches': branches, 'groups': {}, 'domains': {}, 'records': {},
              'families': {k:list(cols) for k, cols in FAMILIES.items()}, 'donor_train_scales_log_bpm_db': scale,
              'gates': {}, 'bootstrap': {'unit':'canonical group', 'draws':2000, 'seed':0, 'interval':'percentile 95%'},
              'within': 'Pearson centers timeseries within each recording; MSE retains the original target units. '
                        'Each canonical group weights its recordings equally. Strongest-null is max group correlation '
                        'or min group MSE among designated controls on the same jointly measurable recordings.',
              'between': 'Observed and predicted scalar time-means per recording averaged within each group. '
                         'Correlate and measure squared error across canonical groups separately.',
              'missing': 'Constant and insufficiently supported correlations are null, never zero.'}
    for domain in ('fd','jd'):
        pool = [r for r in records if r['domain']==domain and r['partition'] in ('val','validation','dev')]
        pool.sort(key=lambda r: (r['group'],r['key']))
        if len(set(r['key'] for r in pool)) != len(pool):
            raise ValueError(f'Duplicate records in {domain}')
        stats = [_record(r, pool, k, predict_hist, predict_both, scale) for r in pool]
        groups = defaultdict(list)
        for r in stats:
            groups[r['group']].append(r)
        output['records'][domain] = [{a:b for a,b in r.items() if a not in ('scores','window_means')} for r in stats]
        group_stats = {name: _group(rows,k,branches) for name,rows in groups.items()}
        output['groups'][domain] = group_stats
        g = len(groups)
        draws = np.random.default_rng(0).integers(0,g,(BOOTSTRAP_N,g)) if g else np.empty((0,0),dtype=int)
        def stack(values):
            return np.asarray(values,dtype=float).reshape(g,k)
        summary = {'within': {}, 'between': {}}
        for mode in ('r','mse'):
            summary['within'][mode] = {}
            for branch, (_, nulls) in branches.items():
                summary['within'][mode][branch] = {}
                for control in (*nulls,'strongest'):
                    margins = stack([r['contrasts'][mode][branch][control] for r in group_stats.values()])
                    summary['within'][mode][branch][control] = _bootstrap(margins,draws)
        truth = stack([r['between_values']['truth'] for r in group_stats.values()])
        for label in ARMS:
            p = stack([r['between_values'][label] for r in group_stats.values()])
            summary['between'][label] = _between(truth,p)
        summary['families'] = {}
        output['gates'][domain] = {}
        for branch, (_, nulls) in primary_branches.items():
            summary['families'][branch], output['gates'][domain][branch] = _family_screen(group_stats, branch, nulls, draws, k)
        output['domains'][domain] = summary
    output['both_domains_pass'] = {
        branch: {family: all(output['gates'][domain][branch][family]['pass'] for domain in ('fd','jd'))
                 for family in FAMILIES if family != 'strength'}
        for branch in primary_branches}
    return _jsonable(output)
