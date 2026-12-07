"""Held-out source-law prediction before native generation; all estimates are composition-paired."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


ARMS = ('factual','global','local','unconditional','nuisance','random','shuffle','shift','donor')
BLOCKS = {'mean':slice(0,96), 'logcov':slice(96,174), 'joint':slice(0,174)}
VIEWS = ('raw', 'clip_mean', 'within_clip')
STYLES = ('Classic','Folk','Mix','Street')
METRICS = ('mse','cosine','residual_cosine_vs_u','residual_pattern_r_vs_u',
           'temporal_coordinate_r','temporal_coordinates','temporal_energy')


def _cos(x,y):
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(np.sum(x*y)/denom,-1.,1.)) if denom > 1e-14 else None


def _measure(y, pred, u, view):
    # shape (crop, time, coordinate). Center on time, separately per crop
    # AND coordinate, to keep the persistent source pose out of temporal scores.
    if view == 'clip_mean':
        y,pred,u = (v.mean(1,keepdims=True) for v in (y,pred,u))
    elif view == 'within_clip':
        y,pred,u = (v - v.mean(1,keepdims=True) for v in (y,pred,u))
    else:
        assert view=='raw'
    residual,estimate = y-u,pred-u
    ra,ea = residual-residual.mean(-1,keepdims=True), estimate-estimate.mean(-1,keepdims=True)
    a,b = y-y.mean(1,keepdims=True),pred-pred.mean(1,keepdims=True)
    ss_a,ss_b = np.sum(a*a,(0,1)), np.sum(b*b,(0,1))
    d = np.sqrt(ss_a*ss_b)
    # Exclude constant predicted/observed coordinates explicitly. With a single
    # temporal bin per clip there is no time-correlation interpretation.
    valid = (ss_a>1e-24)&(ss_b>1e-24)
    cc = np.sum(a*b,(0,1))[valid]/d[valid]
    return {'mse':float(np.mean((y-pred)**2)), 'cosine':_cos(y,pred),
            'residual_cosine_vs_u':_cos(residual,estimate),'residual_pattern_r_vs_u':_cos(ra,ea),
            'temporal_coordinate_r':float(np.clip(cc,-1.,1.).mean()) if cc.size else None,
            'temporal_coordinates':int(valid.sum()),
            'temporal_energy':float(np.mean((estimate-estimate.mean(1,keepdims=True))**2))}


def _group(cases):
    u = np.stack([r['pred']['unconditional'] for r in cases])
    y = np.stack([r['target'] for r in cases])
    result = {}
    for name,block in BLOCKS.items():
        result[name] = {}
        for view in VIEWS:
            scores = {}
            for arm in ARMS:
                p = np.stack([r['pred'][arm] for r in cases])
                scores[arm] = _measure(y[...,block],p[...,block],u[...,block],view)
            result[name][view] = scores
    return result


def _available_mean(values):
    finite = [v for v in values if v is not None]
    return float(np.mean(finite)) if finite else None


def _gain(row, control, block, scope):
    scores = row['scores'][block][scope]
    denom = scores[control]['mse']
    return float(1.-scores['factual']['mse']/denom) if denom>0 else None


def _stratified_bootstrap(by_style, gains):
    """Resample canonical groups once per draw inside their original style strata."""
    ids = [by_style[s] for s in sorted(by_style)]
    if not ids or any(gains[i] is None for group in ids for i in group):
        return None
    rng=np.random.default_rng(0)
    samples=[]
    for group in ids:
        a=np.array([gains[i] for i in group])
        samples.append(a[rng.integers(0,len(group),size=(2000,len(group)))])
    ci=np.quantile(np.median(np.concatenate(samples,axis=1),axis=1),[.025,.975])
    return [float(v) for v in ci]


def _relative(rows, block, view, control, *, bootstrap=False):
    by_style=defaultdict(list)
    values=[]
    for idx,row in enumerate(rows):
        by_style[row['style']].append(idx)
        values.append(_gain(row,control,block,view))
    good=[v for v in values if v is not None]
    medians={}
    for style,indices in sorted(by_style.items()):
        data=[values[i] for i in indices if values[i] is not None]
        medians[style]=float(np.median(data)) if data else None
    result={'median_gain':float(np.median(good)) if good else None, 'mean_gain':_available_mean(values),
            'positive_groups':sum(v>0 for v in good), 'measured_groups':len(good), 'total_groups':len(rows),
            'style_medians':medians}
    if bootstrap:
        result['median_bootstrap_ci95']=_stratified_bootstrap(by_style,values)
    return result


def _diagnostics(rows):
    metrics={}
    for block in BLOCKS:
        metrics[block]={}
        for scope in VIEWS:
            metrics[block][scope] = {'group_equal_arms':{
                a:{m:_available_mean([r['scores'][block][scope][a][m] for r in rows]) for m in METRICS}
                for a in ARMS}, 'factual_vs_controls':{
                    a:_relative(rows,block,scope,a,bootstrap=(block,scope,a)==('logcov','raw','unconditional'))
                    for a in ARMS if a!='factual'}}
    return metrics


def evaluate(cases, *, partition=None):
    """Score a single declared fit or heldout partition and preserve incomplete coverage.

    Required fields per row are id, canonical group, style, start_frame, target
    [6,174] and complete pred arm dictionary of [6,174] arrays. Optional rows'
    'partition' or the partition keyword pins scientific role; 12/32-group callers
    may also pass an already-sliced heldout/fit set. Mixed partitions are refused.
    """
    cases = list(cases)
    declared={r['partition'] for r in cases if 'partition' in r}
    if len(declared)>1 or (declared and partition is not None and declared!={partition}):
        raise ValueError('Fit and heldout composition results must be scored separately')
    all_groups={r['group'] for r in cases}
    role=partition or next(iter(declared),None) or ('fit' if len(all_groups)==32 else 'heldout')
    if role not in ('fit','heldout'):
        raise ValueError('Unknown source evaluation partition')
    included=defaultdict(list)
    failures=[]
    seen=set()
    group_style={}
    group_id={}
    for r in cases:
        key=(r['group'],r['start_frame'])
        if key in seen:
            raise ValueError(f'Duplicated composition and start frame: {key}')
        seen.add(key)
        if (group_style.setdefault(r['group'],r['style'])!=r['style']
                or group_id.setdefault(r['group'],r['id'])!=r['id']):
            raise ValueError(f"Inconsistent single-record composition identity: {r['group']}")
        arrays=[r['target'],*[r['pred'].get(arm) for arm in ARMS]]
        if (not isinstance(r['start_frame'],(int,np.integer)) or r['start_frame']<0
                or any(v is None or np.shape(v)!=(6,174) or not np.isfinite(v).all() for v in arrays)):
            failures.append({'group':r['group'],'start_frame':int(r['start_frame']),'reason':'invalid input or missing required arm'})
            continue
        included[r['group']].append({**r,'target':np.asarray(r['target'],dtype=float),
                                     'pred':{a:np.asarray(r['pred'][a],dtype=float) for a in ARMS}})
    rows=[]
    crop_rows=[[],[]]
    for group in sorted(all_groups):
        crops=sorted(included[group],key=lambda r:r['start_frame'])
        if len(crops)!=2 or crops[1]['start_frame']-crops[0]['start_frame']<360:
            failures.append({'group':group,'reason':'requires two distinct nonoverlapping 360-frame crops'})
            continue
        base={'group':group,'id':group_id[group],'style':group_style[group]}
        rows.append({**base,'starts':[int(r['start_frame']) for r in crops],'scores':_group(crops)})
        for i,row in enumerate(crops):
            crop_rows[i].append({**base,'scores':_group([row])})
    counts=Counter(r['style'] for r in rows)
    expected=8 if role=='fit' else 3
    complete=(not failures and counts=={style:expected for style in STYLES} and len(cases)==2*len(rows)
              and len(set(group_id.values()))==len(group_id))
    summary=_diagnostics(rows)
    primary=summary['logcov']['raw']['factual_vs_controls']
    u=primary['unconditional']
    total=4*expected
    class_positive=sum(v is not None and v>0 for v in u['style_medians'].values())
    def median_at_least(control,amount):
        stats=primary[control]
        return bool(stats['measured_groups']==total and stats['median_gain'] is not None and stats['median_gain']>=amount)
    ci=u['median_bootstrap_ci95']
    checks={'authentic_paired_layout':complete,'heldout_partition':role=='heldout',
            'median_gain_vs_unconditional_ge_0p05':median_at_least('unconditional',.05),
            'eight_positive_vs_unconditional':u['positive_groups']>=8,'three_positive_style_medians':class_positive>=3,
            'median_gain_vs_tempo_level_ge_0p05':median_at_least('nuisance',.05),
            'median_gain_vs_shuffled_pair_ge_0p05':median_at_least('shuffle',.05),
            'lower95_stratified_vs_unconditional_positive':ci is not None and ci[0]>0}
    local=summary['logcov']['within_clip']['factual_vs_controls']
    timevarying=summary['logcov']['within_clip']['group_equal_arms']['factual']['temporal_energy']
    local_supported=bool(timevarying is not None and timevarying>1e-24 and all(
        local[a]['measured_groups']==total and local[a]['median_gain'] is not None and local[a]['median_gain']>0
        for a in ('unconditional','shift')))
    # Keep the numerical protocol distinct from the interpretation of timing evidence.
    gates={'checks':checks,'numeric_source_gate':bool(all(checks.values())),
           'local_timing_supported':local_supported,'covariance_temporal_delta_energy':timevarying,
           'local_timing_definition':'nonconstant covariance correction and positive median centered-logcov gain vs U and shifted audio'}
    crop_views={}
    for crop_num,crop in enumerate(crop_rows):
        crop_views[str(crop_num+1)]={block:{view:{arm:_relative(crop,block,view,arm)
                        for arm in ('unconditional','nuisance','shuffle','shift','donor')}
                        for view in ('raw','within_clip')} for block in ('mean','logcov','joint')}
    return {'partition':role,'expected_groups':total,'measured_groups':len(rows),'style_counts':dict(counts),
            'invalid_or_incomplete':failures,'gates':gates,'summary':summary,'crop_diagnostics':crop_views,
            'groups':{r['group']:{k:v for k,v in r.items() if k!='group'} for r in rows},
            'estimator':'equal weight per bin and equal weight per 12s crop in each composition; raw MSE averages '
                        'coordinates (96 gauge-relative slow mean or 78 isometric logSPD covariance, or 174 jointly). '
                        'Relative gain is 1 minus the factual/alternative MSE ratio per composition. Static and dynamic '
                        'views take the temporal mean or remove it separately in every coordinate and crop. Residual '
                        'geometry subtracts the actual unconditional estimate; undefined cosines stay null. Stratified '
                        'bootstrap resamples compositions within each original style (2000 draws, seed 0).',
            'scope':'Finite original-FineDance compositions; scores assess this prospective source head, not unseen-corpus '
                    'motion, causality in the downstream flow, or native safety.'}
