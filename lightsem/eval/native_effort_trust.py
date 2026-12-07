"""Linearize measured native responses and fit three sampler coefficients on TRAIN."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize, nnls


RATIO_NAMES = (
    'world.speed', 'world.acceleration', 'world.jerk',
    'root_relative.speed', 'root_relative.acceleration', 'root_relative.jerk',
    'raw_relative_jerk_p95_m_s3', 'high_frequency_residual_RMS_m', 'root_vertical_fast_residual_RMS_m',
    'geometric_slide_p95_m_s', 'raw_relative_speed_mean_m_s', 'low_frequency_speed_spread_m_s',
)
RATIO_LIMITS = np.array([1.5, 2., 2., 1.5, 2., 2., 1.25, 1.25, 1.25, 1.2, .8, .8])
LOG_LIMITS = np.log(RATIO_LIMITS)
RATIO_SIGNS = np.array([1.] * 10 + [-1., -1.])  # +1 is a ceiling, -1 a floor.
NPORT = 3


def raw_log_ratios(raw_gate_dict):
    """Extract all frozen ratios without attempting to impute missing/zero support."""
    raw = raw_gate_dict
    values = []
    for scope in ('world', 'root_relative'):
        for metric in ('speed', 'acceleration', 'jerk'):
            values.append(raw[scope]['ratios'][metric])
    physics = raw['raw_physical']
    r = physics['ratios']
    values.extend(r[name] for name in RATIO_NAMES[6:9])
    reference = physics['continued_A']['geometric_slide_p95_m_s']
    candidate = physics['candidate']['geometric_slide_p95_m_s']
    if reference is None or candidate is None or reference <= 0:
        raise ValueError('Support slide cannot supply a finite positive log ratio')
    values.extend((candidate/reference, r[RATIO_NAMES[-2]], r[RATIO_NAMES[-1]]))
    values = np.asarray(values, dtype=float)
    bad = np.flatnonzero(~np.isfinite(values) | (values <= 0))
    if bad.size:
        raise ValueError(f'Undefined native log ratios: {[RATIO_NAMES[i] for i in bad]}')
    return np.log(values)


def _measured_constraints(rows, step, fraction):
    centers, jacobians, signed_limits, labels, signs = [], [], [], [], []
    for row in rows:
        if len(row['plus']) != NPORT or len(row['minus']) != NPORT:
            raise ValueError(f"{row['key']} needs both stencils for each of the three ports")
        scopes = set(row['center'])
        if 'full' not in scopes or scopes - {'full','prefix'}:
            raise ValueError(f"Invalid raw scopes: {row['key']}")
        if any(set(x) != scopes for x in (*row['plus'],*row['minus'])):
            raise ValueError(f"Missing a paired raw scope: {row['key']}")
        for scope in sorted(scopes):
            center_gate = row['center'][scope]
            if center_gate.get('status') != 'pass':
                raise ValueError(f"Rejected raw baseline at {row['key']}/{scope}")
            central = raw_log_ratios(center_gate)
            plus = np.stack([raw_log_ratios(g[scope]) for g in row['plus']])
            minus = np.stack([raw_log_ratios(g[scope]) for g in row['minus']])
            jacobians.append(((plus-minus)/(2*step)).T)
            centers.append(central)
            signed_limits.append(fraction * RATIO_SIGNS * LOG_LIMITS)
            signs.append(RATIO_SIGNS)
            labels.extend({'key':row['key'], 'group':row['group'], 'domain':row['domain'],
                           'scope':scope, 'metric':name} for name in RATIO_NAMES)
    return np.concatenate(centers), np.concatenate(jacobians), np.concatenate(signed_limits), labels, np.concatenate(signs)


def _effort(rows, step):
    fd = [row for row in rows if row['domain']=='fd']
    if not fd:
        raise ValueError('No paired FineDance training truth')
    per_group = Counter(row['group'] for row in fd)
    centers, jacobians, targets, weights = [], [], [], []
    provenance = []
    for row in fd:
        center = np.asarray(row['effort_center'],dtype=float)
        truth = np.asarray(row['human_effort'],dtype=float)
        plus, minus = (np.asarray(row['effort_'+name],dtype=float) for name in ('plus','minus'))
        if (center.ndim!=1 or not len(center) or truth.shape!=center.shape or plus.shape!=(NPORT,len(center))
                or minus.shape!=plus.shape or not all(np.isfinite(x).all() for x in (center,truth,plus,minus))):
            raise ValueError(f"Invalid shared 4-second effort window set on {row['key']}")
        center_weight = 1./(len(per_group) * per_group[row['group']])
        weights.append(np.full(len(center),center_weight/len(center)))
        centers.append(center)
        targets.append(truth)
        jacobians.append(((plus-minus)/(2*step)).T)
        provenance.append({'key':row['key'],'group':row['group'],'windows':len(center),'weight':center_weight})
    return (np.concatenate(centers), np.concatenate(jacobians), np.concatenate(targets),
            np.concatenate(weights), provenance)


def fit_native_effort(rows, *, step=.12, upper=.65, safety_fraction=.70, ridge=.03):
    """Fit once from paired complete-domain stencils. Returns a strict-JSON receipt.

    Every gate in row['center'|'plus'|'minus'] is the normal raw_gate output,
    keyed by full and (when measured) prefix. Efforts already share native clock,
    physical windows and all validity masks; no data-dependent row removal occurs.
    """
    rows = list(rows)
    if (not rows or len({r['key'] for r in rows})!=len(rows)
            or any(r['domain'] not in ('fd','jd') for r in rows)):
        raise ValueError('Expected distinct paired TRAIN FD/JD recordings')
    if not np.isfinite([step, upper, safety_fraction, ridge]).all() or not (
            step>0 and upper>0 and 0<safety_fraction<=1 and ridge>0):
        raise ValueError('Invalid finite-difference scale, trust box, safety fraction or ridge')
    base, grad, limits, labels, signs = _measured_constraints(rows,step,safety_fraction)
    A = signs[:,None] * grad
    bound = limits - signs*base
    if np.min(bound) < -1e-9:
        raise ValueError('Baseline already outside the specified log safety interior')
    effort, J, y, w, counts = _effort(rows,step)
    # Preserve true between-recording effort changes. The only free baseline
    # offset aligns the TRAIN-wide mean once; it is not estimated per song.
    offset = float(np.dot(w,effort-y))
    residual = effort-(y+offset)
    curvature = J.T@(w[:,None]*J)+ridge*np.eye(NPORT)
    linear = J.T@(w*residual)
    intercept = float(np.dot(w,residual**2))
    def objective(x):
        return float(intercept+2*linear@x+x@curvature@x)
    def derivative(x):
        return 2*(curvature@x+linear)
    solution = minimize(objective, np.zeros(NPORT), jac=derivative, method='SLSQP',
                        bounds=Bounds(np.zeros(NPORT),np.full(NPORT,upper)),
                        constraints=[LinearConstraint(A,-np.inf,bound)],
                        options={'maxiter':500,'ftol':1e-13})
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError(f'Convex native-effort fit failed: {solution.message}')
    x=solution.x
    all_A=np.concatenate((A,-np.eye(NPORT),np.eye(NPORT)))
    slack=np.concatenate((bound-A@x,x,upper-x))
    if slack.min() < -1e-8:
        raise ValueError(f'Convex solution violated a linearized constraint by {-slack.min():.3g}')
    active=np.flatnonzero(slack<=1e-7)
    slope=derivative(x)
    multipliers=np.zeros(len(slack))
    if len(active):
        weights, _ = nnls(all_A[active].T,-slope, maxiter=max(100,10*len(active)))
        multipliers[active]=weights
    stationarity=float(np.linalg.norm(slope+all_A.T@multipliers,ord=np.inf))
    if stationarity>1e-5*(1.+np.max(np.abs(slope))):
        raise ValueError(f'Solver stationarity residual {stationarity:.4g} exceeds tolerance')
    raw_receipts=[]
    for i,label in enumerate(labels):
        raw_receipts.append({**label, 'center_log_ratio':float(base[i]), 'd_log_ratio_db':grad[i].tolist(),
                             'sense':'upper' if signs[i]>0 else 'lower',
                             'effective_log_limit':float(signs[i]*limits[i]),
                             'predicted_log_ratio':float(base[i]+grad[i]@x), 'oriented_slack':float(slack[i]),
                             'active':bool(slack[i]<=1e-7),'multiplier':float(multipliers[i])})
    predicted_residual=residual+J@x
    start=0
    for row in counts:
        end=start+row['windows']
        row.update(center_rmse=float(np.sqrt(np.mean(residual[start:end]**2))),
                   fitted_rmse=float(np.sqrt(np.mean(predicted_residual[start:end]**2))),
                   average_d_native_log_effort_db=J[start:end].mean(0).tolist())
        start=end
    return {'coefficients':x.tolist(),'step':step,'box_upper':upper,'safety_log_fraction':safety_fraction,
            'ridge':ridge,'global_human_to_native_log_offset':offset,
            'raw_constraint_metric_order':list(RATIO_NAMES),'ratio_limits':RATIO_LIMITS.tolist(),
            'training_groups':len({v['group'] for v in counts}),'training_windows':len(w),
            'effort_records':counts,'raw_constraints':raw_receipts,'objective_zero':intercept,
            'objective_fit':objective(x),'fit_mse':float(np.dot(w,predicted_residual**2)),
            'objective_hessian':(2*curvature).tolist(),'objective_gradient_at_zero':(2*linear).tolist(),
            'objective_gradient_at_fit':slope.tolist(),'minimum_slack':float(slack.min()),
            'stationarity_residual_inf':stationarity,
            'box_multipliers':{'lower':multipliers[-6:-3].tolist(),'upper':multipliers[-3:].tolist()},
            'active_box':{'lower':(x<=1e-7).tolist(),'upper':(upper-x<=1e-7).tolist()},
            'solver':'SLSQP analytic objective gradients and linear constraints','iterations':int(solution.nit),
            'scope':'TRAIN stencil linearization; nonlinear native validation is separate'}
