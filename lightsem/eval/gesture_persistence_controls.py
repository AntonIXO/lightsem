"""Held-out, same-clock controls for section effort and independent movement persistence."""
from __future__ import annotations

from collections import defaultdict
import warnings

import numpy as np
from scipy.stats import binomtest

from .phrase_gesture_controls import _between, _bootstrap, _mean


PRIMARY_TARGETS = ('overall_log_effort', 'upper_log_effort', 'lower_log_effort', 'direction_lag8',
                   'direction_lag4', 'direction_lag16', 'envelope_lag15')
FRACTIONS = (.20, .35, .50, .65)
PURE = ('audio', 'local_energy', 'strength_proxy')
MODES = (*PURE, 'history')
ARMS = ('own', 'shift20', 'shift35', 'shift50', 'shift65', 'donor1', 'donor2', 'donor3')
VIEWS = ('full', 'first', 'second')
CONTROLS = ('shift', 'donor', 'history_only')
EPS = 1e-12


def _train_donors(row, bank, scale):
    pos = int(row['first_window'])
    length = len(row['target'])
    if not row.get('wav_sha256'):
        raise ValueError(f"Waveform identity required for {row['key']}")
    def coord(r):
        bpm, energy = r['bpm'], r['energy']
        return np.array([np.log(bpm), energy]) if bpm>0 and np.isfinite([bpm,energy]).all() else None
    origin = coord(row)
    candidates = []
    for other in bank:
        if not other.get('wav_sha256'):
            raise ValueError(f"Unauthenticated donor {other['key']}")
        if other['partition'] != 'train':
            raise ValueError('Non-TRAIN recording in donor bank')
        if other['group'] == row['group'] or other['wav_sha256'] == row['wav_sha256']:
            continue
        first = int(other['first_window'])
        if first > pos or first+len(other['inputs']) < pos+length:
            continue
        x = coord(other)
        if x is None or origin is None:
            continue
        distance = float(np.linalg.norm((x-origin)/scale))
        candidates.append((distance, str(other['group']), str(other['key']), other))
    donors, distances, groups, waves = [], [], set(), set()
    for dist, group, _, other in sorted(candidates, key=lambda item: item[:3]):
        if group in groups or other['wav_sha256'] in waves:
            continue
        donors.append(other)
        distances.append(dist)
        groups.add(group)
        waves.add(other['wav_sha256'])
        if len(donors)==3:
            break
    return donors, distances


def _measure(y, mask, predictions):
    """Several arms x original windows x targets; every group of arms has the same support."""
    n = mask.sum(0)
    denom = np.maximum(n,1)
    truth = np.where(mask,y,0.)
    mean_y = truth.sum(0)/denom
    centered = np.where(mask, y-mean_y, 0.)
    preds = np.where(mask[None],predictions,0.)
    mean_p = preds.sum(1)/denom
    centered_p = np.where(mask[None], predictions-mean_p[:,None,:], 0.)
    var_y = (centered**2).sum(0)/denom
    var_p = (centered_p**2).sum(1)/denom
    good = (n>=10) & (var_y>EPS**2) & (var_p>EPS**2)
    d = np.sqrt(var_y*var_p)
    r = np.divide((centered_p*centered[None]).sum(1)/denom, d, out=np.full(d.shape,np.nan), where=good)
    return (np.clip(r,-1.,1.), np.where(n>=10, ((preds-truth[None])**2).sum(1)/denom,np.nan),
            np.where(n>=10,mean_y,np.nan), np.where(n>=10,mean_p,np.nan), np.where(n>=10,var_y,np.nan))


def _contrast(x, sign, only):
    """Means of *individual correlations/errors*, never of a null trajectory."""
    own = x[:,0]
    shift, donor = x[:,1:5], x[:,5:8]
    return np.stack((sign*(own-shift.mean(1)), sign*(own-donor.mean(1)),
                     sign*(own-only[None])), axis=1)


def _row(row, bank, scale, k, predict_pure, predict_history, predict_both):
    y, mask = np.asarray(row['target'],float), np.asarray(row['valid'],bool)
    h, x = row['history'], row['inputs']
    if y.ndim!=2 or y.shape[1]!=k or mask.shape!=y.shape or len(h)!=len(y) or len(x)!=len(y):
        raise ValueError(f"Invalid window arrays for {row['key']}")
    n = len(y)
    domain = row['domain']
    binding = {'key':row['key'], 'group':row['group'], 'domain':domain, 'n':n,
               'source_valid_windows':(mask & np.isfinite(y)).sum(0), 'first_window':int(row['first_window'])}
    if n<10:
        return binding, None, 'fewer_than_10_physical_windows'
    donors, distances = _train_donors(row, bank, scale)
    binding.update(donors=[(r['key'],r['group'],r['domain'],r['wav_sha256']) for r in donors],
                   standardized_donor_distances=distances)
    if len(donors)!=3:
        return binding,None,'insufficient_full_span_distinct_train_donors'
    shifts = [int(np.floor(n*f+.5)) for f in FRACTIONS]
    inputs = [x] + [np.roll(x,offset,axis=0) for offset in shifts]
    for other in donors:
        start = row['first_window']-other['first_window']
        inputs.append(other['inputs'][start:start+n])
    binding['shift_windows'] = shifts
    result = []
    for mode in MODES:
        pred = [predict_both(v,h) if mode=='history' else predict_pure(mode,v) for v in inputs]
        result.append(np.stack(pred,axis=0))
    values = np.array(result,dtype=float)
    if values.shape!=(len(MODES),len(ARMS),n,k):
        raise ValueError('Predictor did not return one value per target and original window')
    minimal, history_only = predict_pure('minimal',x), predict_history(h)
    previous = np.full_like(y,np.nan)
    previous[1:] = np.where(mask[:-1], y[:-1], np.nan)
    aux = np.array([minimal,history_only,previous],dtype=float)
    if aux.shape!=(3,n,k):
        raise ValueError('Static, history and previous-observation controls must share target dimensions')
    if np.any(np.nanmax(aux[0],axis=0)-np.nanmin(aux[0],axis=0) > 1e-6):
        raise ValueError('Minimal tempo+whole-song energy control changed within a recording')
    mask = mask & np.isfinite(y) & np.isfinite(values).all((0,1)) & np.isfinite(aux).all(0)
    joined = np.concatenate((values.reshape(-1,n,k),aux),axis=0)
    cut = n//2
    result = {}
    for name,span in zip(VIEWS,(slice(0,n),slice(0,cut),slice(cut,n)),strict=True):
        r,mse,y_mean,p_mean,y_var = _measure(y[span],mask[span],joined[:,span])
        # The minimal predictor is statically specified; its within-song
        # correlation is undefined regardless of floating-point centering.
        r[-3] = np.nan
        d = {'n':mask[span].sum(0), 'truth_mean':y_mean, 'truth_var':y_var, 'prediction_mean':p_mean}
        for metric,scores,sign in (('r',r,1.),('mse',mse,-1.)):
            shaped = scores[:-3].reshape(len(MODES),len(ARMS),k)
            d[metric] = shaped
            d[metric+'_aux'] = scores[-3:]
            d[metric+'_gain'] = _contrast(shaped,sign,scores[-2])
        result[name] = d
    return binding,result,'measured'


def _compact(x):
    if isinstance(x,dict):
        return {a:_compact(b) for a,b in x.items()}
    if isinstance(x,np.ndarray):
        return _compact(np.around(x,7).tolist()) if x.dtype.kind=='f' else x.tolist()
    if isinstance(x,(list,tuple)):
        return [_compact(a) for a in x]
    if isinstance(x,(np.integer,np.bool_)):
        return x.item()
    if isinstance(x,(np.floating,float)):
        return float(x) if np.isfinite(x) else None
    return x


def _null_report(groups, g, k, draws):
    output = {}
    for view in VIEWS:
        output[view] = {}
        for mode_idx,mode in enumerate(MODES):
            arm = {}
            for metric in ('r','mse'):
                values = np.asarray([row[view][metric+'_gain'][mode_idx] for row in groups],dtype=float).reshape(g,3,k)
                arm[metric] = {}
                for i,name in enumerate(CONTROLS if mode=='history' else CONTROLS[:2]):
                    # The robustness halves retain target-wise coverage and medians.
                    # Bootstrap intervals and positivity tests use the full physical window set.
                    if view=='full':
                        arm[metric][name] = _bootstrap(values[:,i],draws)
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', RuntimeWarning)
                            m = np.nanmedian(values[:,i],axis=0) if g else np.full(k,np.nan)
                        arm[metric][name] = {'median':m, 'n':np.isfinite(values[:,i]).sum(0),
                                              'positive':(values[:,i]>0.).sum(0)}
            output[view][mode] = arm
    return output


def _admission(groups, summary):
    results = {}
    for mode_idx,mode in enumerate(MODES):
        arm = summary[mode]
        endpoints = {}
        for j,name in ((0,'strength'),(3,'direction_lag8'),(6,'envelope_lag15')):
            threshold = .10 if j==0 else .05
            margins = {}
            for null in ('shift','donor'):
                r = arm['r'][null]
                mse = arm['mse'][null]
                measured = r['n'][j]
                margins[null] = bool(measured>0 and measured>=.8*len(groups)
                                     and r['median'][j]>=threshold and r['positive'][j]>=.6*measured
                                     and r['ci95_lo'][j]>0 and mse['n'][j]>=.8*len(groups) and mse['median'][j]>0)
            ctrl = None
            if all(np.isfinite(arm['r'][z]['median'][j]) for z in ('shift','donor')):
                ctrl = min(('shift','donor'),key=lambda z: arm['r'][z]['median'][j])
            vals = np.asarray([a['full']['r_gain'][mode_idx,CONTROLS.index(ctrl),j] for a in groups]) if ctrl else np.array([])
            signs = vals[np.isfinite(vals)&(vals!=0)]
            sign_p = float(binomtest(int((signs>0).sum()),len(signs),alternative='greater').pvalue) if len(signs) else None
            if mode=='history':
                own = arm['r']['history_only']
                margins['history_only'] = bool(own['n'][j]>0 and own['n'][j]>=.8*len(groups) and own['median'][j]>0)
            endpoints[name] = {'pass':all(margins.values()),'comparison_gates':margins,'limiting':ctrl,
                               'sign_p':sign_p,'sign_n':len(signs),'holm_p':None}
        ordered=sorted(('direction_lag8','envelope_lag15'),key=lambda nm: endpoints[nm]['sign_p'] or 1.)
        accum=0.
        for idx,name in enumerate(ordered):
            p=endpoints[name]['sign_p']
            accum=max(accum,min(1.,(2-idx)*(1. if p is None else p)))
            endpoints[name]['holm_p']=accum if p is not None else None
            endpoints[name]['pass'] &= p is not None and accum<=.05
        results[mode]=endpoints
    return results


def _group(rows,k):
    shapes = {'n':(k,), 'truth_mean':(k,), 'truth_var':(k,), 'prediction_mean':(len(MODES)*len(ARMS)+3,k),
              'r':(len(MODES),len(ARMS),k),'mse':(len(MODES),len(ARMS),k),
              'r_aux':(3,k),'mse_aux':(3,k),'r_gain':(len(MODES),3,k),'mse_gain':(len(MODES),3,k)}
    group = {}
    for view in VIEWS:
        group[view]={}
        for key,shape in shapes.items():
            a=np.array([r[view][key] for r in rows],dtype=float).reshape(len(rows),*shape)
            group[view][key] = a.sum(0) if key=='n' else _mean(a)
    return group


def evaluate(records, donor_pool, target_names, predict_pure, predict_history, predict_both, donor_scale):
    """Score one blinded model and window width using only its actual TRAIN donor bank."""
    scale=np.asarray(donor_scale,dtype=float)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('TRAIN donor scales must be positive log-BPM and full-song dB standard deviations')
    if tuple(target_names[:7])!=PRIMARY_TARGETS or len(set(target_names))!=len(target_names):
        raise ValueError('Unexpected V10 endpoint schema')
    k=len(target_names)
    output={'target_names':list(target_names),'modes':MODES,'arm_order':ARMS,'aux_order':['minimal','history_only','previous'],
            'report_precision':'per-row and per-group arrays rounded to 7 decimals after full-precision statistics',
            'donor_scale':scale,'controls':CONTROLS,'domains':{}}
    for domain in ('fd','jd'):
        held=[r for r in records if r['domain']==domain and r['partition'] in ('val','validation','dev')]
        held.sort(key=lambda r:(r['group'],r['key']))
        if len(set(r['key'] for r in held))!=len(held):
            raise ValueError('Duplicate held-out recording')
        grouped=defaultdict(list)
        records_out=[]
        for r in held:
            binding,stats,status=_row(r,donor_pool,scale,k,predict_pure,predict_history,predict_both)
            binding['status']=status
            bucket=grouped[r['group']]
            if stats is not None:
                bucket.append(stats)
                body=stats['full']
                binding['common_counts']=body['n']
                # Individual correlations of all wrong-audio draws are kept for all
                # seven declared aggregate endpoints. The other per-effector channels
                # are reported across independent groups with the same support.
                binding['r_modes_x_arms_x_primary_targets']=body['r'][:,:,:7]
                binding['mse_own_modes_x_primary_targets']=body['mse'][:,0,:7]
                binding['r_shift_and_donor_means']=np.stack((body['r'][:,1:5,:7].mean(1),
                                                              body['r'][:,5:8,:7].mean(1)),axis=1)
            records_out.append(binding)
        keyed={g:_group(rows,k) for g,rows in grouped.items()}
        groups=list(keyed.values())
        g=len(groups)
        draws=np.random.default_rng(0).integers(0,g,(2000,g)) if g else np.empty((0,0),dtype=int)
        summary=_null_report(groups,g,k,draws)
        gates=_admission(groups,summary['full'])
        between={}
        tracked=[(f'{mode}_own',i*len(ARMS)) for i,mode in enumerate(MODES)]
        tracked += [('minimal',-3),('history_only',-2),('previous',-1)]
        truth=np.asarray([r['full']['truth_mean'] for r in groups]).reshape(g,k)
        for label,idx in tracked:
            pred=np.asarray([r['full']['prediction_mean'][idx] for r in groups]).reshape(g,k)
            between[label]=_between(truth,pred)
        areas={}
        for metric in ('r','mse'):
            measurements=np.asarray([v['full'][metric] for v in groups]).reshape(g,len(MODES),len(ARMS),k)
            average = np.mean(measurements[:, :, 1:5],axis=2)
            negative = np.mean(measurements[:, :, 5:8],axis=2)
            def worst_of(arr,axis):
                return np.max(arr,axis=axis) if metric=='r' else np.min(arr,axis=axis)
            areas[metric]={'group_equal_means_all_arms':_mean(measurements), 'mean_shift':_mean(average),
                           'mean_donor':_mean(negative),'mean_worst_shift':_mean(worst_of(measurements[:,:,1:5],2)),
                           'mean_worst_donor':_mean(worst_of(measurements[:,:,5:8],2)),
                           'static_history_previous':_mean(np.asarray([v['full'][metric+'_aux'] for v in groups]).reshape(g,3,k))}
        vwithin=np.asarray([v['full']['truth_var'] for v in groups]).reshape(g,k)
        between_var=_mean((truth-_mean(truth))**2)
        output['domains'][domain]={'records':records_out,'canonical_groups':g,
            'per_group':{name:{'common_counts':r['full']['n'],'within_variance':r['full']['truth_var'],
                               'r_gain':r['full']['r_gain'],'mse_gain':r['full']['mse_gain']}
                         for name,r in keyed.items()},
            'within_group_null_gains':summary,'within_group_arm_measurements':areas,
            'between_song_group_averages':between,'variance':{'mean_within_song':_mean(vwithin),'between_group_means':between_var},
            'gates':gates}
    both={}
    for mode in MODES:
        by_endpoint={name:all(output['domains'][d]['gates'][mode][name]['pass'] for d in ('fd','jd'))
                     for name in ('strength','direction_lag8','envelope_lag15')}
        both[mode]={**by_endpoint,'joint_screen_pass':by_endpoint['strength'] and (by_endpoint['direction_lag8'] or by_endpoint['envelope_lag15'])}
    output['both_domains']=both
    return _compact(output)
