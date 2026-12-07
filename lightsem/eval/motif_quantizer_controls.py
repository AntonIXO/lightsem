"""Quantizer utilization and fixed-recording permutation nulls for motif probabilities."""
from __future__ import annotations

import hashlib

import numpy as np


NLL_FLOOR = 1e-12


def _labels(values, k, name):
    """Allow explicit -1/NaN missing labels. Nonintegral or out-of-range codes are errors."""
    x = np.asarray(values)
    if x.ndim != 1 or x.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a vector of integer codes')
    present = np.isfinite(x) & (x != -1)
    if np.isinf(x).any() or np.any(present & ((x < 0) | (x >= k) | (x != np.floor(x)))):
        raise ValueError(f'{name} contains an invalid code')
    return np.where(present, x, -1).astype(np.int64), present


def _dataset(y, weights, k):
    if not isinstance(k, (int,np.integer)) or k < 2:
        raise ValueError('A motif quantizer needs at least two codes')
    labels, valid = _labels(y,k,'target')
    w = np.asarray(weights,dtype=float)
    if w.shape != labels.shape or not np.isfinite(w).all() or np.any(w < 0) or not np.isfinite(w.sum()):
        raise ValueError('Require finite nonnegative weights, one per window')
    return labels, w, valid & (w>0)


def _coverage(mask,w):
    n = int(mask.sum())
    weight = float(w[mask].sum())
    return {'windows':n, 'total_windows':len(w), 'weight':weight, 'total_weight':float(w.sum()),
            'weight_fraction':weight/float(w.sum()) if w.sum()>0 else None}


def _mean(values,w):
    total = w.sum()
    return float(np.dot(values,w)/total) if total>0 else None


def _kappa(matrix):
    total = matrix.sum()
    if total<=0:
        return None,None,None
    table = matrix/total
    actual = float(table.trace())
    chance = float(table.sum(0)@table.sum(1))
    return actual, chance, (actual-chance)/(1.-chance) if 1.-chance>1e-14 else None


def _optional(x,n):
    if x is None:
        return np.full(n,np.nan)
    a=np.asarray(x,dtype=float)
    if a.shape!=(n,) or np.isinf(a).any():
        raise ValueError('Expected one possibly missing (NaN) scalar per window')
    return a


def quantizer_diagnostics(y, weights, *, k=16, split_a=None, split_b=None, quantization_sse=None,
                          baseline_sse=None, distance_margin=None):
    """Weighted occupancy, even/odd split reliability and paired held-out distortion."""
    codes,w,valid = _dataset(y,weights,k)
    n=len(w)
    counts=np.bincount(codes[valid],minlength=k)
    mass=np.bincount(codes[valid],weights=w[valid],minlength=k)
    probs=mass/mass.sum() if mass.sum()>0 else np.zeros(k)
    positive=probs>0
    entropy=float(-np.dot(probs[positive],np.log2(probs[positive]))) if valid.any() else None
    result={'active_codes':int(positive.sum()), 'entropy_bits':entropy, 'perplexity':2.**entropy if entropy is not None else None,
            'dominant_code':int(np.argmax(probs)) if valid.any() else None,
            'dominant_fraction':float(probs.max()) if valid.any() else None, 'weighted_occupancy':probs.tolist(),
            'code_counts':counts.tolist(), 'coverage':_coverage(valid,w)}
    if (split_a is None)!=(split_b is None):
        raise ValueError('Both independent code assignments are needed to measure split agreement')
    matched=np.zeros(n,dtype=bool)
    matrix=np.zeros((k,k),dtype=float)
    if split_a is not None:
        a,good_a=_labels(split_a,k,'split_a')
        b,good_b=_labels(split_b,k,'split_b')
        if a.shape!=codes.shape or b.shape!=codes.shape:
            raise ValueError('Split assignments and full targets differ in number of windows')
        matched=valid & good_a & good_b
        np.add.at(matrix,(a[matched],b[matched]),w[matched])
    agreement, chance, kappa=_kappa(matrix)
    prevalence=matrix.sum(axis=1,keepdims=True)
    balanced=np.divide(matrix,prevalence,out=np.zeros_like(matrix),where=prevalence>0)
    balanced_agreement,balanced_chance,balanced_kappa=_kappa(balanced)
    result.update(split_agreement=agreement, split_chance_agreement=chance, group_weighted_kappa=kappa,
                  balanced_split_agreement=balanced_agreement, balanced_chance_agreement=balanced_chance,
                  balanced_kappa=balanced_kappa, split_coverage=_coverage(matched,w),
                  split_confusion_weight=matrix.tolist(),
                  balanced_kappa_scope='Equal weight per observed split-A code after applying caller recording/group weights')
    q,base=(_optional(v,n) for v in (quantization_sse,baseline_sse))
    if np.any(q<0) or np.any(base<0):
        raise ValueError('Squared reconstruction errors must be nonnegative')
    shared=valid & np.isfinite(q)&np.isfinite(base)
    q_only=valid & np.isfinite(q)
    qmean=_mean(q[shared],w[shared])
    bmean=_mean(base[shared],w[shared])
    result.update(quantization_sse=_mean(q[q_only],w[q_only]), quantization_coverage=_coverage(q_only,w),
                  paired_quantization_sse=qmean, paired_baseline_sse=bmean,
                  distortion_reduction=1.-qmean/bmean if bmean is not None and bmean>0 else None,
                  distortion_coverage=_coverage(shared,w))
    margin=_optional(distance_margin,n)
    m=valid & np.isfinite(margin)
    stats={'mean':None,'p10':None,'median':None,'p90':None,'nonpositive_fraction':None, 'coverage':_coverage(m,w)}
    if m.any():
        order=np.argsort(margin[m],kind='stable')
        values,wm=margin[m][order],w[m][order]
        cdf=np.cumsum(wm)/wm.sum()
        quantiles=values[np.minimum(np.searchsorted(cdf,[.1,.5,.9]),len(values)-1)]
        stats.update(mean=_mean(values,wm),p10=float(quantiles[0]),median=float(quantiles[1]),
                     p90=float(quantiles[2]),nonpositive_fraction=_mean((values<=0).astype(float),wm))
    result['distance_margin']=stats
    return result


def permutation_control(y, roles, recording_ids, weights, *, k=16, seed=0):
    """Compare actual labels, one shuffled realization and the exact exchangeable null.

    Probability rows are held at their original windows with the caller's weights.
    A uniform permutation exchanges each admitted label with every other admitted
    label in the same recording at equal probability, including itself. Hence the
    exact null uses ordinary empirical class counts, even when window weights differ.
    """
    labels,w,common=_dataset(y,weights,k)
    ids=np.asarray(recording_ids)
    if ids.shape!=labels.shape or ids.dtype.kind not in 'iuUOS':
        raise ValueError('Expected one canonical recording key per window')
    if not roles:
        raise ValueError('Expected one or more probability roles')
    n=len(labels)
    arrays={}
    pre_model=common.copy()
    missing={}
    for name,values in roles.items():
        p=np.asarray(values,dtype=float)
        if p.shape!=(n,k) or np.isinf(p).any():
            raise ValueError(f'Invalid probability table for {name}')
        available=np.isfinite(p).all(1)
        if np.any(np.isfinite(p).any(1)!=available):
            raise ValueError(f'Partially defined probability row for {name}')
        good=p[available]
        if np.any((good<0)|(good>1.+1e-7)) or not np.allclose(good.sum(1),1.,atol=1e-6,rtol=0):
            raise ValueError(f'{name} has unnormalized or invalid probabilities')
        arrays[name]=p
        common &= available
        missing[name]=_coverage(pre_model & ~available,w)
    loc=np.flatnonzero(common)
    admitted_ids=ids[loc]
    if any(not isinstance(key,(str,int,np.integer,np.str_)) or str(key)=='' for key in admitted_ids):
        raise ValueError('Recording keys must be nonempty strings or integers')
    if len({isinstance(key,(str,np.str_)) for key in admitted_ids})>1:
        raise ValueError('Mixed numeric and string recording keys are ambiguous')
    buckets={}
    for i,key in enumerate(admitted_ids):
        buckets.setdefault(key,[]).append(i)
    truth=labels[loc]
    permutation=np.arange(len(loc))
    rng=np.random.default_rng(seed)
    probabilities=np.zeros((len(loc),k))
    recording_info={}
    for key,indices in sorted(buckets.items()):
        ii=np.asarray(indices,dtype=int)
        permutation[ii]=rng.permutation(ii)
        counts=np.bincount(truth[ii],minlength=k)
        probabilities[ii]=counts/len(ii)
        recording_info[str(key)]={'n':len(ii),'weight':float(w[loc[ii]].sum()),
                                  'distinct_codes':int(np.count_nonzero(counts))}
    result={'scope':'uniform permutation among joint-admitted labels within each recording (self assignments allowed)',
            'multiclass_brier':'sum of squared classwise probability errors', 'nll_log_base':2, 'nll_floor':NLL_FLOOR,
            'top1_ties':'lowest code index', 'seed':int(seed),'matched_denominator':_coverage(common,w),
            'valid_target_coverage':_coverage(pre_model,w),'missing_by_role':missing,'recordings':recording_info,
            'permutation_source_window_index_sha256':hashlib.sha256(np.ascontiguousarray(loc[permutation],dtype='<i8').tobytes()).hexdigest(),
            'roles':{}}
    idx=np.arange(len(loc))
    shuffled=truth[permutation]
    ww=w[loc]
    for name,table in arrays.items():
        p=table[loc]
        # Only log scoring applies the numerical floor; Brier and top1 see the unmodified probabilities.
        nll=-np.log2(np.maximum(p,NLL_FLOOR))
        square=1.+np.sum(p*p,axis=1)
        top=np.argmax(p,axis=1)
        def score(label):
            return {'nll':_mean(nll[idx,label],ww), 'brier':_mean(square-2*p[idx,label],ww),
                    'top1':_mean((top==label).astype(float),ww)}
        factual=score(truth)
        sampled=score(shuffled)
        expected={'nll':_mean((probabilities*nll).sum(1),ww),
                  'brier':_mean(square-2*(p*probabilities).sum(1),ww),
                  'top1':_mean(probabilities[idx,top],ww)}
        def gain(null):
            return {metric:(None if factual[metric] is None else (1 if metric=='top1' else -1)*(factual[metric]-null[metric]))
                    for metric in factual}
        low=p<NLL_FLOOR
        result['roles'][name]={'factual':factual,'expected':expected,'permuted':sampled,
                               'gain_vs_expected':gain(expected),'gain_vs_permuted':gain(sampled),
                               'probability_zero_cells':int((p==0).sum()),'probability_floored_cells':int(low.sum()),
                               'factual_floored_windows':int(low[idx,truth].sum()),
                               'permuted_floored_windows':int(low[idx,shuffled].sum()),
                               'expected_target_floored_fraction':_mean((probabilities*low).sum(1),ww),
                               'top1_tied_windows':int(((p==p.max(1,keepdims=True)).sum(1)>1).sum())}
    return result
