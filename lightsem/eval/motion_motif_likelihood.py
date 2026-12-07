"""Composition-paired probability scores for future observed motion motif codes.

All predictors are scored on exactly the same windows. The routine never
learns codebooks, model parameters, priors, temperatures or controls.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from lightsem.eval.motif_quantizer_controls import quantizer_diagnostics, permutation_control

REQUIRED=('full','history_nuisance','untrained','frequency','shift_quarter','shift_half','donor')
CLAIMS={'full':('history_nuisance','shift_quarter','shift_half','donor'),
        'history_nuisance':('history','hn_shift_quarter','hn_shift_half','hn_donor')}
EPS=1e-12
MIN_GROUP=24
OPTIONAL=('split_a','split_b','quantization_sse','baseline_sse','random_sse','distance_margin','energy','missingness')


def _json(x):
    if isinstance(x,dict):return {str(k):_json(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [_json(v) for v in x]
    if isinstance(x,(np.ndarray,np.generic)):return _json(x.tolist())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def _row(raw,k,required):
    target=np.asarray(raw['target'])
    if target.ndim==0:target=target.reshape(1)
    if target.ndim!=1:raise ValueError('Target must contain one code per chronological window')
    n=len(target)
    ids=np.asarray(raw.get('valid',np.ones(n,bool)),dtype=bool).reshape(-1)
    if ids.shape!=(n,):raise ValueError('Target and validity mask lengths differ')
    mask=ids & np.isfinite(target) & (target>=0) & (target<k)
    target_count=int(mask.sum())
    if np.any(target[mask]!=target[mask].astype(int)):raise ValueError('Noninteger motion code')
    probs=raw['probabilities']
    if required-set(probs):raise ValueError(f'Missing probability roles {sorted(required-set(probs))}')
    checked={}
    role_missing={}
    for role,val in probs.items():
        p=np.asarray(val,dtype=np.float64)
        if n==1 and p.shape==(k,):p=p[None]
        if p.shape!=(n,k):raise ValueError(f'Wrong {role} probability shape {p.shape}; expected {(n,k)}')
        available=np.isfinite(p).all(1)
        if np.any((np.isfinite(p).any(1))&~available):
            raise ValueError(f'Partial posterior in {role}')
        bad=(np.any(p<0,axis=1)|np.any(p>1,axis=1)|(np.abs(p.sum(1)-1)>1e-6))
        if np.any(bad & available & ids):raise ValueError(f'Invalid {role} probability vector')
        mask &= available
        role_missing[role]=int(np.sum(~available&ids))
        checked[role]=p
    opt={}
    for name in OPTIONAL:
        v=np.asarray(raw.get(name,np.full(n,np.nan)),float).reshape(-1)
        if v.shape!=(n,):raise ValueError(f'{name} must have one value per target')
        opt[name]=v[mask]
    return {'key':str(raw.get('key',raw['group'])),'group':str(raw['group']),'domain':str(raw['domain']),
            'total':n,'target_valid':target_count,'matched':int(mask.sum()),'role_missing':role_missing,
            'y':target[mask].astype(np.int64),'prob':{r:p[mask] for r,p in checked.items()},'optional':opt}


def window_scores(y,p):
    n=len(y);prob=p[np.arange(n),y];top=p.argmax(1);confidence=p[np.arange(n),top]
    return {'nll_bits':-np.log2(np.maximum(prob,EPS)),
            'brier':1+np.square(p).sum(1)-2*prob,'top1':top==y,'confidence':confidence,
            'entropy_bits':-np.sum(p*np.log2(np.maximum(p,EPS)),axis=1),'floored':prob<EPS}


def _summary(y,p,w):
    s=window_scores(y,p);bin_id=np.minimum((10*s['confidence']).astype(int),9)
    hist=np.stack([np.bincount(bin_id,weights=w*v,minlength=10) for v in
                   (np.ones(len(y)),s['confidence'],s['top1'])],axis=0)
    meta={a:float(w@v) for a,v in s.items()}
    meta['ece10']=float(np.abs(hist[1]-hist[2]).sum())
    return meta,hist


def _bootstrap(x,draws):
    x=np.asarray(x,float)
    if len(x)==0:return {'mean':None,'median':None,'n':0,'positive':0,'lower95':None,'upper95':None}
    avg=x[draws].mean(axis=1)
    lo,hi=np.quantile(avg,[.025,.975])
    return {'mean':float(x.mean()),'median':float(np.median(x)),'n':len(x),
            'positive':int((x>0).sum()),'fraction_positive':float((x>0).mean()),
            'lower95':float(lo),'upper95':float(hi)}


def _collect_group(records,roles,claims):
    admitted=[r for r in records if r['matched']]
    n=sum(r['matched'] for r in admitted)
    if n<MIN_GROUP:return None
    # Split windows of the same recording, if supplied in multiple row chunks,
    # must not earn extra weight for their packaging.
    by_record=defaultdict(int)
    for r in admitted:by_record[r['key']]+=r['matched']
    w=np.concatenate([np.full(r['matched'],1/(len(by_record)*by_record[r['key']])) for r in admitted])
    y=np.concatenate([r['y'] for r in admitted])
    z={s:np.concatenate([r['prob'][s] for r in admitted]) for s in roles}
    opt={s:np.concatenate([r['optional'][s] for r in admitted]) for s in OPTIONAL}
    keys=np.concatenate([np.repeat(r['key'],r['matched']) for r in admitted])
    details={}; hist={}
    for s in roles:details[s],hist[s]=_summary(y,z[s],w)
    gains={}
    for claim in claims:
        reference,quarter,half,donor=CLAIMS[claim]
        gain={s:details[s]['nll_bits']-details[claim]['nll_bits'] for s in roles if s!=claim}
        gain['mean_shift']=(gain[quarter]+gain[half])/2
        gains[claim]=gain
    return {'n':n,'w':w,'y':y,'keys':keys,'roles':z,'details':details,'hist':hist,'optional':opt,'gains':gains}


def _energy_diagnostics(groups,claim):
    result={}
    for key in ('energy','missingness'):
        rows=[]
        for q in groups:
            v=q['optional'][key]
            if np.isfinite(v).sum()<2:continue
            full=window_scores(q['y'],q['roles'][claim])['nll_bits']
            hn=window_scores(q['y'],q['roles'][CLAIMS[claim][0]])['nll_bits']
            take=np.isfinite(v);x=v[take]; gain=(hn-full)[take]
            if np.std(x)>1e-12 and np.std(gain)>1e-12:rows.append(float(np.corrcoef(x,gain)[0,1]))
        result[key]={'groups_with_defined_within_correlation':len(rows),'mean_within_group_r_to_nll_gain':float(np.mean(rows)) if rows else None}
    return result


def _aggregate(groups,roles,k,draws,seed,claims):
    g=len(groups)
    target=np.concatenate([q['y'] for q in groups])
    weights=np.concatenate([q['w']/g for q in groups])
    recording=np.concatenate([np.asarray([f'{i}/{s}' for s in q['keys']]) for i,q in enumerate(groups)])
    prob={s:np.concatenate([q['roles'][s] for q in groups]) for s in roles}
    opt={name:np.concatenate([q['optional'][name] for q in groups]) for name in OPTIONAL}
    quant=quantizer_diagnostics(target,weights,k=k,**{key:opt[key] for key in
        ('split_a','split_b','quantization_sse','baseline_sse','distance_margin')})
    quant['random_quantization_sse_groupbalanced']=None
    m=np.isfinite(opt['random_sse'])&np.isfinite(opt['quantization_sse'])
    if m.any():
        sw=weights[m]/weights[m].sum()
        quant['random_quantization_sse_groupbalanced']=float(sw@opt['random_sse'][m])
        den=sw@opt['random_sse'][m]
        quant['distortion_reduction_vs_random_init']=float(1-sw@opt['quantization_sse'][m]/den) if den>0 else None
    perm=permutation_control(target,prob,recording,weights,k=k,seed=seed)
    role_summaries={}
    for s in roles:
        sums={met:_bootstrap([q['details'][s][met] for q in groups],draws) for met in ('nll_bits','brier','top1','entropy_bits','confidence','floored')}
        hist=np.stack([q['hist'][s] for q in groups])
        mass,confidence,correct=hist.mean(0)
        b=hist[draws].mean(1); ci=np.quantile(np.abs(b[:,1]-b[:,2]).sum(1),[.025,.975])
        bins=[]
        for i in range(10):
            bins.append({'lo':i/10,'hi':(i+1)/10,'weight':mass[i],'accuracy':correct[i]/mass[i] if mass[i] else None,
                         'confidence':confidence[i]/mass[i] if mass[i] else None})
        marginal=weights@prob[s]
        sums.update(ece10=float(np.abs(confidence-correct).sum()),ece10_ci95=ci,
                    reliability=bins,predicted_code_mass=marginal,
                    marginal_predicted_entropy_bits=float(-marginal@np.log2(np.maximum(marginal,EPS))))
        role_summaries[s]=sums
    contrasts={}
    for claim in claims:
        sides={}
        _,quarter,half,_=CLAIMS[claim]
        for role in (*[s for s in roles if s!=claim],'mean_shift'):
            gains=[q['gains'][claim][role] for q in groups]
            bscore=[]
            for q in groups:
                d=q['details']
                ctrl=(d[half]['brier']+d[quarter]['brier'])/2 if role=='mean_shift' else d[role]['brier']
                bscore.append(ctrl-d[claim]['brier'])
            sides[role]={'nll_gain_bits':_bootstrap(gains,draws),'brier_gain':_bootstrap(bscore,draws)}
        contrasts[claim]=sides
    return role_summaries,contrasts,quant,perm


def _gates(summary,contrasts,coverage,claim):
    reference,quarter,half,donor=CLAIMS[claim]
    full=summary[claim];hn=summary[reference]
    paired={}
    for control in (reference,'mean_shift',donor):
        score=contrasts[control]['nll_gain_bits']
        paired[control]=bool(score['mean']>=.05 and score['fraction_positive']>=.60 and score['lower95']>0)
    # Use directly computed equal-group quantities from admitted columns. Split
    # labels and quantization distortion may be absent; absent evidence cannot pass.
    checks={'group_coverage':coverage>=.8,claim+'_entropy':full['entropy_bits']['mean']>=2.,
            claim+'_brier':full['brier']['mean']<=hn['brier']['mean']+.005,
            claim+'_ece10':full['ece10']<=max(.10,hn['ece10']+.03),
            'quarter_positive':contrasts[quarter]['nll_gain_bits']['mean']>0,
            'half_positive':contrasts[half]['nll_gain_bits']['mean']>0}
    checks.update(paired)
    return checks


def quantization_gate(quant):
    def at_least(key,threshold):
        value=quant.get(key)
        return bool(value is not None and np.isfinite(value) and value>=threshold)
    peak=quant.get('dominant_fraction')
    return {'occupied_codes':at_least('active_codes',12),'empirical_entropy':at_least('entropy_bits',2.5),
            'majority_code':bool(peak is not None and np.isfinite(peak) and peak<=.45),
            'split_half_agreement':at_least('split_agreement',.65),
            'quantization_distortion':at_least('distortion_reduction',.10)}


def evaluate(rows,*,expected_groups=None,k=16,bootstrap=2000,seed=0,claims=('full','history_nuisance')):
    """Score prospective validation probabilities, grouped by original composition.

    One row per recording is conventional. Multiple chunks of a recording retain
    its single group-balanced weight. Supply expected_groups mapping domain to
    frozen canonical group IDs (or counts) to identify entirely absent groups.
    """
    if k!=16 or bootstrap!=2000 or seed!=0:raise ValueError('Expected the frozen 16-code, 2000-draw seed-0 protocol')
    claims=tuple(claims)
    if not claims or set(claims)-set(CLAIMS) or len(set(claims))!=len(claims):
        raise ValueError('Unknown, empty or repeated motion-motif claim')
    required={role for claim in claims for role in (claim,*CLAIMS[claim])}
    if 'full' in claims:required.update(REQUIRED)
    rows=[_row(r,k,required) for r in rows]
    if not rows:raise ValueError('Need declared validation records, including zero-coverage rows where possible')
    roles=tuple(sorted(rows[0]['prob']))
    if 'full' not in claims and 'full' in roles:
        raise ValueError('Secondary-only evaluation must not open rich-model predictions')
    if any(tuple(sorted(r['prob']))!=roles for r in rows):raise ValueError('Model roles differ across recordings')
    expected_groups=expected_groups or {}
    result={'arms':roles,'claims':claims,'group_minimum_matched_windows':MIN_GROUP,'probability_floor_for_log2':EPS,
            'calibration_bins':'10 fixed confidence bins [i/10,(i+1)/10), with 1 in the tenth',
            'bootstrap':{'unit':'canonical group','draws':bootstrap,'seed':seed,'interval':'paired percentile 95% for mean'},
            'weights':'each canonical group gets equal mass, each represented recording gets equal mass within group, uniform matched windows within recording',
            'domains':{}}
    for domain in sorted(set(r['domain'] for r in rows)|set(expected_groups)):
        subset=[r for r in rows if r['domain']==domain];bundle=defaultdict(list)
        for r in subset:bundle[r['group']].append(r)
        expected=expected_groups.get(domain)
        if isinstance(expected,(int,np.integer)):total=int(expected);names=set(bundle)
        elif expected is None:total=len(bundle);names=set(bundle)
        else:
            expected=list(map(str,expected));names=set(expected);total=len(names)
            if len(names)!=len(expected) or set(bundle)-names:raise ValueError('Unexpected or duplicated frozen group')
        if len(bundle)>total or total<=0:raise ValueError('Invalid original validation group count')
        groups=[];group_report={}
        for name in sorted(names):
            records=bundle.get(name,[])
            q=_collect_group(records,roles,claims)
            common=sum(r['matched'] for r in records)
            group_report[name]={'original_windows':sum(r['total'] for r in records),'target_valid':sum(r['target_valid'] for r in records),
                                'matched':common,'recordings':sorted(set(r['key'] for r in records)),
                                'role_missing':{s:sum(r['role_missing'][s] for r in records) for s in roles}}
            if q is None:
                group_report[name]['scope']='insufficient_common_windows'
                continue
            groups.append(q)
            group_report[name].update(scope='measured',role_scores=q['details'],nll_gain_bits_by_claim=q['gains'])
            if 'full' in claims:group_report[name]['nll_gain_bits_full']=q['gains']['full']
        denom={'expected_groups':total,'declared_source':domain in expected_groups,'groups_in_rows':len(bundle),
               'eligible_groups':len(groups),'eligible_fraction':len(groups)/total,
               'windows_eligible_groups':sum(q['n'] for q in groups),'groups':group_report}
        if not groups:
            result['domains'][domain]={**denom,'pass':False,'status':'unqualified_no_eligible_groups'};continue
        draw=np.random.default_rng(seed).integers(0,len(groups),size=(bootstrap,len(groups)))
        scores,contrasts,quant,perm=_aggregate(groups,roles,k,draw,seed,claims)
        qchecks=quantization_gate(quant)
        per_claim={}
        for claim in claims:
            checks=_gates(scores,contrasts[claim],denom['eligible_fraction'],claim)
            checks.update(qchecks,known_original_denominator=bool(denom['declared_source']))
            per_claim[claim]={'checks':checks,'pass':all(checks.values())}
        d={**denom,'role_scores':scores,'quantization':quant,'permuted_target':perm,'claim_gates':per_claim,
           'energy_and_missingness':{c:_energy_diagnostics(groups,c) for c in claims},'status':'measured'}
        for c in claims:d[c+'_vs_control']=contrasts[c]
        d['checks']=per_claim['full']['checks'] if 'full' in claims else {}
        d['pass']=per_claim.get('full',{}).get('pass',False)
        result['domains'][domain]=d
    result['claims_pass']={c:all(result['domains'].get(d,{}).get('claim_gates',{}).get(c,{}).get('pass',False)
                                 for d in ('fd','jd')) for c in claims}
    result['both_domains_pass']=result['claims_pass'].get('full',False)
    return _json(result)
