"""Independent CPU measurement of native planner outputs on the original 2-Hz labels.

This measures the supervised 48-channel planner head and its 32-D recurrence
embedding. The separate stereo addition to flow conditioning is not an output
of this head. Temporal filtering below belongs only to the registered label
measurement and never transforms generated 3-D samples.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np


REGIONS=('lower_body','torso','head','left_arm','right_arm','whole_articulation')
QUANTILES=(.1,.5,.9)
DURATION_CLASSES=('<0.5s','[0.5,1)s','[1,2)s','>=2s')
COMPONENT_WEIGHTS={'quantile_huber':1.,'low_bce':.25,'duration_ce':.10,'recurrence_mse':.10}


def _numpy(x):
    # Accept original CPU/GPU Torch outputs detached to CPU for independent scoring.
    if hasattr(x,'detach'):
        x=x.detach().float().cpu().numpy() if x.is_floating_point() else x.detach().cpu().numpy()
    return np.asarray(x)


def _masks(x,shape,name):
    a=_numpy(x)
    if a.shape!=shape or not np.isin(a,(0,1)).all():
        raise ValueError(f'Invalid {name} shape/values: expected {shape}')
    return a.astype(bool)


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def _r(a,b):
    if len(a)<2:return None
    a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/den,-1.,1.)) if den>1e-12 else None


def _huber(error):
    absolute=np.abs(error)
    return np.where(absolute<.1,.5*absolute**2/.1,absolute-.05)


@lru_cache(maxsize=8)
def _recurrence_indices(padded_bins):
    import torch
    # Match the training code's float32 linspace and subsequent floor-to-long.
    # With 1024 padded bins, this is *not* 64 evenly spaced points in one song.
    return torch.linspace(0,padded_bins-1,min(64,padded_bins),dtype=torch.float32).long().unique().numpy()


def observed_labels(*,domain,pose=None,mask=None,native=None):
    """Compute the exact cached supervision recipe from its registered observation.

    FD accepts native139 and uses the fixed frontal projection and canonical
    torso scale. JD accepts the original 13-joint Y-up, hip-centered and already
    torso-normalized projected observations, plus their per-joint validity.
    """
    import torch
    from lightsem.experiments.native_dynamics.kinematics import coarse_targets, project_native
    if domain=='fd':
        if native is None or pose is not None or mask is not None:raise ValueError('FD needs native139 only')
        d=torch.as_tensor(_numpy(native),dtype=torch.float32,device='cpu')
        if d.ndim!=2 or d.shape[1]!=139 or not torch.isfinite(d).all():raise ValueError('Invalid FD native source')
        with torch.no_grad():
            p,_=project_native(d[None],torch.ones((1,len(d)),dtype=torch.bool))
        xy=p[0].numpy();valid=np.ones(xy.shape[:2],bool)
    elif domain=='jd':
        if native is not None or pose is None or mask is None:raise ValueError('JD needs original normalized pose and mask')
        xy=_numpy(pose).astype(np.float32)
        if xy.ndim!=3 or xy.shape[1:]!=(13,2):raise ValueError('JD observations must be [T,13,2]')
        valid=_masks(mask,xy.shape[:2],'observed joint')
        if not np.isfinite(xy[valid]).all():raise ValueError('Nonfinite observed JD joint')
    else:raise ValueError('Unknown motion-supervision domain')
    if len(xy)<10:raise ValueError('No measurable native 30-Hz observation interval')
    return coarse_targets(xy,valid)


def _pred_arrays(pred,n,padded_bins):
    parsed={}
    for key,width in (('raw',48),('packed',48),('embedding',32)):
        a=_numpy(pred[key])
        if key!='embedding' and a.ndim>=3 and a.shape[-2:]==(6,8):
            a=a.reshape(*a.shape[:-2],48)
        if a.ndim==3 and a.shape[0]==1:a=a[0]
        if a.ndim!=2 or a.shape[1]!=width or a.shape[0] not in (n,padded_bins):
            raise ValueError(f'{key}: expected [{n} or {padded_bins},{width}], optionally single-batch')
        a=a[:n].astype(float)
        if not np.isfinite(a).all():raise ValueError(f'Nonfinite planner output in original song bins ({key})')
        parsed[key]=a if key=='embedding' else a.reshape(n,6,8)
    return parsed


def _reliability(p,y,*,confidence=False):
    if len(p)==0:return {'n':0,'ece10':None}
    idx=np.minimum((np.clip(p,0.,1.)*10).astype(int),9)
    count=np.bincount(idx,minlength=10)
    predicted=np.bincount(idx,weights=p,minlength=10)
    observed=np.bincount(idx,weights=y,minlength=10)
    return {'n':int(len(p)),'ece10':float(np.abs(predicted-observed).sum()/len(p)),
            'bin_count':count.tolist(),'bin_prediction_sum':predicted.tolist(),
            'bin_observed_sum':observed.tolist(),
            'calibration_target':'categorical top-class correctness' if confidence else 'observed regional low-speed fraction'}


def _component(x,mask):
    return _mean(x[mask])


def score_record(labels,predictions,*,padded_bins=1024):
    """Score one complete recording. Every arm uses identical original valid bins.

    labels = {plan[B,48], plan_valid[B,6,3], time[B], pose_context[B,26],
    pose_context_valid[B]}. Each predictions[role] holds raw[B,48], packed[B,48]
    and embedding[B,32], allowing original padded width or singleton batch.
    Overall loss is undefined if any of the four registered components is
    unobserved. 'observed_weighted_sum' explicitly states its reduced scope.
    """
    t=_numpy(labels['time']).astype(float)
    if (t.ndim!=1 or not len(t) or len(t)>padded_bins or not np.allclose(t,(np.arange(len(t))*15+7)/30,
                                                                        atol=1e-5,rtol=0)):
        raise ValueError('Labels must use the complete 2-Hz planner clock (native frame 15*b+7)')
    n=len(t)
    target=_numpy(labels['plan']).astype(float)
    if target.shape not in ((n,48),(n,6,8)):raise ValueError('Expected [B,48] native planner labels')
    target=target.reshape(n,6,8)
    masks=_masks(labels['plan_valid'],(n,6,3),'planner supervision')
    qm,hm,dm=(masks[...,i] for i in range(3))
    # Missing-confidence or censored cells may carry numerical fillers. They are
    # never interpreted as observed rests or a fifth duration class.
    speed=target[:,:,:3][qm];low=target[:,:,3][hm];dur=target[:,:,4:][dm]
    if (not np.isfinite(speed).all() or np.any(speed<0) or np.any(np.diff(speed,axis=1)<-1e-6)
            or not np.isfinite(low).all() or np.any((low<0)|(low>1))
            or not np.isin(dur,(0.,1.)).all() or not np.all(dur.sum(1)==1)):
        raise ValueError('Invalid supported planner labels')
    contexts=_numpy(labels['pose_context']).astype(float)
    known=_masks(labels['pose_context_valid'],(n,),'pose-context validity')
    if contexts.shape!=(n,26) or not np.isfinite(contexts[known]).all():raise ValueError('Invalid supported pose context')
    idx=_recurrence_indices(int(padded_bins)); real=idx[idx<n]; sampled=real[known[real]]
    lag=np.abs(sampled[:,None]-sampled[None,:])>=4
    i,j=np.where(lag)
    v=contexts[sampled];v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    true_recurrence=(v[i]*v[j]).sum(1)
    support={'bins':n,'quantile_region_bins':int(qm.sum()),'quiet_region_bins':int(hm.sum()),
             'duration_region_bins':int(dm.sum()),'duration_censored_or_missing':int(dm.size-dm.sum()),
             'pose_context_valid_bins':int(known.sum()),'recurrence_sampling_bins':int(len(idx)),
             'recurrence_valid_sampled_bins':sampled.tolist(),'ordered_recurrence_pairs':int(len(i)),
             'by_region':{name:{'quantile':int(qm[:,r].sum()),'low':int(hm[:,r].sum()),'duration':int(dm[:,r].sum()),
                                'duration_counts':target[:,r,4:][dm[:,r]].sum(0).astype(int).tolist()} for r,name in enumerate(REGIONS)}}
    result={'support':support,'loss_weights':dict(COMPONENT_WEIGHTS),'padded_bins':int(padded_bins),'roles':{}}
    for name,pred in predictions.items():
        p=_pred_arrays(pred,n,int(padded_bins));packed=p['packed'];raw=p['raw']
        if (np.any(packed[:,:,:3]<-1e-6) or np.any(np.diff(packed[:,:,:3],axis=2)<-1e-6)
                or np.any(packed[:,:,3:]< -1e-6) or np.any(packed[:,:,3:]>1+1e-6)
                or not np.allclose(packed[:,:,4:].sum(2),1.,atol=3e-4,rtol=0)):
            raise ValueError(f'{name}: expected packed regional quantiles and probabilities (not later fusion/latent state)')
        z=raw[:,:,3]; yy=target[:,:,3]; low_loss=np.logaddexp(0.,z)-yy*z
        zd=raw[:,:,4:]; mx=zd.max(2,keepdims=True); lprob=zd-mx-np.log(np.exp(zd-mx).sum(2,keepdims=True))
        duration_loss=-(target[:,:,4:]*lprob).sum(2)
        delta=packed[:,:,:3]-target[:,:,:3];qloss=_huber(delta).mean(2)
        embedding=p['embedding'][sampled]
        predicted_recurrence=(embedding[i]*embedding[j]).sum(1)
        components={'quantile_huber':_component(qloss,qm),'low_bce':_component(low_loss,hm),
                    'duration_ce':_component(duration_loss,dm),'recurrence_mse':_mean((predicted_recurrence-true_recurrence)**2)}
        available=[k for k,x in components.items() if x is not None]
        observed=sum(COMPONENT_WEIGHTS[k]*components[k] for k in available) if available else None
        complete=len(available)==len(COMPONENT_WEIGHTS)
        rp={}
        for r,region in enumerate(REGIONS):
            m=qm[:,r];qh=packed[:,r,:3][m];qt=target[:,r,:3][m]
            h=hm[:,r]; hp=packed[h,r,3];ht=target[h,r,3]
            d=dm[:,r]; dp=packed[d,r,4:];dt=target[d,r,4:]
            correct=dp.argmax(1)==dt.argmax(1) if len(dp) else np.empty(0,bool)
            rp[region]={'log1p_quantile_mae':np.abs(qh-qt).mean(0).tolist() if len(qh) else [None]*3,
                        'quantile_within_r':[_r(qh[:,k],qt[:,k]) for k in range(3)],
                        'pred_log_quantile_sd':qh.std(0).tolist() if len(qh) else [None]*3,
                        'observed_log_quantile_sd':qt.std(0).tolist() if len(qh) else [None]*3,
                        'quantile_huber':_mean(qloss[:,r][m]),'low_bce':_mean(low_loss[:,r][h]),
                        'low_fraction_mse':_mean((hp-ht)**2),'low_frame_brier':_mean(ht*(1-hp)**2+(1-ht)*hp**2),
                        'low_true_mean':_mean(ht),'low_predicted_mean':_mean(hp),'low_within_r':_r(hp,ht),
                        'duration_ce':_mean(duration_loss[:,r][d]),'duration_brier':_mean(((dp-dt)**2).sum(1)),
                        'duration_top1':_mean(correct),'duration_predicted_mass':dp.mean(0).tolist() if len(dp) else [None]*4,
                        'duration_observed_mass':dt.mean(0).tolist() if len(dt) else [None]*4}
        allp=packed[:,:,4:][dm]
        allh=packed[:,:,3][hm]
        durations_ok=allp.argmax(1)==dur.argmax(1) if len(allp) else np.empty(0,bool)
        packerr=np.max(np.abs(np.exp(lprob)-packed[:,:,4:]))
        sig=np.exp(-np.logaddexp(0.,-z))
        qpack=np.logaddexp(0.,raw[:,:,:3]).cumsum(2)
        packerr=float(max(packerr,np.max(abs(sig-packed[:,:,3])),np.max(abs(qpack-packed[:,:,:3]))))
        result['roles'][name]={
            'loss':observed if complete else None,'observed_weighted_sum':observed,'components':components,
            'complete':complete,'missing_components':[c for c in COMPONENT_WEIGHTS if c not in available],
            'packing_max_abs_difference':packerr,'by_region':rp,
            'low_calibration':_reliability(allh,low),
            'duration_calibration':_reliability(allp.max(1),durations_ok,confidence=True) if len(allp) else {'n':0,'ece10':None},
            'recurrence_pair_correlation':_r(predicted_recurrence,true_recurrence),
            'recurrence_target_similarity_mean':_mean(true_recurrence),'recurrence_prediction_mean':_mean(predicted_recurrence),
            'valid_sampled_embedding_norm_mean':_mean(np.linalg.norm(embedding,axis=1)) if len(embedding) else None}
    return result
