"""Measured original-clock summaries of the V8 quarter-beat actor tables."""
from __future__ import annotations

import numpy as np

NAMES = ('overall_log_effort','upper_minus_lower_log_effort','upper_hold_fraction','lower_hold_fraction',
         'wrist_vertical_fraction','ankle_vertical_fraction','wrist_mirror_cosine','ankle_mirror_cosine',
         'wrist_coactivity','ankle_coactivity')


def time_grid(start,end,width):
    start,end=(np.asarray(x,dtype=np.float64) for x in (start,end))
    if (start.ndim!=1 or end.shape!=start.shape or not len(start) or not np.isfinite(start).all()
            or not np.isfinite(end).all() or np.any(end<=start) or np.max(np.abs(start[1:]-end[:-1]),initial=0)>1e-7):
        raise ValueError('Expected contiguous chronological measured quarter-beat intervals')
    first=int(np.ceil(start[0]/width-1e-9));last=int(np.floor(end[-1]/width+1e-9))
    return first, np.arange(first,last+1,dtype=float)*width


def integral(start,end,value,times):
    """Exact integral of piecewise constant values over measured unequal-duration quarters."""
    value=np.asarray(value,dtype=np.float64)
    flat=value.reshape(len(start),-1)
    idx=np.clip(np.searchsorted(start,times,side='right')-1,0,len(start)-1)
    totals=np.r_[np.zeros((1,flat.shape[1])),np.cumsum(flat*(end-start)[:,None],axis=0)]
    out=totals[idx]+flat[idx]*np.clip(times-start[idx],0,end[idx]-start[idx])[:,None]
    return out.reshape((len(times),)+value.shape[1:])


def phrase_targets(start,end,target,valid,coverage,width):
    start,end=(np.asarray(x,dtype=float) for x in (start,end))
    y=np.asarray(target,dtype=float);mask=np.asarray(valid,bool);cov=np.asarray(coverage,float)
    if (y.shape!=(len(start),10) or mask.shape!=y.shape or cov.shape!=y.shape
            or not np.isfinite(y[mask]).all() or not np.isfinite(cov).all() or np.any(cov<0) or np.any(cov>1+1e-6)):
        raise ValueError('Invalid actor table shape, observed value or coverage')
    first,edges=time_grid(start,end,width)
    n=max(len(edges)-1,0)
    values=np.zeros((n,10));covers=np.zeros_like(values);valid_out=np.zeros_like(values,dtype=bool)
    def integrate(x): return np.diff(integral(start,end,x,edges),axis=0)
    def put(i,target,observed,good=True):
        confident=(observed >= .70*width-1e-7)&np.isfinite(target)&good
        values[:,i]=np.where(confident,target,0.)
        covers[:,i]=np.clip(observed/width,0,1)
        valid_out[:,i]=confident
    # Exact simultaneous support cannot be reconstructed from partial-bin
    # marginals. Conservatively keep fully observed joint quarters in ratios.
    paired=mask[:,:2].all(1)&(cov[:,:2]>=1-1e-6).all(1)
    observed=integrate(paired);dur=np.maximum(observed,1e-12)
    logpower=np.exp(2*np.where(mask[:,:2],y[:,:2],0.))
    powers=integrate(paired[:,None]*logpower)/dur[:,None]
    put(0,.5*np.log(np.maximum(powers.mean(1),1e-6)),observed)
    put(1,.5*np.log(np.maximum(powers[:,0],1e-6)/np.maximum(powers[:,1],1e-6)),observed)
    for region in (0,1):
        wt=np.where(mask[:,region],cov[:,region],0.)
        dur=integrate(wt)
        held=y[:,region]<np.log(.10)
        put(2+region,integrate(wt*held)/np.maximum(dur,1e-12),dur)
    for limb,offset in enumerate((2,6)):
        coords=slice(offset,offset+4)
        wt=mask[:,coords].all(1)&(cov[:,coords]>=1-1e-6).all(1)
        v=np.where(mask[:,coords],y[:,coords],0.).reshape(-1,2,2)
        dur=integrate(wt); safe=np.maximum(dur,1e-12)
        power=integrate(v**2*wt[:,None,None])/safe[:,None,None]
        energy=power.sum((1,2))
        put(4+limb,power[:,:,1].sum(1)/np.maximum(energy,1e-12),dur,energy>1e-10)
        dot=integrate(wt*(v[:,0]*v[:,1]).sum(1))/safe
        length=np.sqrt(np.prod(power.sum(2),axis=1))
        put(6+limb,np.clip(dot/np.maximum(length,1e-12),-1,1),dur,length>1e-10)
        magnitude=np.linalg.norm(v,axis=2)
        means=integrate(wt[:,None]*magnitude)/safe[:,None]
        cross=integrate(wt*magnitude.prod(1))/safe-means.prod(1)
        variance=np.maximum(power.sum(2)-means**2,0.)
        denominator=np.sqrt(variance.prod(1))
        put(8+limb,np.clip(cross/np.maximum(denominator,1e-12),-1,1),dur,denominator>1e-8)
    return {'first_window':first,'time':edges[:-1],'target':values.astype('f'),'valid':valid_out,'coverage':covers.astype('f')}
