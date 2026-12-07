"""Unfiltered 30 Hz actor persistence on fixed windows of original audio time."""
import numpy as np

from scripts.motion.build_native_beat_actor_corpus import actor_targets


EFFECTORS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
EFFECTOR_NAMES = ("log_effort", "direction_lag8", "direction_lag4", "direction_lag16", "envelope_lag15")
NAMES = ("overall_log_effort", "upper_log_effort", "lower_log_effort", *EFFECTOR_NAMES[1:])
LAGS = (8, 4, 16, 15)


def native_endpoints(time, xy, observed):
    """Use precisely the V8 torso coordinates and native edge masks at every original sample."""
    t = np.asarray(time, dtype=np.float64)
    if t.ndim != 1 or len(t) < 4 or not np.isfinite(t).all() or not np.allclose(np.diff(t), 1/30, atol=1e-5, rtol=0):
        raise ValueError("Expected the original continuous 30 Hz sample clock; missing joints require masks")
    native = actor_targets(t, xy, observed, t[:-1], t[1:])
    q = np.concatenate((native["position_start"], native["position_end"][-1:])).astype(np.float64)
    edge_valid = native["valid"][:, 2:].reshape(len(t)-1, 4, 2).all(2)
    return t, q, edge_valid


def _window_stats(t, q, edge_valid):
    n = len(t) - 3
    # Both 100 ms velocities and their full intervening span must be observed;
    # differencing unrelated endpoints across a dropout would fake persistence.
    bad = np.concatenate((np.zeros((1,4),np.int32), (~edge_valid).cumsum(0, dtype=np.int32)))
    vel = (q[3:] - q[:-3]) / (t[3:] - t[:-3])[:,None,None]
    power = np.square(vel).sum(2)
    present = (bad[3:] - bad[:-3]) == 0
    possible = np.asarray([n, *(n-lag for lag in LAGS)], dtype=np.int16)
    counts = np.zeros((4,len(EFFECTOR_NAMES)),np.int16)
    values = np.zeros(counts.shape,np.float64); valid = np.zeros(counts.shape,bool)
    counts[:,0] = present.sum(0)
    valid[:,0] = counts[:,0] >= .60*n
    energy = (power * present).sum(0) / np.maximum(1,counts[:,0])
    values[:,0] = .5 * np.log(np.maximum(1e-6,energy))
    envelope = .5*np.log(np.maximum(power, 1e-6))
    envelope -= (envelope*present).sum(0) / np.maximum(1,counts[:,0])
    for col, lag in enumerate(LAGS,1):
        pair = (bad[3+lag:] - bad[:-(3+lag)]) == 0
        counts[:,col] = pair.sum(0)
        if col == 4:
            a,b = envelope[:-lag,:,None], envelope[lag:,:,None]
        else:
            a,b = vel[:-lag], vel[lag:]
        w = pair[...,None]
        dot = np.sum(w*a*b,axis=(0,2))
        norm = np.sqrt(np.sum(w*a*a,axis=(0,2))*np.sum(w*b*b,axis=(0,2)))
        valid[:,col] = (counts[:,col] >= .60 * possible[col]) & (norm > 1e-10*np.maximum(1,counts[:,col]))
        values[:,col] = np.clip(dot / np.maximum(norm,1e-12),-1,1)
    return np.where(valid,values,0), valid, counts, possible


def summarize_windows(t, q, edge_valid, width, beats=None):
    if width not in (4,8):
        raise ValueError("Only the registered four- and eight-second windows are supported")
    first = int(np.ceil(t[0]/width-1e-8))
    last = int(np.floor(t[-1]/width+1e-8))
    starts = width*np.arange(first,last,dtype=np.float64)
    shape=(len(starts),4,len(EFFECTOR_NAMES))
    effector=np.zeros(shape,np.float32); ev=np.zeros(shape,bool); counts=np.zeros(shape,np.int16)
    possible=np.empty((len(starts),len(EFFECTOR_NAMES)),np.int16)
    if beats is None:
        beats = np.empty(0)
    beats = np.asarray(beats,dtype=float)
    if beats.ndim!=1 or not np.isfinite(beats).all() or np.any(np.diff(beats)<=0):
        raise ValueError("Invalid measured beats")
    beat_count = (np.searchsorted(beats,starts + width)-np.searchsorted(beats,starts)).astype(np.int16)
    bpm=np.zeros(len(starts),np.float32); bpm_valid=np.zeros(len(starts),bool)
    for k,s in enumerate(starts):
        lo=np.searchsorted(t,s-1e-8)
        hi=np.searchsorted(t,s+width+1e-8,side="right")
        if hi-lo not in (round(width*30),round(width*30)+1):
            raise ValueError("Incomplete regular samples inside a complete physical window")
        effector[k],ev[k],counts[k],possible[k]=_window_stats(t[lo:hi],q[lo:hi],edge_valid[lo:hi-1])
        use=(beats[:-1]<s+width)&(beats[1:]>s)
        if use.any():
            bpm[k]=60 / np.median(np.diff(beats)[use]);bpm_valid[k]=True
    y=np.zeros((len(starts),len(NAMES)),np.float32); mask=np.zeros_like(y,dtype=bool); cov=np.zeros_like(y)
    ratios=counts/np.maximum(1,possible[:,None,:])
    for i,col in enumerate((0,0,0,1,2,3,4)):
        available=ev[:,:,col].copy()
        if i==1:available[:,2:]=False
        if i==2:available[:,:2]=False
        allowed=available.any(1) if i in (1,2) else available[:,:2].any(1)&available[:,2:].any(1)
        n=available.sum(1).clip(min=1)
        vals=effector[:,:,col]
        if col==0: vals=np.exp(2*vals)
        result=np.sum(available*vals,axis=1)/n
        if col==0: result=.5*np.log(np.maximum(result,1e-6))
        y[:,i]=np.where(allowed,result,0)
        cov[:,i]=np.where(allowed,np.sum(available*ratios[:,:,col],axis=1)/n,0);mask[:,i]=allowed
    return {"first_window":np.array(first,dtype=np.int32),"time":starts,"target":y,"valid":mask,"coverage":cov,
            "effector":effector,"effector_valid":ev,"counts":counts,"possible":possible,"bpm":bpm,
            "bpm_valid":bpm_valid,"beat_count":beat_count}


def persistence_windows(time, xy, observed, width, beats=None):
    return summarize_windows(*native_endpoints(time,xy,observed),width,beats)
