"""Conditional low-frequency transport of the native sampler's initial distribution.

Only the fitted audio regression and the original noise draw enter inference.
The 32-step native flow, its solver clock and the other native slots are untouched.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.interpolate import CubicSpline


JOINTS=(1,2,3,4,5,6,7,8,9,12,13,14,16,17,18,19)
CHANNELS=np.concatenate([np.arange(3+6*j,9+6*j) for j in JOINTS])
TRI=np.triu_indices(12)
TRI_SCALE=np.where(TRI[0]==TRI[1],1.,np.sqrt(2.))
SHRINK=.30
NATIVE_HZ=30.
BAND_HZ=2.


def low_band(x):
    x=np.asarray(x,dtype=np.float64)
    if len(x)<2 or not np.isfinite(x).all():raise ValueError('Invalid source clock or state')
    coeff=dct(x,type=2,axis=0,norm='ortho')
    coeff[np.arange(len(x))*NATIVE_HZ/(2*len(x))>BAND_HZ]=0
    return idct(coeff,type=2,axis=0,norm='ortho')


def symfun(a,func,positive=True):
    a=(np.asarray(a)+np.swapaxes(a,-1,-2))*.5
    v,q=np.linalg.eigh(a)
    if not np.isfinite(v).all() or (positive and np.any(v<=0)):raise ValueError('Invalid positive-definite geometry')
    return (q*func(v)[...,None,:])@np.swapaxes(q,-1,-2)


def pack(a):
    return a[...,TRI[0],TRI[1]]*TRI_SCALE


def unpack(x):
    m=np.zeros(x.shape[:-1]+(12,12))
    m[...,TRI[0],TRI[1]]=np.asarray(x)/TRI_SCALE
    m[...,TRI[1],TRI[0]]=m[...,TRI[0],TRI[1]]
    return m


def log_covariance(x,basis):
    """Trace-normalized and shrunk before taking SPD logs; no energy credit."""
    z=(x-x.mean(axis=-2,keepdims=True))@basis
    cov=np.swapaxes(z,-1,-2)@z/z.shape[-2]
    trace=np.trace(cov,axis1=-2,axis2=-1)
    if np.any(trace<=1e-12):raise ValueError('Unmeasurably small covariance on a source bin')
    unit=cov*(12/trace)[...,None,None]
    return symfun((1-SHRINK)*unit+SHRINK*np.eye(12),np.log)


def targets(a,g,basis):
    if a.shape!=g.shape or a.shape[1:]!=(60,96):raise ValueError('Expected equal two-second source bins')
    ga=log_covariance(g,basis)
    return np.column_stack(((a-g).mean(1),pack(log_covariance(a,basis)-ga))),ga


def interpolate_bins(values,n):
    """Smooth only the audio-derived source parameters on the original 30Hz clock."""
    if len(values)==1:return np.repeat(values,n,axis=0)
    knots=(np.arange(len(values))+.5)*60-.5
    return CubicSpline(knots,values,axis=0,bc_type='clamped')(np.clip(np.arange(n),knots[0],knots[-1]))


class SourceLaw:
    def __init__(self,params):
        self.p=params

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            p={k:a[k] for k in a.files}
        if not np.array_equal(p['channels'],CHANNELS) or p['gesture_basis'].shape!=(96,12):
            raise ValueError('Unrecognized native source law')
        return cls(p)

    def _compact(self,x):
        p=self.p
        v=np.asarray(x,dtype=np.float64)
        if v.shape[-1]!=1136 or not np.isfinite(v).all():raise ValueError('Expected raw Base92, MuQ and 20 physical features')
        v=np.clip((v-p['raw_center'])/p['raw_scale'],-6,6)
        return np.concatenate((v[...,:92],v[...,92:1116]@p['muq_basis'],v[...,1116:]),axis=-1)

    def features(self,record):
        section=self._compact(record['audio_sections_raw'])
        global_audio=self._compact(record['audio_global_raw'])
        loc=section-section.mean(0)
        delta=np.diff(section,axis=0,prepend=section[:1]);delta-=delta.mean(0)
        bv=np.column_stack((loc,delta))
        return global_audio,bv

    def _design(self,record):
        p=self.p;ga,lb=self.features(record)
        global_components=np.clip((ga-p['g_center'])/p['g_scale'],-6,6)@p['global_basis']
        local_components=np.clip((lb-p['l_center'])/p['l_scale'],-6,6)@p['local_basis']
        xg=np.clip((global_components-p['gp_center'])/p['gp_scale'],-5,5)
        xl=np.clip((local_components-p['lp_center'])/p['lp_scale'],-5,5)
        return xg,xl-xl.mean(0)

    def _nuisance(self,record):
        db=np.asarray(record['section_rms_db']).reshape(-1)
        bpm=float(record['bpm']); level=float(record['global_rms_db'])
        if bpm<=0 or not np.isfinite(np.r_[db,bpm,level]).all():raise ValueError('Invalid measured BPM or level')
        g=np.asarray([np.log(bpm),level]); d=np.diff(db,prepend=db[:1]); l=np.column_stack((db-db.mean(),d-d.mean()))
        return g,l

    def predict(self,record,kind='factual'):
        p=self.p;xg,xl=self._design(record)
        zero=np.zeros((len(xl),len(p['unconditional'])))
        if kind=='unconditional':return p['unconditional']+zero
        if kind=='nuisance':
            xg,xl=self._nuisance(record)
            xg=np.clip((xg-p['ng_center'])/p['ng_scale'],-5,5)
            xl=np.clip((xl-p['nl_center'])/p['nl_scale'],-5,5)
            xl-=xl.mean(0)
            family='nuisance'
        elif kind in ('factual','global','local','shuffle','random'):
            family=kind if kind in ('shuffle','random') else 'factual'
        else:raise ValueError('Unknown source-law arm '+kind)
        zg=xg@p[family+'_global']
        zl=xl@p[family+'_local']
        return p['unconditional']+(0. if kind=='local' else zg)+(zero if kind=='global' else zl)

    def _transport(self,packed):
        p=self.p;ref=p['ref_sqrt']; inv=p['ref_inv_sqrt']
        target=symfun(p['ref_log']+unpack(np.asarray(packed)),np.exp,positive=False)
        target*= (12/np.trace(target,axis1=-2,axis2=-1))[...,None,None]
        t=inv@symfun(ref@target@ref,np.sqrt)@inv
        # The actual fixed stationary noise is isotropic across these orthonormal
        # coordinates. Preserve its expected trace in the PC subspace as well.
        return t*(np.sqrt(12)/np.sqrt(np.sum(t*t,axis=(-1,-2))))[...,None,None]

    def audio_cov(self,record,mode='audio'):
        """Audio-only predicted signed relative log-covariance, including U."""
        kind={'audio':'factual','shuffled':'shuffle'}.get(mode,mode)
        return unpack(self.predict(record,kind)[:,96:])

    def bases(self,record,noise,mode='audio'):
        """Return U and D additive fields as tensors at the same device and dtype."""
        import torch
        if not isinstance(noise,torch.Tensor) or noise.ndim!=3 or noise.shape[0]!=1 or noise.shape[-1]!=139:
            raise ValueError('Expected one actual [1,T,139] innovation draw')
        p=self.p;n=noise.shape[1];z=noise.detach().cpu().numpy()[0]
        kind={'audio':'factual','shuffled':'shuffle'}.get(mode,mode)
        predicted=self.predict(record,kind)
        if len(predicted)!=(n+59)//60:
            raise ValueError('Two-second physical audio sections do not cover the source clock')
        projected=low_band(z[:,CHANNELS])@p['gesture_basis']
        unconditional=p['unconditional']; Tu=self._transport(unconditional[96:])
        U=(projected@(Tu-np.eye(12)))@p['gesture_basis'].T + unconditional[:96]
        # Interpolate log transport parameters rather than SPD matrix elements,
        # then solve the symmetric positive transport at each native timestamp.
        pred_t=interpolate_bins(predicted,n)
        Tf=self._transport(pred_t[:,96:])
        D=(np.einsum('ti,tij->tj',projected,Tf-Tu)@p['gesture_basis'].T
           + pred_t[:,:96]-unconditional[:96])
        def native(active):
            full=np.zeros((n,139),np.float64)
            full[:,CHANNELS]=low_band(active)
            return torch.as_tensor(full,device=noise.device,dtype=noise.dtype).unsqueeze(0)
        return native(U),native(D)
