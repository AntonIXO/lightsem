"""Group-trained conditional velocity and effort at real musical quarter-beat bins."""
from __future__ import annotations

import numpy as np

SCOPES = ('absolute', 'within_bar', 'within_beat')
TARGETS = ('log_upper_speed','log_lower_speed','left_wrist_out_vel','left_wrist_up_vel',
           'right_wrist_out_vel','right_wrist_up_vel','left_ankle_out_vel','left_ankle_up_vel',
           'right_ankle_out_vel','right_ankle_up_vel')


def _group_center(x, labels):
    group = np.cumsum(np.r_[True, np.diff(labels) != 0]) - 1
    count = np.bincount(group)
    total = np.zeros((len(count),x.shape[1]),dtype=np.float64)
    np.add.at(total,group,x)
    return x - (total[group] / count[group,None]).astype(x.dtype)


class BeatActor:
    """Pure audio predictions require only this file and physical-time audio bins.

    History predictions require past real or simulated observations expressed in
    the same torso coordinates. They must never take future or test actor labels.
    """
    def __init__(self, arrays):
        self.arrays = arrays

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            if tuple(z['target_names'])!=TARGETS or tuple(z['scopes'])!=SCOPES:
                raise ValueError('Incorrect saved beat actor schema')
            return cls({k:z[k] for k in z.files})

    def audio_design(self, audio, phase, bar_phase):
        audio=np.asarray(audio,dtype=np.float32)
        phase=np.asarray(phase)
        bar_phase=np.asarray(bar_phase)
        n=len(audio)
        if (audio.shape!=(n,1136) or n<1 or phase.shape!=(n,) or bar_phase.shape!=(n,)
                or not np.isfinite(audio).all() or not np.array_equal(phase,np.arange(n)%4)
                or not np.array_equal(bar_phase,np.arange(n)%16)):
            raise ValueError('Expected contiguous acoustic bins on four measured quarters per beat')
        p=self.arrays
        z=np.clip((audio-p['source_mean'])/p['source_std'],-12,12)
        local=np.concatenate((z[:,:92],z[:,92:1116]@p['muq_projection'],z[:,1116:]),axis=1)
        local=(local-local.mean(axis=0,dtype=np.float64)).astype(np.float32)
        compressed=local@p['context_projection']
        i=np.arange(n)
        ctx=np.concatenate((_group_center(compressed,i//4),_group_center(compressed,i//16),
                            compressed[np.maximum(0,i-1)],compressed[np.minimum(n-1,i+1)],
                            compressed[np.maximum(0,i-16)]),axis=1)
        event=np.tanh(local@p['event_projection'])
        interaction=(np.eye(4,dtype=np.float32)[phase,:,None]*event[:,None,:]).reshape(n,-1)
        return np.concatenate((local,ctx,interaction),axis=1),np.eye(16,dtype=np.float32)[bar_phase],event

    def history_design(self,y,valid):
        y=np.asarray(y,np.float32)
        valid=np.asarray(valid,bool)
        if y.shape!=valid.shape or y.ndim!=2 or y.shape[1]!=10 or not np.isfinite(y[valid]).all():
            raise ValueError('Expected B×10 raw observed values and validity masks')
        z=np.clip((y-self.arrays['history_mean'])/self.arrays['history_scale'],-6,6)
        y=np.column_stack([np.where(valid,z,0.),valid]).astype(np.float32)
        parts=[]
        for shift in (1,4):
            lag=np.zeros_like(y)
            lag[shift:]=y[:-shift]
            parts.append(lag)
        return np.column_stack(parts)

    def design(self, audio_parts, history):
        a,phase,event=audio_parts
        # The observed-history by acoustic interaction changes only when one
        # of these two observed sources changes, without adding a phase clock.
        hm=np.tanh(history@self.arrays['history_projection'])
        return np.column_stack((a,phase,history,hm*event)).astype(np.float32,copy=False)

    def _prediction(self, design, role):
        p=self.arrays
        idx=p['idx_'+role]
        x=np.clip((design[:,idx]-p['design_mean'][idx])/p['design_scale'][idx],-6,6)
        return np.stack([x@w+b for w,b in zip(p[role+'_weight'],p[role+'_intercept'],strict=True)])

    def predict(self,audio,phase,bar_phase):
        parts=self.audio_design(audio,phase,bar_phase)
        empty=np.zeros((len(phase),40),np.float32)
        result=self._prediction(self.design(parts,empty),'audio')
        return dict(zip(SCOPES,result,strict=True))

    def predict_with_history(self,audio,phase,bar_phase,observed,valid):
        parts=self.audio_design(audio,phase,bar_phase)
        result=self._prediction(self.design(parts,self.history_design(observed,valid)),'audio_history')
        return dict(zip(SCOPES,result,strict=True))
