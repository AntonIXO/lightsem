"""Frozen prediction of four-second native log RMS effort from original music."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SectionEffortPredictor(nn.Module):
    """The one audio-only effort output validated on the observed V10 actors."""

    block_frames = 120

    def __init__(self):
        super().__init__()
        for name, shape in (("source_mean",(1136,)), ("source_std",(1136,)), ("muq_projection",(1024,32))):
            self.register_buffer(name, torch.zeros(shape,dtype=torch.float32))
        for name, shape in (("audio_center",(437,)), ("audio_scale",(437,)), ("audio_weight",(437,)),
                            ("audio_bias",()), ("effort_center",()), ("effort_sd",())):
            self.register_buffer(name, torch.zeros(shape,dtype=torch.float64))

    @classmethod
    def from_npz(cls, path):
        path = Path(path)
        receipt = json.loads((path.parent / "PACK.json").read_text())
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        if receipt["weights_sha256"] != digest or receipt["target_name"] != "overall_log_effort":
            raise ValueError("Unverified section effort weights or unexpected target")
        head = cls()
        with np.load(path,allow_pickle=False) as z:
            head.load_state_dict({k:torch.as_tensor(z[k].copy()) for k in z.files},strict=True)
        if not all(torch.isfinite(t).all() for t in head.buffers()) or any(torch.any(t<=0) for t in
                    (head.source_std,head.audio_scale,head.effort_sd)):
            raise ValueError("Invalid section effort parameters")
        return head.eval()

    def frame_features(self,music,base,*,base_waveform_sha256,base_time=None):
        """Return 144 normalized descriptors, mixture RMS, measured BPM and whole-song dB.

        The caller supplies the original or analyzed waveform hash authenticated by
        its Base92 receipt. Base92 must be sampled on the native 30 Hz clock.
        """
        meta=music.metadata
        binding=meta.get("base92",{})
        if not isinstance(base_waveform_sha256,str) or len(base_waveform_sha256)!=64:
            raise ValueError("A verified Base92 waveform identity is required")
        original=meta.get("input_sha256"); analyzed=meta.get("analyzed_waveform_sha256")
        paired_original=binding.get("original_waveform_sha256",binding.get("input_sha256"))
        if (meta.get("intervention") is not None or binding.get("intervention") is not None
            or not original or paired_original!=original or base_waveform_sha256 not in (original,analyzed)
            or (binding.get("analyzed_waveform_sha256") is not None and binding["analyzed_waveform_sha256"]!=analyzed)):
            raise ValueError("Base92 and music timeline have different source waveforms or interventions")
        enc=meta["muq"]; model=enc["model_receipt"]
        if (enc["layer"]!=9 or model["model_id"]!="OpenMuQ/MuQ-large-msd-iter" or
            model["revision"]!="0562a57814f6f8bbd9fdea0a25921a2fce1a841a" or
            model["artifacts"]["model.safetensors"]["sha256"]!="273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6"):
            raise ValueError("Incorrect section effort MuQ source")
        t=np.asarray(music.time,dtype=np.float64)
        mt=np.asarray(music.muq_time,dtype=np.float64)
        beats=np.asarray(music.beats,dtype=np.float64)
        base=np.asarray(base); n=min(len(t),len(base))
        valid_base_time=base_time is None or (np.shape(base_time)==(len(base),) and
                         np.allclose(base_time,np.arange(len(base))/30,atol=1e-5,rtol=0))
        if (n<self.block_frames or base.shape!=(len(base),92) or abs(len(t)-len(base))>8
            or not valid_base_time or t.shape!=(len(t),) or not np.allclose(t,np.arange(len(t))/30,atol=1e-5,rtol=0)
            or len(mt)<2 or not np.isfinite(mt).all() or np.any(np.diff(mt)<=0) or not 0<=mt[0]<=.04
            or abs(mt[-1]-t[-1])>.1 or np.shape(music.muq)!=(len(mt),1024)
            or np.shape(music.sources)!=(len(t),4,4) or np.shape(music.mixture)!=(len(t),4)
            or len(beats)<2 or not np.isfinite(beats).all() or np.any(np.diff(beats)<=0)):
            raise ValueError("Section effort requires four seconds, two measured beats, and valid paired native clocks")
        dev=self.source_mean.device
        def native(x):
            return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device=dev)
        mean=self.source_mean.float(); sd=self.source_std.float()
        # Clip and project at the original timestamp of each MuQ embedding.
        # Moving the nonlinearity across the interpolation changes the trained input.
        z=((native(music.muq)-mean[92:1116])/sd[92:1116]).clamp(-12,12) @ self.muq_projection.float()
        right=np.searchsorted(mt,t[:n]).clip(1,len(mt)-1)
        alpha=native(((t[:n]-mt[right-1])/(mt[right]-mt[right-1])).clip(0,1))[:,None]
        right=torch.as_tensor(right,device=dev)
        projected=torch.lerp(z[right-1],z[right],alpha)
        mix=native(music.mixture)
        physical=torch.cat((native(music.sources[:n]).reshape(n,16),mix[:n]),dim=1)
        x=torch.cat((((native(base[:n])-mean[:92])/sd[:92]).clamp(-12,12),projected,
                     ((physical-mean[1116:])/sd[1116:]).clamp(-12,12)),dim=1)
        if not torch.isfinite(x).all() or not torch.isfinite(mix).all() or torch.any(mix[:,0]<0):
            raise ValueError("Invalid native audio descriptors")
        level=10*torch.log10(mix[:,0].double().square().mean().clamp_min(1e-12))
        return x,mix[:n,0],float(60/np.median(np.diff(beats))),float(level)

    def sections(self,features,rms,bpm,full_db):
        """Return one raw log-effort prediction for each complete nonoverlapping four seconds."""
        if features.ndim!=2 or features.shape[1]!=144 or rms.shape!=(len(features),) or len(features)<120:
            raise ValueError("Incomplete 4 s acoustic input")
        if not math.isfinite(bpm) or bpm<=0 or not math.isfinite(full_db):
            raise ValueError("Measured BPM and finite whole-song level are required")
        n=len(features)//self.block_frames
        f=features[:n*120].float().reshape(n,120,144)
        power=rms[:n*120].double().reshape(n,120).square()
        def db(x):
            return 10*torch.log10(x.clamp_min(1e-12))
        simple=torch.stack((power.new_full((n,),math.log(bpm)),power.new_full((n,),full_db),
                            db(power.mean(1)),db(power).std(1,unbiased=False),
                            db(power[:,60:].mean(1))-db(power[:,:60].mean(1))),1)
        x=torch.cat((f.mean(1),f.std(1,unbiased=False),f[:,60:].mean(1)-f[:,:60].mean(1),simple.float()),1)
        values=((x.double()-self.audio_center.double())/self.audio_scale.double()).clamp(-6,6)
        return values @ self.audio_weight.double() + self.audio_bias.double()

    def curve(self,section_predictions,n,standardized=True):
        """Clamped cubic spline at section centers, constant before the first and after the last.

        Fit the standard C2 cubic interpolant with zero derivative at both ends.
        This transforms the predicted audio conditioning, before any native body exists.
        """
        y=torch.as_tensor(section_predictions,device=self.audio_weight.device,dtype=torch.float64)
        if y.ndim!=1 or not len(y) or n<120 or not torch.isfinite(y).all():
            raise ValueError("At least one finite, measured four-second prediction is required")
        if standardized:y=(y-self.effort_center.double())/self.effort_sd.double()
        if len(y)==1:return y.expand(n).float()
        # The tridiagonal system is the uniform-knot clamped cubic B-spline,
        # expressed via second derivatives. The right-hand side fixes end slopes.
        h=len(y)
        diagonal=y.new_full((h,),4);diagonal[[0,-1]]=2
        triangle=torch.diag(diagonal)+torch.diag(torch.ones_like(y[:-1]),1)+torch.diag(torch.ones_like(y[:-1]),-1)
        dy=y.diff()
        rhs=6*torch.cat((dy[:1],dy.diff(),-dy[-1:]))
        second=torch.linalg.solve(triangle,rhs)
        pos=(torch.arange(n,dtype=y.dtype,device=y.device)/120-.5).clamp(0,h-1)
        i=pos.floor().long().clamp_max(h-2);v=pos-i;u=1-v
        value=u*y[i]+v*y[i+1]+((u**3-u)*second[i]+(v**3-v)*second[i+1])/6
        return value.float()
