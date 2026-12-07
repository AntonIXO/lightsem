"""Measured native one-second directional motifs and matched original-music inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lightsem.eval.native_gesture_persistence import native_endpoints
from scripts.motion.build_native_beat_actor_corpus import checked, project_world, read_json, sha
from scripts.motion.screen_native_gesture_persistence import music
from scripts.motion.study_native_dance_compatibility import CORPUS, CORPUS_SHA, fit_audio_transform


NPHASE = 5
UPPER = np.triu_indices(8)
TRIU_WEIGHT = np.where(UPPER[0] == UPPER[1], 1., np.sqrt(2.))
EFFECTORS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
NUISANCE = ("mixture_db","energy_onset","spectral_flux") + tuple(
    f"{bound}_{kind}_{value}" for bound in ("start","end") for kind in ("beat","downbeat")
    for value in ("phase_sin","phase_cos","interval_s")) + ("measured_track_bpm","full_track_db")


def signed_shape(means):
    """N x 5 x 4 x 2 directions; covariance block uses temporal phase variation."""
    mat=np.asarray(means,dtype=np.float64).reshape(-1,5,8)
    raw=mat.reshape(len(mat),40)
    scale=np.linalg.norm(raw,axis=1)
    centered=mat-mat.mean(1,keepdims=True)
    cov=centered.transpose(0,2,1)@centered/5
    cov_norm=np.linalg.norm(cov.reshape(len(cov),64),axis=1)
    direction=raw/np.maximum(scale[:,None],1e-12)
    packed=cov[:,UPPER[0],UPPER[1]]*(TRIU_WEIGHT[None]/np.maximum(cov_norm[:,None],1e-12))
    shape=np.column_stack((np.sqrt(.75)*direction,np.sqrt(.25)*packed))
    valid=(scale>1e-12)&(cov_norm>1e-12)
    return np.where(valid[:,None],shape,0.).astype('f'),valid


def motion_windows(time, xy, observed):
    """Use four in-phase 100 ms edges inside each 200 ms slice on a contiguous physical clock."""
    t,q,edge=native_endpoints(time,xy,observed)
    if abs(t[0])>1.e-8:raise ValueError("Native excerpt must be on the complete original recording clock")
    n=int(np.floor(t[-1]+1e-8))
    starts=np.arange(n,dtype=np.int32)*30
    frame=starts[:,None,None]+6*np.arange(5)[None,:,None]+np.arange(4)[None,None,:]
    # Displacement endpoints and both intermediate 30 Hz observations must all
    # be geometrically connected. A valid sample on either side cannot fill a hole.
    keep=edge[frame]&edge[frame+1]&edge[frame+2]
    v=(q[frame+3]-q[frame])/(t[frame+3]-t[frame])[...,None,None]
    power=np.square(v).sum(-1)
    counts=keep.sum(2)
    def average(mask):
        denom=mask.sum(2)
        return (v*mask[...,None]).sum(2)/np.maximum(1,denom)[...,None]
    mean=average(keep)
    shape,nondeg=signed_shape(mean)
    ep=(power*keep).sum((1,2))/np.maximum(1,keep.sum((1,2)))
    rms=np.sqrt(ep.mean(1))
    fullvalid=(counts>=3).all((1,2))&nondeg&(rms>.10)
    results={"time":starts.astype(np.float64)/30,
             "target":np.where(fullvalid[:,None],shape,0.).astype('f'),"valid":fullvalid,
             "coverage":(counts/4).astype('f'),"counts":counts.astype('uint8'),
             "activity_rms":rms.astype('f'),"effector_rms":np.sqrt(ep).astype('f'),
             "region_rms":np.column_stack((np.sqrt(ep[:,:2].mean(1)),np.sqrt(ep[:,2:].mean(1)))).astype('f')}
    both=fullvalid.copy()
    for parity,label in ((0,"even"),(1,"odd")):
        km=keep&((frame%2==parity)[...,None])
        desc,good=signed_shape(average(km))
        vk=(km.sum(2)>0).all((1,2))&good&fullvalid
        results[label+"_target"]=np.where(vk[:,None],desc,0.).astype('f')
        results[label+"_valid"]=vk;both&=vk
    results["reliability_valid"]=both
    for name,idx in (("start",starts),("end",starts+30)):
        # Only return boundary positions with a real observed adjacent edge;
        # histories outside this support are not eligible.
        ok=np.zeros((len(idx),4),bool)
        ok[idx>0]|=edge[idx[idx>0]-1]
        ok[idx<len(edge)]|=edge[idx[idx<len(edge)]]
        results["position_"+name]=np.where(ok[...,None],q[idx],0.).astype('f')
        results["position_"+name+"_valid"]=ok
    return results


def event_phase(events,times):
    """Reported true phase only between measured consecutive detector events."""
    ev=np.asarray(events,dtype=np.float64)
    if ev.ndim!=1 or not np.isfinite(ev).all() or np.any(np.diff(ev)<=0):
        raise ValueError("Invalid measured event clock")
    if len(ev)<2:return np.zeros((len(times),3),'f'),np.zeros(len(times),bool)
    k=np.searchsorted(ev,times,side="right")-1
    ok=(times>=ev[0])&(times<=ev[-1]);j=k.clip(0,len(ev)-2)
    duration=ev[j+1]-ev[j];phase=2*np.pi*((times-ev[j])/duration)
    x=np.column_stack((np.sin(phase),np.cos(phase),duration))
    return np.where(ok[:,None],x,0.).astype('f'),ok


def music_windows(features,rms,bpm,clip_db,beats,downbeats,mixture,n):
    if features.shape[1]!=144 or min(len(features),len(rms),len(mixture))<n*30:
        raise ValueError("Missing original audio coverage")
    f=features[:n*30].reshape(n,5,6,144)
    mi=mixture[:n*30].astype(np.float64).reshape(n,5,6,4)
    level=10*np.log10(np.maximum(1e-12,np.mean(mi[:,:,:,0]**2,axis=2)))
    phases=np.stack((level,mi[:,:,:,1].mean(2),mi[:,:,:,3].mean(2)),axis=-1)
    clock=np.arange(n*5,dtype=np.float64)/5
    extra=[];valid=np.ones(len(clock),bool)
    for t in (clock,clock+.2):
        for events in (beats,downbeats):
            pos,ok=event_phase(events,t);extra.append(pos);valid&=ok
    nuisance=np.column_stack((phases.reshape(n*5,3),*extra,np.full(n*5,bpm),np.full(n*5,clip_db))).reshape(n,5,-1).astype('f')
    if nuisance.shape!=(n,5,len(NUISANCE)) or not np.isfinite(nuisance).all():
        raise ValueError("Invalid measured nuisance")
    return {"audio":f.mean(axis=2,dtype=np.float64).astype('f'),"nuisance":nuisance,
            "nuisance_phase_valid":valid.reshape(n,5),"nuisance_valid":valid.reshape(n,5).all(1)}


def record(row,transform):
    if row["partition"]!="train":raise ValueError("Original validation/test payload forbidden")
    with np.load(checked(row["pose"],row["pose_sha256"])) as z:
        if row["domain"]=="fd":
            xy=project_world(z["joints"]);observed=np.isfinite(xy).all(-1);time=np.arange(len(xy))/30
        else:xy=z["pose"];observed=z["mask"];time=z["time"]
    out=motion_windows(time,xy,observed)
    f,rms,bpm,clip_db,beats=music(row,transform)
    with np.load(checked(row["timeline"],row["timeline_sha256"])) as z:
        mixture=z["mixture"];down=z["downbeats"];t=z["time"]
        if not np.allclose(t,np.arange(len(t))/30,atol=1e-5,rtol=0):raise ValueError("Invalid music clock")
    # Donor music remains available through every complete acoustic second
    # even if the corresponding motion capture ended before the final sample.
    n=len(f)//30
    result={}
    for k,v in out.items():
        if k=="time":result[k]=np.arange(n,dtype=np.float64)
        elif len(v)>=n:result[k]=v[:n]
        else:
            expanded=np.zeros((n,*v.shape[1:]),dtype=v.dtype);expanded[:len(v)]=v;result[k]=expanded
    result.update(music_windows(f,rms,bpm,clip_db,beats,down,mixture,n))
    return result,{"bpm":bpm,"level":clip_db,"first_window":0,
                   "complete_source_motion_seconds":len(out["time"]),"complete_source_audio_seconds":n}


def frozen_rows():
    """Assign complete groups strictly within the original TRAIN partition."""
    rows=[{**r} for r in read_json(checked(CORPUS,CORPUS_SHA))["entries"] if r["partition"]=="train"]
    for domain in ("fd","jd"):
        groups=sorted({r["group"] for r in rows if r["domain"]==domain},
                      key=lambda name:hashlib.sha256(("v16-motion-token/"+name).encode()).hexdigest())
        pilot=set(groups[::5])
        calibration=set([g for g in groups if g not in pilot][::10])
        for row in rows:
            if row["domain"]==domain:
                row["split"]="pilot" if row["group"] in pilot else "calibration" if row["group"] in calibration else "core"
    return rows


def build(rows,out,scratch,*,protocol_sha256,split_sha256,core_label="core"):
    """Input list is an already frozen original TRAIN split; label is metadata only."""
    for r in rows:
        if r["partition"]!="train":raise ValueError("Only an original TRAIN population is admissible")
    for name in ("group","wav_sha256","pose_sha256"):
        split={}
        for r in rows:
            if split.setdefault(r[name],r["split"])!=r["split"]:raise ValueError(f"{name} crosses V16 partitions")
    fit=[r for r in rows if r["split"]==core_label]
    if {r["domain"] for r in fit}!={"fd","jd"}:raise ValueError("Both training domains required to estimate PCA")
    out=Path(out);scratch=Path(scratch)
    if not scratch.resolve().is_relative_to("/dev/shm"):raise ValueError("Use dedicated temporary storage")
    out.mkdir(exist_ok=False,parents=True);scratch.mkdir(mode=0o700,exist_ok=False,parents=True)
    with threadpool_limits(limits=2):p=fit_audio_transform(fit)
    ppath=out/"AUDIO_TRANSFORM.npz"
    with ppath.open("xb") as output:np.savez_compressed(output,**p)
    for d in ("fd","jd"):(scratch/d).mkdir()
    entries=[]
    for row in rows:
        result,extra=record(row,p)
        path=scratch/row["domain"]/(row["key"]+".npz")
        with path.open("xb") as z:np.savez_compressed(z,**result)
        entries.append({**{k:row[k] for k in ("key","domain","split","group","wav_sha256","base","timeline","pose",
                                                "base_sha256","timeline_sha256","pose_sha256")},
                        **extra,"path":str(path.resolve()),"sha256":sha(path),"windows":len(result["valid"]),
                        "valid_motif":int(result["valid"].sum()),"reliable":int(result["reliability_valid"].sum()),
                        "nuisance_valid":int(result["nuisance_valid"].sum()),"bytes":path.stat().st_size})
    info={"schema":"native.directional_motif_1s.v1","code_sha256":sha(__file__),"source_corpus_sha256":CORPUS_SHA,
          "protocol_sha256":protocol_sha256,"split_sha256":split_sha256,"transform_path":str(ppath.resolve()),"transform_sha256":sha(ppath),
          "transform_core_groups":sorted({r["group"] for r in fit}),"entries":entries,
          "payload_bytes":sum(r["bytes"] for r in entries),"effector_order":EFFECTORS,"axis_order":["outward","up"],
          "nuisance_names":NUISANCE,"nuisance_scope":"Each of five slices contains raw mixture dB, energy onset and spectral flux from its six source audio frames, and true bracketing beat/downbeat phase and interval on each boundary of that 200ms slice. Outside bracketing events, phase fields are zero, nuisance_phase_valid false; nuisance_valid requires all five slices. Complete original acoustic donor windows remain accessible independent of motion validity. No absolute clock, group, category, or mask in acoustic predictor.",
          "geometry":"Use only four 100ms native velocities fully inside each of five 200ms phases at 30Hz. Mask requires both endpoint & all intermediate stable torso/limb edges. Require at least 3/4 of four start times for each physical phase and effector. Effort = RMS torso lengths/s with mean per endpoint, across observed edges and phases. Require gross actual speed >0.10 torso lengths/s, nonzero direction, nondegenerate temporal covariance. Temporal parity targets require >=1 start from each designated parity, every phase/endpoint. No cross-gap filling.",
          "descriptor":"Flatten row-major velocity phase means (N=5 phases x L/R wrist, L/R ankle x outward/up), normalized to unit Frobenius. Center 8-D velocities over phase; compute empirical 8x8 coordination covariance; divide by Frobenius norm; pack row-major np.triu_indices(8) with sqrt(2) off-diagonal weight. Concatenate sqrt(.75)*direction, sqrt(.25)*covariance. Size 76, unit norm invariant to uniform positive velocity scaling. Invalid fields zero with separated boolean control.",
          "source_units":"Normed torso from original 30Hz raw actor observation via exact V8/V10 frontal torso-local geometry; no generated body, fit score, class label or validation-linked preload."}
    manifest=out/"MANIFEST.json"
    with manifest.open("x") as f:json.dump(info,f,indent=2,allow_nan=False);f.write("\n")
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,required=True);ap.add_argument("--protocol-sha256",required=True)
    ap.add_argument("--split",type=Path,required=True);ap.add_argument("--split-sha256",required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--scratch",type=Path,required=True)
    a=ap.parse_args(); checked(a.protocol,a.protocol_sha256)
    rows=frozen_rows(); sealed=read_json(checked(a.split,a.split_sha256))
    for domain in ("fd","jd"):
        for split in ("core","pilot","calibration"):
            if set(sealed[domain][split])!={r["group"] for r in rows if r["domain"]==domain and r["split"]==split}:
                raise ValueError("Recomputed V16 core/calibration/pilot split differs from the registered group list")
    p=build(rows,a.out,a.scratch,protocol_sha256=a.protocol_sha256,split_sha256=a.split_sha256)
    print(json.dumps({"manifest":str(p),"sha256":sha(p)}),flush=True)


if __name__=="__main__":main()
