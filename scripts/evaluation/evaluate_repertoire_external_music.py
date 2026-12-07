"""Evaluate the frozen repertoire field on three source-bound third recordings."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_model, sha
from lightsem.dance.pipeline import load_stereo_context, native_body, prepare_native_repertoire, sha_array
from lightsem.eval.music_motion import motion_profile, phrase_structure_alignment
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import MIXTURE_FIELDS, MusicTimeline
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate, write_receipt
from scripts.evaluation.run_dance_feature_causal import _load_inputs, _prepare_generation


N = 1800
SEED = 7001


def verified(row, name):
    return checked_asset({"path": row[name], "sha256": row[name+"_sha256"]})


def track(row, config):
    wav = verified(row, "wav")
    timeline, base, binding = _load_inputs(wav, verified(row,"timeline"), verified(row,"base92"), config)
    stereo, stereo_binding = load_stereo_context(wav, timeline, config, automatic_manifest=verified(row,"stereo_manifest"))
    checked_asset({"path": row["stereo_context"], "sha256": stereo_binding["context_sha256"]})
    extra,_ = model_features(timeline, np.arange(N)/30.)
    return {"timeline": timeline, "base": base.astype(np.float32), "stereo": stereo.astype(np.float32),
            "parts": (base[:N].astype(np.float32), extra.astype(np.float32), stereo[:N].astype(np.float32)),
            "wav_sha256": row["wav_sha256"], "identity": binding, "stereo_identity": stereo_binding}


def donor_inputs(info):
    row = json.loads(verified(info, "ready").read_text())
    timeline = MusicTimeline.load(verified(info,"timeline"))
    checked_asset({"path":row["wav_path"],"sha256":row["wav_sha256"]})
    manifest = json.loads(verified(row,"stereo_manifest").read_text())
    if not any(r["audio_sha256"]==row["wav_sha256"] and r["context_sha256"]==row["stereo_context_sha256"]
               for r in manifest["rows"]):
        raise ValueError("Wrong stereo donor identity")
    with np.load(checked_asset({"path":row["cache_path"],"sha256":row["cache_sha256"]})) as z:
        base, extra = (np.asarray(z[k][:N],np.float32) for k in ("x","extra"))
    with np.load(verified(row,"stereo_context")) as z:
        time = np.arange(N)/30.
        if z["time30"][0] > .1 or z["time30"][-1] < time[-1] - .1:
            raise ValueError("Incomplete donor clock")
        stereo = np.stack([np.interp(time, z["time30"], col) for col in z["fused30"].T],axis=1).astype(np.float32)
    return (base,extra,stereo),timeline,row["wav_sha256"]


def phrase(t, w, source):
    profile = motion_profile(w)
    n = len(w)
    timeline = t["timeline"]
    onset = t["base"][:n,77] if source=="base92_onset77" else timeline.mixture[:n,MIXTURE_FIELDS.index("onset")]
    beats = timeline.beats[(timeline.beats>=0) & (timeline.beats<n/30)]
    return phrase_structure_alignment(timeline.time[:n],onset,profile["time"],profile["energy"],beats,n_null=50,seed=SEED)


def velocity(w):
    rel = w[:,1:].astype(np.float64)-w[:,:1]
    v = np.diff(rel,axis=0)*30
    return (v-v.mean(0)).ravel()


def compare(a,b):
    x,y=velocity(a),velocity(b)
    return float(np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-12))


def read_raw(path):
    with np.load(path,allow_pickle=False) as z:
        return z["world"].copy(),z["native"].copy()


def save_raw(path, native, world):
    np.savez_compressed(path,time=np.arange(len(native))/30.,native=native,world=world)
    w,code=read_raw(path)
    if not np.array_equal(native,code) or not np.array_equal(world,w):
        raise ValueError("Raw serialization failed")
    return w, {"path":str(path.resolve()),"sha256":sha(path)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    spec=json.loads(args.protocol.read_text())
    refs={k:json.loads(checked_asset(p).read_text()) for k,p in spec["references"].items()}
    baseline,candidate=refs["baseline"],refs["candidate"]
    tracks={r["id"]:track(r,baseline) for r in refs["tracks"]["rows"]}
    names=list(tracks)
    report={"protocol_sha256":sha(args.protocol),"procedure_sha256":sha(__file__),"prefix_frames":N,
            "draw_seed":SEED,"full_tracks":{},"prefix":{},"score_scope":spec["purpose"]}
    for song,t in tracks.items():
        folder=args.out/song
        folder.mkdir()
        recs={}
        for label,conf in (("baseline",baseline),("V13",candidate)):
            body,_,_,ident=native_body(t["timeline"], t["base"], conf, stereo=t["stereo"],device="cpu",
                                       base_waveform_sha256=t["wav_sha256"])
            w,artifact=save_raw(folder/(label+"_full.npz"),body.native,body.world)
            if label=="baseline":
                factual=w
                noise_identity=body.metadata["noise_sha256"]
            if body.metadata["noise_sha256"]!=noise_identity:
                raise ValueError("Unpaired full-song innovation")
            recs[label]={"raw":raw_gate(w,factual),"artifact":artifact,"checkpoint":ident,
                         "noise_sha256":noise_identity,"frames":len(w),
                         "repertoire":body.metadata.get("repertoire"),
                         "phrase":{key:phrase(t,w,key) for key in ("base92_onset77","mixture_onset")}}
        report["full_tracks"][song]=recs
        print(song,"full",recs["V13"]["raw"]["status"],flush=True)

    model,norms,ident=load_model(candidate,"cpu")
    base_model,base_norms,_=load_model(baseline,"cpu")
    noise=cpu_noise(model.flow,8320,SEED)[:,:N].contiguous()
    report["prefix_noise_sha256"]=sha_array(noise.numpy())
    if report["prefix_noise_sha256"]!=refs["old_scores"]["shared_noise_sha256"]:
        raise ValueError("Historical 60-second draw mismatch")
    posteriors={song:prepare_native_repertoire(model,t["timeline"],base_waveform_sha256=t["wav_sha256"])[0]
                for song,t in tracks.items()}
    def forward(m,norm,parts,control=None):
        code,_,_,_,_=_prepare_generation(m,norm,*parts,norm[2],N,noise,repertoire_control=control)
        return code[0].cpu().numpy(),joints_from_features(code)[0].detach().cpu().numpy()
    worlds={}
    statuses=[]
    for song,t in tracks.items():
        folder=args.out/song
        prior=refs["old_scores"]["arms"]["baseline"]["track"][song]
        old_donor=refs["old_donor_scores"]["records"]["baseline"][song]
        donor=refs["donors"]["selected"][song]["donor"]
        parts,d_t,d_w=donor_inputs(donor)
        d_control,_=prepare_native_repertoire(model,d_t,base_waveform_sha256=d_w)
        inputs={"own":(t["parts"],posteriors[song]),"common_style":(t["parts"],posteriors["good_mistake"]),
                "shift":(tuple(np.roll(x,450,axis=0) for x in t["parts"]),posteriors[song]),
                "matched_donor":(parts,d_control)}
        rows={}
        for arm,(parts,control) in inputs.items():
            reference = ({"path":old_donor["donor_native_path"],"sha256":old_donor["donor_native_sha256"]}
                         if arm=="matched_donor" else prior["shift" if arm=="shift" else "own"])
            oldpath=checked_asset(reference)
            ref,refcode=read_raw(oldpath)
            check,_=forward(base_model,base_norms,parts)
            if not np.array_equal(refcode,check):
                raise ValueError(f"Parent prefix differs: {song}, {arm}")
            code,w=forward(model,norms,parts,control)
            if arm=="own":
                if not np.array_equal(forward(model,norms,parts,control)[0],code):
                    raise ValueError("Nondeterministic factual arm")
            w,art=save_raw(folder/(arm+"_60s.npz"),code,w)
            worlds[song,arm]=w
            raw=raw_gate(w,ref)
            if arm in ("own","common_style"):
                statuses.append(raw["status"]=="pass")
            rows[arm]={"artifact":art,"parent_raw":str(oldpath),"raw":raw,"style_posterior":control[0].tolist(),
                       "target_phrase":{k:phrase(t,w,k) for k in ("base92_onset77","mixture_onset")}}
        report["prefix"][song]={"arms":rows,"matched_donor_binding":old_donor["matched_donor"]}
    deltas=[]
    report["pair_cosines"]={}
    for i,j in combinations(names,2):
        scores={k:compare(worlds[i,k],worlds[j,k]) for k in ("own","common_style")}
        deltas.append(scores["common_style"]-scores["own"])
        report["pair_cosines"][f"{i}/{j}"]=scores
    report["mean_common_minus_factual"]=float(np.mean(deltas))
    report["all_factual_common_raw_pass"]=all(statuses)
    report["intervention_gate"]=bool(all(statuses) and np.mean(deltas)>=.03)
    write_receipt(args.out/"REPORT.json",report)


if __name__=="__main__":
    main()
