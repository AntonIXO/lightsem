"""Measure V10 persistence in the preauthenticated V9 same-music actor pairs."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lightsem.eval.native_gesture_persistence import NAMES, persistence_windows
from lightsem.experiments.native_dynamics.rtmpose_cache import masked_track
from scripts.evaluation.audit_native_actor_repeats import correlation, independent_boxes
from scripts.motion.build_native_beat_actor_corpus import checked, project_world, read_json, sha


TARGETS=(0,3,6)
V9_PIN="68d0c293186dfcae2667a16f0ee0e01a1542cc5f706e14108366878cbd33e637"
V10_PIN="3e0c5704e8d7ab894a7364f0e91820188b1603bcb9cc1d626743aa0f995399b8"


def saved(row):
    with np.load(checked(row["path"],row["sha256"])) as z:
        return {k:z[k+"4"] for k in ("time","target","valid")}


def second_fd(row,offset):
    if offset==0:return saved(row)
    with np.load(checked(row["pose"],row["pose_sha256"])) as z:
        xy=project_world(z["joints"])
    return persistence_windows(np.arange(len(xy))/30-offset,xy,np.isfinite(xy).all(-1),4)


def same_video(pair,original):
    path=checked(pair["raw_pose_path"],pair["raw_pose_sha256"])
    with np.load(path) as archive:z={k:archive[k] for k in archive.files}
    meta=json.loads(z["meta"].item())
    if meta["source_sha256"]!=pair["video_sha256"]:raise ValueError("Changed original V9 source video")
    time=z["t"]-float(meta["audio_start_s"]);fr=z["frame_index"]
    duration=read_json(Path(original["wav_path"]).with_suffix(".json"))
    if duration["wav_sha256"]!=pair["waveform_sha256"] or duration["source_sha256"]!=pair["video_sha256"]:
        raise ValueError("No V9 audio binding")
    actors=[]
    for tid in pair["track_ids"]:
        ix=np.flatnonzero(z["track_id"]==tid);idx=fr[ix]
        if len(np.unique(idx))!=len(idx):raise ValueError("Ambiguous track")
        b=np.full((len(time),4),np.nan,dtype=np.float32);b[idx]=z["box"][ix]
        kp=np.full((len(time),17,2),np.nan,np.float32);kp[idx]=z["K"][ix]
        c=np.full((len(time),17),np.nan,np.float32);c[idx]=z["C"][ix]
        obs,_=masked_track(kp,b,time,duration["duration_s"],meta["height"],confidence=c)
        actors.append((b,obs))
    sep=independent_boxes(actors[0][0],actors[1][0],meta["width"],meta["height"])
    output=[]
    for _,obs in actors:
        t=obs["time"];hi=np.searchsorted(time,t).clip(0,len(time)-1);lo=(hi-1).clip(0)
        idx=np.where(np.abs(time[lo]-t)<=np.abs(time[hi]-t),lo,hi)
        mutually_seen=(sep[idx] & (np.abs(time[idx]-t)<=.035) & np.isin(np.floor(t/4)*4,pair["verified_4s_window_starts"]))
        output.append(persistence_windows(t,obs["pose"],obs["mask"] & mutually_seen[:,None],4))
    return output


def score(a,b,wrong,allowed):
    common=np.array(sorted(set(a["time"]) & set(b["time"]) & set(wrong["time"]) & set(allowed)))
    ix=[np.searchsorted(rec["time"],common) for rec in (a,b,wrong)]
    out={}
    for k in TARGETS:
        mask=np.logical_and.reduce([rec["valid"][i,k] for rec,i in zip((a,b,wrong),ix)])
        ya,yb,yd=[rec["target"][i[mask],k] for rec,i in zip((a,b,wrong),ix)]
        same_r,other_r=correlation(ya,yb),correlation(ya,yd)
        out[NAMES[k]]={"n_common":int(mask.sum()),"r_same":same_r,"r_donor":other_r,
                       "gain":None if same_r is None or other_r is None else same_r-other_r}
    return out


def summary(pairs):
    res={}
    for domain in ("fd","jd"):
        for split in ("all","val","train"):
            pick=[p for p in pairs if p["domain"]==domain and (split=="all" or p["partition"]==split)]
            stats={}
            for k in TARGETS:
                name=NAMES[k];gg=defaultdict(list)
                for p in pick:
                    values=p["scores"][name]
                    if values["gain"] is not None:gg[p["group"]].append([values["r_same"],values["r_donor"],values["gain"]])
                g=np.array([np.mean(v,axis=0) for v in gg.values()])
                out={"eligible_groups":len(g),"paired_performances":sum(len(rows) for rows in gg.values())}
                if len(g):
                    ci=np.median(np.random.default_rng(0).choice(g[:,2],(2000,len(g)),replace=True),axis=1)
                    out.update(r_same=float(np.median(g[:,0])),r_donor=float(np.median(g[:,1])),
                               paired_margin=float(np.median(g[:,2])),positive=int((g[:,2]>0).sum()),
                               bootstrap95=np.quantile(ci,[.025,.975]).tolist())
                stats[name]=out
            res[domain+"_"+split]={"authenticated_pairs":len(pick),"measures":stats}
    return res


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v9-receipt",type=Path,required=True);ap.add_argument("--v10-manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    v9=read_json(checked(args.v9_receipt,V9_PIN));v10=read_json(checked(args.v10_manifest,V10_PIN))
    rows={(r["domain"],r["key"]):r for r in v10["entries"]}
    native_path=Path("/mnt/lightsem-data/experiments/lightsem/native_dynamics_full_all_20261007_seed0_v1/data/MANIFEST.json")
    native={r["recording_id"]:r for r in read_json(checked(native_path,v9["new_raw_actor_admission_manifest_sha256"]))["entries"]}
    pairs=[]
    for pair in v9["pairs"]:
        if pair["status"]!="authenticated_pair":continue
        dom=pair["domain"]
        if dom=="fd":
            a=saved(rows[dom,pair["a"]]);b=second_fd(rows[dom,pair["b"]],pair["offset_b_minus_a_seconds"])
            key=pair["a"]+"/"+pair["b"]
        else:
            key=pair["key"];a,b=same_video(pair,native[key])
        wrong=saved(rows[dom,pair["donor"]])
        scores=score(a,b,wrong,pair["verified_4s_window_starts"])
        pairs.append({"key":key,"domain":dom,"group":pair["group"],"partition":pair["partition"],"donor":pair["donor"],
                      "offset_b_minus_a_seconds":pair["offset_b_minus_a_seconds"],"scores":scores})
    result={"method":"Same authenticated V9 actor pairs, waveform-window sets, camera clocks, side/rigid-motion-copy exclusions, different-song donors and masks. Original V10 4s native velocity statistics on pairwise complete windows, minimum four nonconstant common windows. No new source search. Per-domain paired canonical-group median, group bootstrap. Descriptive performer reproducibility; auxiliary, development-only counts disclosed.",
            "source_v9":str(args.v9_receipt.resolve()),"v9_sha256":V9_PIN,"source_v10":str(args.v10_manifest.resolve()),
            "v10_sha256":V10_PIN,"scoring_implementation_sha256":sha(__file__),"summary":summary(pairs),"pairs":pairs}
    with args.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({d:s["measures"] for d,s in result["summary"].items() if d.endswith(("_all","_val"))}))
if __name__=="__main__":main()
