"""Build small motion-observation tables for the V10 physical-time screen."""
import argparse
import json
from pathlib import Path

import numpy as np

from lightsem.eval.native_gesture_persistence import EFFECTORS, EFFECTOR_NAMES, NAMES, native_endpoints, summarize_windows
from scripts.motion.build_native_beat_actor_corpus import checked, project_world, read_json, sha


V8_HASH = "7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378"
V10_HASH = "2a271ae8086a3f269818b743709615574a4d5a99fbb7187b23b21ac7a421c6b0"


def build(row, output):
    src = checked(row["pose"], row["pose_sha256"])
    timeline = checked(row["timeline"], row["timeline_sha256"])
    with np.load(src, allow_pickle=False) as z:
        if row["domain"]=="fd":
            xy=project_world(z["joints"])
            observed=np.isfinite(xy).all(-1)
            time=np.arange(len(xy),dtype=np.float64)/30
        else:
            xy, observed, time=z["pose"],z["mask"],z["time"]
    with np.load(timeline, allow_pickle=False) as z:
        beats=z["beats"]; audio_time=z["time"]
    if abs(time[0]-audio_time[0])>1e-5 or abs(time[-1]-audio_time[-1])>.26:
        raise ValueError(f"Source motion/audio clocks disagree: {row['key']}")
    t, q, edge_valid=native_endpoints(time,xy,observed)
    arrays={"beats":beats, "audio_span":np.asarray([audio_time[0],audio_time[-1]]),
            "motion_span":np.asarray([time[0],time[-1]])}
    statistics={}
    for width in (4,8):
        result=summarize_windows(t,q,edge_valid,width,beats)
        arrays.update({f"{k}{width}":v for k,v in result.items()})
        y,mask=result["target"],result["valid"]
        statistics[str(width)]={"num_windows":len(y),"valid":mask.sum(0).tolist(),
            "sums":np.sum(np.where(mask,y,0),axis=0,dtype=np.float64).tolist(),
            "squared_sums":np.sum(np.where(mask,y.astype(np.float64)**2,0),axis=0).tolist()}
    path=output/row["domain"]/(row["key"]+".npz")
    with path.open("xb") as handle:np.savez_compressed(handle,**arrays)
    return {**{k:row[k] for k in ("domain","group","partition","key","wav_sha256","pose","pose_sha256","timeline","timeline_sha256")},
            "path":str(path.resolve()),"sha256":sha(path)},statistics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus",type=Path,required=True)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    manifest=checked(args.corpus/"MANIFEST.json",V8_HASH);checked(args.protocol,V10_HASH)
    original=read_json(manifest)
    args.out.mkdir(parents=True,exist_ok=False)
    for domain in ("fd","jd"):(args.out/domain).mkdir()
    records=[]; stats={}
    for row in original["entries"]:
        rec,moments=build(row,args.out);records.append(rec)
        for w,m in moments.items():
            detail=stats.setdefault(f"{rec['domain']}_{rec['partition']}_{w}s",
                                    {"windows":0,"valid":np.zeros(len(NAMES),int),"sums":np.zeros(len(NAMES)),"squared_sums":np.zeros(len(NAMES))})
            detail["windows"]+=m["num_windows"]
            for k in ("valid","sums","squared_sums"):detail[k]+=np.asarray(m[k])
    for d in stats.values():
        counts=d["valid"];mu=d.pop("sums")/counts.clip(1);mean_square=d.pop("squared_sums")/counts.clip(1)
        d["valid_fraction"]=(counts/d["windows"]).tolist()
        d["observed_variance"]=np.maximum(0,mean_square-mu**2).tolist();d["valid"]=counts.tolist()
    total_bytes=sum(Path(r["path"]).stat().st_size for r in records)
    if total_bytes>=10_000_000:raise ValueError(f"Compact targets exceed 10 MB: {total_bytes}")
    dst=args.out/"MANIFEST.json"
    payload={"schema":"lightsem.native_100ms_gesture_persistence.v1","entries":records,"group_counts":original["group_counts"],
             "record_counts":original["record_counts"],"source_manifest":str(manifest.resolve()),"source_manifest_sha256":V8_HASH,
             "protocol":str(args.protocol.resolve()),"protocol_sha256":V10_HASH,"builder_sha256":sha(__file__),
             "persistence_geometry_sha256":sha(Path(__file__).parents[2]/"lightsem/eval/native_gesture_persistence.py"),
             "torso_geometry_sha256":sha(Path(__file__).with_name("build_native_beat_actor_corpus.py")),
             "target_names":NAMES,"effector_names":EFFECTORS,"effector_target_names":EFFECTOR_NAMES,
             "lag_frames":{"velocity_displacement":3,"primary_direction":8,"sensitivity_direction":[4,16],"envelope":15},
             "physical_summary":"Displacement velocity from samples 100 ms apart on the original 30Hz clock, every intervening geometry/mask edge valid. Effort = log RMS torso lengths/s, floor 0.001. Direction = dot-product sequence sum divided by geometric mean of velocity square sums. Envelope = cosine of scalar log speeds at lag 15, individually centered against all valid 100ms velocities in the current window. Undefined variance excluded. Require >=60% physically possible endpoint pairs. Equal means of valid endpoint autocorrelations, equal endpoint energy for RMS effort; overall requires at least one wrist and one ankle. All candidate pairs start and end inside each complete nonoverlap window. counts[window,effector,metric] and possible[window,metric] retain denominators. beat_count is true events in [start,end), bpm is median period of overlapping measured beat intervals; no extrapolation.",
             "coverage_and_variance":stats,"target_payload_bytes":total_bytes,"test_access":False}
    with dst.open("x") as f:json.dump(payload,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({"records":len(records),"bytes":total_bytes,"sha256":sha(dst)}))


if __name__=="__main__":
    main()
