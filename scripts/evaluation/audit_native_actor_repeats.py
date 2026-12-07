"""Measure 4 s repeatability across different captured actors under verified common music."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from lightsem.eval.phrase_gesture_targets import NAMES, phrase_targets
from lightsem.experiments.native_dynamics.rtmpose_cache import masked_track
from scripts.motion.build_native_beat_actor_corpus import EXPERIMENTS, actor_targets, checked, read_json, sha


WIDTH = 4
WAV_RATE = 2205
FAMILIES = {"effort":[0], "recruitment":[1], "holds":[2,3], "axis_allocation":[4,5], "coordination":[6,7,8,9]}


def quarters(table, offset=0.):
    return phrase_targets(table["start"] - offset, table["end"] - offset, table["target"],
                          table["valid"], table["coverage"], WIDTH)


def load_table(row):
    with np.load(checked(row["path"],row["sha256"])) as z:
        table = {k:z[k] for k in ("start","end","target","valid","coverage","beats")}
        bpm = 60 / np.median(np.diff(table["beats"]))
        rms = np.average(z["audio"][:,1132], weights=table["end"]-table["start"])
    return table, np.log([bpm, max(1e-8,rms)])


def correlation(x,y):
    if len(x)<4 or min(np.std(x),np.std(y)) < 1e-7:
        return None
    return float(np.clip(np.corrcoef(x,y)[0,1],-1,1))


def score_pair(a,b,donor,window_set):
    common = sorted(set(a["time"]) & set(b["time"]) & set(donor["time"]) & window_set)
    if not common: return {"common_windows":0, "targets":{}}
    t=np.asarray(common)
    ai,bi,di = [np.searchsorted(record["time"],t) for record in (a,b,donor)]
    result={}
    for k,name in enumerate(NAMES):
        mask=a["valid"][ai,k]&b["valid"][bi,k]&donor["valid"][di,k]
        yy,bb,dd = [record["target"][index[mask],k] for record,index in ((a,ai),(b,bi),(donor,di))]
        same,wrong=correlation(yy,bb),correlation(yy,dd)
        result[name]={"windows":int(mask.sum()),"same_actor_pair_r":same,"matched_other_song_r":wrong,
                      "margin":None if same is None or wrong is None else same-wrong}
    return {"common_windows":len(t),"targets":result}


def donor_for(row,rows,descriptor,scale):
    candidates=[r for r in rows if r["domain"]==row["domain"] and r["partition"]==row["partition"] and r["group"]!=row["group"]]
    def distance(other):
        delta=(descriptor[(row["domain"],row["key"])]-descriptor[(other["domain"],other["key"])])/scale[row["domain"]]
        return (float(delta @ delta),other["key"])
    return min(candidates,key=distance)


def small_wave(p):
    w,sr = sf.read(p,dtype="float32",always_2d=True)
    gcd=math.gcd(sr,WAV_RATE)
    return signal.resample_poly(w.mean(1),WAV_RATE//gcd,sr//gcd)


def normcorr(a,b):
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64)
    a=a-a.mean();b=b-b.mean()
    return float(a @ b / max(np.linalg.norm(a)*np.linalg.norm(b),1e-10))


def audio_alignment(wa,wb,same_hash):
    """Fixed sample offset only; verify the waveform in each credited 4 s block."""
    n=8*WAV_RATE
    offsets=[0] if same_hash else []
    if not same_hash and min(len(wa),len(wb)) >= n:
        total=np.r_[0.,np.cumsum(wb,dtype=np.float64)]
        total2=np.r_[0.,np.cumsum(wb.astype(np.float64)**2)]
        center=total[n:]-total[:-n]
        norm=np.sqrt(np.maximum(total2[n:]-total2[:-n]-center*center/n,1e-10))
        for ai in np.unique(np.linspace(0,len(wa)-n,9,dtype=int)):
            ref=wa[ai:ai+n];ref=ref-ref.mean()
            cc=signal.correlate(wb,ref,mode="valid",method="fft") / (norm*max(np.linalg.norm(ref),1e-6))
            j=int(np.argmax(cc))
            if cc[j] >= .90: offsets.append(j-ai)
    best=(set(),None,None)
    for off in sorted(set(offsets)):
        windows=set(); cc=[]
        for tm in range(0,len(wa)//WAV_RATE-WIDTH+1,WIDTH):
            i=tm*WAV_RATE;j=i+off;length=WIDTH*WAV_RATE
            if j<0 or j+length>len(wb):continue
            a,b=wa[i:i+length],wb[j:j+length]
            if min(np.std(a),np.std(b))<1e-4:continue
            z=normcorr(a,b)
            if z>=.90:windows.add(tm);cc.append(z)
        if len(windows)>len(best[0]):best=(windows,off,float(min(cc)))
    return best


def fd_copy_distance(row_a,row_b,times,offset):
    """Pose identity screen invariant to global rotation, translation, reflection and side swaps."""
    td=np.concatenate([t+np.arange(0,WIDTH,1/15) for t in sorted(times)])
    def pose(row,tt):
        with np.load(checked(row["pose"],row["pose_sha256"])) as z: x=z["joints"]
        return x[np.round(tt*30).astype(int).clip(0,len(x)-1)][:,[1,2,4,5,7,8,16,17,18,19,20,21]]
    a=pose(row_a,td)
    left,right=np.triu_indices(a.shape[1],1)
    def distances(p):
        q=np.linalg.norm(p[:,left]-p[:,right],axis=-1)
        return q-q.mean(0)
    va=distances(a);best=float("inf")
    for delta in (-1/30,0,1/30):
        b=pose(row_b,td+offset+delta)
        for perm in (np.arange(12),np.arange(12)^1):
            vb=distances(b[:,perm])
            ratio=np.linalg.norm(va-vb)/max(1e-7,np.sqrt(.5*(np.sum(va**2)+np.sum(vb**2))))
            best=min(best,float(ratio))
    return best


def fd_pairs(rows,lookup,tables,phrases,donors):
    grouped=defaultdict(list)
    for r in rows:
        if r["domain"]=="fd":grouped[r["group"]].append(r)
    pairs=[]
    for group,members in grouped.items():
        for a,b in itertools.combinations(members,2):
            pair={"domain":"fd","group":group,"partition":a["partition"],"a":a["key"],"b":b["key"],
                  "identity":"Different recorded captures; human performer IDs unavailable."}
            ua=lookup[a["key"]];ub=lookup[b["key"]]
            wa=small_wave(checked(ua["wav_path"],a["wav_sha256"])); wb=small_wave(checked(ub["wav_path"],b["wav_sha256"]))
            windows,offset,lowest=audio_alignment(wa,wb,a["wav_sha256"]==b["wav_sha256"])
            pair.update(waveform_sha256=[a["wav_sha256"],b["wav_sha256"]],pose_sha256=[a["pose_sha256"],b["pose_sha256"]],
                        verified_audio_blocks=len(windows),offset_b_minus_a_seconds=None if offset is None else offset/WAV_RATE,
                        min_accepted_audio_corr=lowest)
            if len(windows)<4:
                pair["status"]="insufficient_authenticated_waveform_overlap"
            else:
                off=offset/WAV_RATE
                distance=fd_copy_distance(a,b,windows,off);pair["rigid_mirror_normalized_copy_distance"]=distance
                if distance<.20 or a["pose_sha256"]==b["pose_sha256"]:
                    pair["status"]="exact_or_near_identical_performance"
                else:
                    dr=donors[("fd",a["key"])]
                    sc=score_pair(phrases[("fd",a["key"])],quarters(tables[("fd",b["key"])],off),
                                  phrases[("fd",dr["key"])],windows)
                    pair.update(status="authenticated_pair",donor=dr["key"],score=sc,verified_4s_window_starts=sorted(windows))
            pairs.append(pair)
    return pairs


def independent_boxes(boxes_a,boxes_b,width,height):
    a,b=boxes_a,boxes_b
    area=lambda box:np.maximum(box[:,2]-box[:,0],0)*np.maximum(box[:,3]-box[:,1],0)
    common=np.column_stack((np.maximum(a[:,:2],b[:,:2]),np.minimum(a[:,2:],b[:,2:])))
    overlap=area(common)/np.maximum(1,area(a)+area(b)-area(common))
    dx=np.abs((a[:,0]+a[:,2])-(b[:,0]+b[:,2]))/2
    return ((area(a)>.03*width*height)&(area(b)>.03*width*height)&(dx>=.12*width)
            &(overlap<.15)&(a[:,3]-a[:,1]>=.3*height)&(b[:,3]-b[:,1]>=.3*height))


def masked_copy_distance(a,b):
    xa,ma=a; xb,mb=b
    u,v=np.triu_indices(13,1)
    da=np.linalg.norm(xa[:,u]-xa[:,v],axis=-1)
    best=None
    for perm in (np.arange(13),np.array([0,2,1,4,3,6,5,8,7,10,9,12,11])):
        for lag in (-1,0,1):
            xa_idx=np.arange(max(0,-lag),min(len(xa),len(xb)-lag),2)
            xb_idx=xa_idx+lag
            mbp=mb[xb_idx][:,perm]
            m=ma[xa_idx][:,u]&ma[xa_idx][:,v]&mbp[:,u]&mbp[:,v]
            db=np.linalg.norm(xb[xb_idx][:,perm[u]]-xb[xb_idx][:,perm[v]],axis=-1)
            good=m.sum(0)>=60
            if good.sum()<20:continue
            ok=m[:,good]; aa=da[xa_idx][:,good];bb=db[:,good]
            va=np.where(ok,aa-(aa*ok).sum(0)/ok.sum(0),0.)
            vb=np.where(ok,bb-(bb*ok).sum(0)/ok.sum(0),0.)
            ratio=float(np.linalg.norm(va-vb)/max(1e-8,np.sqrt(.5*(np.sum(va**2)+np.sum(vb**2)))))
            best=ratio if best is None else min(ratio,best)
    return best


def audio_camera_sync(path,expected,clock):
    """Check the new raw-detection audio against the original timeline's RMS at zero lag."""
    wave,rate=sf.read(path,dtype="float32",always_2d=True)
    mono=wave.mean(1)
    gcd=math.gcd(rate,22050)
    if rate!=22050:mono=signal.resample_poly(mono,22050//gcd,rate//gcd)
    padded=np.pad(mono,(1024,1024),mode="reflect"); power=np.r_[0.,np.cumsum(padded.astype(float)**2)]
    pos=np.arange(0,len(mono),735)
    rms=np.sqrt(np.maximum(0,(power[pos+2048]-power[pos])/2048))
    observed=np.interp(clock,np.arange(len(rms))/30,rms)
    # Log-RMS retains quiet sections and is invariant to constant mix gain.
    a,b=np.log(np.maximum(expected,1e-3)),np.log(np.maximum(observed,1e-3))
    # Fixed +/-0.5s disagreement check; no offset is fitted into the dancer.
    cut=16;center=a[cut:-cut]
    cc=[normcorr(center,b[cut+j:len(b)-cut+j]) for j in range(-15,16)]
    return float(cc[15]), int(np.argmax(cc))-15


def jd_pairs(rows,tables,phrases,donors):
    sub=EXPERIMENTS/"native_dynamics_full_all_20261007_seed0_v1"
    manifest=sub/"data/MANIFEST.json"
    raw_rows=read_json(manifest)["entries"]
    by_id=defaultdict(list)
    for r in raw_rows:by_id[r["recording_id"]].append(r)
    ids={r["recording_id"]:r for r in read_json(EXPERIMENTS/"native_admission_package_20261007_v2/RECORDING_IDENTITY.json")["rows"]}
    out=[]
    for row in rows:
        key=row["key"]
        if row["domain"]!="jd" or len(by_id[key])<2:continue
        rs=by_id[key]; e=rs[0]
        pair={"domain":"jd","group":row["group"],"partition":row["partition"],"key":key,
              "identity":"Simultaneous, spatially separated recorded actors in the same native video frames; no named human identity."}
        try:
            p=checked(e["raw_pose_path"],e["raw_pose_sha256"])
        except OSError as ex:
            pair.update(status="source_pose_unreadable",reason=str(ex));out.append(pair);continue
        with np.load(p) as archive: z={k:archive[k] for k in archive.files}
        meta=json.loads(z["meta"].item())
        if meta["source_sha256"] != ids[key]["source_hashes"]["video"] or meta["source_sha256"]!=e["source_sha256"]:
            raise ValueError(f"Video identity drift: {key}")
        pair.update(raw_pose_sha256=e["raw_pose_sha256"],video_sha256=meta["source_sha256"],raw_pose_path=str(p))
        t=z["t"]-meta["audio_start_s"]; fr=z["frame_index"]; tids=z["track_id"];w=meta["width"];h=meta["height"]
        tr={}
        for tr_id in sorted({x["track_id"] for x in rs}):
            ix=np.flatnonzero(tids==tr_id); ts=fr[ix]
            if len(ts)!=len(np.unique(ts)):raise ValueError(f"Duplicate track detection at frame in {key}")
            box=np.full((len(t),4),np.nan,dtype=np.float32);box[ts]=z["box"][ix]
            tr[tr_id]=(ix,box)
        quarter=tables[("jd",key)];phrase=phrases[("jd",key)]
        eligible=[]
        for i,j in itertools.combinations(tr,2):
            sep=independent_boxes(tr[i][1],tr[j][1],w,h)
            good=np.histogram(t[sep],bins=np.r_[phrase["time"],phrase["time"][-1]+WIDTH])[0]
            enough=good >= WIDTH*meta["fps_eff"]*.70
            if enough.sum()>=4:eligible.append((int(enough.sum()),int(good[enough].sum()),i,j,phrase["time"][enough]))
        if not eligible:
            pair["status"]="no_sufficient_simultaneous_distinct_boxes";out.append(pair);continue
        _,_,i,j,times=max(eligible,key=lambda e:(e[0],e[1],-e[2],-e[3]))
        try:
            wav=checked(e["wav_path"], e["wav_sha256"])
        except OSError as ex:
            pair.update(status="source_audio_unreadable",reason=str(ex));out.append(pair);continue
        wave_receipt=read_json(wav.with_suffix(".json"))
        if wave_receipt["wav_sha256"]!=e["wav_sha256"] or wave_receipt["source_sha256"]!=meta["source_sha256"]:
            raise ValueError(f"Audio/video binding mismatch: {key}")
        with np.load(row["timeline"]) as music:
            envelope_r,lag=audio_camera_sync(wav,music["mixture"][:,0],music["time"])
        pair.update(waveform_sha256=e["wav_sha256"],timeline_sha256=row["timeline_sha256"],zero_lag_log_rms_r=envelope_r,
                    peak_rms_lag_frames=lag,track_ids=[i,j],distinct_box_windows=len(times))
        if envelope_r<.95 or abs(lag)>1:
            pair["status"]="cannot_bind_feature_timeline_to_video_clock";out.append(pair);continue
        pm=[]; observations=[]
        for k in (i,j):
            ix,box=tr[k]; frames=fr[ix]
            kp=np.full((len(t),17,2),np.nan,np.float32); conf=np.full((len(t),17),np.nan,np.float32)
            kp[frames]=z["K"][ix];conf[frames]=z["C"][ix]
            obs,_=masked_track(kp,box,t,wave_receipt["duration_s"],h,confidence=conf,confidence_gate=False)
            # Only intervals with both bodies simultaneously spatially resolved qualify.
            sep=independent_boxes(tr[i][1],tr[j][1],w,h)
            nearest=np.searchsorted(t,obs["time"]).clip(0,len(t)-1)
            lo=(nearest-1).clip(0); chosen=np.where(np.abs(t[lo]-obs["time"])<=np.abs(t[nearest]-obs["time"]),lo,nearest)
            mask=obs["mask"]&(sep[chosen] & (np.abs(t[chosen]-obs["time"])<=.035))[:,None]
            mask &= np.isin(np.floor(obs["time"]/WIDTH)*WIDTH,times)[:,None]
            try:
                vals=actor_targets(obs["time"],obs["pose"],mask,quarter["start"],quarter["end"])
            except ValueError as ex:
                if "nondegenerate torso" not in str(ex):raise
                break
            pm.append(phrase_targets(quarter["start"],quarter["end"],vals["target"],vals["valid"],vals["coverage"],WIDTH))
            observations.append((obs["pose"],mask))
        if len(pm)<2:
            pair["status"]="insufficient_common_torso_support";out.append(pair);continue
        distance=masked_copy_distance(*observations)
        pair["rigid_mirror_normalized_copy_distance"]=distance
        if distance is None or distance<.20:
            pair["status"]="unresolved_or_duplicated_actor_motion";out.append(pair);continue
        dr=donors[("jd",key)]
        sc=score_pair(pm[0],pm[1],phrases[("jd",dr["key"])],set(times))
        pair.update(status="authenticated_pair",donor=dr["key"],score=sc,verified_4s_window_starts=times.tolist(),offset_b_minus_a_seconds=0.)
        out.append(pair)
    return out,sha(manifest)


def summarize(pairs):
    result={}
    for domain in ("fd","jd"):
        for split in ("all","train","val"):
            selected=[r for r in pairs if r["domain"]==domain and (split=="all" or r["partition"]==split)]
            families={}
            for fam,cols in FAMILIES.items():
                bygroup=defaultdict(list)
                for r in selected:
                    sc=r.get("score",{}).get("targets",{})
                    values=[sc[NAMES[i]] for i in cols if NAMES[i] in sc and sc[NAMES[i]]["margin"] is not None]
                    if len(values)==len(cols):
                        bygroup[r["group"]].append(np.mean([[v["same_actor_pair_r"],v["matched_other_song_r"],v["margin"]] for v in values],axis=0))
                data=np.array([np.mean(v,axis=0) for v in bygroup.values()])
                if not len(data):families[fam]={"groups":0};continue
                boot=np.random.default_rng(0).choice(data[:,2],(2000,len(data)),replace=True)
                families[fam]={"groups":len(data),"median_actor_r":float(np.median(data[:,0])),
                    "median_other_r":float(np.median(data[:,1])),"median_paired_margin":float(np.median(data[:,2])),
                    "positive_groups":int((data[:,2]>0).sum()),"median_margin_bootstrap95":np.quantile(np.median(boot,axis=1),[.025,.975]).tolist()}
            result[f"{domain}_{split}"]={"attempted":len(selected),"authenticated":sum(r.get("status")=="authenticated_pair" for r in selected),"families":families}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--corpus",type=Path,required=True)
    ap.add_argument("--protocol",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    protocol=sha(a.protocol); v8=a.corpus/"MANIFEST.json"
    checked(v8,"7b5c3b3cf41df6d0a65c32346bea172f1475c4fcdff4919d2f3450eaef663378")
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    meta=read_json(v8);rows=meta["entries"]
    tables={};descs={};phrases={}
    for row in rows:
        key=row["domain"],row["key"];table,desc=load_table(row);tables[key]=table;descs[key]=desc;phrases[key]=quarters(table)
    scales={d:np.maximum(np.std([descs[(d,r["key"])] for r in rows if r["domain"]==d and r["partition"]=="train"],axis=0),1e-5) for d in ("jd","fd")}
    donors={(r["domain"],r["key"]):donor_for(r,rows,descs,scales) for r in rows}
    fd_rows={r["key"]:r for r in read_json(meta["inputs"]["fd"]["path"])["entries"]}
    fds=fd_pairs(rows,fd_rows,tables,phrases,donors)
    jds,jdm=jd_pairs(rows,tables,phrases,donors)
    pairs=fds+jds
    report={"code_sha256":sha(__file__),"protocol":str(a.protocol.resolve()),"protocol_sha256":protocol,
            "v8_manifest_sha256":sha(v8),"new_raw_actor_admission_manifest_sha256":jdm,
            "phrase_target_code_sha256":sha(Path(__file__).parents[2]/"lightsem/eval/phrase_gesture_targets.py"),
            "scope":"Observational variation across verified distinct recordings or simultaneous actors. Multiple coaches in one capture can share choreography; named identity absent. This is reproducibility, not a numerical upper bound on every generator.",
            "method":"FD: same canonical ID, verify every credited absolute 4s original-audio block with normalized 2205Hz waveform correlation >=.90, single fixed offset, require >=4 such blocks. Reject transformed or side-swapped duplicate recorded body if temporal 3D pairwise-distance ratio <.20. JD: use only simultaneously spatially separated source-video actors, minimum 4 original-clock windows with joint separated boxes >=70% duration; at least four eligible common outcome windows and both series nonconstant. Source video hashes plus actual independently bound waveform; verify zero-lag log-RMS >.95 and +/-15-frame maximum within one video frame equivalent at 30Hz. Reuse original 13-point masked observation conversion to measure; no regenerated pose detector or saved replacement pose cache. Per recording choose pair with most simultaneous qualifying windows, then most qualifying distinct frames, then track IDs. Donor: closest other same-domain/split composition in standardized log BPM and whole-clip log RMS; pairwise-complete on common time in seconds. No retiming, independent performer IDs not inferred.",
            "donor_scale_train":{d:v.tolist() for d,v in scales.items()},"window_length_s":WIDTH,
            "summary":summarize(pairs),"pairs":pairs}
    result=a.out/"REPEATABILITY.json"
    with result.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:{n:dct for n,dct in v.items() if n!="families"}|{"recruitment":v["families"]["recruitment"]} for k,v in report["summary"].items()}))


if __name__=="__main__":
    main()
