"""Freeze the composition-level split, semantic placebo and paired oracle queries."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from lightsem.dance.baseline import sha


CLASSES = ("Classic", "Folk", "Mix", "Street")


def key(salt, group):
    return hashlib.sha256((salt + ":" + group).encode("utf-8")).digest()


def pseudolabels(rows, salt):
    """Shuffle tags across compositions; a four-class codebook rename is not a negative control."""
    recipient = sorted(rows, key=lambda r:r["group"])
    donor = sorted(rows, key=lambda r:(key(salt,r["group"]),r["group"]))
    result = {a["id"]: b["style"] for a,b in zip(recipient,donor)}
    if Counter(result.values()) != Counter(r["style"] for r in rows):
        raise ValueError("Associations shuffle unexpectedly changed class sizes")
    return result


def freeze(manifest, out, *, held_per_class=5):
    source = json.loads(manifest.read_text())
    if len(source["rows"]) != 109 or list(CLASSES) != source["classes"]:
        raise ValueError("Expected the frozen 109-group native TRAIN inputs")
    if len({r["group"] for r in source["rows"]}) != 109:
        raise ValueError("Repeated canonical group")
    per_class = defaultdict(list)
    for r in source["rows"]:
        per_class[r["style"]].append(r)
    held = sorted((r for style in CLASSES for r in sorted(per_class[style],
                   key=lambda x:(key("native-v18-oracle-escrow-v1",x["group"]),x["group"]))[:held_per_class]),
                  key=lambda r:r["id"])
    held_ids = {r["id"] for r in held}
    train = sorted((r for r in source["rows"] if r["id"] not in held_ids),key=lambda r:r["id"])
    pseudo = dict(pseudolabels(train,"native-v18-fit-placebo-v1"),
                  **pseudolabels(held,"native-v18-confirm-placebo-v1"))
    if {r["waveform_sha256"] for r in train} & {r["waveform_sha256"] for r in held}:
        raise ValueError("Identical waveform on both sides of source split")
    cases = {}
    for r in source["rows"]:
        n=int(r["frames"])
        if n<360:
            raise ValueError("Original release is too short")
        cases[r["id"]] = {"group":r["group"],"true":r["style"],"pseudo":pseudo[r["id"]],
                          "split":"oracle_escrow" if r["id"] in held_ids else "pilot_fit",
                          "wave_sha256":r["waveform_sha256"],"target":r["target"],
                          "target_sha256":r["target_sha256"],"condition":r["condition"],
                          "condition_sha256":r["condition_sha256"],"raw25_posterior":r["raw25_posterior"],
                          "start":(n-360)//2,"count":360,"full_frames":n}
    tables = {}
    for name,partition in (("pilot_fit",train),("oracle_escrow",held)):
        joint = Counter((r["style"], pseudo[r["id"]]) for r in partition)
        tables[name] = {c: {d:joint[(c,d)] for d in CLASSES} for c in CLASSES}
    long_ids = [min(r["id"] for r in held if r["style"]==label) for label in CLASSES]
    v={"schema":"lightsem.native-style-oracle-split.v1", "source":str(manifest.resolve()),
       "source_sha256":sha(manifest),"procedure_sha256":sha(__file__),"classes":list(CLASSES),
       "fit_ids":[r["id"] for r in train],"escrow_ids":[r["id"] for r in held],"full_sentinel_ids":long_ids,
       "rows":cases,"contingencies":tables,"seed":0,"draw_seed":7001,"noise_reference_frames":8320,
       "draw_offsets":[0,900],"probe_frames":360,"fit_groups":len(train),"escrow_groups":len(held),
       "scope":"All groups in the original FineDance TRAIN split. Escrow is unseen by the two new pilot expert fits. Native ancestor and historical full-style readouts have seen these groups; neither artist independence nor external native generalization follows.",
       "fit_contract":"Each arm receives identical acoustic data, real movement, initial parent and random draw, crop/group sequence and step budget. Only the mapping from composition to training condition or semantic supervision changes. Every class-derived target, prototype, membership, correct/wrong mask, balance or statistics must use the assigned semantic tags in its arm; use one shared balanced TRUE-style group schedule for paired exposure, independent of the arm. Fit conditional preprocessing and independent primary/secondary readouts on the 89 fitting groups. For final 109-TRAIN fit append the already frozen escrow permutation; do not pick a favorable shuffle.",
       "oracle_contract":"Freeze the two pilot checkpoints and their training schedule hashes before readout. For each escrow carrier, its fixed centered native input and each of the two offsets of one authentic draw, execute four demanded one-hot styles under both arms. Keep audio, stereo, planner, other conditions, support, and time identical. Run ordinary soft-acoustic prediction separately; an oracle one-hot is unavailable in deployment. Raw checks use paired selected baseline for every generated case; independent actor signatures use the exact 360-frame crop. Check four prespecified complete factual recordings, one per class. The broad DEV/TEST and AIST remain sealed on pilot failure."}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f: json.dump(v,f,indent=2,allow_nan=False);f.write("\n")
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=freeze(args.manifest,args.out)
    print(result["fit_groups"],result["escrow_groups"],result["contingencies"])
