"""Stress-test the FineDance style readouts by purging neighboring release IDs from TRAIN."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from lightsem.dance.baseline import load_config, sha
from lightsem.dance.pipeline import write_json
from scripts.evaluation.audit_annotated_dance_style import CentroidClassifier, balanced, load_groups


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    conf, _ = load_config()
    samples, labelsets, parts, _ = load_groups(args.data, args.actors, conf)
    ids = defaultdict(list)
    for r in json.loads(args.data.read_text())["entries"]:
        if r["canonical_id"] in samples and r["partition"] in {"train", "val"} and r["audio_eligible"] and not r["excluded"]:
            ids[r["canonical_id"]].append(int(r["key"]))
    groups = sorted(k for k in samples if len(labelsets[k])==1)
    labels = np.array([next(iter(labelsets[k])) for k in groups])
    train = np.array([parts[k]=="train" for k in groups])
    classes = np.unique(labels[train])
    fields = ("audio","motion","audio_nuisance","motion_nuisance")
    x = {k:np.stack([np.mean([r[k] for r in samples[g]],axis=0) for g in groups]) for k in fields}
    results = {}
    for gap in (0,10,20):
        rows = []
        for i in np.flatnonzero(~train):
            distances = np.array([min(abs(a-b) for a in ids[groups[i]] for b in ids[g]) for g in groups])
            keep = train & (distances>gap)
            if len(np.unique(labels[keep]))!=len(classes):
                rows.append({"group":groups[i],"truth":labels[i],"status":"missing_train_class"})
                continue
            closest = min(np.flatnonzero(keep), key=lambda j:(distances[j],min(ids[groups[j]])))
            preds = {"catalog":labels[closest]}
            for k in fields:
                clf = CentroidClassifier(x[k][keep],labels[keep],classes)
                preds[k] = clf.predict(x[k][i])
            rows.append({"group":groups[i],"truth":labels[i],"status":"measured","predictions":preds,
                         "min_train_id_distance":int(distances[closest]),"train_groups":int(keep.sum())})
        measured = [r for r in rows if r["status"]=="measured"]
        truth = np.array([r["truth"] for r in measured])
        scores = {k:balanced(truth,np.array([r["predictions"][k] for r in measured]),classes)
                  for k in ("catalog",*fields)}
        results[str(gap)] = {"scores":scores,"rows":rows,"measured":len(measured)}
    write_json(args.out/"REPORT.json",{"protocol_sha256":sha(args.protocol),"script_sha256":sha(__file__),
               "readout_implementation_sha256":sha(Path(__file__).with_name("audit_annotated_dance_style.py")),
               "data_sha256":sha(args.data),"actors_sha256":sha(args.actors),"gaps":results})
    for gap,rec in results.items():
        print(gap,rec["measured"],{k:round(v,3) for k,v in rec["scores"].items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","data","actors","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
