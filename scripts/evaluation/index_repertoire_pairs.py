"""Bind native role exports to their paired FineDance teacher before independent scoring."""
import argparse
import json
from pathlib import Path

from lightsem.dance.baseline import checked_asset
from lightsem.dance.pipeline import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("cohort","manifest","baseline","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--validation",type=Path,help="Sealed paired evaluation including V13 candidate")
    args=ap.parse_args()
    full=json.loads(args.cohort.read_text())["rows"]
    source={r["key"]:r for r in json.loads(args.manifest.read_text())["entries"]}
    initial=json.loads(args.baseline.read_text())["rows"]
    val=None if args.validation is None else json.loads(args.validation.read_text())["rows"]
    rows=[]
    expected={r["id"] for r in full if r["source_partition"]=="val"}
    if len(expected)!=32 or set(initial)!=expected or (val is not None and set(val)!=expected):
        raise ValueError("Expected the exact full dev release set")
    for r in sorted((x for x in full if x["id"] in expected),key=lambda x:x["id"]):
        original=source[r["key"]]
        name=r["id"]
        if original["canonical_id"]!=r["canonical_id"] or original["partition"]!="val" or original["wav_sha256"]!=r["wav_sha256"]:
            raise ValueError("Wrong canonical group, waveform, or partition")
        rec={"id":name,"group":r["canonical_id"],"style":r["label"]["style1"],
             "ambiguous":r["style_label_ambiguous"],"bpm":original["tempo_bpm"],
             "actor":{"path":r["path"],"sha256":r["sha256"]},"baseline":initial[name]["arrays"]}
        if val is not None:
            # Each role's authenticated arrays are scored on the generation
            # backend that produced the pair, not mixed CPU/GPU reference bytes.
            for role in ("baseline","candidate"):
                rec[role]=val[name]["full"][role]["arrays"]
        for role in ("actor","baseline","candidate"):
            if role in rec:
                checked_asset(rec[role])
        rows.append(rec)
    write_json(args.out,rows)


if __name__=="__main__":
    main()
