"""Bind the native repertoire conditions to exact original 25 Hz music posteriors."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.native_dynamics.repertoire_field import AcousticRepertoire
from scripts.motion.prepare_native_repertoire import CLASSES, atomic_json, check_hash, lock


@torch.inference_mode()
def build_style_inputs(protocol_path, source_protocol, actor_manifest, scratch, smoke_inputs):
    protocol_hash = sha(protocol_path)
    source_hash = sha(source_protocol)
    config = json.loads(source_protocol.read_text())
    for field, pin in config["input_hashes"].items():
        check_hash(config[field], pin)
    teacher = json.loads(Path(config["style_teacher_report"]).read_text())
    check_hash(actor_manifest, teacher["actor_manifest_sha256"])
    actors = {r["key"]:r for r in json.loads(actor_manifest.read_text())["entries"]
              if r["domain"]=="fd" and r["partition"]=="train"}
    rows = [r for r in json.loads(Path(config["frozen"]).read_text())["rows"] if r["split"]=="train"]
    if len(rows)!=109 or len({r["group"] for r in rows})!=109:
        raise ValueError("Expected 109 distinct original TRAIN groups")
    base, _ = load_config()
    if config["parent_sha256"]!=base["checkpoint"]["sha256"]:
        raise ValueError("Parent checkpoint changed")
    _, norms, _ = load_model(base, device="cpu")
    readout = AcousticRepertoire().eval()
    with np.load(config["audio_style_readout"], allow_pickle=False) as weights:
        readout.load_readout(weights, *norms[1])
    bindings = {}
    for row in sorted(rows, key=lambda r:r["id"]):
        ident = row["id"]
        source = actors[row["key"]]
        if (row["group"] != source["group"] or row["wav_sha256"] != source["wav_sha256"]
                or not row["include_in_style_selection"] or row["style_label_ambiguous"]):
            raise ValueError(f"Wrong TRAIN binding for {ident}")
        timeline = Path(source["timeline"])
        meta_path = timeline.with_suffix(".json")
        check_hash(timeline, source["timeline_sha256"])
        check_hash(meta_path, source["timeline_metadata_sha256"])
        music = MusicTimeline.load(timeline)
        muq = music.metadata["muq"]
        weights = muq["model_receipt"]
        pin = base["muq"]
        if (music.metadata["input_sha256"] != row["wav_sha256"] or music.metadata.get("intervention") is not None
                or muq["layer"] != pin["layer"] or weights["revision"] != pin["revision"]
                or weights["model_id"] != pin["model_id"]
                or weights["artifacts"]["model.safetensors"]["sha256"] != pin["weights_sha256"]):
            raise ValueError(f"Unpinned raw25 source for {ident}")
        if not np.isfinite(music.muq).all() or not np.isfinite(music.muq_time).all() or not np.all(np.diff(music.muq_time)>0):
            raise ValueError(f"Invalid MuQ values/clock: {ident}")
        # Retain the complete raw MuQ sample axis used by the actor readout.
        x = np.asarray(music.muq, dtype=np.float32)
        q = readout.from_muq(torch.from_numpy(x)[None])[0]
        if q.shape!=(len(CLASSES),) or not torch.isfinite(q).all() or abs(float(q.sum())-1)>1e-5:
            raise ValueError(f"Bad raw25 style posterior: {ident}")
        bindings[ident] = {
            "timeline":str(timeline.resolve()), "timeline_sha256":source["timeline_sha256"],
            "timeline_metadata":str(meta_path.resolve()), "timeline_metadata_sha256":source["timeline_metadata_sha256"],
            "muq25_frames":int(len(x)), "muq25_hz":pin["native_hz"],
            "raw25_posterior":q.tolist(), "raw25_class":CLASSES[int(q.argmax())],
            "waveform_sha256":row["wav_sha256"], "id":ident, "group":row["group"],
            "style":row["label"]["style1"], "style_index":CLASSES.index(row["label"]["style1"])
        }
    # Small, fully authenticated replica for the canonical four-class engineering smoke.
    smoke = []
    for ready in json.loads(smoke_inputs.read_text())["rows"]:
        acoustic = bindings[ready["id"]]
        if any(ready[k] != acoustic[k] for k in ("id","group","style","timeline_sha256","waveform_sha256")):
            raise ValueError("Engineering source/conditioning mismatch")
        for key in ("condition", "target"):
            check_hash(ready[key], ready[key+"_sha256"])
        smoke.append({**ready, **acoustic})
    if sorted(r["style"] for r in smoke)!=sorted(CLASSES):
        raise ValueError("Expected exactly one engineering example for each style")
    smoke_file = scratch / "RAW25_SMOKE.json"
    smoke_info = {"protocol_sha256":protocol_hash,"source_protocol_sha256":source_hash,"classes":CLASSES,"rows":smoke}
    if not smoke_file.exists():
        atomic_json(smoke_file, smoke_info)
    elif json.loads(smoke_file.read_text())["rows"]!=smoke:
        raise ValueError("Smoke bindings drifted")
    print(f"Prepared all 109 original MuQ25 posteriors, checksum-valid smoke rows {smoke_file}",flush=True)
    return bindings


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bindings = build_style_inputs(args.protocol,args.source_protocol,args.actors,args.scratch,args.smoke_inputs)
    while not args.native_manifest.exists():
        if args.poll_s<=0:
            raise FileNotFoundError(args.native_manifest)
        time.sleep(args.poll_s)
    manifest = json.loads(args.native_manifest.read_text())
    check_hash(args.source_protocol, manifest["protocol_sha256"])
    if {r["id"] for r in manifest["rows"]} != set(bindings):
        raise ValueError("Native condition records and raw25 recording membership differ")
    enriched = []
    for row in manifest["rows"]:
        acoustic = bindings[row["id"]]
        check_hash(acoustic["timeline"],acoustic["timeline_sha256"])
        check_hash(acoustic["timeline_metadata"],acoustic["timeline_metadata_sha256"])
        for key in ("group","style","waveform_sha256","timeline_sha256"):
            if acoustic[key]!=row[key]:
                raise ValueError(f"V1/V2 source differs: {row['id']} {key}")
        for key in ("condition","target"):
            check_hash(row[key],row[key+"_sha256"])
        enriched.append({**row, **acoustic, "raw25_reconstruction_max_difference":
                      float(np.max(np.abs(np.array(row["raw25_posterior"])-acoustic["raw25_posterior"])))})
    atomic_json(args.output,{"schema":"lightsem.native_repertoire_training_inputs.raw25.v2",
               "protocol_sha256":sha(args.protocol),"native_manifest":str(args.native_manifest.resolve()),
               "native_manifest_sha256":sha(args.native_manifest),"source_protocol_sha256":manifest["protocol_sha256"],
               "preparer_sha256":sha(__file__), "parent_sha256":manifest["parent_sha256"],
               "readout_sha256":manifest["readout_sha256"],"classes":list(CLASSES),
               "scientific_style_field":"raw25_posterior","native30_style_field":"posterior",
               "total_frames":manifest["total_frames"],"rows":enriched})
    print(f"Sealed {len(enriched)} native input records with original raw25 style: {sha(args.output)}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("protocol","source-protocol","actors","native-manifest","output","scratch","smoke-inputs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--poll-s",type=float,default=0)
    args=p.parse_args()
    torch.set_num_threads(2)
    with lock(args.scratch):
        run(args)
