"""Bind the validated human-effort predictor to the stationary native arm."""
import argparse
import json
from pathlib import Path
import torch
from lightsem.dance.baseline import load_config, checked_asset, sha
from lightsem.experiments.native_dynamics.effort_prior import SectionEffortPrior
from lightsem.experiments.native_dynamics.section_effort import SectionEffortPredictor
from scripts.motion.fit_native_conditional_prior import write

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("weights","protocol","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    args=ap.parse_args()
    cfg,_=load_config()
    source=checked_asset(cfg["checkpoint"])
    protocol=json.loads(args.protocol.read_text())
    if sha(args.weights)!=protocol["head"] or sha(source)!=protocol["baseline"]:
        raise ValueError("Frozen source or section-effort predictor has changed")
    parent=torch.load(source,weights_only=False,map_location="cpu")
    prior=SectionEffortPrior()
    prior.predictor=SectionEffortPredictor.from_npz(args.weights)
    parent["model"].update({"section_effort_prior."+k:v for k,v in prior.state_dict().items()})
    parent["config"]={**parent["config"],"section_effort_prior":True}
    parent["identity"]={**parent["identity"],"section_effort":{"original":cfg["checkpoint"],
        "protocol_sha256":sha(args.protocol),"effort_pack_sha256":sha(args.weights),
        "pack_receipt_sha256":sha(args.weights.parent/"PACK.json"),"target":"overall_log_effort","fit":"template_zero"}}
    args.out.mkdir(parents=True,exist_ok=False)
    ck=args.out/"candidate.pt";torch.save(parent,ck)
    cfg={**cfg,"status":"research_candidate","id":"native-cross-corpus-section-effort-template",
         "selection_scope":"Diagnostic research checkpoint; stationary when zero-initialized.",
         "checkpoint":{"path":str(ck.resolve()),"sha256":sha(ck)}}
    write(args.out/"candidate.json",cfg)
