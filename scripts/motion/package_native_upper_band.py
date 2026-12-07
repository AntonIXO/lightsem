"""Package the registered three upper-band candidates from one shared TRAIN fit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lightsem.experiments.native_dynamics.upper_band_prior import UpperBandPrior
from scripts.motion.fit_native_conditional_prior import sha,write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("parent","selection","statistics","protocol","out"):
        ap.add_argument("--"+k,required=True,type=Path)
    args=ap.parse_args()
    cfg=json.loads(args.parent.read_text())
    selected=json.loads(args.selection.read_text())
    if selected["arms"][selected["selected"]]["config_sha256"]!=sha(args.parent) or sha(cfg["checkpoint"]["path"])!=cfg["checkpoint"]["sha256"]:
        raise ValueError("Parent differs from frozen TRAIN-selected V3")
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(args.statistics) as f:
        stats={k:torch.from_numpy(f[k]).float() for k in f.files}
    map_names={"fast_center":"center","fast_spread":"spread","fast_weight":"weight","fast_low":"low","fast_high":"high",
               "fast_within_slope":"slope_within","fast_between_slope":"slope_between"}
    for mode in ("upper_slow","upper_fast_within","upper_fast_both"):
        state=torch.load(cfg["checkpoint"]["path"],map_location="cpu",weights_only=False)
        prior=UpperBandPrior(state["config"]["slow_prior_sigma"],state["config"]["slow_prior_pooling"],mode)
        prefix="articulation_prior."
        old={k[len(prefix):]:v for k,v in state["model"].items() if k.startswith(prefix)}
        fit={k:stats[name] for k,name in map_names.items()} if mode!="upper_slow" else {}
        prior.load_state_dict({**prior.state_dict(),**old,**fit},strict=True)
        state["model"].update({prefix+k:v for k,v in prior.state_dict().items()})
        state["config"]["upper_band_prior"]=mode
        state["identity"]["upper_band"]={"statistics_sha256":sha(args.statistics),"statistics":str(args.statistics.resolve()),
               "mode":mode,"parent":cfg["checkpoint"],"protocol_sha256":sha(args.protocol)}
        ck=args.out/(mode+".pt")
        torch.save(state,ck)
        write(args.out/(mode+".json"),{**cfg,"id":"native-articulation-"+mode,"checkpoint":{"path":str(ck.resolve()),"sha256":sha(ck)}})


if __name__=="__main__":
    main()
