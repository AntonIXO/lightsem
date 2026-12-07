"""Bind predicted support masks and leave scalar trust strengths at zero before fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.experiments.native_dynamics.support_prior import SupportConditionalPrior
from scripts.motion.fit_native_conditional_prior import sha,write

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","weights","protocol","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.parent.read_text())
    if sha(cfg["checkpoint"]["path"])!=cfg["checkpoint"]["sha256"]:
        raise ValueError("Parent pin mismatch")
    state=torch.load(cfg["checkpoint"]["path"],weights_only=False,map_location="cpu")
    if state["config"]["upper_band_prior"]!="upper_fast_within":
        raise ValueError("Fixed within-track parent required")
    model=SupportConditionalPrior(state["config"]["slow_prior_sigma"],state["config"]["slow_prior_pooling"])
    pre="articulation_prior."
    with np.load(a.weights) as data:
        updates={"support_weight":torch.from_numpy(data["weight"]),"support_intercept":torch.from_numpy(data["intercept"])}
    old={k[len(pre):]:v for k,v in state["model"].items() if k.startswith(pre)}
    model.load_state_dict({**model.state_dict(),**old,**updates},strict=True)
    state["model"].update({pre+k:v for k,v in model.state_dict().items()})
    state["config"]["support_conditional_prior"]=True
    state["identity"]["support_conditional_prior"]={"parent":cfg["checkpoint"],"protocol_sha256":sha(a.protocol),
                                                  "support_weight_sha256":sha(a.weights),"fitted_trusts":False}
    ck=a.out/"candidate.pt"
    torch.save(state,ck)
    write(a.out/"candidate.json",{**cfg,"id":"native-support-prior-template","checkpoint":{"path":str(ck.resolve()),"sha256":sha(ck)}})
