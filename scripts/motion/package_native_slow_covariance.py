"""Build the four frozen TRAIN calibration candidates from learned statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lightsem.experiments.native_dynamics.slow_covariance import SlowCovariancePrior
from scripts.motion.fit_native_conditional_prior import sha,write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent-config",type=Path,required=True)
    ap.add_argument("--statistics",type=Path,required=True)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.parent_config.read_text())
    if sha(cfg["checkpoint"]["path"]) != json.loads(args.protocol.read_text())["parent_v2"]:
        raise ValueError("Wrong V2 parent")
    with np.load(args.statistics,allow_pickle=False) as ar:
        basis=torch.from_numpy(ar["basis"])
        covariance=torch.from_numpy(ar["covariance_weight"])
        center=torch.from_numpy(ar["covariance_center"])
    if basis.shape!=(114,24) or covariance.shape!=(483,300):
        raise ValueError("Wrong TRAIN fit dimensions")
    if not torch.allclose(basis.T @ basis,torch.eye(24),atol=1e-5,rtol=1e-5) or not torch.isfinite(covariance).all():
        raise ValueError("Invalid TRAIN gesture basis/covariance weights")
    for sigma in (3,6):
        for pooling,tag in ((.5,"05"),(1.,"10")):
            state=torch.load(cfg["checkpoint"]["path"],map_location="cpu",weights_only=False)
            prior=SlowCovariancePrior(sigma,pooling)
            old={k.removeprefix("articulation_prior."):v for k,v in state["model"].items() if k.startswith("articulation_prior.")}
            prior.load_state_dict({**prior.state_dict(),**old,"gesture_basis":basis,"covariance_weight":covariance,"covariance_center":center})
            state["model"].update({"articulation_prior."+k:v for k,v in prior.state_dict().items()})
            state["config"].update(slow_prior_sigma=sigma,slow_prior_pooling=pooling)
            state["identity"]["slow_conditional_covariance"]={"statistics":str(args.statistics.resolve()),
                "statistics_sha256":sha(args.statistics),"protocol_sha256":sha(args.protocol),
                "sigma":sigma,"pooling":pooling,"parent":cfg["checkpoint"]}
            label=f"s{sigma}_p{tag}";weights=args.out/f"{label}.pt"
            torch.save(state,weights)
            write(args.out/f"{label}.json",{**cfg,"id":"native-conditional-covariance-"+label,
                  "checkpoint":{"path":str(weights.resolve()),"sha256":sha(weights)}})


if __name__=="__main__":
    main()
