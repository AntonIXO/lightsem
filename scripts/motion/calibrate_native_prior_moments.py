"""Group cross-fitting of conditional moment reliability, using TRAIN labels only."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from scripts.motion.fit_native_conditional_prior import read_record, sha, write
from lightsem.experiments.native_dynamics.conditional_prior import ConditionalArticulationPrior


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = json.loads((args.fit/"candidate.json").read_text())
    fit = json.loads((args.fit/"FIT.json").read_text())
    if sha(cfg["checkpoint"]["path"]) != fit["candidate_sha256"] or sha(fit["training_manifest"]) != fit["training_manifest_sha256"]:
        raise ValueError("Parent checkpoint or TRAIN data manifest drift")
    state = torch.load(cfg["checkpoint"]["path"], map_location="cpu", weights_only=False)
    head = ConditionalArticulationPrior()
    prefix = "articulation_prior."
    head.load_state_dict({k[len(prefix):]:v for k,v in state["model"].items() if k.startswith(prefix)})
    manifest = json.loads(Path(fit["training_manifest"]).read_text())
    rows = [r for r in manifest["entries"] if r["partition"] == "train" and r["audio_eligible"] and not r["excluded"]]
    group_size = Counter(r["canonical_id"] for r in rows)
    X, Y, w, folds, slices = [], [], [], [], []
    offset = 0
    for r in rows:
        a, y = read_record(r, state, head)
        x = (head.design(a[None])[0] - head.center) / head.spread
        X.append(x.clamp(-5,5).double()); Y.append(y.double())
        n = len(y)
        k = int(hashlib.sha256(r["canonical_id"].encode()).hexdigest(), 16) % 5
        w.append(torch.full((n,),1/(n*group_size[r["canonical_id"]]),dtype=torch.float64))
        folds.append(torch.full((n,),k))
        slices.append(slice(offset,offset+n));offset+=n
    x,y,weights,fold = map(torch.cat,(X,Y,w,folds))
    preds = torch.empty_like(y)
    for k in range(5):
        keep = fold != k
        wi = weights[keep]/weights[keep].sum()
        xt,yt = x[keep],y[keep]
        xm,ym=wi@xt,wi@yt
        xt,yt=xt-xm,yt-ym
        eye=torch.eye(x.shape[-1],dtype=x.dtype)
        beta=torch.linalg.solve(xt.T @ (xt*wi[:,None]) + .5*eye,xt.T @ (yt*wi[:,None]))
        preds[~keep]=((x[~keep]-xm)@beta).clamp(head.lower.double(),head.upper.double())
    for segment in slices:
        preds[segment] -= preds[segment].mean(0)
        y[segment] -= y[segment].mean(0)
    covariance=(weights[:,None]*preds*y).sum(0)
    variance=(weights[:,None]*preds.square()).sum(0)
    reliability=(covariance/variance.clamp_min(1e-9)).clamp(0,1).float()
    if not torch.isfinite(reliability).all():
        raise ValueError("Nonfinite reliability")
    state["model"][prefix+"reliability"]=reliability
    state["config"]["conserve_prior_moments"]=True
    bindings={"source_fit":str(args.fit.resolve()),"source_checkpoint_sha256":fit["candidate_sha256"],
              "protocol":str(args.protocol.resolve()),"protocol_sha256":sha(args.protocol),
              "training_manifest_sha256":fit["training_manifest_sha256"],"group_count":len(group_size)}
    state["identity"]={**state["identity"],"conditional_moment_calibration":bindings}
    ck=args.out/"candidate.pt"
    torch.save(state,ck)
    cfg["id"]="native-conditional-moments-20261127-v2"
    cfg["checkpoint"]={"path":str(ck.resolve()),"sha256":sha(ck)}
    write(args.out/"candidate.json",cfg)
    report={**bindings,"reliability":reliability.tolist(),"checkpoint_sha256":sha(ck),
            "median_pose_slope":float(reliability[:114].median()),"median_effort_slope":float(reliability[114:].median())}
    write(args.out/"FIT.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="reliability"}))


if __name__=="__main__":
    main()
