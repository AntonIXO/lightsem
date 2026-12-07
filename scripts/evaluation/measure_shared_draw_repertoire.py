"""Measure same-clock kinetic similarity across compositions without counting pairs as independent observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from lightsem.dance.baseline import checked_asset, sha
from lightsem.dance.pipeline import write_json
from scripts.evaluation.audit_annotated_dance_style import unit


def velocities(world):
    # These are native frames [60,420) on every recording, so the stochastic
    # input has the same clock even when song lengths differ.
    w = np.asarray(world[60:420], dtype=np.float64)
    if w.shape != (360,22,3) or not np.isfinite(w).all():
        raise ValueError("Expected twelve common native seconds starting at t=2")
    side = w[:,2]-w[:,1]
    side[:,1] = 0
    side = unit(side[:-1]+side[1:])
    up = np.broadcast_to([0.,1.,0.],side.shape)
    basis = np.stack((side,up,np.cross(side,up)),axis=1)
    rel = w[:,1:] - w[:,:1]
    v = np.einsum("tja,tka->tjk",30*np.diff(rel,axis=0),basis)
    return (v-v.mean(axis=0)).ravel()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    rows=[r for r in json.loads(args.pairs.read_text()) if not r["ambiguous"]]
    if len(rows)!=30 or len({r["group"] for r in rows})!=30:
        raise ValueError("All thirty unambiguous canonical compositions are required")
    labels=np.array([r["style"] for r in rows])
    roles=("actor","baseline","candidate") if "candidate" in rows[0] else ("actor","baseline")
    ii,jj=np.tril_indices(len(rows),k=-1)
    out={"interval_s":[2.,14.],"fps":30,"velocity":"root-relative anatomical signed velocity, temporal mean removed",
         "pair_hash":sha(args.pairs),"source_sha256":sha(__file__),"n":len(rows),"roles":{}}
    for role in roles:
        features=[]
        for r in rows:
            path=checked_asset(r[role])
            with np.load(path) as z:
                features.append(velocities(z["joints" if role=="actor" else "world"]))
        f=np.stack(features)
        gram=f@f.T
        length=np.diag(gram)
        corr=gram/np.maximum(np.sqrt(np.outer(length,length)),1e-12)
        rms=np.sqrt(np.maximum(length[:,None]+length[None,:]-2*gram,0)/f.shape[1])
        sets={"all":np.ones(len(ii),bool),"different_annotated_style":labels[ii]!=labels[jj],
              "same_annotated_style":labels[ii]==labels[jj]}
        out["roles"][role]={name:{"pairs":int(mask.sum()),"median_velocity_cosine":float(np.median(corr[ii[mask],jj[mask]])),
                                    "median_pair_rms_m_s_per_coordinate":float(np.median(rms[ii[mask],jj[mask]]))}
                            for name,mask in sets.items()}
        # Composition-bootstrap the median distance/cosine. Samples of the same
        # composition drawn twice are still one identity, never a zero-distance pair.
        groups=[np.flatnonzero(labels==tag) for tag in sorted(set(labels))]
        rng=np.random.default_rng(0)
        boot=[]
        for _ in range(2000):
            sampled=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
            a,b=sampled[ii],sampled[jj]
            keep=a!=b
            boot.append([np.median(corr[a[keep],b[keep]]),np.median(rms[a[keep],b[keep]])])
        out["roles"][role]["all"]["composition_ci95_cosine_rms"]=np.quantile(boot,[.025,.975],axis=0).tolist()
    write_json(args.out,out)


if __name__=="__main__":
    main()
