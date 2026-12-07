"""Build a self-contained listening-test page referencing a verified two-song grid delivery."""
import argparse
import base64
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from lightsem.dance.baseline import checked_asset, sha
from scripts.rendering.render_body_transfer import PARENTS


def body_views(source, starts, duration):
    """Equal scale for both dancers; fix the camera per excerpt, never per frame."""
    clips = {}
    bodies = {}
    for name, roles in source["inputs"].items():
        row = roles["candidate"]
        path = checked_asset({"path":row["body"], "sha256":row["body_sha256"]})
        gen = checked_asset({"path":row["raw_generation"], "sha256":row["raw_generation_sha256"]})
        if json.loads(gen.read_text())["raw_safety_gate"]["status"] != "pass" or row["body_song"] != name:
            raise ValueError(f"Missing own-song raw safety for {name}")
        with np.load(path) as data:
            clock, world = data["time"], data["world"]
            if not np.allclose(clock,np.arange(len(world))/30,rtol=0,atol=1e-5):
                raise ValueError("Unexpected body clock")
            for start in starts:
                w = world[start*30:(start+duration)*30].astype(np.float64)
                if w.shape!=(duration*30,22,3) or not np.isfinite(w).all():
                    raise ValueError("Invalid raw body interval")
                w[...,0] -= w[0,0,0].copy()
                w[...,2] -= w[0,0,2].copy()
                clips[name,start] = w
        bodies[name] = {"body_sha256":row["body_sha256"],"clips":{}}
    all_joints=np.concatenate(list(clips.values())).reshape(-1,3)
    ymin,ymax=all_joints[:,1].min(),all_joints[:,1].max()
    scale=min(122.,116./np.abs(all_joints[:,[0,2]]).max(),224./(ymax-ymin))
    for (name,start),w in clips.items():
        xy=np.stack((128.+scale*w[...,0],384.+scale*w[...,2],8.+scale*(ymax-w[...,1])),axis=-1)
        pix=np.rint(xy).astype("<i2")
        bodies[name]["clips"][str(start)] = base64.b64encode(pix.tobytes()).decode("ascii")
    return {"songs":bodies, "scale_px_m":float(scale), "floor_y_px":float(8+scale*ymax),
            "parents":[int(i) for i in PARENTS], "fixed_clip_start_camera":True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delivery", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    source = json.loads(args.delivery.read_text())
    dims = source["dimensions"]
    if dims != [1536, 824]:
        raise ValueError(f"Unexpected grid dimensions: {dims}")
    tracks = {}
    for name, item in source["videos"].items():
        if (item["column_order"] != ["baseline", "candidate"] or item["row_order"][0] != name
                or not item["decoded_pcm_equals_source"] or item["uniform_pts"] != "30/1"
                or item["frames"] != 6048):
            raise ValueError(f"Incompatible A/V source: {name}")
        file = checked_asset(item)
        tracks[name] = {"url": quote(os.path.relpath(file, args.out.parent)), "sha256": item["sha256"],
                        "row_order": item["row_order"]}
    if set(tracks) != {"shpongle","cure_for_me"} or any(set(t["row_order"]) != set(tracks) for t in tracks.values()):
        raise ValueError("Expected both soundtrack assignments")
    starts=[22,52,82,112,142,172]
    data = {"schema": "lightsem.blind_repertoire_review.v2", "delivery_sha256": sha(args.delivery),
            "tracks": tracks, "times": starts, "duration": 8, "fps": 30,
            "geometry":body_views(source, starts, 8)}
    template = Path(__file__).with_name("blind_dance_review.html.in").read_text()
    token = "__LIGHTSEM_INPUTS__"
    if template.count(token) != 1:
        raise ValueError("Missing listening-test binding")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as target:
        target.write(template.replace(token, json.dumps(data).replace("<", "\\u003c")))
    print(args.out.resolve())


if __name__ == "__main__":
    main()
