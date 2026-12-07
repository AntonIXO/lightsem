"""Prepare full-record native conditioning for the frozen repertoire training cohort."""
import argparse
import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.native_dynamics.repertoire_field import AcousticRepertoire
from scripts.motion.train_articulation_field import load_row, model_inputs


CLASSES = ("Classic", "Folk", "Mix", "Street")


def check_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed input: {path}")


def atomic_json(path, value):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".partial", delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        tmp = Path(f.name)
    os.link(tmp, path)
    tmp.unlink()


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "prepare.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class TrainingInputs:
    def __init__(self, protocol_path, actor_manifest, scratch):
        self.protocol_hash = sha(protocol_path)
        self.opts = json.loads(protocol_path.read_text())
        self.scratch = scratch.resolve()
        for name, pin in self.opts["input_hashes"].items():
            check_hash(self.opts[name], pin)
        self.frozen = Path(self.opts["frozen"]).resolve()
        frozen = json.loads(self.frozen.read_text())
        self.rows = sorted((r for r in frozen["rows"] if r["split"] == "train"), key=lambda r: r["id"])
        if (len(self.rows) != 109 or len({r["group"] for r in self.rows}) != 109 or
                len({r["wav_sha256"] for r in self.rows}) != 109 or
                any(r["source_partition"] != "train" or r["style_label_ambiguous"] or
                    not r["include_in_style_selection"] for r in self.rows)):
            raise ValueError("Expected 109 unambiguous TRAIN composition/master bindings")
        self.teacher = json.loads(Path(self.opts["style_teacher_report"]).read_text())
        check_hash(actor_manifest, self.teacher["actor_manifest_sha256"])
        self.actor = {r["key"]: r for r in json.loads(actor_manifest.read_text())["entries"]
                      if r["domain"] == "fd" and r["partition"] == "train"}
        cfg, _ = load_config()
        if cfg["checkpoint"]["sha256"] != self.opts["parent_sha256"]:
            raise ValueError("Wrong stationary parent")
        checked_asset(cfg["checkpoint"])
        self.model, self.norms, _ = load_model(cfg, device="cpu")
        self.model.eval()
        self.pin = cfg["muq"]
        self.readout = AcousticRepertoire().eval()
        with np.load(self.opts["audio_style_readout"], allow_pickle=False) as arrays:
            self.readout.load_readout(arrays, *self.norms[1])
        self.code_hash = sha(__file__)

    def verify_ready(self, row):
        path = self.scratch / row["id"] / "READY.json"
        record = json.loads(path.read_text())
        if (record["id"] != row["id"] or record["group"] != row["group"] or
                record["protocol_sha256"] != self.protocol_hash or record["preparer_sha256"] != self.code_hash):
            raise ValueError(f"Cannot resume a different prepared run: {path}")
        check_hash(record["source_ready"], record["source_ready_sha256"])
        for key in ("condition", "target"):
            check_hash(record[key], record[key + "_sha256"])
        return record

    def validate_timeline(self, row):
        a = self.actor[row["key"]]
        if (a["group"] != row["group"] or a["wav_sha256"] != row["wav_sha256"] or
                a["timeline_sha256"] != self.teacher["source_hashes"][row["key"]][2]):
            raise ValueError(f"Actor classifier uses different recording: {row['id']}")
        path = Path(a["timeline"])
        check_hash(path, a["timeline_sha256"])
        check_hash(path.with_suffix('.json'), a["timeline_metadata_sha256"])
        m = MusicTimeline.load(path)
        mq = m.metadata["muq"]
        receipt = mq["model_receipt"]
        if (m.metadata["input_sha256"] != row["wav_sha256"] or m.metadata.get("intervention") is not None
                or mq["layer"] != self.pin["layer"] or receipt["revision"] != self.pin["revision"]
                or receipt["model_id"] != self.pin["model_id"]
                or receipt["artifacts"]["model.safetensors"]["sha256"] != self.pin["weights_sha256"]):
            raise ValueError(f"Timeline does not hold the pinned own-song MuQ: {row['id']}")
        return m.muq, a["timeline_sha256"]

    @torch.inference_mode()
    def prepare_row(self, row):
        folder = self.scratch / row["id"]
        if folder.exists():
            return self.verify_ready(row)
        source_ready = self.frozen.parent / "ready" / (row["id"] + ".json")
        data = load_row(row, self.frozen.parent)
        args, kw = model_inputs(data["audio"], self.norms)
        cond = self.model.condition(*args, **kw)[0][0].contiguous()
        target = np.ascontiguousarray(data["target"], dtype=np.float32)
        n = row["frames"]
        if cond.shape != (n, self.model.flow.conditioning_dim) or target.shape != (n, 139):
            raise ValueError(f"Native schema/clock mismatch: {row['id']}")
        if not torch.isfinite(cond).all() or not np.isfinite(target).all():
            raise ValueError(f"Nonfinite training input: {row['id']}")
        posterior = self.readout(args[0][...,92:92+1024])[0]
        raw, timeline_hash = self.validate_timeline(row)
        muq_mean, muq_std = self.norms[1]
        raw_norm = (torch.from_numpy(np.array(raw, dtype=np.float32)) - muq_mean[:1024]) / muq_std[:1024]
        raw_post = self.readout(raw_norm[None])[0]
        if not all(torch.isfinite(p).all() and abs(float(p.sum())-1) < 1e-5 for p in (posterior, raw_post)):
            raise ValueError(f"Invalid acoustic posterior: {row['id']}")
        # Publish the data and receipt together so a trainer cannot see partially written arrays.
        stage = Path(tempfile.mkdtemp(prefix=row["id"] + ".partial.", dir=self.scratch))
        record = dict(id=row["id"], group=row["group"], style=row["label"]["style1"],
                      style_index=CLASSES.index(row["label"]["style1"]),
                      frames=n, condition_width=int(cond.shape[1]), dtype="float32",
                      posterior=posterior.tolist(), raw25_posterior=raw_post.tolist(),
                      raw25_30_argmax_agrees=bool(raw_post.argmax() == posterior.argmax()),
                      protocol_sha256=self.protocol_hash, preparer_sha256=self.code_hash,
                      source_ready=str(source_ready), source_ready_sha256=data["receipt"],
                      waveform_sha256=row["wav_sha256"], timeline_sha256=timeline_hash)
        for key, array in (("condition", cond.numpy()), ("target", target)):
            tmp = stage / (key+".npy")
            np.save(tmp, array, allow_pickle=False)
            record[key] = str(folder / tmp.name)
            record[key+"_sha256"] = sha(tmp)
        atomic_json(stage / "READY.json", record)
        stage.rename(folder)
        return record

    def run(self, output, poll_s):
        available = {}
        while len(available) < len(self.rows):
            new = []
            for row in self.rows:
                if row["id"] in available:
                    continue
                if (self.frozen.parent / "ready" / (row["id"] + ".json")).exists():
                    available[row["id"]] = self.prepare_row(row)
                    new.append(row["id"])
                    if len(available) == 1 or len(available)%10 == 0:
                        print(f"{len(available)} / {len(self.rows)} verified; latest {row['id']}", flush=True)
            if len(available) != len(self.rows):
                if not poll_s:
                    raise FileNotFoundError("Waiting for remaining TRAIN stereo features")
                if not new:
                    time.sleep(poll_s)
        records = [self.verify_ready(row) for row in self.rows]
        atomic_json(output, {"schema":"lightsem.native_repertoire_training_inputs.v1",
                    "source_frozen":str(self.frozen), "source_frozen_sha256":sha(self.frozen),
                    "protocol_sha256":self.protocol_hash, "preparer_sha256":self.code_hash,
                    "parent_sha256":self.opts["parent_sha256"], "readout_sha256":self.opts["input_hashes"]["audio_style_readout"],
                    "classes":list(CLASSES), "raw25_30_argmax_agreements":sum(r["raw25_30_argmax_agrees"] for r in records),
                    "total_frames":sum(r["frames"] for r in records), "rows":records})
        print(f"Prepared {len(records)} canonical TRAIN inputs; manifest SHA256 {sha(output)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--actor-manifest", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--poll-s", type=float, default=0)
    args = parser.parse_args()
    if not args.scratch.resolve().is_relative_to(Path("/dev/shm")) or args.output.exists():
        raise ValueError("Expected a new manifest and RAM-backed scratch")
    torch.set_num_threads(2)
    with lock(args.scratch):
        TrainingInputs(args.protocol,args.actor_manifest,args.scratch).run(args.output, args.poll_s)
