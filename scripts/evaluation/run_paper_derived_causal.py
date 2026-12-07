#!/usr/bin/env python3
"""Audit saved LightSem causal interventions with paper-derived diagnostics.

This CLI is intentionally post-generation.  It never opens a checkpoint,
generates a body, smooths a trajectory, applies fixture caps, or renders video.
The manifest points at saved factual/counterfactual raw arrays and provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from lightsem.eval.causal_attribution import (
    body_intervention_report,
    decoded_dmx_intervention_report,
    paired_raw_safety_gate,
    validate_provenance,
)
from lightsem.eval.training_health import _json_value


SCHEMA = "lightsem.paper_causal.manifest.v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def _array(path: Path, preferred: tuple[str, ...]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as values:
        for key in preferred:
            if key in values:
                return np.asarray(values[key]).copy()
        if len(values.files) == 1:
            return np.asarray(values[values.files[0]]).copy()
    raise ValueError(f"{path} does not contain one of {preferred}")


def _mapping(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError(f"decoded endpoint JSON must be an object: {path}")
        return {key: np.asarray(item) for key, item in value.items()}
    with np.load(path, allow_pickle=False) as values:
        return {key: np.asarray(values[key]).copy() for key in values.files}


def _audio(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as values:
        required = ("time", "onset", "beats")
        if any(key not in values for key in required):
            raise ValueError(f"audio diagnostic must contain {required}: {path}")
        return {
            "time": np.asarray(values["time"], dtype=np.float64),
            "onset": np.asarray(values["onset"], dtype=np.float64),
            "beats": np.asarray(values["beats"], dtype=np.float64),
            "beats_per_bar": int(values["beats_per_bar"]) if "beats_per_bar" in values else 4,
        }


def _validate_manifest(path: Path) -> tuple[dict[str, Any], Path]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    songs = manifest.get("songs")
    if not isinstance(songs, dict) or not songs:
        raise ValueError("manifest.songs must be a non-empty object")
    base = path.parent
    for label, row in songs.items():
        if not isinstance(row, dict) or "factual_body" not in row:
            raise ValueError(f"song {label} requires factual_body")
        if not isinstance(row.get("interventions", {}), dict):
            raise ValueError(f"song {label}.interventions must be an object")
        validate_provenance(row.get("provenance", {}), allow_missing=False)
        factual = _resolve(base, row["factual_body"])
        if not factual.is_file():
            raise FileNotFoundError(f"{label}.factual_body: {factual}")
        if row.get("audio") and not _resolve(base, row["audio"]).is_file():
            raise FileNotFoundError(f"{label}.audio: {_resolve(base, row['audio'])}")
        if row.get("factual_decoded_dmx") and not _resolve(base, row["factual_decoded_dmx"]).is_file():
            raise FileNotFoundError(f"{label}.factual_decoded_dmx: {_resolve(base, row['factual_decoded_dmx'])}")
        for arm, intervention in row.get("interventions", {}).items():
            if not isinstance(intervention, dict) or "body" not in intervention:
                raise ValueError(f"{label}/{arm} requires body")
            candidate = _resolve(base, intervention["body"])
            if not candidate.is_file():
                raise FileNotFoundError(f"{label}/{arm}.body: {candidate}")
            if intervention.get("decoded_dmx") and not _resolve(base, intervention["decoded_dmx"]).is_file():
                raise FileNotFoundError(f"{label}/{arm}.decoded_dmx: {_resolve(base, intervention['decoded_dmx'])}")
    return manifest, base


def run(manifest_path: Path) -> dict[str, Any]:
    manifest, base = _validate_manifest(manifest_path)
    fps = float(manifest.get("fps", 30.0))
    output: dict[str, Any] = {
        "schema": "lightsem.paper_causal.report.v1",
        "protocol_id": manifest.get("protocol_id"),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha(manifest_path),
        "status": "diagnostic_only",
        "papers": manifest.get("papers", []),
        "songs": {},
        "gates": manifest.get("gates", {}),
        "scope": "saved raw native body and decoded DMX; no generation, smoothing, retiming, caps, or video",
    }
    for label, row in manifest["songs"].items():
        factual_path = _resolve(base, row["factual_body"])
        factual = _array(factual_path, ("body", "world", "native_body"))
        audio_path = _resolve(base, row["audio"]) if row.get("audio") else None
        audio = _audio(audio_path)
        factual_report = {"path": str(factual_path), "sha256": sha(factual_path), "raw": None}
        song_report: dict[str, Any] = {"factual": factual_report, "interventions": {}}
        for name, intervention in row.get("interventions", {}).items():
            if not isinstance(intervention, dict) or "body" not in intervention:
                raise ValueError(f"{label}/{name} requires body")
            body_path = _resolve(base, intervention["body"])
            candidate = _array(body_path, ("body", "world", "native_body"))
            body_report = body_intervention_report(factual, candidate, fps=fps, audio=audio, seed=int(manifest.get("seed", 0)))
            body_report["safety_gate"] = paired_raw_safety_gate(
                body_report["candidate_raw"], body_report["factual_raw"],
                speed_ratio=float(manifest.get("raw_safety", {}).get("speed_ratio", 1.5)),
                acceleration_ratio=float(manifest.get("raw_safety", {}).get("acceleration_ratio", 2.0)),
                jerk_ratio=float(manifest.get("raw_safety", {}).get("jerk_ratio", 2.0)),
            )
            row_report: dict[str, Any] = {"body": body_report, "body_path": str(body_path), "body_sha256": sha(body_path)}
            dmx = intervention.get("decoded_dmx")
            factual_dmx = row.get("factual_decoded_dmx")
            if dmx and factual_dmx:
                f_path, c_path = _resolve(base, factual_dmx), _resolve(base, dmx)
                f_map, c_map = _mapping(f_path), _mapping(c_path)
                row_report["decoded_dmx"] = decoded_dmx_intervention_report(
                    f_map, c_map,
                    angle_unit=str(manifest.get("dmx", {}).get("angle_unit", "degrees")),
                    angle_ranges_deg=tuple(manifest.get("dmx", {}).get("angle_ranges_deg", [360.0, 180.0])),
                )
                row_report["decoded_dmx_paths"] = {"factual": str(f_path), "candidate": str(c_path)}
            song_report["interventions"][name] = row_report
        output["songs"][label] = song_report
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="validate paths/provenance without loading arrays")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.out}")
    manifest = json.loads(args.manifest.read_text())
    if args.dry_run:
        _validate_manifest(args.manifest.resolve())
        report = {
            "schema": "lightsem.paper_causal.report.v1",
            "protocol_id": manifest.get("protocol_id"),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha(args.manifest),
            "status": "dry_run_validated",
            "songs": sorted(manifest.get("songs", {})),
            "scope": "manifest/provenance validation only; no arrays loaded",
        }
    else:
        report = run(args.manifest.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.out.resolve()), "status": report["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
