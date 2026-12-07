# Paper-derived causal audit

This protocol is a measurement layer for the frozen LightSem pipeline. It
does not generate bodies, alter checkpoints, smooth trajectories, apply
fixture caps, retime data, or render video.

The reusable post-generation checker is:

```bash
bash run.sh scripts/evaluation/run_paper_derived_causal.py \
  --manifest /path/to/paper_causal_manifest.json \
  --out /mnt/lightsem-data/experiments/lightsem/<new-root>/REPORT.json
```

The manifest must use `lightsem.paper_causal.manifest.v1` and provide, for
each own-song arm, an authenticated factual raw body, every counterfactual raw
body, optional decoded endpoint arrays, and all required provenance fields:
waveform, feature, checkpoint, seed, mapper, and renderer hashes.

The checker reports support-matched intervention effects, raw motion safety,
phrase/structure changes when audio arrays are supplied, and decoded pan/tilt,
RGB, luma, brightness, event, and duplicate-stream endpoints. FANS/PNS,
Jacobian, CMI, CKA, and attention routing remain screening diagnostics; a
causal claim requires the matched saved forward intervention and the raw
safety gate.

The native fixed-C runner now accepts new explicit arms such as
`local_base92_rhythm_phase`, `local_base92_event`,
`local_base92_timbre_chroma`, `local_muq`, `mean_muq`,
`local_extra_events`, and `local_extra_style_history`. They are opt-in and do
not change the historical default arms.

`PROTOCOL.json` is the frozen protocol identity. `PAPERS.json` contains the
verified arXiv metadata and the claim boundary for each paper. New waveform,
feature, checkpoint, code, seed, or threshold hashes require a new artifact
root and protocol identity.
