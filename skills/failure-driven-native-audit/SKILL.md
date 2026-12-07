---
name: failure-driven-native-audit
description: Run LightSem native causal audits and diagnostic demos to completion while preserving waveform provenance, raw-body safety, endpoint separation, and failure artifacts.
metadata:
  short-description: Finish native causal audits without hiding failure modes
---

# Failure-driven native audit

Use this skill for a paper-derived causal audit, native-C comparison, hidden
state interchange, LightLayers collapse diagnosis, mapper/DMX verification, or
a diagnostic demo. The output is an evidence-backed decision and a canonical
receipt, not a visually active video made from a different computation.

## Required order

1. Resolve the exact user-supplied audio paths. Preserve the original source
   hash and, when decoding m4a to WAV, record the decoded hash and command.
   Never silently substitute a historical hash-bound file.
2. Create a new artifact root. Preserve every failed attempt in a separate
   retry root; never overwrite partial extraction, context, body, or report
   artifacts.
3. Extract fresh pinned MuQ/Base92/timeline features for both Shpongle and
   AURORA — Cure For Me. Extract hash-bound stereo context with unique manifest
   row IDs. A combined context manifest with duplicate `id="input"` silently
   drops one song and is invalid.
4. Audit saved raw 30-Hz bodies before mapper, interpolation, DMX, or video.
   Require finite values, exact repeats, representation/sample diversity,
   inactivity, raw speed/acceleration/jerk ratios, and source sensitivity.
5. Run actual forward interventions. Jacobian, CKA, CMI and PNS are screens;
   they do not replace a matched forward intervention.
6. Map only raw-safe bodies. Keep body, decoded angular pan/tilt, RGB, luma,
   brightness, events, saturation and exact duplicate streams separate.
7. Render a demo only from the saved own-song body and saved mapper/DMX output.
   Use both songs, choose a measured bright representative window, and label
   the result diagnostic-only when qualification is incomplete.

## Hidden-state interchange

For planner or fusion attribution, swap the saved hidden conditioning state
before the native flow while keeping target fine audio, target stereo context,
checkpoint, seed/noise and clock fixed. Always include:

- factual target state;
- donor state;
- circular/time-shift donor state;
- fixed-seed random-location state.

Report target `Cause`, off-target `Isolate`, raw safety ratios and exact input
hashes. A large donor delta that is matched by random-location delta is global
state sensitivity, not a localized circuit claim.

## Collapse diagnosis

Separate these mechanisms:

- latent/context collapse: effective rank, temporal variance and pairwise
  geometry are unhealthy;
- output-head collapse: context is diverse but logits, cues, palette IDs or
  fixture streams are nearly constant;
- inactivity: few events or low dimmer activity;
- saturation: channels stuck at numeric limits;
- duplicate outputs: exact stream equality;
- intentional fixed controls: for example fixed-body pan/tilt during a color
  intervention.

For LightLayers, inspect chromatic-logit distribution, cue count, palette-ID
occupancy, context rank/variance, RGB/luma/brightness and decoded angular DMX.
If zeroing a group increases cues, that is evidence of a head/calibration or
feature-distribution interaction; it is not proof that the group is musical.

## Operational failure lessons

- The default Torch environment may lack `muq`; use the configured
  `night-access` environment through `TORCH_ENV` and `run_torch.sh`, never
  system pip.
- Full arm matrices are too slow on CPU. Add/use an explicit CUDA device path;
  set `CUBLAS_WORKSPACE_CONFIG` before importing PyTorch when deterministic
  CUDA attention is enabled. Use CPU only when GPU is busy or unavailable.
- Active `cached_tracks` can reuse stale loudness/color assets when a new file
  happens to share an old audio hash. For a fresh waveform, use an
  artifact-local config with cached tracks disabled and bind every new asset.
- `DanceResult.load` requires body sidecars (`body.json` and its hash), not
  only `body.npz`.
- Native LightLayers input is 94-D: causal 92-D bus plus two BeatThis rhythm
  channels. If the model requires a four-frame block, use only an explicit
  endpoint hold and record the padding.
- Combined group reports must have unique song IDs and a two-song root before
  decoded-DMX aggregation.
- A raw-only health report can correctly be `unqualified` because streams are
  intentionally absent. Do not call that a body failure; report which gates
  were measured and which were not.
- Do not train a new DiscoForcing-style architecture merely because a paper
  suggests it. First run rhythm/phase interventions and hidden-state controls.
  When the user explicitly requests the applicable-method suite and the
  mechanism has been diagnosed, a one-seed pilot is allowed only after the
  raw-safety, phrase and provenance gates are preregistered; keep it
  diagnostic until own-song phrase evidence passes.

## Demo and receipt rules

Select bright windows from measured LUFS/dimmer/beam activity, not from visual
guessing. Preserve own-song audio, body, mapper, P2, loudness and DMX hashes in
the demo receipt. Do not add oscillators, reused bodies, soundtrack swaps,
posthoc smoothing, retiming or fixture caps. Keep all failed raw bodies and
failed environment attempts in the artifact root.

Validate this skill with `quick_validate.py` after edits. Update the project
`AGENTS.md` when a new failure lesson changes the default operating procedure.

## Applicable-method campaign contract

When the user requests training and checking every cited method, create a
campaign manifest before GPU work. Include one row per paper/method with:

- `method_id`, paper id, LightSem adaptation, trainable/diagnostic/deferred
  class, dataset and split, seed, checkpoint/implementation hashes;
- the primary prediction, raw-safety gate, phrase/structure gate, endpoint
  gate, resource cap and stop condition;
- output receipt path and a final status of `qualified_improvement`,
  `regression`, `diagnostic_only`, `unqualified`, `not_applicable` or
  `blocked_missing_contract`.

Train every method that has a defensible LightSem adaptation and a valid data
contract in one serialized seed. Do not call a diagnostic metric a trained
method. For papers whose method is attribution, interchange, or evaluation,
run the corresponding forward/metric protocol instead of inventing a model.
For a paper such as Motive, require a training-window manifest and gradient
aggregation path; otherwise record the exact missing contract and stop that
row.

Before final delivery, provide a per-method summary and a separate list of
decisions the agent cannot make safely (for example promotion, default change,
or an architecture choice with conflicting gates). Present those options to
the user before claiming the campaign is complete.
