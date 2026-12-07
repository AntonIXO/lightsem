# Temporal Integrity, 2026-12-03

This is a diagnostic pilot on the three sealed complete-song runs of
`song-only-dfg-raw-jerk` (Shpongle, AURORA — Cure For Me, Mr Little Jeans — Good
Mistake). Source root `runs/20261203_song_only_dfg_refine_v1`. No RNG at
inference, D4/D6 off, SSL off, mapper 01 distributed gain, original P2-based
color and LUFS dimmer, simulated 8 beams + 5 lasers + 50 bulbs. The fixed-C
control is the matched native 30 Hz raw-safety reference already saved by
each run. Compare its angular channel through the same map with caps off.

## Frozen measurements

- Authenticate the entire WAV and timeline, sealed native body, reference,
  planner, patch and universes. Enforce the sealed matched raw gate before
  using downstream streams. Independently recompute raw activity, sample and
  output diversity. Use the saved latent to characterize collapse separately.
- Audio timestamps come from positive broadband RMS-difference peaks at
  30 Hz, Beat This beats/downbeats, and internal All-In-One section starts.
  These are detector-defined references. Use windows ±125, ±100, ±150, and
  ±1000 ms, respectively. Section labels do not establish drops, entries,
  anticipation, sustained targets, or human phrase boundaries.
- Motion accent = peak of pelvis-relative joint RMS speed or RMS motor
  pan/tilt speed. Use derivative midpoints, a 180-ms minimum peak separation
  and prominence of 0.25 × (P90−P10), on the analysis interval. Assess native
  body at 30 Hz, resampled body at 40 Hz, requested motor angles reconstructed
  from saved targets, and decoded 16-bit pan/tilt on the original 40 Hz clock.
  Measure RGB and dimmer rate separately. The section-scale proxy is speed
  or color/dimmer change in the mean across 1.5-s windows on either side of
  a timestamp, using amplitude magnitude, 4-s separation and 0.25 prominence.
- Common interior is [2 s, final 40 Hz timestamp − 2 s). Pair events
  one-to-one, maximizing count first and minimizing total absolute error
  second. Report counts, precision/recall/F1, median signed and mean absolute
  lag, p90 absolute lag, and mean error of intervals between consecutive
  paired reference events. No numeric lag if nothing matches. For each
  music event retain direct matches plus the chain through successive seams.
  For motion peaks the seam tolerances are 75, 125 and 25 ms. Section proxy
  seams use ±1 s. Positive lag means the downstream event was later.
- Null for microtiming is a circular phase shift of event timestamps within
  each All-In-One section (clip sections to the analysis interior, cover any
  gaps). Section novelty uses a whole-interior circular shift. Use the same
  24 evenly spaced fractions in [0.07, 0.93] for every stream. Report median
  and 95th percentile null F1. Beat-trigger is a timestamps-only control.
  Fixture synchrony is the matched-fixture fraction and p90 interfixture
  timestamp span for events with at least two participating motors.
- Confirm the matcher recovers a known 125-ms lag even with missing/extra
  observations and retains one-to-one assignment. Verify every emitted
  motor sample against same-frame intent rounded to 16 bits, including
  representable-range clips. Replay actual DMX at the original fixture
  count and use full-clock frozen-body and 16/10/100 fixture controls.
  For density-sensitive motion peaks compare angular F1 using a 75-ms
  window and record event counts. Fixture count tests preserve the body
  timing while changing the layout.
- If CPU replay matches the sealed body within 0.1 mm max per coordinate,
  run a local audio-feature delay test on every song. Delay all 1,281 input
  channels by 500 ms in windows [30,42), [90,102), [150,162) with 4-s
  cosine tapers just outside each window. Compare body and angular onset
  F1 against the original and +500-ms labels in the 12-s cores, excluding
  500 ms on either side of the cores. Save raw intervention bodies and
  latents, verify the existing matched C raw gate, then map only passing
  intervention bodies. This tests a local change in the model's feature
  clock. The waveform and instrument-level content are not edited.

## Predictions and interpretation

Primary prediction: mean decoded motor F1 against onset proxies exceeds
the mean section-preserving null median by at least 0.05 (absolute), with
positive margins in at least two of three songs and observed F1 above
the null 95th percentile in at least two of three songs. This scale is
a practical threshold. The pilot has no estimated statistical power.

Engineering prediction: same-frame quantization explains 100% of decoded
motor samples. Require at least 95% intent/decoded peak retention in a
25-ms collar, median signed lag of zero, and zero movement from frozen
body motors. Count invariance screen requires F1 ≥ 0.80 at 75 ms.

For the local feature-delay screen, the mean angular onset F1 advantage
for delayed over original labels should increase by at least 0.05 versus
the identical label contrast on sham replay. Report all three song-level
effects. This is diagnostic, with a different intervention from moving a
single waveform event. All gates are per scope with no promotion,
training, authored lighting semantic targets, or human evaluation.
