# Drum entrance after a quiet section

Use complete sealed RNG-free DFG runs for Shpongle and Cure For Me. Select
one review event per song from the authenticated frozen HTDemucs drum
observations, before inspecting motion or light around it. Find positive
RMS-difference peaks with 4 native frame minimum spacing and P75 prominence.
Keep candidates within 150 ms of an internal All-In-One chorus start, after
at least six tenths of a second of low drum activity (P80 of the 18 samples
from -700 to -100 ms at most the song's P55). Require mean RMS in 0–500 ms at
least the song's P70 and a post/pre contrast of at least 8 after adding
0.003 to the pre RMS. Select by post/pre contrast and the earlier time on a tie.

The only intended edit is to the per-fixture dimmer allocation. Keep each
song's original body, P2-derived RGB, laser/bulb channels, pan/tilt and total
integer beam dimmer per frame. Use four innermost of the eight beams as a
symmetric group, moving available integer dimmer ticks from the outer four to
that group. Weight the transfer by the separated drum RMS above its quiet
level, scaled by the mean RMS of its first 500 ms, multiplied by a linear
release over 600 ms. Apply only at or after the selected onset. Bounded by
available dimmer ticks and the receiving channels' headroom. There is no
permanent change to the default renderer or to learned weights.

Observation controls use a fresh CPU separation of a local excerpt from the
original waveform through the pinned HTDemucs. First compare its extracted
drum onset to the cached observation. Delay the estimated drum waveform by
500 ms and mute it on that excerpt; recompute physical observations from
each stem waveform. Keep the structural search region, original body and
baseline dimmer fixed. This is a causal test of the added lighting branch;
it does not rerun music-conditioned body inference on edited mixtures.
Deliver the unmodified track audio in both demonstration panels.

Gates per song: matched raw body passes; pixels show both own-song bodies in
an identical camera; all RGB, motion, laser and bulb DMX and integer beam
sum are identical; no pre-onset dimmer change; first quantized effect within
one 40 Hz tick; centre group's largest increase at least 0.12 in normalized
mean dimmer; removing the drum waveform yields no cue; the delayed drum entry's
first effect is 500 ± 50 ms later on the emission clock. Actual pixel
diagnostics cover a pre-onset frame, the first visible frame, maximum centre
dimmer delta and the post-cue region. Outside the allocated cue both panels
must render identical source pixels. Review clip on the original clock from
roughly 4 s before to 7 s after the event.
