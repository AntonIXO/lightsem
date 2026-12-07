# Local feature-delay control

Use the 500-ms intervention and acceptance criteria in PROTOCOL.md. Sham
and intervention use the same CPU backend and frozen weights. Score both
against both label sets. Also compare delayed output peaks to sham output
peaks and the same sham peaks shifted by 500 ms. This secondary measure
tests whether the clock perturbation travels through the generator and
mapper even when audio-to-motion alignment is weak. Use the same onset
collar and core windows for all four comparisons. Retain the unchanged
feature rows outside the tapers.
