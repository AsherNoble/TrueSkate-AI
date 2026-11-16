# Pico timing recovery — 2026-11-17

Question: can recording-level regions recover the timing fault without discarding transients or weakening 2% admission?
Result: the exact gesture-17 regression detects the change after frame 1139; native checks are in progress.
Decision: corpus rebuild and training remain blocked pending independent checks and human review.
Next: measure clip 01's fast segment and later gestures; reopen the same ten native clips.
Link: Model 1 labels → expert gesture labels → Model 2's Workshop kickflip.

## Implementation

The median/L1 scan checks eligible boundaries with at least three observations per side.
A change must exceed 10 ms, three times within-region MAD, and reduce median absolute
residual by 40%. Isolated transients stay in diagnostics. One or two regions retain
pooled drift; two require four independent anchor gestures per region and at least
40% improvement in leave-one-gesture-out prediction. Multiple supported changes refuse.
Each region reports empirical gesture and observation counts, held-out median-offset
p90/max errors, and held-out observation errors separately. These are not guarantees.
The boundary is an interval between observations, not an invented exact change time.

Bundle v4 retains ordered source board-time knots, source contacts, mapped paths/events,
region mappings, excluded contacts/intervals and frame-validity masks. Loaders recompute
derived arrays, reject incompatible formats, and bind all bytes to upload/resume identity.
No interpolation crosses the timing discontinuity; support ends at the anchors. Clips
crossing unsupported frames or contacts are excluded. Original labels and checkpoints
remain available for inspection, and recording-level split assignment is unchanged.

Admission adds speed-scaled region prediction error to independent spatial-fit error.
Native edge measurements withhold whole gestures from fitting; absent evidence excludes
clips, including motion faster than measured coverage. The 2% position cap is unchanged.
The standard aligner accepts an optional independent-edge file tied to the source video;
without it, timing candidates can be inspected but cannot supply admitted training clips.

## Verification in progress

74 focused checks passed before the final evidence-identity integration, including the
real transient, two-region recovery, insufficient/multiple changes, gaps, crossing
contacts, source endpoints, finite states, CPU loading and synthetic checkpoint resume.
No rig actions, spending, recorded-corpus training or model test scoring.
