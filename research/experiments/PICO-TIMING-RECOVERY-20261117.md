# Pico timing recovery — 2026-11-17

Question: can recording-level regions recover the timing fault without discarding transients or weakening 2% admission?
Result: same-ten human review is 10/10 OK, including corrected 01; native edge residual remains 2.20% at frame 40, and all ten windows remain excluded.
Decision: retain the partial correction and explicit refusals; corpus rebuild and training remain blocked.
Next: distinguish trail-edge measurement bias from remaining fast-segment timing error before rebuilding.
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

## Independent native checks

Whole gestures 6/15/31/51 were withheld from clip 01's recording fit. Four early
and five late anchor gestures remain. Region offsets are 865.842 and 848.295 ms;
pooled drift remains −23.2 ppm. Empirical held-out gesture p90/max errors are
2.395/2.679 ms early and 1.652/1.954 ms late. These offset cross-validation values
are conditional on detected region membership; independent native checks below
are required to guard that limitation. The broad change interval is never labelled.

A different spatial estimator reads the native trail's falling half-peak edge.
Its discrepancy from the parametric tip supplies empirical spatial-fit error;
its discrepancy from the clock prediction supplies an independent timing check.
Whole measured gestures are omitted from the clock fit. This estimator is not
physical touch ground truth: glow/sampling ambiguity remains. Speed coverage is
limited to measured motion, and insufficient evidence excludes a clip.

The retained native edge measurement at clip 01/frame 40 gives **84.413 → 9.317 pt**
lead, or **2.196%** normalized error after correction. Among three checked fast
frames (39–41), maximum error is **3.478%**. This fails the unchanged 2% bar; no
manual shift, switch to held sampling or threshold relaxation was applied.
Later withheld gesture 31's timing errors improve from 13.1–13.7 to 7.5–8.1 ms;
gesture 51 improves from 5.2–6.9 to 0.4–1.3 ms. Improving the early part did not
conceal those residual later discrepancies; they constrain admission.

Three moving windows from the same recording survive empirical admission:
starts 430, 687 and 771, with normalized path extents 0.414, 0.217 and 0.618.
These are counts/geometry checks, not replacement review clips or model scores.
No corpus was built, no recorded-corpus training or model test scoring occurred.

## Same-ten review and verification

The original codes, recording splits, frame windows and native clip bytes are
unchanged. Six corrected candidates (01/03/04/05/06/09) remain excluded: 05 exceeds
the combined position error cap; the others exceed independent speed coverage.
Four (02/07/08/10) keep clearly marked unchanged rejected diagnostics because
withholding independent gestures leaves insufficient timing-region support.
No reviewed window is admitted. Unsupported frames are masked, never silently
converted into valid no-touch training targets. Historical overlays are labelled.

The completed export `report-20261116T211808877128Z.json` was validated against the
same selection, native clip hashes and metadata hashes, then imported: **10 OK,
0 Fault, 0 Unsure**, with no comments. This includes corrected 01 and the four
unchanged rejected diagnostics. The temporary server exited normally after Export.
Browser automation was unavailable; the manifest and all native endpoints were checked.
This establishes visual approval of the displayed labels, not independent confirmation
that every label is within 2% or that the four diagnostic recordings have a supported map.
96 focused tests pass, including CPU loading, synthetic checkpoint training/resume,
complete paths/endpoints, gaps, boundary contacts, identity tampering, gradual drift,
and multiple changes. Originals and checkpoints are unchanged. Archive integrity and public-safety checks pass.

## Evidence and recommendation

Bulk evidence: `/Users/ashernoble/TrueSkate-evidence/PICO-TIMING-RECOVERY-20261117/`.
`INDEX.md` maps the scratch paths; `review-run/diagnostics.json` retains all fits,
independent measurements and exclusions. `native_validation.json` retains the fast
and later checks. The small committed `research/evidence/PICO-TIMING-RECOVERY-20261117/summary.json`
contains the decision evidence. No paid work or rig actions occurred.

Recommend retaining the visually approved corrections and checking whether the
remaining fast-segment residual comes from the trail-edge estimator or label timing
before changing admission or rebuilding. Human review is complete, but the 2%
measurement discrepancy is unresolved. Keep all current refusals and the training
hold; visual approval alone does not satisfy the full empirical success condition.
