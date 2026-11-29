# Lingering Pico alignment error — 2026-11-16

Question: why does clip 01 still lead the trail after complete-source recovery?
Result: the original timing fault was retained for diagnosis; the new stability detector misses its known change, while broad extrema gates reject visually good clips.
Decision: no training or corpus rebuild; source-boundary repair is visually accepted in 10, clock admission still needs repair.
Next: robust change-point detection on the exact contradictory observation sequence, without changing the one-offset label model.
Link: Model 1 training labels → expert gesture labels → Model 2's Workshop kickflip.

## Review received

Validated and imported the export `report-20261116T124941267988Z.json` from
`PICO-COMPLETE-SOURCE-FIX-20261116/review-run/review/`. The temporary server stopped.
Nine OK; only 01 Fault: “Especially in the last segment of the first gesture the ring
still leads ahead.” Clip 10, previously faulty at its starts, is now OK.
The report is retained beside this record's small measurements in research/evidence.
This is human label review, not model/test-set scoring.

## Three-agent investigation and independent checks

**Sampler/viewer:** 01 is soak-2/segment-0058, source start 559. Video bytes,
frame timestamps and all 120 ring states are exactly unchanged. The recording was
rejected; its old mapping was kept visibly marked for diagnosis. Complete-source
endpoint supervision does not draw these rings. Reconstruction matches execution
receipts within 8 µs. No new indexing, reconstruction or endpoint defect explains 01.
The parent independently confirmed state/time identity and reran the pixel profile:
at frame 40, target position 169.913 pt along the segment versus half-peak edge 85.5 pt,
a lead of 84.413 pt. Fast motion amplifies roughly 13 ms of timing mismatch.

**Timing mechanism:** existing native measurements show incompatible early and late
mapping, including a change inside straight gesture 17. Delayed continuous sampling
and held-state sampling are confounded locally. Nearest-knot evidence does not cleanly
support one held-state offset throughout the recording. Background optical flow around
1139→1140 is too small to supply an independent scene clock (median 0.013 logical pt,
p75 0.55 pt). Capture timing versus input/render sampling remains unresolved. Do not
claim a Pico oscillator fault or globally replace continuous sampling with holds.

**Admission defect:** the new midpoint detector produces no contradictory track for
the known gesture-17 example. It splits 11 observations into halves: median difference
16.703 ms, but maximum within-half range 18.818 ms because frame 1138 has an isolated
883.386 ms offset. Its `jump > noise` condition fails. The parent reproduced this.
Thus the broad >10 ms recording range gate, not the intended coherent-track detector,
currently rejects this known failure. Synthetic tests missed this real sequence.
A diagnostic median/L1 scan with at least three points per side finds a −16.71 ms
change after frame 1139, residual p90 2.31 ms; the parent independently reproduced it.

The extrema gates are also too blunt for the review evidence. Bad 01's retained-median
range stays 19.3 ms after trimming both extremes (original 20.3 ms), with strong temporal
structure. Good 05/06/10 ranges 17.0/22.6/15.6 ms collapse to 6.1/5.8/5.5 ms after that
same diagnostic trimming. Good 04's 21.8 ms uncertainty is driven by one track burst;
good 08's 10.7 ms maximum comes from one observation whose gesture median is only
1.7 ms from the global offset. These are diagnostic comparisons, not new production
thresholds or permission to discard inconvenient observations.

Nine clips are refused although nine were judged OK: eight reviewed clips disagree
with admission. This does not establish whole-recording false-positive rates. The sole
survivor, 07, is a stationary ~100 ms reset hold with exactly zero path extent, confirmed
by the parent. The reviewed set therefore has no admitted moving example.

## Recommendation

Run a bounded local follow-up (about 90 minutes, $0, no rig): regress the exact gesture-17
sequence and test a robust change-point scan, requiring at least three observations
on each side and accounting separately for isolated transients. Verify it rejects the
known sustained change while isolated fit errors do not masquerade as clock shifts.
Keep one recording offset and pooled drift; fail recordings whose coherent evidence
contradicts that model. Do not silently add per-gesture or piecewise offsets.

Replace raw global extrema as an accuracy claim only after independent native-frame
checks establish how fitted observation uncertainty transfers to clip position error.
Use the same reviewed clips and speed ranges; preserve original splits. A passing
software test or a stationary survivor is not enough to authorize a corpus rebuild.
If stable moving clips pass those checks, prepare a new review; otherwise leave them
excluded and propose a separate clock-model investigation. No production changes,
training, corpus rebuild, phone actions or spend occurred in this investigation.

Bulk evidence: `/Users/ashernoble/TrueSkate-evidence/PICO-LINGERING-ERROR-20261116/`.
`INDEX.md` maps each agent's scratch files and the parent's independent reproductions.
