# Moving-trail alignment — 2026-11-16

Question: align Pico labels to moving trail endpoints rather than touch-down appearance.
Result: operator approved all three v3 clips, each with “Zero perceptible lag”.
Decision: retain v3; preserve originals when applying it to a separate corpus candidate.
Next step: propose wider automatic relabelling; training remains held.
Link: Model 1 training labels → expert gesture labels → Model 2 kickflip loop.

The operator stopped after 15 of 30 clips intentionally. The [partial export](../evidence/PICO-MOVING-ALIGN-20261116/original-partial-review.json) records nine faults, one unsure and five OK (two OK are resets, one blank). This is feedback, not a recovery-rate benchmark. Training remains on hold.

## Implementation

`align_pico_motion.py` sequentially decodes the original recording and checks its frame count against FFprobe timestamps. On isolated single-finger movement, it fits a Gaussian-blurred, exponentially fading trail along a straight section of the original reported path. Its endpoint, unlike the brightest pixel behind it, supplies a clock observation. Ambiguous/curved sections and poor fits cannot become anchors. Curved paths, holds, two-finger contacts and lifts remain unchanged in output.

Each gesture contributes equally to a robust recording offset; at least eight gestures must agree. Pooled drift stays −23.2 ppm. Exact frame PTS select the last original report, without the onset fitter's half-frame allowance. Nanosecond comparison prevents floating-point equality from choosing the previous report. This is an exploratory visual model, not a claim of exact game input latency.

| Original review code | Recording | Advance | Gestures | Fit residual p90 |
|---|---|---:|---:|---:|
| 05 | soak-2/segment-0037 | 13.3 ms | 10 | 6.0 ms |
| 07 | soak-2/segment-0064 | 11.8 ms | 10 | 1.8 ms |
| 10 | soak-3/segment-0011 | 9.6 ms | 11 | 5.4 ms |

Residuals measure agreement among fitted gestures, not independent endpoint accuracy. The first brightest-point prototype failed the agreement check and emitted no labels. Sequential OpenCV and FFmpeg frames agreed on inspection; OpenCV frame-number seeking returned a different frame, so no seeking is used in the fitter.

`pico_realign_review.py` preserves original video bytes and frame windows, checks source/timestamps/fit success, and creates review-only material. New review selections include label metadata in their identity, preventing old verdicts or browser state from attaching to changed labels. Existing exported selections remain readable.

## Validation and use

29 targeted tests cover synthetic fading trails at different speeds, insufficient/conflicting fits, exact report boundaries, drift, duplicate reports, both fingers/lifts, clip-source mismatch, unchanged source video, review identity and export/server shutdown. No phone actions, fresh collection, training or corpus changes.

```sh
PYTHONPATH=src <main-venv-python> scripts/ops/align_pico_motion.py <segment.json> --out <new-fit-folder> --drift-ppm -23.2
PYTHONPATH=src <main-venv-python> scripts/model1/pico_realign_review.py --source-clip <old-run-folder> --alignment <new-fit-folder> --out <new-review-root>
```

Evidence: `~/TrueSkate-evidence/PICO-MOVING-ALIGN-20261116/INDEX.md` maps sources, failed prototype, isolated successful fits and `review-v2`. New codes 01/02/03 correspond to old 05/07/10. Recommendation: approve or reject these corrected clips before using the candidate for further labels; if disagreement remains concentrated at bends, inspect those frames rather than warping segments to force agreement.

## Follow-up: v2 rejected; continuous-path output (v3)

The [exported review](../evidence/PICO-MOVING-ALIGN-20261116/endpoint-v2-review.json) faults all three: repeated ring positions in clip 1, fast final segment escaping the ring in clip 2, and lag throughout clip 3. The temporary server stopped after export. Tests and low fitting residuals did not establish visual quality.

The fitter interpolated reports but output selected the last report. That mismatch adds up to a report interval of delay and can duplicate positions across native frames. In the reviewed windows, seven moving pairs repeated in clip 1; continuous sampling changes points by up to 63.2/41.2/67.3 logical screen points in clips 1/2/3. These are changes, not measured accuracy improvements.

V3 keeps the fitted offsets and interpolates position between adjacent down reports of the same finger. Contact remains discrete: no interpolation through a lift, across gestures or before onset; identical positions remain holds. There is no extrapolation past the last report. This matches the path used by the fitter, without changing segment timing or endpoints.

Inspected eight consecutive frames around fast movement in each clip, using sequential decode and red v2/green v3 overlays. Stepping is removed but residual visual mismatch remains in places; v3 is still a candidate. Diagnostic strips and fits are under `PICO-MOVING-ALIGN-20261116`, `review-v3` holds the same original videos. Recommendation: judge v3's remaining lag, particularly clip 1's last gesture; do not promote the corpus based on synthetic tests or smoothness alone.

## Operator result: v3 approved

The [v3 export](../evidence/PICO-MOVING-ALIGN-20261116/continuous-v3-review.json) marks all three clips OK, each with “Zero perceptible lag”. The temporary reviewer stopped. This supersedes the pending review status above, not the rejected v2 findings.

There were no manual coordinate or timestamp edits. The method deterministically fits one offset per recording from visible trail endpoints, retaining pooled drift, then samples the same continuous path at each video timestamp. The human work was designing/debugging the method, inspecting frames and judging the results. The same inputs and implementation produce the same result, subject to numerical-library/platform precision. Whole-corpus processing and training have not run. Recommendation: apply unchanged fitting/sampling to a separate corpus candidate, retaining failures rather than forcing fits.
