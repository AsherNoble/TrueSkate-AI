# Corrected Pico training corpus — 2026-11-16

Question: fix the alignment audit failures and rebuild existing recordings without changing originals.
Result: 143 of 300 recordings yield 4,212 clips in a verified version-2 bundle; 157 refused.
Decision: format/integrity verified, but research confirms timing, source-boundary and decoder defects; not ready for training.
Next step: fix source-to-decoder recovery and recording stability; see PICO-LABEL-CAUSE-20261116.
Link: Model 1 training labels → expert gesture labels → Model 2's Workshop kickflip.

## Scope and provenance

Copied soaks 1–5 from `training-server`'s `PICO-WIFI-RECORDING-20261112` evidence
into a separate local evidence folder. These are the existing XR2/Workshop collections,
not fresh phone observations. Collection and rig services were not changed.

All 1,038 inventoried files match read-only rig SHA-256/length checks: 25,409,848,792
bytes across 423 collection attempts. Of these, 123 had already failed collection;
their original reasons remain in `completion.json`. Only the 300 passing recordings
entered relabelling. Processing used at most four local workers. No cloud upload,
paid training, corpus training or research-test scoring ran; synthetic CPU regression
fixtures exercise training/checkpoint compatibility.

## Correction and admission

- Reconstruct all 60 Hz knots from saved parameters, schedule length and origin, using
  the receiver's existing 2 ms conversion. Require the exact receipt state-change
  sequence, complete distinct contacts and execution differences ≤500 µs. All 300
  reconstruct; maximum difference is **9 µs**. This checks board execution evidence,
  not physical touch accuracy. Future collector files also save versioned knots.
- Fitting and frame sampling share that trajectory, including unchanged hold knots.
  Actual source contact intervals stay separate. Interpolation never bridges a lift.
- One offset per recording; shared drift stays **−23.2 ppm**. Only straight sections
  with three-knot speed variation ≤10% can anchor. Tracks need three observations
  spanning two video intervals, endpoint progression within 20% of elapsed time and
  within-track residual p90 ≤15 ms. At least eight gestures, 80% of eligible tracks,
  all three recording thirds, the 25 ms outlier band and 15 ms between-gesture p90
  are required. Short detections are reported but cannot qualify as tracks.
- Admission checks source intervals, excluding hidden second-finger contacts and
  unsampled first-finger events. Labels enforce normalized finite states, ordered
  timestamps, complete contacts and exact decoded frame counts. Applicable menu,
  trace-mismatch and contamination markers exclude sources/bundles.
- The normal labelling, bundling, expansion, loading, upload and resume paths require
  corrected provenance and content identity. Historical labels remain inspectable;
  they cannot silently enter a corrected run. Review export uses the same contact
  admission, coordinates and unrounded native-frame times, and remains review-only.

Accepted between-gesture residual p90: median **5.43 ms**, 90th percentile **13.18 ms**,
maximum **14.77 ms**. Diagnostics retain 23,222 observations and identify 2,901 rejected
observations, including tracks that cannot qualify. These are fitting residuals,
not an independent visual-accuracy measurement.

## Bundle

Local evidence: `/Users/ashernoble/TrueSkate-evidence/PICO-CORPUS-CORRECTED-20261116/`.
`INDEX.md` maps original sources, per-recording diagnostics, labels and the bundle.

- `bundle/`: compressed frames, corrected labels and `bundle.json`, about 4 GB.
- Format: bundle version 2; 120 native-time frames per clip, resized to **64×144**
  as in the existing Pico builder; two-finger source states, single-finger targets.
- Identity binds actual label/frame contents, source identity, trajectory version,
  sampler version and alignment method. Every stage validates it. Recording split
  assignments retain the existing name-based rule; duplicate recordings/sources refuse.

Verified identity:

```text
e5e8e594b1bbddac48e9e840fbef3f5fe3d22d741c2d94849bc411db74300c0e
```

| Split | Recordings | Clips | Gesture occurrences |
|---|---:|---:|---:|
| Train | 103 | 3,003 | 6,930 |
| Validation | 25 | 761 | 1,771 |
| Test | 15 | 448 | 1,040 |
| Total | 143 | 4,212 | 9,741 |

Overlapping clips repeat gestures within their recording's split. Source contacts
in the bundled recordings: 10,935 straight-family contacts (including second fingers)
and 143 reset contacts. The old generator's “straight” family includes 1–3 joined
straight segments. No new diverse-family collection occurred.

Training occurrences are 9,456 straight-family gestures and 285 resets. By split:
train 6,725/205, validation 1,721/50, test 1,010/30 (straight/reset).
Resets are explicitly counted, not presented as trick gestures.

## Refusals and bounded inspection

| Relabelling refusal | Recordings |
|---|---:|
| Too few agreeing moving gestures | 117 |
| Between-gesture p90 above 15 ms | 20 |
| Missing recording-third coverage | 10 |
| Fewer than 80% of eligible tracks retained | 7 |
| Existing onset initialization fails | 3 |

Inspected the first example of each category, capped at five recordings and under
one hour: soak-1/0004 and 0006; soak-2/0023 and 0050; soak-3/0017. Diagnostics and
native-frame samples did not demonstrate another defect requiring salvage. All five
remain excluded; `INDEX.md` records their reasons.

The three previously approved visual clips were rebuilt first. Their source hashes
match this copy, all changes reconstruct within 8 µs, but only 6/6/4 tracks survive;
the new eight-track rule refuses them. Their original visual approvals remain intact.
`reviewed-rechecks/` retains the final-admission diagnostics. No replacement labels
or new viewer were emitted for failed fits. The approved clips do not establish
whole-corpus visual accuracy.

## Verification and recommendation

**346 Pico tests pass**: production compression/hold reconstruction, curves, pauses,
overlapping fingers, short taps, lifts, duplicate timestamps, missing receipts,
video gaps, static scenery, contradictory clocks, speed changes, contact admission,
review/training coordinate agreement, decoded counts, content tampering, legacy
upload rejection and checkpoint identity. All source hashes match. CPU loading of
train and validation yields `[120, 3, 144, 64]` frames and `[120, 2]` position targets;
no model evaluated the research test partition. Archive/public-safety checks pass.

## Operator review follow-up

Random within split: four train, three validation, three test clips. The operator
marked eight OK and two Fault; this small stratified review is not an overall
accuracy estimate. [Export](../evidence/PICO-CORPUS-CORRECTED-20261116/random10-report.json),
[selection](../evidence/PICO-CORPUS-CORRECTED-20261116/random10-selection.json) and
[draw](../evidence/PICO-CORPUS-CORRECTED-20261116/random10-draw.json) retain the evidence.

- **01**, soak-2/segment-0058, start 559: operator sees the trace lagging well behind
  the ring on fast motion, especially gesture 1's final segment.
- **10**, soak-5/segment-0092, start 2845: operator sees a spatial mismatch in
  frames 34–36 and 90–96; timing appears accurate in the review; subsequent diagnosis is linked below.

Export was validated/imported and the temporary server stopped. Bundle bytes and
identity remain unchanged. The earlier readiness result establishes engineering
compatibility, not visual approval. Recommendation: inspect these exact native
frames before training; do not adjust clocks or paths from the comments alone.

Research follow-up: [PICO-LABEL-CAUSE-20261116](PICO-LABEL-CAUSE-20261116.md) confirms
recording-internal timing changes, lost source gesture boundaries and decoder-capacity
failures. Current `completion.json` now marks readiness false; the earlier engineering
report is retained as `completion-format-check.json`. The bundle itself is unchanged.
