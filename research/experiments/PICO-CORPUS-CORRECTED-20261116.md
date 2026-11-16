# Corrected Pico training corpus — 2026-11-16

Question: fix the alignment audit failures and rebuild existing recordings without changing originals.
Result: 143 of 300 recordings yield 4,212 clips in a verified version-2 bundle; 157 refused.
Decision: this bundle is ready for a new Model 1 run; original labels and checkpoints remain unchanged.
Next step: train a new validation-selected Model 1, then check its expert labels; no paid training started here.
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

Recommendation: use this separate bundle for the next Model 1 run, selecting on
validation. Keep originals and existing checkpoints; do not resume an old bundle's
checkpoint as though its labels were unchanged. Then check expert kickflip labels
and replay before expanding collection. Paid work remains a separate action.
