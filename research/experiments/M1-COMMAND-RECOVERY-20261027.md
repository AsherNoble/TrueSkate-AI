# Model 1 command recovery — 2026-10-27

Question: can short WDA commands be learned reliably, then recovered within 2%?
Result: endpoint Model 1 on 2,600 equal-park clips: validation 2% pass 2.1% → 20.5%, test 23.9%; adopted.
Decision: new teacher replaces MVP epoch 46; the 1% self-fit rule, not path error, now caps the pass rate.
Next: choose the fit threshold on validation, paired replay, then Model 2 relabel with the $7 reserve.
Link: expert video → Model 1 command labels → existing Model 2 → executor → landed trick.

## Approved limits

Explore. Model 1 $18 ($1.50 benchmark, $15 main, $1.50 overhead); Model 2 reserved $7.
Eight active hours per phone, concurrent where practical. Finite batches, no autonomous
collection. Training: 60 epochs, seed 0, effective batch 4, AdamW 3e-4/weight decay .01.
New corpus equal across Inbound, Newark 2016, Super Crown 2015, LosAngeles 2015 and Macba;
whole sessions assigned 70/15/15 before capture; command duplicates cannot cross splits.
The historical long-only quotas and qualification rounds do not apply.

## Direct-route diagnostic

Each phone completed 200 diagnostic commands (20 patterns × 10), plus 20 instrumented
W3C references bracketing blocks. Every direct request held one gesture. Logger source
matches the retained physical helper exactly. No healthy WDA was rebuilt or restarted.
XR1 reports revision `ae50404aac12d9f8c41f6c3fa8776e97975eaef5`; XR2 honestly reports
`unversioned`. Ordinary/coalesced events, native sample time, callback time, cancellation,
overflow and sparse stationary holds remain separate.

| Core command | XR1 worst repeat deviation | XR2 worst repeat deviation | Duration distortion, median |
|---|---:|---:|---:|
| 75 ms pop | 0.247% | 0.361% | ~0 ms on both |
| 60+40 ms flick | 0.220% | 0.253% | +8.33 ms on both |

All ten repetitions of each core command reached every required sampled corner/endpoint
exactly in logical coordinates. These are helper observations, not True Skate ground truth.
Repeat deviations interpolate native samples on common elapsed time; no duration warp.
Stationary holds can legitimately have only begin/end touch samples; they are reported
as sparse, not silently rejected. Sub-contract commands remain diagnostic-only.

XR2's wall-clock epoch base shifted ~359 ms across the cohort, mostly in the first block.
The original epoch-based binding refused it. Its native sample timestamps stayed within
13–26 ms of instrumented monotonic submission. Binding now uses both reference requests'
monotonic request windows, and checks each reference's native begin against its iOS
submission/completion window. The same 50 ms tolerance remains. Original logs/receipts
are retained; direct submission timestamps remain explicitly unavailable.

## Inbound video and operator review

One isolated minute per phone, all 20 commands sent, no missing execution events.
Native full-decode counts: XR1 3,530 at 59.87 Hz; XR2 3,505 at 59.94 Hz.
Independent middle marker errors: −5.0 ms / −3.6 ms; both accepted unchanged checks.
Eight native-frame review clips use the existing curved/trick UI. Export stopped
its temporary server. Operator: 6 OK, 2 Fault, both XR2 trails short of commanded ends.
Raw verdicts: [game review](../evidence/M1-COMMAND-RECOVERY-20261027/game-review.json).
Short visible trails do not replace command endpoints. No compensation law introduced.
All diagnostic/pilot footage is excluded from training.

## Compute benchmark

One L4, four CPU cores, 64 GiB; 32 existing training and eight validation clips.
No test labels loaded. Batch 4 fits, peak allocated GPU memory 18,106,523,648 bytes.
Load: 1.167 s/clip; train: 0.211 s/clip; validation decoding: 0.089 s/clip;
optimizer/model checkpoint: 0.016 s. Host frames budgeted at 13,934,592 bytes/clip.
Forecast includes loading, 60 checkpoint/validation cycles, baseline validation,
selected new-test evaluation and 20% headroom. At unconstrained collection throughput,
2,600 clips forecast $14.33 and 30.8 GB host frames. Pilot admits 56/56 XR1 and 61/61 XR2 clips. Three recorded minutes per phone take
304.4 s including capture retrieval. A checksum-verified 71.9 MB rig→laptop transfer
takes 14.6 s. With thirteen usable clips retained per session, 2,600 clips fit the
remaining phone allowance; setup/outcome/recovery buffers are retained. Session
assignments were written before bulk capture (200 sessions, thirteen clips each).
Published prices checked 2026-10-27: https://modal.com/pricing .
Benchmark reservations: $0.374832 compute + $0.50 startup/overhead; final billing not
reconciled. Initial local decorator failure dispatched no cloud work and cost zero.
Main training has not started; $7 Model 2 reserve untouched.
Rerun with the training engine's deterministic settings: train 0.233 s/clip, validation
0.096 s/clip, load 0.098 s/clip. 2,600 clips still fit ($14.07 with headroom); host RAM,
not cost, is the binding limit. Reservation $0.374832 + $0.10 startup.

Inbound batch p0-004: XR1's second minute (p0-d0-train-07) failed at recorder stop
("Unable to locate XCTest screen recording"). Root tunnel was running; one stale
attachment was removed with the documented `--delete xr1` cleanup (re-list: zero;
`/wda/video` null). No original exists; the session takes a fresh minute. Because
`tailscale ssh` exits 0 on remote failure, the coordinator went on to admission and
crashed on the missing original. It now records such minutes as failed admissions,
resumes a crashed batch without re-admitting, and continues only after a written diagnosis.
Laptop admission then slowed to 10–30 min per four-clip encode group. Cause: `select`
kept every split branch open to the last source frame and FFmpeg 9 stalled (6 min 16 s
wall, 19% CPU). `trim` closes each branch after its window: 22 s, byte-identical clips.
A further ~78 min was lost to laptop sleep; long local jobs now run under `caffeinate`.
Inbound and Newark each completed 40/40 sessions (520 quota clips; surplus retained
separately) and are staged on Modal. Twice (p1-001, p2-005) XR2's pre-start attachment
listing failed ("no start attempted"); tunnel registry and a manual dry-run were healthy,
and the next batch recorded normally. Those sessions moved to a later batch.
Budget change (user, 2026-10-28): main-run cap raised from $15 to $20 (runtime cap
48,000 s), Model 1 total $23; $7 Model 2 reserve unchanged. Forecast is still ~$12;
the headroom only prevents a slow or resumed run from pausing. Recipe stays 60 epochs.

Collection complete 2026-10-28: all five parks 40/40 sessions; manifest
`56c7552c…` (2,600 clips: 1,820 train, 390 validation, 390 test; 30 equal cells;
1,492 surplus outside training). Five die-five calibration rejections (LA ×2 XR2,
Macba ×3 XR1; none in the first three parks) were diagnosed and re-recorded.
Macba was reached by agent menu navigation (`agent-menu/run-2`). Bundle `7cc7975d…`;
main run `m1-command-recovery-v1`, attempt `main-1`, detached, 48,000 s cap.

## Main run result (2026-10-28)

Run `m1-command-recovery-v1`, attempt `main-1`: 60 epochs × ~486 s on one L4, $13.49 billed
(`modal billing report`; ledger settled). Selected checkpoint epoch 60 (`e179318b…`), chosen on
validation 2% pass (20.5%; epoch 26 and 53 reached 18.6%, the metric swings 8–20% between epochs).

| Validation, 390 clips / 748 gestures | Old (epoch 46) | New (epoch 60) | New test, once |
|---|---:|---:|---:|
| Gesture pass at 2% / 5% | 2.1% / 8.0% | 20.5% / 24.2% | 23.9% / 29.5% |
| Clip pass at 2% | 0.8% | 10.0% | 12.6% |
| Timing (±2 frames both ends) | 59.0% | 94.9% | 95.5% |
| Count accuracy | 66.9% | 97.2% | 97.2% |
| Mean path error | 8.2% | 1.3% | 1.3% |
| Endpoint bias pop / flick | 9.1% / 7.1% | 1.2% / 0.4% | 1.2% / 0.4% |
| Onset / release mean abs error | 26 / 19 ms | 6.2 / 6.8 ms | 6.6 / 7.0 ms |

Adoption rule met (+18.4 pp, bias reduced, timing/count up). Strata, new model, 2% pass:
validation parks Inbound 11%, Newark 18%, Super Crown 23%, LosAngeles 21%, Macba 28%;
test parks 26/24/22/12/36%; XR1 19–23%, XR2 22–25%. Test families: catch 49%, pop 29%,
push 20%, flick 19%, random 4%. Inbound's validation timing (91%) is lowest.

The pass rate is capped by the decoder, not path accuracy. A gesture passes only if its
1–4 segment fit stays within 1% (`FIT_TOLERANCE`, curved v1's rule) of the model's own
per-frame track; 551/739 validation and 514/735 test predictions fail that alone. Path
error is scored on the fitted path that would be executed: 50.5% of validation and 54.4% of
test gestures are on time and within 2% everywhere. On 156 single-gesture validation clips,
the fit threshold trades as: 1% → 20% pass (84% of kept gestures correct); 1.5% → 36%;
2% → 45% (67%); none → 49% (50%). Thresholds were examined on validation only; the test
numbers above stay as scored under the 1% rule.

Results: evidence `results/comparison.json`, `results/new-test-results.json`; checkpoint
`trueskate-models:/command-recovery/m1-command-recovery-v1/validated-teacher.pt`.

## Implementation and evidence

Endpoint `down_xy`/`up_xy` heads copy the MVP position head; existing losses remain,
plus event-Gaussian weighted Smooth-L1 (/0.02), weight 0.5 each. Decoder reads refined
boundaries, fits legal paths, counts unsafe/unrepresentable predictions as failures.
Architecture and WDA-command semantics are versioned; legacy checkpoint loading remains.
Campaign-wide cost and per-phone runtime ledgers retain unknown/failed reservations.
Atomic optimizer/RNG resume remains; accumulation 2 supports diagnosed batch-4 OOM.
Selection uses equal-park validation 2% joint pass, endpoint error and timing; adoption
needs +5 pp, reduced pop/flick endpoint bias, ≤2 pp timing/count declines. New test once.
Model 2's retained working policy/checkpoints are untouched. Its teacher interface carries
both endpoint signals through full-recording inference, stitching and separate caches;
the epoch-46 teacher remains the default. No Model 2 paid run has started.

Evidence roots: `/Users/ashernoble/TrueSkate-evidence/M1-COMMAND-RECOVERY-20261027/`
and `/Users/training-server/trueskate-evidence/M1-COMMAND-RECOVERY-20261027/`.
Each INDEX maps original scratch paths. Rig source is staged separately from deployment.
Clapperboard's four listed XR2 data files were copied and hashed before the operator's
approved uninstall freed the helper slot. Both installed WDA runners were retained.
Full suite before the latest review additions: 894 passed, 2 skipped. Targeted current
contracts cover endpoints, resume, clocks, quotas, ownership and cache separation.
