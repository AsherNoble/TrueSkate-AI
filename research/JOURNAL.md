# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

## 2026-12-09 — Round-3 tooling for two-minute recordings; isolated mini-campaign passed

- **Ran** (operator: "go 2-min") the campaign path for long plans: clip caps scale with plan length (20 per 42 s → 45 for 95 s), take-start margin = recording + 5 s, label-worker bound, `build_long_recording_plans.py procedural|convert`, `round_batch_timing.py`, and a round-3 wrapper (evidence `round3/`). Then an isolated mini-campaign (`mini-01`: 3 × 100 s rows, one cell, round-2 image and receiver) through the real wrapper, capture-ahead, label worker and admission.
- **Result** 3/3 recorded, exact cleanup each time, phone empty after; 2 admitted (47 and 43 overlap clips, 600-frame clips included), 1 withheld: phone-clock held-out exchange off by 2.9 ms. This reason never appeared in round 2; the other 6 long takes were 0.0 ms. 900 s tunnel: 2 takes per batch (490 s). In the campaign, setup inside the recording took 13.4–14.1 s, so 100 s plans had only 0.9–1.2 s left at the end.
- **Decision** two-minute rounds use 95 s plans (22 sequences; 19.5 s setup allowance). Ready for round 3; watch the held-out clock withholdings, and run the Step-5 sudo (1800 s tunnel, 6 takes per batch).

## 2026-12-08 — 2- and 3-minute native recordings work on XR2 (LONG-RECORDING-20261208)

- **Ran** (operator: "run the recording tests") isolated XR2 takes with new continuous 100 s and 160 s plans (`build_long_recording_plans.py`; 24/40 sequences, same 5 ms firmware, spin jitter and checks) in 2-/3-minute recordings; recorder stop 1.5 s before the recording length. Three more one-minute limits had to be lifted first: the display observer (59 s), the timed player (60 s) and the native duration check (60 s).
- **Result** 6 recordings, 0 recorder start failures, 0 stop timeouts, 0 attachments left behind, stock firmware restored each time. Stop replies took 0.1–0.2 s and returned about 100 bytes: the movie is pulled, not sent back in base64. 2 min: 278 MB, 43 s pull, 6,730 frames, about 162 s from stop to verified export. 3 min: 429 MB, 72–87 s pull, about 10,350 frames, about 265 s. Setup ~9–10 s, about 5 s left at the end. Rig RAM ≤ 4.9 GiB used, swap flat at 277 MB. Timing proof: 2 min, 2 of 3 passed (1 withheld: no display phase, 17 of 110 round-2 takes). 3 min, 1 of 2 passed (1 withheld: no equal-duration pair, 3 of 110 round-2 takes). A third 3-min take recorded and cleaned up, then failed its post-stop touch-anchor check on a WDA timeout.
- **Decision** longer recordings are viable. Adopting them needs the operator's go: regenerate unstarted rows as 100 s plans through the manifest extension path, admission/campaign support for the long profiles, and the AGENTS.md/DEPLOYMENT.md one-minute rule changed. Recommend 2 min first. Live campaign resumed.

## 2026-12-08 — Round-2 release-11: no empty callbacks, faster native decode, direct park detour

- **Ran** release-11 on coordinator-14 (0.52 h, 9 takes, then the Step-0 PAUSE): a failed reuse-park reset goes straight to one alternate-park detour; a take callback that finds two stopped movies waits (until the batch cutoff) for the native worker instead of returning empty; the admission code identity no longer imports torch (−5.5 s per callback, identity hash unchanged); the per-batch native worker decodes with 2 threads (same strict ffprobe decode; idle bench 392 → 211 s); up to 5 takes per batch.
- **Result** empty callbacks 7 → 0; native decode 155 s → 60–130 s per take; takes now start 1–8 s after the previous one ends. Rate 17.8 → 17.3 takes/h (12.5 → 12.1 gameplay min/h), but 4 of 9 takes were cell changes (board switch + session marker, 130–250 s setup) and the sample is short. Not done: one long-lived take process (it would weaken the one-take-per-callback fault isolation; the per-callback start-up work is now ~3 s plus imports). Step 4 found little to trim: the ~13 s before and ~17 s after each recording are touch-anchor clock calibrations and attachment proofs.
- **Decision** keep release-11. Next lever is Step 5 (30-min tunnel, one operator sudo run) and fewer cell changes per hour; re-measure over ≥ 1 h after the Step-0 tests.

## 2026-12-08 — Round-2 throughput fixes: rig supervisor, batch-end handoff, binding memo

- **Ran** (operator: "all three") release-10 on coordinator-13: capture-ahead `--native-handoff` ends a batch once the last take's movie is saved; the next batch's worker decodes it and does the unchanged decode-before-delete cleanup while it records. `round_binding_memo.py` skips the 21 s per-callback round-binding re-hash while every file it read keeps its exact stat identity (≤ 6 h). Rig launchd supervisor (`supervisor/` in the evidence folder) restarts dead coordinators (auto-recover → heal → next coordinator) and sends one ntfy on a real stop or a deck-review item.
- **Result** binding check 21.2 → 0.95 s; both live batches handed off and the handed-off takes finished with exact cleanup in the next batch; take start 13–19 s (was ~21 s). Steady 15.6 → 17.7 takes/h and 10.9 → 12.4 recorded gameplay min/h (20 min sample). Supervisor started coordinator-13 by itself after the swap. manifest-02 was already grouped by cell with selector reuse, so no reorder was needed.
- **Decision** keep collecting on release-10 under the supervisor. To disable it, `touch supervisor/OFF` (see INDEX.md). Remaining 842 clips ≈ 5–6 h of running time.

## 2026-12-08 — Agent-approved deck fallback; round 2 resumed (M1-RECURSIVE-ROUND2-20261207)

- **Ran** visual review of the 4 SLS 2016 board-0 pre-dispatch rejects (30033, 20008, 30069, 20028): reference vs rejected screenshot.
- **Result** the same pink-camo deck each time, respawned rotated 180° after the cadence reset (reversed grip score 12.19 > 12).
- **Decision** operator: "skip the check … and treat it as if it has passed … an agentic fall back". release-09: `captures/deck-check-approvals.json` (per park + board, written by `approve_deck.py` only after an agent sees the same deck); failing takes there pass the deck check logged `deck_check: agent-approved`; deck failures are copied to `captures/deck-review-queue/` for review. A different deck is never approved. Cap 4 → 5 (operator-authorised); coordinator-12 started.

## 2026-12-07 — Round-2 collection throughput profile and batch changes

- **Ran** timeline of coordinator-08 run-04 (3.26 h steady, 23 tunnel batches, 46 takes) from batch, supervisor and take file times. Each 900 s Wi-Fi tunnel batch took ~511 s for 2 takes: ~27 s start, ~125–150 s per take, ~175 s waiting for the last take's strict decode and phone cleanup. 14.1 takes/h, 9.9 gameplay min/h.
- **Result** the fixed per-batch cost (start + final drain, ~205 s) is the main waste. Longer plans don't fit: in-recording setup is 9–10 s, so 58.5 s stop − 4 s reserve allows ≤ ~44.5 s. The held-frames gate would withhold two admitted round-2 takes (20045, 20046), so it was not deployed.
- **Decision** release-08: up to 4 takes per tunnel with no new take after 7.5 min (drain still inside the tunnel), and up to 3 WDA launches when WDA is not ready. Plans stay 42 s. Collection is stopped by the consecutive-fault cap: SLS 2016 board-0's reversed grip check scores 12.19 > 12 on all 4 takes, which needs an operator decision.

## 2026-12-07 — IDM collection round 2 started (M1-RECURSIVE-ROUND2-20261207)

- **Ran** new campaign bound to its own image (07cba6, the 5 ms image + spin guard) by `recursive_round.py`: fresh 5 ms receiver, then isolated smokes until admitted clips covered 120/300/600 with a supported jittered spin (19005/06/07/10/11; 19011 gave the 600s). Manifest: 360 continuous spin-jittered procedural plans (12/cell, 33 clips/cell) plus 90 IDM-v1 human-derived replays interleaved by `extend_round_manifest.py --interleave` (+10 clips per plan; 1,890 clips target).
- **Result** early smokes hit pre-dispatch time-budget faults and one receiver-list setup error; later smokes admitted 4 of 5. Screenshot menu checks are now advisory on recursive parks (recorded, RESET still refuses). The delivered human plans reused procedural template seeds 20100–20199, so they were rebuilt from fresh seeds 30000+.
- **Decision** collect to quota with the round-1 coordinator/wrapper pattern; no training until the corpus is reviewed (see memory: review and wear first).
## 2026-12-09 — Timed IDM v2 on both re-cut rounds (IDM-TIMED-V2-20261209)

- **Ran** packed 165 recordings / 2391 clips (train 2017, validation 321, fresh round-2 test 53; round-1 test left out, already scored for v1) and warm-started two Modal L4 runs from v1 (epoch 155) with the contact on/off loss weighted ×3 and ×10, lr 1e-4, early stop after 20 epochs without a better validation event F1. Stopped ×3 at epoch 11 (behind at 10 of 11 epochs). About US$4.3.
- **Result** ×10 early-stopped at epoch 55; best epoch 35 matched 112 of 186 validation contacts (event F1 0.377; v1 on the same clips 50/186, 0.227). Median onset error 11 ms (v1 15.5); spin 7/14 (v1 3/14); overlapping-finger contacts 19/40 (v1 7/40). Worse: median lift error 175 ms (v1 70), still about 2 predictions per real contact, no finger identity in overlaps. Single test score (4 recordings, 20 contacts): 7 matched, event F1 0.21.
- **Decision** v2 (`IDM-TIMED-V2-20261209/idm-timed-v2-best.pt`) replaces v1 as the labeller for the round-3 relabel of the operator's footage; next model work targets lift timing and extra predictions. [Evidence](/Users/ashernoble/TrueSkate-evidence/IDM-TIMED-V2-20261209/INDEX.md)

## 2026-12-09 — IDM clips re-cut so none ends mid-gesture (IDM-RECUT-R2-20261209, IDM-RECUT-R1B-20261209)

- **Ran** the round-2 audit (IDM-CLIP-AUDIT-R2-20261208) stopped at 11: 01/03 cut a gesture at the end (lifts 4 and 29 ms before the last frame), 05/11 opened 8–16 ms after an unlabelled contact (round 2 was admitted without the trail re-cut). Added to the re-cut: no contact active at the first frame, and every contact touching down by the last frame lifts ≥200 ms before it (spin holds included); re-ran both rounds' selectors offline.
- **Result** round 2: 1887 → 1861 clips (120/300/600 = 878/778/205), all 112 recordings keep clips; round 1: 599 → 553 (563 with the start rule alone), 4 recordings lose all clips. 0 violations on an independent re-check; the 4 flagged spans are gone.
- **Decision** build IDM v2 from the `episodes.json` lists (repack frames); operator re-reviews 50 random re-cut round-2 clips (IDM-CLIP-AUDIT-R2B-20261209).

## 2026-12-07 — First timed IDM training on the re-cut clips (IDM-TIMED-V1-20261207)

- **Ran** three 150-epoch Modal L4 runs of the timed IDM on the re-cut bundle (58 recordings; 445/89/29 train/validation/test clips): learning rates 3e-4 and 1e-4 at width 24, and 3e-4 at width 48. The old 1e-3 rate predicted no contacts in 80 epochs on the earlier clips. About US$6.
- **Result** the best run (1e-4, epoch 123) matched 20 of 76 validation contacts (event F1 0.23). Median onset error was 12.7 ms; none passed the strict 8 ms / 2% check. Single test score: matched 9 of 24 (event F1 0.26), median onset 6.4 ms, 0 strict passes. Validation was still rising at epoch 150.
- **Resumed** the 1e-4 run to epoch 400: validation peaked at epoch 155 (19 of 76 matched, 87 predicted, event F1 0.233) and then drifted down, so more epochs alone do not help. Epoch 155 is the labeller; the test split was already used for epoch 123 and is not scored again.
- **Decision** use it as a rough first labeller only. For v2, weight the contact on/off loss more heavily and add data. [Evidence](/Users/ashernoble/TrueSkate-evidence/IDM-TIMED-V1-20261207/INDEX.md)

## 2026-12-07 — IDM clips re-cut so none opens on an earlier gesture's trail (IDM-RECUT-20261207)

- **Ran** measured the trail fade at the lift point on 12 Inbound recordings (65 clean contacts), then re-ran each admitted recording's own clip selector with two extra rules: no contact lifts in the 400 ms before a clip's first frame, and the first frame is ≥400 ms after the start of its valid label interval (intervals start right after a refused or calibration contact). Frames repacked offline, same `pyav-area-rgb24-128x288-v1` transform.
- **Result** trails fade 150–263 ms after lift (one faint 359 ms; ~990 ms readings were warm scenery, checked by eye). 300/599 admitted clips opened inside a fade: 111 right after a labelled lift (median ~13 ms), 209 at an interval head after an unlabelled contact, the case behind audit clips 39 and 45 (20 both). Re-cut: 563 clips (155 unchanged, 408 new spans; 120/300/600 = 326/203/34); 300 ms would give 580.
- **Decision** train on the re-cut bundle (evidence `IDM-RECUT-20261207/dataset`); unlabelled earlier gestures cannot be pulled into a clip, so those clips start after the fade instead.

## 2026-12-07 — Jittered spin presses: 50/50 activated spin on XR2 (SPIN-JITTER-20261207)

- **Ran** spin press point now seeded-uniform in the spin hitbox inset 16 pt (HID x 387–1445, y 3764–4471; host, label and firmware guards); 50 solo 0.8 s presses at 50 points, three native XR2 takes in SLS 2013 on a temporary firmware build, stock image restored and verified.
- **Result** every USB report carried its planned point, all takes passed receipt checks, and each press was followed by a ~1 s camera view change. The operator marked all 50 OK (spin activated).
- **Decision** keep the 16 pt inset region; jitter on for new plans. Install the relaxed-guard firmware build before the next collection (current collection images keep the exact centre guard).

## 2026-12-07 — One PyAV decode per recording for publish, verify and pack

- **Ran** counted full native decodes in the offline worker (ffprobe native step, publish witness, `verify_export` witness during pack, pack RGB) on 10027, 10008 and 05037. Then reran them with the opt-in `TRUESKATE_NATIVE_DECODE_CACHE`, all on one laptop.
- **Result** 1 ffprobe + 3 PyAV decodes became 1 ffprobe + 1 PyAV. Per recording: 36.7→21.7 s, 36.5→21.9 s and 122.9→65.6 s; pack went from 19–62 s to about 2 s. Every proof, label, admission, bundle and `frames.npy` byte was identical. Only the worker receipt's code identity changed. Plain PyAV accepted 3 of 5 byte-flipped files that ffprobe's explode check refused.
- **Decision** keep ffprobe as the strict pre-cleanup decode. Deploy the cache to the rig's label worker after a single-recording byte check there.

## 2026-12-06 — "Model 1" and "Model 2" renamed to the IDM and the policy

- **Ran** renamed the packages, scripts, tests and current docs: `trueskate_ai.idm`, `trueskate_ai.policy`, `scripts/idm`, `scripts/policy`.
- **Result** all tests pass. Epoch 46 gave byte-identical outputs from the old and renamed code, and no saved checkpoint pickles a module path. Saved schema, manifest, flag, bundle and Modal names keep `model1`/`model2` (GESTURES.md, Legacy names).
- **Decision** current docs and new journal entries say IDM and policy; `tests/test_terminology.py` enforces it.

## 2026-11-30 — Rig outage was a GPU panic, not idle sleep (M1-RECURSIVE-PILOT-20261129)

- **Ran** inspected power settings, boot time and system crash reports after remote recovery; installed persistent user keep-awake service and verified launchd restart.
- **Result** AC/battery sleep already 0 and SleepDisabled=1. GPU restarts and WindowServer watchdog at 07:41 UTC preceded Intel integrated-GPU firmware panic at 07:42 UTC; next boot at 08:32 UTC. Both system and idle sleep assertions now active indefinitely after login.
- **Decision** keep sleep prevention separate from collection; a GPU/kernel panic cannot be prevented by caffeinate alone. Retain existing recording and admission gates.

## 2026-11-30 — Independent recording and proof queues; Inbound 120/120 (M1-RECURSIVE-PILOT-20261129)

- **Ran** completed Inbound quotas, collected three new GB takes while native transfer/strict timing proof ran independently; audited two earlier timing failures against physical display holds.
- **Result** 120/600 ledger clips. GB 10005 passed and packed 20 overlapping clips awaiting ledger admission. GB 10042, 10130, 10124 rejected on genuine marker/phase evidence, not a looser gate; last raw 10102 stopped safely but tunnel expired before exact cleanup.
- **Decision** preserve the 5 ms/2% gate, separate proof backlog from on-phone attachment cap, use two-take batches and strict decode checkpoints, continue later cells after exhausting prior sources. No training/spend.

## 2026-11-30 — Continuous stock, HEVC and overlapping windows passed; 96 total (M1-RECURSIVE-PILOT-20261129)

- **Ran** 10094 continuous stock without obsolete in-game sweeps, compared 13.1 s H.264/HEVC clips, and used the operator-approved 60-frame overlap stride on two HEVC recordings.
- **Result** 10094 supported 8 disjoint windows, registered 5 within quota (72 then); HEVC 32.6 MB vs 66.0 MB, finish 20.46 vs 23.54 s, both 60 fps/1656×3584. 10000/10001 each admitted 12 (96 total), ~111 clips/h for the first sequential pair including pause/selection.
- **Decision** preserve exact label timing and recording-level split, use new cross-cell pipeline; ~2h goal requires 252/h for remaining 504, not yet demonstrated. No training/spend. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-composite-smoke-pass-and-production-release)

## 2026-11-30 — Bulk speed coverage isolated and a higher receiver tier passed (M1-RECURSIVE-PILOT-20261129)

- **Ran** compared 05045 (19/25 speed refusals, zero clips) and 05287 (14/24, four clips), then qualified the additional isolated 5 ms 3.5-tier moving receiver. Old per-layout caps were 2.2–2.73/s; no measured timing/position fault in refused contacts.
- **Result** six layouts passed at ≥3.6036/s, worst direct clock 0.120 ms, max step 0.018 and receiver error 0.000554 normalized. Original firmware restored and verified. Pilot 50 + bulk 13 = 63. Pilot middle/index/spin/overlap clips 48/29/8/7; first 11 bulk 11/2/1/2.
- **Decision** use additional receiver prospectively only; original 5 ms/2% actual admission gate and historical labels unchanged. Bulk resumed, no spend. Private rig proof `M1-RECURSIVE-PILOT-20261129/inbound-load-and-pilot-01/five-ms-speed35-physical-01/`.

## 2026-11-30 — Exact 50-clip pilot completed with both physical cadences (M1-RECURSIVE-PILOT-20261129)

- **Ran** retained the 27 registered 2 ms clips and completed the remaining cell quotas with physically qualified 5 ms capture.
- **Result** 50/50 clips from 17 actual native recordings: 38×120, 9×300, 3×600; 25 train/16 validation/9 test; physical 27×2 ms/23×5 ms. Slots 00/01/02/03/04/06: 9/9/8/8/8/8. Six old hardware failures retained, zero new 5 ms hardware faults and one post-migration timing withholding. Original firmware restored and verified.
- **Decision** migrate the remaining bulk to the qualified 5 ms profile; collect 550 more independent clips before training. No Modal spend or training yet. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-composite-smoke-pass-and-production-release)

## 2026-11-30 — Isolated 5 ms physical fallback qualified (M1-RECURSIVE-PILOT-20261129)

- **Ran** three neutral trials (323/323 each), six fresh direct moving contact-layout checks and one isolated Inbound slot 03 stock capture at 5 ms physical cadence.
- **Result** all layouts passed; stock completed 4,035/4,035 USB reports and 2,889/2,889 expected changes, maximum lateness 2 µs. Native movie 3,329 frames/55.628 s (59.8 fps); independent clock and four 120-frame clips passed. Original firmware restored and verified; eight disarmed replies passed.
- **Decision** migrate only future campaign rows to explicit 5 ms delivery; retain 27 prior 2 ms admissions. The four isolated clips are qualification only, excluded from the 600. Model 1 query remains 2 ms; no training or spend.

## 2026-11-30 — Pilot reached 27 admissions; physical fallback qualification underway (M1-RECURSIVE-PILOT-20261129)

- **Ran** continued independently registered 2 ms pilot capture, validated the stock clock v3 proof, and demonstrated a 50 ms reset press returning to the exact original Inbound reference.
- **Result** 27/50 actual clips: slots 00/01/02/03 have 9/9/8/1. The separate 5 ms fallback has three neutral trials reporting 323/323 completions and six direct contact-layout passes; actual stock qualification is pending.
- **Decision** retain all 27 immutable admissions and original scene/timing checks. Finish independent 5 ms stock qualification before using it for new data. No Model 1 training or spend yet.

## 2026-11-30 — Inbound actual composite smoke and five-park qualification passed (M1-RECURSIVE-PILOT-20261129)

- **Ran** independently registered the first-cell captures 08013 validation, 08016 test and 05000 train, and completed each park’s own display-clock qualification.
- **Result** at 15:46 UTC the actual gate passed: nine admitted clips (one 600, three 300, five 120) across three native recordings, not one. Full source/label bytes unchanged; new bundles declare direct resize.
- **Decision** continue bounded detached production toward exactly 600, retaining source-family split isolation and all episode gates. No Model 1 training yet. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-composite-smoke-pass-and-production-release)

## 2026-11-30 — Faster explicitly versioned native RGB packing (M1-RECURSIVE-PILOT-20261129)

- **Ran** benchmarked the same earlier 3,110-frame native movie and 1,020 admitted frame indices, comparing legacy resize, selected legacy resize and direct PyAV area resize; checked all native PTS and dimensions.
- **Result** local decode/resize loops took 110.49, 46.09 and 14.68 s. Selected legacy pixels were byte-identical; direct resize differed by ≤2/255 for 99% of RGB channels, with mean absolute difference 0.284/255. One-thread cv2 gave no speed gain.
- **Decision** explicit fast transform for new records only, preserve full native video/labels and original indices, match the declared transform in human inference. Private benchmark `M1-RECURSIVE-PILOT-20261129/native-rgb-packing-benchmark-01/`.

## 2026-11-30 — Unique display phase rechecked three complete Inbound recordings (M1-RECURSIVE-PILOT-20261129)

- **Ran** reanalyzed original native movies and physical display timing logs after four strict 2 ms acquisitions. Required matching foreground evidence, one unique timing phase and held-out checks.
- **Result** 05030 had 21 candidate offsets (6 out of scope, 14 contradicted, one surviving), 05002 had 108 (60, 47, one); mapping plus timing-log errors were 1.145 and 1.159 ms. Rig supported 300/120 and 120 frames; bidirectional offline 05024 moved from 840 fresh frames/four contacts to 2,842/ten.
- **Decision** no 600-frame smoke or registered new training clips yet. Use independently proven phases only. Requalify other parks under the same timing limits. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-display-clock-and-scene-recovery)

## 2026-11-30 — Asymmetric smoke schedule and strict split provenance (M1-RECURSIVE-PILOT-20261129)

- **Ran** moved complete sequences into 14.0- and 7.9-second intervals within the existing 42-second plan, retaining all 18 calibration gestures; audited all 396 original proposals and source families.
- **Result** all 396 nominal 2 ms plans support mixed lengths. Twelve fresh rows were added to the bounded manifest, with original attempted plans unchanged. Source identity checks distinguish historical partition from the one assigned to recursive descendants.
- **Decision** keep symmetric default and use explicit asymmetric profile for new smoke candidates only. No change to actual contact, timing, frame or episode admission. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-display-clock-and-scene-recovery)

## 2026-11-30 — Verified idle navigation and reset marker recovery (M1-RECURSIVE-PILOT-20261129)

- **Ran** compared GB's settled scenery and navigation scores before/during an acknowledged push; reproduced the lost Session Marker after a park change.
- **Result** GB scenery correlations 0.99988–0.99998; navigation disappeared during motion and returned while stopped. A short reset without marker could select a different waypoint, breaking the original scenery check.
- **Decision** allow verified idle navigation in protected recursive gameplay only, keep other menu exclusions; deterministically set/confirm marker and permit one guarded alternate park reload. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-display-clock-and-scene-recovery)

## 2026-11-30 — Inbound 2 ms delivery recovered; longest clip still unavailable (M1-RECURSIVE-PILOT-20261129)

- **Ran** authorized bounded 600-clip campaign (20 per park/skateboard cell, no review; train after full corpus). Tested neutral-repeat omission at 2 ms before and after XR2 brightness was lowered.
- **Result** earlier active USB completion took 4.265 ms and stopped; next run completed 8,240/8,240, matched 6,360 expected changes, max lateness 2 µs. Verified 2,923 fresh displayed frames, one duplicate excluded, max discrepancy 1.390 ms; 23 contacts qualified. Disjoint 300/120-frame clips available, no 600-frame clip.
- **Decision** keep 2 ms and the three-length smoke gate, retry fresh bounded plans, optionally register four disjoint clips per qualified recording. 5 ms fallback offline only. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#november-30-inbound-run)

## 2026-11-29 — Inbound substitutes for missing Workshop (M1-RECURSIVE-PILOT-20261129)

- **Ran** calibrated Inbound's fixed route after the operator confirmed Workshop missing after restart; carried forward 78 verified unchanged cases, ran 13 new transitions and one combined check.
- **Result** 91/91 transitions across 61 ordered pairs and 4/4 combined checks passed, with 331 matching screenshot receipts. Full qualification gate passed; rig released in Inbound, slot 00.
- **Decision** use Inbound as the fifth collection park and first pilot park. Establish its own display timing and admission before collection, which remains paused.

## 2026-11-29 — Fixed-coordinate selectors (M1-RECURSIVE-PILOT-20261129)

- **Ran** replaced OCR/template navigation with manually calibrated fixed XR2 taps, linear gestures and waits; exercised all six boards and four visible parks.
- **Result** 78/78 accessible transitions (55 board, 23 park; 52 ordered pairs), 14 source setups and 3/3 combined checks manually confirmed. Median 42.5 s board, 60.6 s park. Pico disarmed postflight passed. Finished 10:03 UTC, within two hours.
- **Decision** fixed routes replace visual selection. Workshop absent: 13 transition cases and one combined check outstanding; full campaign correctly blocked. Collection stays paused.

## 2026-11-29 — Selector qualification shortened and detached (M1-RECURSIVE-PILOT-20261129)

- **Ran** tested all 36 active skateboard pairs once, then 14 repeat cases; renewed the developer connection between bounded sessions.
- **Result** 50/50 consecutive cases passed in the corrected navigation version. The operator reduced the required case set to 91, with 33 accessible and 13 Workshop-dependent cases left after existing passes.
- **Decision** run the remaining accessible cases on the rig itself, detached from the laptop; retain every earlier result. Collection remains paused.

## 2026-11-29 — Six active skateboard slots and four park routes (M1-RECURSIVE-PILOT-20261129)

- **Ran** homed the numbered board carousel, equipped each slot, and loaded four requested parks through the homed All list. Compared selection receipts with actual gameplay and verified the park-filter cycle.
- **Result** all six active slots and four park scenes mapped. Slot 05 differed from the iPhone 11 description. Workshop was absent from the observed All and Installed lists; its actual name still needs a selectable route.
- **Decision** operator excluded slot 05. Train with integer skateboard provenance; require 183 ordered menu transitions and four combined checks before a new campaign. Collection remains paused. [Evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#equipment-and-park-menu-preparation)

## 2026-11-29 — Debug Probe v2.3.1 restored communication (M1-RECURSIVE-PILOT-20261129)

- **Ran** backed up and updated the Mac-facing Debug Probe. Checked SWD, disarmed clock replies and XR2's attached USB accessory, then ran zero-contact USB tests with the timed Pico image.
- **Result** all 24 production clock checks passed. The one-second run completed 819/819 USB reports. The ten-second run stopped at 5.227 seconds with a late-report fault, 2,436/2,437 confirmed completions and zero contacts down.
- **Decision** the original Pico firmware was restored and verified. Collection is paused at the operator’s request. [Load test and evidence](experiments/M1-RECURSIVE-PILOT-20261129.md#debug-probe-update-and-zero-contact-load-test)

## 2026-11-29 — Mac-facing Debug Probe recovery (M1-RECURSIVE-PILOT-20261129)

- **Ran** scoped device and data-port resets, suspend/resume, independent USB 2 and USB 3 hub cycles, then switched all ten external hub sockets off together. Checked the phone's accessory inventory independently.
- **Result** the hub chips re-enumerated and all 24 logical power bits were restored. The Mac could not enumerate the probe. XR2 still identified the attached target Pico. Actual probe supply voltage remains unmeasured.
- **Decision** keep the native movies and existing firmware intact. The vendor's verified probe update is staged for a supervised BOOTSEL connection. [Recovery tests](experiments/M1-RECURSIVE-PILOT-20261129.md#recovery-of-the-mac-facing-debug-probe)

## 2026-11-29 — First complete multi-contact Workshop playback (M1-RECURSIVE-PILOT-20261129)

- **Ran** two bounded Workshop takes. Seed 3202 stopped on a late USB completion. Seed 3206 played all 42 seconds and the Pico completed 20,312 reports, including every one of the 6,224 scheduled changes.
- **Result** the second movie had 2,831 frames over 52.078 seconds. Across the 18 identical single-finger calibration gestures, the game displayed 32.67 fresh frames/s against 59.87 in the prior take, with the same 200 USB reports and positions per gesture. The longest independently matched continuous portion had 50 frames.
- **Decision** retain both original takes as diagnostics. Repeat on cooled XR2 once its Mac-facing Debug Probe responds. The firmware was restored and recording stopped. [Workshop pilot](experiments/M1-RECURSIVE-PILOT-20261129.md)

## 2026-11-29 — Moving board contacts and spin verified on XR2 (M1-RECURSIVE-PILOT-20261129)

- **Ran** a 15-second receiver replay with both board fingers, spin and every ordered pair on the distinct inactive-ID firmware. A separate four-point check restored the phone's 1:1 coordinate mapping.
- **Result** all 7,398 USB reports completed, with 17 normal contacts and 467 matching positions. Worst independent timing error was 0.116 ms and position error 0.000554 normalized. All six stationary triple orders cancelled in a separate test.
- **Decision** collect 50 mixed-length Workshop clips using measured pair layouts. Verify every recording against its own display and touch clocks. [Pilot and input coverage](experiments/M1-RECURSIVE-PILOT-20261129.md)

## 2026-11-28 — First camera-free Pico gameplay admitted for Model 1 (XR2-FRAME-GENERATIONS-20261128)

- **Ran** one 42-second Workshop schedule with five human-derived and five random sequences on XR2. Recorded same-boot touch anchors, native video and the display timing log.
- **Result** all 20,274 USB reports completed. The display timing log matched 2,694 game images. All 26 contacts qualified at up to 1.779 ms one-sided timing uncertainty. Disjoint 600-, 300- and 120-frame episodes contained 23 contacts. Both Macs reproduced the labels and loaded all nine batches. One CPU forward pass returned finite loss.
- **Decision** use this recording for training. Capture a separate validation recording with held-out source clips before scaling. The original Pico firmware is restored and collection is paused. [Timing and admission](experiments/XR2-FRAME-GENERATIONS-20261128.md#first-admitted-pico-gameplay)

## 2026-11-28 — Restored Pico link exposed an opening touch-clock timeout (XR2-FRAME-GENERATIONS-20261128)

- **Ran** retried the four opening helper taps after cycling the probe’s hub port. Compared the failed command receipts with the board watchdog, then measured sender scheduling on the training Mac.
- **Result** eight disarmed clock replies and 834/834 neutral USB reports passed. Before the first tap, the watchdog stopped playback at 100.002 ms. The next replacement arrived 0.117 ms later. A requested 0.5 ms sleep overshot by 14.995 ms at p99 in the nested test and 0.227 ms from a fresh desktop launch.
- **Decision** use the desktop launch for playback. The sender now timestamps reservations after reading incoming receipts and decodes each event once. The delayed C++ regression and the full 42-second simulated schedule passed. Physical admission is pending.

## 2026-11-28 — XR2 still sees the Pico during the Mac USB dropout (XR2-FRAME-GENERATIONS-20261128)

- **Ran** repeated the display-clock qualification on the training Mac, checked the disarmed Pico, then queried the phone and Mac independently after the serial link dropped.
- **Result** 918 game presentations matched again and the Pico answered eight clock requests. The next checks received zero bytes. macOS recorded 71 timed-out USB control transfers to the Debug Probe while XR2 identified the normal Pico accessory and external power. The smoke stopped before programming or recording.
- **Decision** keep the phone wiring and reseat the probe at the existing 10-port hub. Verify a new USB connection and advancing Pico time before retrying. Private evidence is in `XR2-INVERSE-CORPUS-20261128/stock-pico-ready-20/physical-preflight-01/`.
