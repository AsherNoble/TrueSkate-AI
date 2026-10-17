# Scene policy integration foundation

**Question:** Can the mixed-trick scene-to-gesture path run offline, and what is its inference latency on the execution computer?
**Result:** 30 operator clips (~100 s) imported; epoch46 predicts 112 touches. Operator marks 27 usable, excludes two flawed sources, and marks one incorrect. Technical checks retain 21 raw examples. Replay/training pending. Earlier suite: 922 passed, two skipped.
**Decision:** Prepare reviewed raw sequences for replay before training. Keep strict guards and the 64-width, one-layer latency fallback. No phone attempts, training or landings yet.
**Next:** Manually reset/arm XR1 for the control and raw replay attempts, then select training labels from replay evidence.
**Link:** [SYSTEM_MAP](../SYSTEM_MAP.md) · [scene policy workflow](../../docs/SCENE_POLICY.md)

## What ran

The full repository test suite passed 922 tests with two skipped and six warnings, including calibration-marker WDA status validation. The integration tests cover variable-length sequences, curved and held paths, quantization rejection, overlapping Model 1 windows, leakage prevention, automatic clip IDs, optional behavior tags, clip-level splits, whole-sequence candidate consistency, checkpoint reload, scheduler deadlines, stale frames and no retry on execution errors.

The intake assigns an ID to each complete attempt clip; a parent-session ID is optional. Model 2's six recent pre-touch frames include the visible board state and momentum, which is the intended conditioning context across attempts. Behavior-name tags in training reviews are optional and never enter the policy.

The execution host is an x86 CPU with MPS unavailable. With four CPU threads and six synthetic 207×448 RGB frames, width 128/two Transformer layers measured 176.55 ms median and 195.75 ms p95 over 20 runs. Width 64/one layer measured 155.26 ms median and 185.83 ms p95. These timings cover model inference only. They exclude frame decode/resizing, disk writes and the foreground guard; therefore they do not establish the end-to-end 250 ms receive-age check. The runtime aborts when that limit is exceeded.

At the foundation benchmark, no footage was present. No Modal training spend, live phone attempt or trick outcome was recorded. The existing collection and rig protections remain active.

Branch bug review fixed browser drafts leaking between label runs with reused generated IDs, sidecar rows being applied by array order rather than episode ID, and malformed correction JSON silently exporting the previous correction. A JavaScript regression test exercises the shipped review page. Two-frame predicted contacts whose sub-frame endpoints coincide now keep their native observed span with explicit flags instead of crashing the import. No rig protections or model contracts changed.

## Expert clip intake and labelling

Operator supplied 30 clips from Downloads/Clips and requested copies inside the repository. Originals remain unchanged; ignored session folder `data/workshop-scene-demos-20261017/` contains `workshop-attempt-001.mp4` through `030.mp4`, with `intake.json` mapping every original filename and `INDEX.md` describing artifacts. Source confirmed by operator: iPhone 11, logical 375×812, exports 750×1624. This initial cohort totals 99.913 s; it does not meet the original ten-minute footage aim. No exact duplicate files; native PTS are monotonic at ~60 Hz, without >50 ms gaps. Header frame counts are unreliable; the decoder checks actual PTS counts.

Clips 16 (110 native frames) and 21 (107) are shorter than the original two-second admission rule. Scene-only intake now accepts these via the existing end-frame padding used for inference windows. Only Model 1 context is padded; emitted signals, timestamps, review frames and Model 2 observations remain native. Both episodes carry `short_clip_padded_model1_context`. Model 1 training/loaders/artifacts and holdouts are untouched. Regression covers actual short-video decode and padded network input.

Fixed epoch46 produces 112 touches, one complete proposed episode per clip, with 20 train and 10 validation clips. Every episode has a four-segment fit warning, six have a duration-support warning, and two have short-context warnings. These are review warnings, not quality approval. A reviewed usable verdict now admits unchanged raw sequences only after the existing structural/path/context checks; previously any flag vetoed the review decision. Regression verifies warnings stay in coverage and raw labels are unchanged.

Technical precheck passes 23 episodes. Clips 1/21/28/29/30 lack history before the predicted first touch; clips 24/25 violate usable bounds/protected controls; clip 28 also has a moving segment collapsed by quantization. No repairs were applied. `labels-v1/intake-summary.json` records details beside raw signals and predicted sequences. The temporary review viewer is the next step; no training or replay is justified from technical validity alone.

Intake regressions plus the full repository suite: 925 passed, two skipped, six existing warnings. Archive, public-safety and diff checks passed. The Luna max-effort intake audit confirmed timing, dimensions, no exact duplicates and the unreliable header counts. No phone gestures or cloud jobs ran.

Operator correction: expert review rates Model 1 action recovery only. Removed the demonstration outcome field from UI, exports, validation and dataset generation. Legacy sidecars still load, with that unused field discarded. Browser draft identity and episode IDs remain unchanged so existing ratings survive a refresh. Runtime replay/learned outcome reporting remains a separate step.

## Operator review and raw dataset

Received the 30-row [action review](../evidence/SCENE-POLICY-20261017/action-review.json): 27 usable, one incorrect (025), two incomplete ratings whose notes explicitly exclude flawed source clips 004/011 from the experiment. Those two are source rejections, not evidence of Model 1 recovery failure. Source outcomes are absent. Operator requested the boundary checkbox requirement waived for this export only; the sidecar records that exception and unchanged checkbox values. The isolated server stopped after export and the normal validator remains strict.

Imported that exact exported batch with its recorded checkbox exception; no checkbox values or gestures were edited. All other validation remained active. The [coverage export](../evidence/SCENE-POLICY-20261017/action-coverage.json) retains 21 raw examples (15 train, 6 validation), capacity six gestures/four segments. Six otherwise usable examples reject for unsafe paths, collapsed motion or insufficient pre-touch history. Every cached six-frame observation and split was loaded/checked. `raw-dataset-v1/` and 21 prepared `replay-sequences/` files remain in the ignored intake folder. No phone attempt or training ran.

XR1 preflight: screenshot confirms Workshop; 414×896 logical layout verified. Operator explicitly authorized the agent to tap reset position while away from the rig. The guarded reset request completed and before/after screenshots are retained under rig `SCENE-POLICY-20261017/preflight/`. Primary Appium 4723 lacks session discovery; an isolated loopback 4725 server supplies it while primary Appium/WDA remain running. Added `--appium-port` to the scene runner, retaining XR1 WDA/MJPEG/identity/geometry. Scene tests: 46 passed. The exact approved candidate_19 is staged for control replay using the unchanged original run_trial schedule; no result is asserted yet.

## First execution evidence and observation acquisition

Replay 01 is the exact approved candidate_19 executor control, using original run_trial scheduling. Recording: 3,536 native frames; admission accepted; held-out middle error −2.407 ms; pop-to-flick submission gap 351 ms. Agent inspection sees HUD KICKFLIP and the board back upright/stable through ~18 s; operator landing review is pending. It is downstream-control evidence, not a raw full-chain result. Original control plan is retained alongside the reporting metadata.

Replay 02 (raw clip 009, heelflip shown in the source HUD) stopped during observation acquisition before any trick gestures. Error: gap in observation stream. The original runner records rejected_prediction, but no policy prediction occurred; this is a technical failure in interpretation, not evidence against the gesture labels. Recording/logs are preserved; no retry was made. Two of the sprint's 20 replay slots are consumed.

A separate 10-second no-touch/no-recording stream diagnostic received 248 frames, all 207×448, with 43.1/50.8 ms median/p95 receive gaps (maximum 51.7 ms). Of 58 snapshot probes, 37 passed; 18 failed on a gap and three lacked startup history. Transport had no errors. Snapshot preprocessing/receive age still matters for the 250 ms first-submission limit.

Acquisition now waits at most one second for an input history accepted by the unchanged six-frame/30-Hz sampler, before making the single prediction. Transport/unexpected frame errors abort immediately, and acquisition timeout is a technical failure. No gestures or model predictions are retried; no polling is added between gestures; the 250 ms first-submission guard remains. Failed acquisition saves receive-time/shape diagnostics. Synthetic regressions cover valid-history arrival, timeout, transport failure and technical-failure classification.

Post-fix scene suite: 50 passed. Synthetic six-frame preprocessing on the rig measured 9.44/36.72 ms median/p95 at default threads; forcing one OpenCV thread did not improve it (11.13/36.02 ms), so threading stays unchanged. Current [execution summary](../evidence/SCENE-POLICY-20261017/execution-summary.json) records consumed slots and distinguishes the frame-acquisition failure from label quality. Modal pricing was checked against https://modal.com/pricing and matches existing rate pins; no cloud job has started.

Replay 03 (raw clip 008, laser-flip source) stopped before its first calibration marker and before any trick gestures: calibration marker deadline missed. Three replay slots are consumed. No-touch foreground probes took 40–77 ms; observation age after the check was 101–150 ms. The scene runner used plain time.sleep, unlike the original control's existing deadline_sleep, which addresses known macOS wake-up coalescing. It now reuses that helper for acquisition, sequence and marker scheduling. Marker guards begin 500 ms before the unchanged target instead of 200 ms; the 100 ms lateness gate remains. Guard/ready timestamps are saved even on failure. Tests cover a 350 ms marker guard without moving marker times; 63 scene/shared-sleeper tests passed. The new logs will distinguish guard duration from wake-up delay.
