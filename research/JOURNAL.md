# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

## 2026-11-27 — The Mac clips source paths before they reach XR2 (PATH-SAMPLING-20261127)

- **Ran** reconstructed archived Pico submissions, checked two earlier operator-audited clips, swept 1,000 placements of the 60 Hz grid and compared alternative encoders offline.
- **Result** the measured 78 ms reference flick retained 64.1% of its travel and reached XR2 as 66 ms. In two Workshop schedules, preserving timestamped vertices at 2 ms reduced contacts with same-time position error over 2% from 62/99 to 5/99. All stored endpoints and bends were represented.
- **Decision** implement versioned timed paths, verify delivery with the XR2 touch logger, then compare matched Workshop landings. Keep old execution labels and the video clock correction independent. [Study and plan](experiments/PATH-SAMPLING-20261127.md)

## 2026-11-27 — XR2 logs the Pico finger on the phone clock (INPUT-TIMELINE-20261127)

- **Ran** one native 28.965 s UIKit recording on XR2 after renewing the helper's Personal Team profile. Measured independent clock exchanges, eight taps, eight sweeps and four reference flicks.
- **Result** 12,193/12,193 USB reports completed and all 20 presses and lifts reached UIKit. Median sample-minus-USB interval was −2.56 to +3.23 ms for down and −2.52 to +3.27 ms for lift. The four nominal 78 ms flicks reached the phone as 66.03–66.10 ms. All 1,736 native frames identified their source draw.
- **Decision** use the phone-reported paths as the hand target. Account for the 60 Hz resampling that shortened the flick before tuning hand timing. [Measurement](experiments/INPUT-TIMELINE-20261127.md)

## 2026-11-27 — First visible finger glow aligns with held-out moving trails (TRAIL-DETECTOR-20261127)

- **Ran** two onset detectors on three saved XR2 Workshop recordings, with agent-marked starts, no-touch windows and six sweeps held out of the clock fit.
- **Result** background-relative glow hit 26/26 visual intervals versus 5/26 for orange, with zero alarms in 13 controls for both. Held-out camera crossing midpoint error fell from 31 to 5 ms median. The Nov 18/26 schedules offered only five/four geometrically eligible tracks after common holdouts at the measured offsets. Eight must agree.
- **Decision** use background-relative onset as the experimental seed. Add isolated straight calibration sweeps across the proposed schedule and check their geometry offline before a bounded phone smoke. [Validation](experiments/TRAIL-DETECTOR-20261127.md)

## 2026-11-26 — Pico smoke timing depends on movement at touch-down

- **Ran** — Read the current scene-policy campaign and compared first-visible trail frames with returned Pico transitions for isolated touches on November 18 and 26.
- **Result** — Touches remaining within 12 logical pixels for the first 50 ms showed glow a median 52.6 and 52.8 ms later than touches that moved outside that circle. The November 26 smoke delivered every report. A fast-motion starting estimate still yielded only three agreeing moving gestures, below eight required.
- **Decision** — Use the paired optical/native recordings to validate an observable timing reference before another capture. Keep the XR1 replay as a benchmark. [Pipeline update](experiments/PIPELINE-READINESS-20261124.md#november-26-update-from-codexscene-policy)

## 2026-11-26 — Pico delivery restored, Workshop smoke stopped at onset alignment (PICO-CAMPAIGN-20261125)

- **Ran** batch-0002 after the replug. Eight disarmed pings passed with clock progress, then XR2 recorded 46 Workshop gestures across 3,319 frames in 55.48 s.
- **Result** all 23,682 submitted reports completed. The detector found 38 onsets, four bright enough for the initial timing fit (eight required). Zero episodes reached length admission.
- **Decision** keep collection paused. Within 84 ms, 30/38 onsets reached the brightness threshold, but selecting by peak brightness left 20.9 ms timing spread across 13 retained onsets (15 ms limit). Inspect early and late trails against receipts. Evidence is in the rig campaign folder PICO-EPISODES-20261118-run2/batch-0002 and its diagnostics.

## 2026-11-26 — WDA trust restored, Pico link silent in the Workshop smoke (PICO-CAMPAIGN-20261125)

- **Ran** the directly signed XR2 runner in Workshop with one bounded recording, followed by a disarmed 1 Mbaud Debug Probe check.
- **Result** the routine timed out. Export recovered 74,055,090 bytes and 3,708 frames over 61.86 s. No usable gesture receipts or episodes. The enumerated probe returned zero bytes to HELLO.
- **Decision** restore the Pico link before further capture. Isolated collection now checks the disarmed link before recorder start and requests stop before the failure backoff.

## 2026-11-26 — Saved XR2 frame mismatch reproduced and campaign fixes checked offline (PICO-CAMPAIGN-20261125)

- **Ran** the Nov 18 movie through the rig decoder, native admission, and two dry ledger replays. Checked 880 schedules and exercised packing, CPU resume, and simulated Modal interruptions.
- **Result** AVFoundation inserted frame 0 at 0 ms. Native decode returned 3,320 frames starting at 91.667 ms. Only five moving gestures agreed on timing, so zero episodes qualified. The revised seed 0 produced 31 overlapping 600-frame candidates at zero phase with ideal timing.
- **Decision** reconnect the Pico and verify one Workshop recording yields all three lengths before collection or paid training. Diagnostics are in the laptop evidence folder PICO-CAMPAIGN-20261125.

## 2026-11-24 — A live learned kickflip and an exact WDA target

- **Ran** — Replayed saved policy inputs, rebuilt human labels and compared WDA payloads with actual submissions. Checked all 20 native repeats of one XR2 command.
- **Result** — Plan-07 landed once on XR1/ESP32. Epoch 46 regenerated all six WDA requests of landed human 023 exactly. Two Model 2 checkpoints can represent that path exactly. On XR2, Model 1 recovered median flick span of 77% and plan-08 failed three reviewed episodes.
- **Decision** — Propose three XR1 WDA controls interleaved with three unchanged 023 attempts. If 023 repeats, learn when to select it. Diagnose the Pico policy and stopped data campaign independently. [Pipeline plan](experiments/PIPELINE-READINESS-20261124.md)

## 2026-11-19 — XR2 recording cleanup verified with exact-file removal

- **Ran:** recovered and hashed four old recordings, reset XR2 testmanagerd, added an exact-UUID file-service fallback for exported recordings.
- **Result:** XCTest returned success while leaving the new file. The fallback removed it. Two gesture-free captures, 5.2 and 1.2 seconds, were exported and each verified zero attachments after cleanup.
- **Decision:** use the isolated release with the cleanup fix for a bounded Pico smoke after reconnection. Full-length frame admission remains to be verified.

## 2026-11-18 — XR2 Pico episode campaign stopped on attachment cleanup (PICO-EPISODES-20261118)

- **Ran:** isolated XR2 campaign with 120/300/600-frame quotas, dense waypoints, and a quota-gated Model 1 launch.
- **Result:** first recording returned 3,320 frames with all 23,680 Pico reports delivered. The exact-UUID deletion returned success but left all four attachments listed. Supervisor stopped capture. No training launched.
- **Decision:** preserve the recording and run offline admission. Confirm the documented XR2 attachment recovery before restarting the campaign.

## 2026-11-17 — Separate actual input from the trail response (INPUT-TRACE-BOUNDARIES-20261117)
- **Ran:** operator clarification and existing label-convention audit; no device run or data changes.
- **Result:** executor delivery, input-to-visible response and clock mapping are distinct. Pico USB completion is not game input receipt; trail-fitted alignment cannot independently establish actual-input synchronisation.
- **Decision:** retain old labels/conventions; measure explicitly named input boundaries before any correction. Prepared a bounded physical-contact/trace visibility check with occlusion refusal, pending operator approval/readiness. [Scope](experiments/INPUT-TRACE-BOUNDARIES-20261117.md).

## 2026-11-17 — Native frames matched to the optical reference (PICO-TRACE-DELAY-20261117)
- **Ran:** all 2,135 native frames/actual PTS, fixed spatial registration, all 30 contact diagnostics; 20 moving-profile matches and six paired visual checks including late pauses/reversals; read-only overlay research.
- **Result:** one image-time offset, per-gesture empirical median/p90/max 4/8/12 ms, later held-out gestures max 12 ms; native bright-patch centre estimates 81–113 ms. Absolute capture/display clocks remain inseparable. No supported overlay-off switch found; operator confirms the first gesture restores brightness and fades (does not remove) the overlay.
- **Decision:** retain display-referenced frame correspondence; resolve exact head geometry before a label correction. No training, admission changes or rig actions. [Comparison](experiments/PICO-NATIVE-OPTICAL-COMPARISON-20261117.md).

## 2026-11-17 — Moving optical head proxy is about 100 ms late (PICO-TRACE-DELAY-20261117)
- **Ran:** all 14,262 camera frames, 64 LED-spill/receipt matches, all 30 gesture onsets, 12 straight centre crossings, threshold/position sensitivity and early→late reference check.
- **Result:** 4.166611 ms/frame; late LED edges predicted within 4.99 ms. Brightest-patch proxy 85–123 ms (position/persistence sensitivity 77–144); moving first glow 69–90 ms, taps 110–173 ms depending threshold. No physical-finger or exact head-delay claim.
- **Decision:** use saved paired native movie to resolve capture timing/head geometry next; no universal shift, admission relaxation, labels or training. [Measurement](experiments/PICO-OPTICAL-MEASUREMENT-20261117.md).

## 2026-11-17 — Moving optical retry delivered in full (PICO-TRACE-DELAY-20261117)
- **Ran:** fresh camera-confirmed 30-gesture pilot, non-halting SRAM read, receipt matching and full native-video decode.
- **Result:** 14,750/14,750 reports; all 64 LED edges match successful completions; GPIO 2–9 us after callback. Native 2,135 frames/35.597 s, largest gap 33.334 ms. Cleanup RPC still leaves the attachment.
- **Decision:** retain paired evidence and measure the original Slo-mo movie next; no moving-delay estimate, label shift or training yet. [Pilot](experiments/PICO-TRACE-DELAY-20261117.md).

## 2026-11-17 — Moving optical pilot stopped clock repaired (PICO-TRACE-DELAY-20261117)
- **Ran:** inspected failed pilot receipts, reproduced with neutral reports, read core/timer state; idle reset, non-halting SRAM extraction and before/after clock/neutral checks; 37 offline checks.
- **Result:** first command correctly rejected a source 4,083 us ahead of a frozen timer; core 1 was debug-halted after prior SWD extraction. Reset restored clock; running reads preserve it; 757/757 and 761/761 neutral reports, zero touches. Native export recovered via newer attachment path; deletion still unconfirmed.
- **Decision:** retain failure, require spaced clock progress before filming, retry the approved 30 gestures only after fresh camera confirmation; no label changes or training. [Pilot](experiments/PICO-TRACE-DELAY-20261117.md).

## 2026-11-17 — Optical pilot measures two trace-onset delays (PICO-TRACE-DELAY-20261117)
- **Ran:** opt-in Pico completion LED, bounded camera-gated schedules, 30 offline checks, isolated RP2350 build/flash and disarmed preflight; original flash preserved.
- **Result:** two camera-visible taps, 1,898/1,898 reports and four receipt-matched LED edges: onset windows ≈126–147 / 84–105 ms; n=2, scanout/exposure uncalibrated. Native export refused by phone access policy.
- **Decision:** method usable; no universal-delay or physical-finger claim. Resolve native export, then moving pilot; no label shifts, rebuild or training. [Pilot](experiments/PICO-TRACE-DELAY-20261117.md).

## 2026-11-17 — Pico timing regions recover part of the fault (PICO-TIMING-RECOVERY-20261117)
- **Ran:** local median/L1 recovery, v4 label/loader contract, independent native edges and the same-ten reviewer; no rig, paid work or corpus training.
- **Result:** exact jump found after 1139 with transient retained; 01/frame 40 improves 84.4→9.3 pt but remains 2.20% (fast max 3.48%); three moving windows survive admission.
- **Decision:** review imported: 10/10 OK, including 01; server stopped. All ten still excluded by empirical checks; resolve edge-measurement/admission discrepancy before rebuild/training. [Record](experiments/PICO-TIMING-RECOVERY-20261117.md).

## 2026-11-16 — Lingering Pico fault and over-broad admission (PICO-LINGERING-ERROR-20261116)
- **Ran:** imported nine OK/one Fault; three requested research agents plus parent exact-state, native-edge and clock-detector reproductions; server stopped.
- **Result:** 01 retains the original 84 pt lead. The new midpoint detector misses its known 17 ms jump; broad gates reject eight reviewed-OK clips and admit only a stationary reset.
- **Decision:** training/rebuild held; regress real contradictory tracks and validate robust stability admission before recovery. Capture versus input/render origin remains unresolved. [Investigation](experiments/PICO-LINGERING-ERROR-20261116.md).

## 2026-11-16 — Complete Pico source recovery and timing refusals (PICO-COMPLETE-SOURCE-FIX-20261116)
- **Ran:** local implementation, synthetic/CPU checks and cached-evidence recheck of the same ten clips; no corpus training, test scoring or rig actions.
- **Result:** complete-source targets and Pico endpoint decoding recover all 11 TRAIN gestures within 2%; nine of ten clips now refused by clock/position gates, one review candidate.
- **Decision:** training held; inspect the same ten with explicit rejection reasons before rebuilding. Old corpus and checkpoints retained. [Fix and review](experiments/PICO-COMPLETE-SOURCE-FIX-20261116.md).

## 2026-11-16 — Research explains the admitted Pico faults (PICO-LABEL-CAUSE-20261116)
- **Ran:** three requested research agents and parent native-frame/oracle reproductions; offline, no models, training, rig actions or pipeline edits.
- **Result:** 01 averages timing across a ~17 ms within-record shift; frame 40's label leads the edge by 84 pt. 10 loses 71/38 pt of source starts; 4/11 TRAIN oracle gestures also exceed 2% under the decoder's 40 ms limit.
- **Decision:** readiness revoked, bundle bytes retained. Fix complete-source targets/decoding and recording-stability admission before rebuilding; physical origin of timing changes remains unlocalized. [Evidence and bounded next proposal](experiments/PICO-LABEL-CAUSE-20261116.md).

## 2026-11-16 — Random corrected Pico review exposes two faults (PICO-CORPUS-CORRECTED-20261116)
- **Ran:** ten random clips, stratified 4 train / 3 validation / 3 test, in the native-frame reviewer; validated/imported the operator export and confirmed server stopped.
- **Result:** eight OK, two Fault: 01's ring runs ahead on fast motion; 10 has spatial mismatches at frames 34–36 and 90–96 while timing looks accurate. Causes not independently verified yet.
- **Decision:** retain bundle unchanged; inspect those exact native frames before training. Format/loader checks do not establish visual approval. [Export and mapping](experiments/PICO-CORPUS-CORRECTED-20261116.md#operator-review-follow-up).

## 2026-11-16 — Corrected Pico training bundle ready (PICO-CORPUS-CORRECTED-20261116)
- **Ran:** local soak 1–5 rebuild with checked knots/contact admission; ≤4 workers, 346 offline tests and CPU train/validation loading; all 1,038 source file hashes match.
- **Result:** 143/300 recordings → 4,212 clips; 157 explicit refusals. Max board reconstruction difference 9 µs; version-2 identity binds labels, frames and processing versions. No corpus training or test scoring.
- **Decision:** use the separate bundle for a new validation-selected Model 1; originals/checkpoints unchanged, no paid training. [Counts, identity and evidence](experiments/PICO-CORPUS-CORRECTED-20261116.md).

## 2026-11-16 — Red team breaks Pico label generalization (PICO-ALIGN-REDTEAM-20261116)
- **Ran:** four independent offline code/synthetic attacks, scoped to alignment and adjacent code; parent reproduced all main failures.
- **Result:** valid hold smears by 101.4 points; contradictory observations can report zero scatter; static background passes; normal builder still selects old labels and its identity ignores changed contents; a short second-finger event can evade clip admission.
- **Decision:** no corpus promotion/training yet. Fix shared path reconstruction, fitter admission and versioned training integration; retain three real clip approvals. All prior training being affected is unproven. [Audit](experiments/PICO-ALIGN-REDTEAM-20261116.md).

## 2026-11-16 — Operator approves continuous-path labels (PICO-MOVING-ALIGN-20261116)
- **Ran:** read v3 export for the same three clips; confirmed temporary reviewer stopped. No fresh fitting, collection or training.
- **Result:** all three marked OK, each with “Zero perceptible lag”. Offsets were fitted automatically; continuous sampling interpolates reported positions within contacts, with no manual timestamp or position edits.
- **Decision:** retain v3; recommend applying the same fitter/sampler to a separate corpus candidate, keeping refusals and original labels. Three reviewed clips do not establish whole-corpus quality. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-16 — Operator rejects endpoint v2; fix sampling mismatch (PICO-MOVING-ALIGN-20261116)
- **Ran:** read three exported faults, confirmed viewer stopped; inspected consecutive native frames; compared continuous fitter against stepwise output.
- **Result:** clip 1 had seven repeated-position moving pairs; interpolation changes some positions by up to 67 screen points across the three clips. Offset unchanged; residual visual mismatch remains in places.
- **Decision:** v2 rejected, corpus/training unchanged. v3 interpolates only within a contact, retaining holds/lifts; same clips prepared for human review. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-16 — Moving-trail labels prepared for review (PICO-MOVING-ALIGN-20261116)
- **Ran:** operator's partial 15/30 review; offline endpoint fit on three existing recordings, one offset each, pooled drift retained; 29 targeted alignment/clip/review checks pass.
- **Result:** old codes 05/07/10 advance 13.3/11.8/9.6 ms; equal-gesture fit residual p90 6.0/1.8/5.4 ms, not independent accuracy. Brightest-point prototype refused; fading-trail endpoint model passes.
- **Decision:** inspect the same three native clips with corrected labels before applying to the corpus. Training and collection remain held. [Record](experiments/PICO-MOVING-ALIGN-20261116.md).

## 2026-11-13 — Pico report times label 297 of 300 recordings (PICO-WIFI-RECORDING-20261112)

- **Ran:** `label_pico_recordings.py` over the 300 passing recordings of soaks 1–5 on the rig (bright single-finger onsets fit one offset per recording; one pooled clock drift).
- **Result:** 297 labelled, 22,949 gestures; drift −23 ppm; onset scatter about the fit 7.7 ms median, 10.8 ms p90 (under one 16.7 ms frame). Labels sit next to each video as `.labels.npz`.
- **Decision:** cut single-finger Model 1 training clips from them next; retrain once the new gesture mix adds data.

## 2026-11-13 — Operator decisions for the Model 1 retrain (PICO-WIFI-RECORDING-20261112)

- **Ran:** decision round, no experiment. `label_pico_recordings.py` labels every passing recording from the Pico's report times (running on the rig).
- **Result:** operator chose: leave two-finger gestures out of Model 1 for now; make the gesture mix as diverse as possible, as several random families (straight, many waypoints with uneven segment times, curves, taps, holds, mid-gesture pauses, 20–1500 ms); Modal cap US$15 for the retrain.
- **Decision:** the collector plays the new mix from the next run (second finger one in ten). Retrain once the probe is replugged and new data is labelled.

## 2026-11-13 — WDA re-signed over Wi-Fi; the Debug Probe has hung and needs a replug (PICO-WIFI-RECORDING-20261112)

- **Ran:** operator ran Build For Testing in the Xcode window (command-line `xcodebuild` cannot renew the profile on the rig: "No Accounts", as on 5 Nov). Then the version-stamped command-line build, `pymobiledevice3 apps install` through the Wi-Fi tunnel, and the collector.
- **Result:** install over Wi-Fi worked; new profile expires 2026-11-19 13:10 UTC; WDA launches. Three "Runner Is No Longer Available" alerts covered the game; `phone_session` now dismisses alerts. The Pico then never answered: XR2 still lists it on USB, but the Debug Probe took no bytes and failed a string-descriptor read. A USB reset from the Mac made the probe vanish from the bus. The rig's hubs cannot switch port power.
- **Decision:** collection waits for someone to unplug and replug the probe's USB cable. Cause of the hang unknown (it began ~132 minutes into soak 5, ~9 hours into use). Offline work continues on the ~290 passing recordings.

## 2026-11-12 — Soak 5 stopped at 143 minutes: XR2's WDA signing profile expired (PICO-WIFI-RECORDING-20261112)

- **Ran:** soak 5 (10 h planned) straight after the dashboard began reading XR2's live video over Wi-Fi all the time.
- **Result:** 48/125 passed. Frames per recording fell steadily from ~3,310 to ~2,500 over the first 80 minutes (49 short videos, 12 `LATE` disarms), then snapped back to 3,306–3,322 for 50 minutes with nothing changed by us. At 10:34 UTC the runner's 7-day profile expired; the phone's log says `Profile Expired` and every WDA launch is refused. This route relaunches WDA with each 13-minute session, so it stops the moment the profile lapses.
- **Decision:** collection on XR2 waits for a re-signed WDA. The always-on video relay is the suspect for the slowdown (unconfirmed); the dashboard now reads a Wi-Fi phone's video only between Connect and Disconnect. Judge by the next soak's frame counts.
