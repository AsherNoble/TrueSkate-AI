# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).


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

## 2026-11-12 — Pico collector passes 84–94% of recordings; the rest are phone hiccups (PICO-WIFI-RECORDING-20261112)

- **Ran:** soak 3 (125 min, session replaced before the tunnel limit) and soak 4 (97 min, disarm errors now name the Pico's fault). Then the control dashboard was pointed at XR2's WDA over Wi-Fi with a pause file shared with the collector.
- **Result:** soak 3 94/112, soak 4 75/80; no tunnel-limit failures. Soak 3 lost 10 recordings to dropped frames (3,035–3,144 of ~3,300, clustered 40–53 min in) and 5 to Pico disarms; the one disarm named so far is `LATE`: the phone did not take a touch report in time, so the host link is not at fault. Others: 2 corrupt serial frames, 2 interrupted pulls, 2 brief foreground losses (probably the WDA runner starting). Dashboard: Connect pauses the collector within one recording, a drawn gesture, Open True Skate and Disconnect all worked on XR2 with no USB link.
- **Decision:** keep discarding those recordings (their timing is suspect) and accept the ~10% loss; no fix needed before collection. Heat is the unconfirmed suspect for the phone hiccups. Next: gesture mix from the operator, then the recording-to-training-clip step.

## 2026-11-12 — Pico collector soak: the Pico holds, a 15-minute tunnel limit caused most failures (PICO-WIFI-RECORDING-20261112)

- **Ran:** `scripts/ops/collect_pico_gestures.py` on XR2 (no USB link): per segment one reset tap, 3 s settle, ~50 s of random gestures (50–600 ms, 1–3 straight segments, one in five with a second finger; a placeholder mix), native 60 fps recording pulled and deleted over Wi-Fi. Soak 2 ran 97 minutes. `measure_pico_label_timing.py` on four segments: each gesture's first Pico report against the first frame its glow shows at the start point.
- **Result:** 71/91 segments passed, 5,470 gestures, 3,298–3,325 frames each, every report completed. 17 failures were the root tunnel helper's own 900 s lifetime limit and the segments around it; 3 were the Pico link (one corrupt frame, two disarms, both disarms at a tunnel shutdown). Timing: fast, bright gestures scatter 7–10 ms sd around one offset and drift per segment (almost all within ±16 ms); slow gestures fade in and read up to ~110 ms late; fitted drift is poorly pinned (−535 to +507 ppm from 13–20 points). Gestures overlapping another in time were not measured.
- **Decision:** operator agreed labels use the frame the trail appears. Label every gesture from the Pico's timestamps through a per-recording offset and drift fitted on fast gestures. The collector now replaces its session before the tunnel limit; soak 3 checks that.

## 2026-11-12 — Native 60 fps recording works with the Pico attached and no USB link (PICO-WIFI-RECORDING-20261112)

- **Ran:** `scripts/ops/check_wifi_recording.py` on XR2 with the Pico 2 in its Lightning port and no USB link to the rig: WDA's `/wda/video/start` and `/stop` over the Wi-Fi tunnel, then `pull_phone_file.py` pulls `Attachments/<UUID>` from testmanagerd's container through the same tunnel. One 60 s recording while the Pico played four reset-and-kickflip routines.
- **Result:** 828×1792 H.264, 3,595 frames in 60.1 s (59.8 fps), 70.5 MB pulled in 12 s; all four routines sent in full. Appium's own pull (`devicectl`) cannot see a phone on another subnet, and pymobiledevice3's `read-file` crashed the phone's file daemon (a second request on the session's connection; "non-reply msg on the reply channel" in the phone log). Sending the transfer request on a fresh connection works.
- **Delete after pull:** `delete_phone_recordings.py` (testmanagerd's delete call, as Appium uses) removed the three test recordings through the same tunnel; the phone lists none. Open: label timing against the trails and a multi-hour soak.
- **Decision:** one phone can collect Pico-played clips with no new hardware. Next: clock anchors and label timing, then the soak. Operator's plan: new Model 1 data played by the Pico, one unscuffed deck, Workshop only.

## 2026-11-11 — Model 2 plays live through the Pico from Wi-Fi frames (MODEL2-PICO-LIVE-20261111)

- **Ran:** `scripts/model2/play_plan_pico.py`: the BLE player's closed loop with WDA's MJPEG stream over Wi-Fi as its frames and the Pico 2 (1 Mbaud, plans queued 60 ms ahead) as its touches; plan-08, 3 episodes of 6 s, one reset tap each. The model is fed its own planned states, not the Pico's receipts.
- **Result:** 3/3 episodes ran to the end with clean cancels, every report completed, no rejected plans; 79–90 planned touch frames each, touch glow seen. Frames arrive at ~30 fps (59–61% of 60 Hz ticks repeat a frame) and a touch shows up in them ~200 ms after it is sent (six test pushes, 174–209 ms), so every plan lands roughly 100 ms after its first state was due. Inference 36–38 ms a decision.
- **Fixes on the way:** a 35 ms queue lead got plans rejected (replies wait behind receipts at 1 Mbaud); a Python full collection stalled the Pico thread 62 ms and tripped its 100 ms watchdog (collection now off during an episode).
- **Operator review** ([export](evidence/MODEL2-PICO-LIVE-20261111/review.json)): all three episodes failed, "the same jittery, sporadic" play as before on the Bluetooth board.
- **Decision:** the whole loop now runs on the phone, so the executor is no longer the blocker; plan-08's play is. The frame delay (~200 ms, probably WDA's screen capture: ping is ~20 ms) makes it worse but did not cause it. Next: retrain Model 2 on frames at the live rate and delay, planning further ahead. Clips: laptop `MODEL2-PICO-LIVE-20261111/plan08-run-4/`.

## 2026-11-11 — Streamed kickflip routine completes on XR2 at 1 Mbaud (PICO-PROBE-LINK-20261111)

- **Ran:** Pico 2 on XR2, Debug Probe UART, Wi-Fi WDA video running. At 2M a second gameplay attempt again lost bytes at a receipt boundary (five bytes across two frames); three 10 s no-touch loads at 2M had passed. Rebuilt at 1 Mbaud (full receipts need ~85 of 100 KB/s): three 10 s no-touch loads, then four attempts (one reset tap, routine at 0/4/8/12 ms against the 60 Hz grid).
- **Result:** 1 Mbaud: 3/3 loads and 4/4 attempts complete, submissions = completions (3,969–3,972), all seven gestures sent. The flick as sent is 62 ms (x 0.60–0.62 → 0.78–0.79) at 0/4 ms and 80 ms (x 0.58–0.59 → 0.81–0.82) at 8/12 ms; reference 78 ms, 0.56 → 0.83. Clips ~26 fps; attempt 1's clip is 5 s with a 1.4 s gap.
- **Operator review** ([export](evidence/PICO-PROBE-LINK-20261111/review-1m.json)): attempts 2–4 each show three pushes and a landed kickflip with the catch; 2 (4 ms) clean, 3 and 4 (8/12 ms) labelled HARD FLIP by the game, which the operator disputes; 3 "a bit wonky". Attempt 1's short clip shows only the reset.
- **Decision:** 60 Hz states through the Pico land the kickflip, so no firmware in-filling for now; keep 1 Mbaud (the 2M loss under gameplay plus video is unexplained). Next: Model 2's live output through this path.

## 2026-11-11 — Pico phone replay reaches recording; receipt corruption stops first attempt (PICO-PROBE-LINK-20261111)

- **Ran:** refreshed XR2 RemotePairing over trusted USB; Wi-Fi tunnel then worked with Pico 2 attached. WDA initially refused its signature/trust, then launched after the operator's phone-side check.
- **Result:** Workshop foreground verified. Four-phase batch stopped in attempt 1 (phase 0): 6,921 retained receipt events, then corrupt/oversized receive frame. One MP4 saved; operator later judged three pushes then a kickflip landing upright, with the catch absent. Console logging also crashed on a duplicate `name` argument.
- **Decision:** fix logging, retain player stdout/stderr, and review the saved clip before more touches. Added the existing kickflip viewer for standalone streamed clips. Evidence on rig and laptop: `PICO-PROBE-LINK-20261111/streamed-four-phases/`; [export](evidence/PICO-PROBE-LINK-20261111/initial-review.json).

## 2026-11-11 — Debug Probe fixes the Mac↔Pico command link (PICO-PROBE-LINK-20261111)

- **Ran:** Debug Probe UART in place of the WROVER/CH340, old RP2040 Pico on the rig hub (not on a phone), 2M baud, no contacts down. Disarmed ping bursts, then normal-receipt neutral loads from the desktop session with the current `pico_stream` build (byte-identical to the 6 Nov deadline-aware build).
- **Result:** 4-ping bursts 149/150 exact (the one miss was a missing challenge straight after a deliberate 32-ping overflow), 8-ping 20/20, read-pause 20/20, 5×320 paced pings exact; CH340 gave 21 valid/6 damaged. Ten 3 s loads all pass: 1272–1274 submissions = completions each, clock width 3.3–4.3 ms. 16/32-ping bursts still drop at the Pico's 256 B buffer (by design; credits prevent them). The older flashed image disarmed under the same load.
- **Decision:** the probe is the command link; WROVER retired from this path. Next: streamed kickflip on XR2 against the 20/20 fixed replay. Pico 2 (RP2350) build compiles, not yet flashed. Evidence: rig `PICO-PROBE-LINK-20261111/INDEX.md`.

## 2026-11-06 — Correct two-phone scope: collection, not dual inference (XERXES-UTILITY-20261106)

- **Ran:** operator clarification applied to hardware/system notes; previous dual-Model2 interpretation was agent error. No rig actions.
- **Result:** two collection phones need separate high-fidelity Pico executors and shared command transport/recording support. Only one phone needs the Model2 live loop; dual low-latency video/inference is not required.
- **Decision:** retain one-Pi/two-Pico target; test dual collection receipts + native recording/alignment, keep single-phone live-video qualification separate. No collection restart or purchase. [Record](experiments/XERXES-UTILITY-20261106.md).

## 2026-11-06 — Two phones must share one full Pi (XERXES-UTILITY-20261106)

- **Ran:** official Pi3B+ UART/USB specifications and existing wiring/video inventory review; operator makes simultaneous two-phone use a requirement. No rig changes.
- **Result:** target one shared Pi, separate Pico per phone; header PL011 serves one, second needs USB-UART/bridge path. Existing WROVER on Linux remains testable. Two-stream forwarding/Mac inference not qualified.
- **Decision:** no second Pi purchase. Test owned Pi then WROVER/Linux; wired video still needs per-phone NIC/host arrangement and shared LAN/Mac NIC. [Record](experiments/XERXES-UTILITY-20261106.md).

## 2026-11-06 — Actual learned outputs through receipt-backed Pico coordinator (PICO-COORDINATOR-20261106)

- **Ran:** transport-free coordinator/planner, actual plan-08 checkpoint + historical live review video through native Runtime/XR profile; synthetic80/160ms clocks and charged rig inference time. 347 related tests pass; no device actions.
- **Result:**6 neutral replans pass; extended run stops on first nonneutral suffix at protected y0.020;160ms profile stops late inference. ACK mirror/past receipts stay separate; pending CANCEL drain and4ms admission budget fixed.
- **Decision:** retain candidate, explicit stops and unchanged checkpoint; Pi UART and measured coexisting video remain required before phone deployment. [Record](experiments/PICO-COORDINATOR-20261106.md).
