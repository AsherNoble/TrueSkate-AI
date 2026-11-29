# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

## 2026-11-29 — Fixed-coordinate selectors (M1-RECURSIVE-PILOT-20261129)

- **Ran** replaced OCR/template navigation with manually calibrated fixed XR2 taps, swipes and waits; exercised all six boards and four visible parks.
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

## 2026-11-28 — First Pico recording forecast from measured motion and video (XR2-FRAME-GENERATIONS-20261128)

- **Ran** moved seed 44’s actual USB contacts onto the compact schedule and replayed the exporter and episode selector with original frame times, measured receiver motion and run 19’s display error.
- **Result** at 0.402 ms assumed touch-anchor error, all 26 contacts and all three disjoint window lengths fit at four grid offsets. At 1.00 ms, 22 contacts survived and no set fit. One missing central frame in each training block also broke the 600-frame window.
- **Decision** keep the 42-second plan. Measure its own touch error and uninterrupted display spans in the physical run. [Forecast](experiments/XR2-FRAME-GENERATIONS-20261128.md#forecast-for-the-first-pico-recording)

## 2026-11-28 — Actual XR2 game timing recovered without a camera (XR2-FRAME-GENERATIONS-20261128)

- **Ran** two single-push rolling re-entries, comparing the original Workshop movie and actual drawable and physical refresh timestamps through each switch.
- **Result** distinct repeated-display patterns mapped 675 and 918 game presentations one-to-one to native frames. Run 19 held 752 verified consecutive frames within 1.101 ms, covering all three target window sizes.
- **Decision** run one compact 50:50 Pico plan with the same clock and independent touch anchors. Both timing controls used WDA. [Study](experiments/XR2-FRAME-GENERATIONS-20261128.md)

## 2026-11-28 — True Skate presents at 60 Hz while the native recording can skip a refresh (XR2-FRAME-GENERATIONS-20261128)

- **Ran** recorded one Workshop push and 18 s of verified game coast with two ReplayKit reads, native video and Apple Instruments display events.
- **Result** the delayed read removed all 15 marker reversals in 3,538 paired callbacks. The opening offset still missed the closing offset by 16.717 ms. Instruments measured 202 game presentations and a movie gap during uninterrupted game refreshes.
- **Decision** retain the game’s presentation clock and use a separately observable on-screen event to connect it to each native image. No new training examples qualified. [Study](experiments/XR2-FRAME-GENERATIONS-20261128.md)

## 2026-11-28 — A surface counter resolves two-refresh staleness but leaves one refresh ambiguous (XR2-FRAME-GENERATIONS-20261128)

- **Ran** recorded the buffer generation on XR2 during two bounded measurements, returned the existing Workshop waypoint and recorded one push. Inspected a separate native PiP diagnostic.
- **Result** 236 opening marker samples in run 10 agreed locally within 0.132 ms. In run 12 all four surface states shifted about 16.6 ms between bookends. None of 38 moving-frame pairs passed. PiP requested before app activation yielded zero visible tags.
- **Decision** test scheduled marker presentations, a delayed read of the same pixel buffer and foreground PiP activation before starting the Pico smoke. [Study](experiments/XR2-FRAME-GENERATIONS-20261128.md)

## 2026-11-28 — XR2 starts an authorized broadcast from the verified button (XR2-INVERSE-CORPUS-20261128)

- **Ran** tapped Start Broadcast once through WDA on the selected XR2 Frame Witness sheet, with a one-minute capture and no game gesture.
- **Result** XR2 authenticated the new stream 3.517 s after the tap. The rig retained 2,813 samples and a timed end. One opening marker went backwards despite a 0.0434 ms maximum error on the held-out forward changes.
- **Decision** use the automated tap for future bounded runs and keep this source excluded from label timing. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — ReplayKit revisits earlier frames during a Workshop push (XR2-INVERSE-CORPUS-20261128)

- **Ran** recorded one acknowledged 130 ms Workshop push using both capture paths and rechecked every adjacent marker pair in the earlier source-only recording.
- **Result** native marker error reached 0.483 ms on 98 held-out changes. ReplayKit marker IDs went backwards 23 times during paired capture and twice in the earlier source-only run. None of 52 consecutive matched moving-frame pairs agreed within 5 ms.
- **Decision** reject both recordings for label timing, retain native video as the reference and require ordered marker evidence before qualifying another witness. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — XR2 ReplayKit passes the phone marker clock check (XR2-INVERSE-CORPUS-20261128)

- **Ran** recorded the opening and closing marker periods from the running picker on XR2, using ReplayKit alone.
- **Result** the rig received 2,691 source video samples and missed 885 packets. On 165 held-out marker changes the maximum difference from the phone’s logged presentation was 0.011 ms.
- **Decision** record one guarded Workshop push through ReplayKit and the native recorder together. Require independent agreement on moving game frames before using this clock for training labels. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — Fresh XR2 control starts the recorder, source ends before markers (XR2-INVERSE-CORPUS-20261128)

- **Ran** opened a fresh control connection after the broadcast began and exported the short native recording.
- **Result** The 82 source frames ended 1.395 seconds before the helper relaunched. All 19 native frames showed marker 201 beneath an iOS broadcast error. No gesture ran.
- **Decision** keep the picker process alive for markers and test it first with ReplayKit alone. Check changing source markers on both sides of native recorder startup before sending any gesture. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — XR2 delivered timestamped ReplayKit frames (XR2-INVERSE-CORPUS-20261128)

- **Ran** started the signed ReplayKit extension on XR2 and recovered the final 976 video samples.
- **Result** The saved 16.249 seconds had continuous frame timestamps at 60.004 Hz. The control tunnel expired during the operator wait. This run has no simultaneous native movie or game gesture.
- **Decision** keep listening for the phone independently, then open a fresh control connection on broadcast start for the paired moving-game diagnostic. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — On-device screenshots miss the game clock budget (XR2-INVERSE-CORPUS-20261128)

- **Ran** timed eight XCTest screenshots inside stock True Skate, tried CoreDevice streaming, applied validation finger review revision 40 and passed one UIKit control through the rolling Model 2 minibatch.
- **Result** The fastest screenshot pair spanned 205 ms. CoreDevice returned zero frames. All 571 subframe position samples survived in the receiver control. Validation seed 18 has zero unassigned human contacts.
- **Decision** qualify ReplayKit on XR2. First admit 120-, 300- and 600-frame Workshop examples before training. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-28 — Reviewed 50:50 replay reached stock True Skate (XR2-INVERSE-CORPUS-20261128)

- **Ran** applied 20 finger decisions, tested both moving fingers and six triple orders, then replayed a reviewed 52-second schedule in Workshop. Measured screenshot timing and direct USB-to-UIKit clock transfer separately.
- **Result** 571/571 receiver changes and 24,988/24,988 stock USB reports completed. All triple orders cancelled. The motion-aware detector found all 18 calibration sweeps. Five closing marker codes and zero in-game clock witnesses left zero admitted episodes. Two isolated contacts predicted 967 held-out UIKit sample times within 0.402 ms in four helper recordings.
- **Decision** bracket the next stock replay with same-boot touch anchors, allow time for both markers and measure moving game-frame presentation. Use sequential schedules and the measured two-finger hand recipe. [Study](experiments/XR2-INVERSE-CORPUS-20261128.md)

## 2026-11-27 — Timed paths reach XR2 and change the Workshop trick (TIMED-PICO-PATHS-20261127)

- **Ran** compiled a sparse timed-path protocol, compared four UIKit touch-event logs, then recorded five matched Workshop pairs through the regular player.
- **Result** XR2 matched 1,620/1,620 timed positions. Each 78 ms flick reached the phone as 39 positions over 77.840–77.991 ms. Timed landed 5/5 upright, all HUD HARD FLIP. Legacy landed 4/5 upright, two HUD KICKFLIPs.
- **Decision** use timed playback for calibrated execution and hand transfer. Preserve landed legacy controls, isolate the flick, and keep training collection paused pending versioned admission. Original rig firmware restored and checked. [Study](experiments/TIMED-PICO-PATHS-20261127.md)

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

