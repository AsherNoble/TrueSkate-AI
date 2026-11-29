# First recursive Model 1 clips

**Question.** Can gameplay video recover when the index and middle touch, where they move through an overlap, and how long the spin control is held?

**Starting point.** The first calibrated Pico recording yielded three usable sequential-contact clips. The new teacher has only run a forward pass.

**Decision.** The original 50-clip review proposal was superseded by authorization for 600 accepted clips: 20 per park/skateboard combination across five parks and six active boards, without another manual review. Use 120, 300 and 600 native frames (about 2, 5 and 10 seconds). Train only after the complete corpus qualifies.

**Next.** The bounded overnight campaign is active in Inbound, which replaced the missing Workshop. The first complete 2 ms run yielded timing-qualified contacts but not all three clip lengths. Retry fresh plans without weakening admission.

**Link.** Known inputs on the phone → timed gameplay clips → Model 1 → proposed paths from expert videos → measured replays for the next Model 1.

## Training design

The first model includes two board fingers and the spin control. In later rounds each trained model labels more of the operator's original footage. Keep the source movie, teacher version, performer assignments where available, and whether each replay was procedural or human-derived. Train on the contacts actually delivered when the Pico replays a proposed path. An incorrect proposal can still produce a measured replay, while the question of whether it reproduces the human action remains open. Check transfer on held-out human originals and on unchanged in-game replays. Keep related versions of each original in the same split.

The target mix is about 50% random and 50% human-derived sequences. Report the resulting mix in clips and contacts as well, since one sequence can contain several contacts. The operator will specify the park counts and deck list. Cover the park and deck combinations once these are supplied.

The originally chosen five parks were The Workshop, Skateboard GB 2024, SLS 2016 Super Crown, SLS 2016 Newark and SLS 2013 Super Crown. The three SLS parks were drawn without replacement from the 11 arenas in `scripts/collection/collect_sls_xctest.py` using Python's `Random(20261129).sample`. The operator chose to exclude slot 05 while True Skate equipment sync differs between the iPhone 11 and XRs. The original 50-clip review proposal was nine each on slots 0 and 1 and eight each on 2, 3, 4 and 6. That proposal is superseded by the 600-clip booking described below. Each immutable skateboard is recorded as an integer slot in `config/skateboards.json`. The current camera-free capture route has only been verified in Workshop. Establish independent park and display-timing evidence at each new park before admitting its clips.

The earlier full-collection proposal was 525 accepted clips per park, 2,625 total. Slot 05 is excluded, leaving 30 active park/skateboard combinations. The authorized first collection is 600 accepted clips, 120 per park and 20 per combination. Mix lengths and input layouts across those combinations and split by recording and original human source. Decks wear naturally. The operator chose to retain their appearance in the native videos for optional qualitative review later, with no wear metric, per-stage quota or required grading step. The proposed model width is 12, giving 97,723 trainable parameters against 92,918 for the October command teacher. The current bounded booking supersedes the earlier 50-clip review.

The laptop and rig evidence folder `M1-RECURSIVE-PILOT-20261129/` contains the separate full three-contact and two-contact schedules. Each includes five random and five human-derived sequences per recording. The two-contact plans include board-finger overlaps and board-finger-plus-spin overlaps. Only intervals supported by measured contacts and displayed frame times count toward the final corpus.

## Receiver checks and scene

With distinct IDs in inactive USB slots, all six ordered pairs held for about 650 ms and ended normally without a spurious jump to the origin. All six three-contact orders cancelled. These were stationary positions measured in the signed helper.

The first moving helper replay after changing Accessibility Zoom delivered 17 starts and 17 normal ends. All 467 distinct USB positions had phone counterparts. Across the entire replay the phone reported approximately `x_phone = 0.8 × x_sent + 0.2` and `y_phone = 0.8 × y_sent`, consistent to within 0.00081 in normalized coordinates. The original coordinates failed validation, including the stationary anchors. A separate run after the operator software changed the Zoom switch to off recorded zero touches. The setting subsequently read on again, so its state throughout that run is unknown. Both are diagnostic evidence under `XR2-INVERSE-CORPUS-20261128/receiver-*-distinct-*` and `receiver-distinct-zoomoff-03`.

A genuine Pico three-finger double-tap restored 1:1 coordinates while the accessibility feature remained enabled. Four independent stationary points agreed to within 0.000397 in normalized coordinates. Repeating the moving qualification delivered 7,398 successful USB reports, 17 of 17 complete touches and all 467 distinct positions at their requested coordinates. Both board fingers individually, spin alone, both fingers moving together and either finger moving with spin passed. Across those layouts the worst independent input-time residual was 0.116 ms and the largest normalized position error was 0.000554. These are phone input measurements. Each game recording must establish its own display timing. Receiver evidence is in `receiver-zoom-identity-05` and `receiver-moving-identity-06`.

The current grip differs from the one used for the previous recording. The in-game menu identified deck slot 02. After returning to the saved start, fixed Workshop roof beams, arch windows and the closed door aligned with three earlier screenshots at zero pixel offset. A fresh post-menu still is the new park reference. The deck tip overlapped two of the older park-matching regions. Four separate scenery regions above the deck retain the existing texture and correlation thresholds. All 15 confirmed Workshop views passed, including two grip designs and the earlier moving dispatch. All 20 training frames from five other parks and all 11 menu or editor views were rejected. A narrow DIY toolbar required measuring the red controls in the occupied part of the toolbar row.

## First gameplay takes

The first seed stopped during a calibration swipe. A USB completion was still outstanding 2.504 ms after submission, and the Pico disarmed. The next Mac reservation was rejected after the stop. Seed 3202's movie stays in diagnostics. The sender now listens briefly after this failure to preserve the eventual completion and safety lift if they arrive.

On seed 3206, True Skate ran the entire 42-second input schedule. The Pico completed all 20,312 reports and all 6,224 scheduled state changes. The same-boot helper checks completed on both sides of the movie, the recorder stopped and its exact attachment was backed up and removed. The movie contained 2,831 frames in 52.078 seconds, or 54.36 fps. The display trace independently counted 2,290 newly displayed game frames in 45.046 seconds, or 50.84 fps. The longest uninterrupted stretch of native video lasted 155 frames. Four possible frame alignments prevented a unique whole-recording match. Neither take qualifies for the reviewer.

The 18 isolated index calibration swipes were identical to those in the accepted stock take 22. Both runs delivered exactly 200 USB reports and 200 identical ordered positions per swipe, at a median interval of 2.000 ms. Using each run’s own phone touch clock, we grouped physical display intervals by which fingers were down at the midpoint. During the calibration swipes, True Skate displayed 59.87 fresh frames/s in take 22 and 32.67 in seed 3206. In the intervening neutral intervals it displayed 60.01 and 58.99 respectively. Across the whole new schedule the rates were 59.07 with no contact down, 33.15 with one contact, and 29.48 with two. The same single-finger input produced different frame rates across recordings. The comparison leaves changes to the firmware’s contact encoding and phone or game state unresolved.

Over the 42-second dispatch, take 22 logged 2,519 game requests to present a Metal frame and 2,519 confirmed displayed frames. Seed 3206 logged 2,261 presentation requests and 2,107 confirmed displays. Another 154 callbacks carried status 3. During the identical calibration swipes, the game requested 59.58 frames/s in take 22 and 41.67 in seed 3206. It displayed 59.86 and 32.78 frames/s inside those same intervals. A frame displayed near a contact boundary can have been requested before that contact. The full-dispatch counts show deficits both before and after presentation was requested.

The signed helper also slowed during touch with unchanged candidate firmware. In runs 04 and 06 it replayed the same 17-contact plan. At the transformed viewport, its actual Metal presentation rates were 60.0, 59.8 and 59.2 frames/s during zero, one and two contacts. After restoring 1:1 geometry, those rates were 59.9, 51.4 and 51.3. The 95th percentile from a moving main touch sample to its UIKit callback rose from 6.55 to 22.11 ms. Temperature and other phone state were uncontrolled. The same-run four-point viewport check used only brief stationary contacts, so it cannot isolate the effect of changing the viewport on sustained motion. See `diagnostics/receiver-04-vs-06-frame-rate.json`.

The authenticated prelude screenshot and recorder start ruled out two of the four alignments, which differed from the helper clock by 3.78 and 37.66 seconds. The other two agreed with that clock within 0.50 ms and matched two separate parts of gameplay. Searching for supported portions between frame drops found at most 50 consecutive game frames. The shortest requested clip needs 120. Measured rates, USB counts and candidate intervals are in the pilot evidence folder under `diagnostics/stock-3206-vs-22-rate-by-input.json`, `stock-3206-candidate-settings.json` and `stock-3206-local-cadence.json`.

After the second take, the rig restored and verified the original Pico firmware and confirmed eight clock replies. The Mac subsequently lost communication through both interfaces on the USB Debug Probe. XR2 returned to its idle Home Screen. Retry with a responding probe and recheck gameplay frame rate on the next independently recorded seed. A separate attempt to test all three contacts together stopped before installing firmware. The private evidence folder contains the native movies, traces and `diagnostics/stock-3206-frame-support.json`.

## Recovery of the Mac-facing Debug Probe

XR2's own accessory inventory identified the target Pico twice during the Mac USB failure. Independently, the Mac could no longer read a USB descriptor or the Debug Probe's CMSIS-DAP information, and the Pico returned no serial clock replies.

| Software test on the training Mac | Observed outcome |
|---|---|
| Reset the existing probe, suspend and resume it, reset its downstream data port, then disable and re-enable that port | The OS accepted the supported transitions. Real USB control and debug requests continued to time out. |
| Turn the individual port's logical power off and back on | The stale macOS device and serial entry disappeared. The hub sensed a connected device again, but macOS could not enumerate it. |
| Cycle the second and first levels of the dedicated external hub, covering USB 2 and USB 3 | The subordinate hub chips returned with new registry identities. The Debug Probe stayed absent. The machine used built-in Wi-Fi and had no mounted external disk. |
| Switch all ten external user sockets off together, then isolate both cascade levels for six seconds | All ten reported off together. All 24 logical port-power bits were restored across the six hub chips. The probe did not enumerate. The software readings cannot measure voltage at the probe. |
| Request a driver-coordinated external hub re-enumeration and query the Mac's upstream root ports | macOS refused exclusive access to the external hub. Its two root-hub objects rejected a class request for downstream port status. The physical probe port and both upstream port services returned unsupported to macOS's normal rescan request. |

The phone-side Pico and the Mac-facing Debug Probe are separate devices. Updating the latter requires its own BOOTSEL button on this installed firmware. Its USB descriptors match early official firmware configurations without a remote reset interface. Raspberry Pi's later firmware includes recovery for some USB-controller stalls. Whether that fixes this unit remains open. The manufacturer image for v2.3.1 was staged as a regular file on the rig and its size and SHA-256 matched the GitHub release metadata. The software recovery did not change firmware on either board. The rig's SSH account lacked an unattended host restart grant. The graphical restart route required macOS user consent. [Manufacturer update procedure](https://www.raspberrypi.com/documentation/microcontrollers/debug-probe.html#updating-the-firmware-on-the-debug-probe) · [USB recovery release notes](https://github.com/raspberrypi/debugprobe/releases/tag/debugprobe-v2.1.0)

Evidence is in `M1-RECURSIVE-PILOT-20261129/software-recovery-3206/` on both machines. The `diagnostics/` folder on the laptop also contains the firmware source comparison and host restart preflight.

## Debug Probe update and zero-contact load test

On November 29 the operator held BOOTSEL on the Mac-facing Debug Probe. Its RP2040 flash identity matched the previously working probe at the same hub port. The rig backed up and verified the full 2 MiB of original probe flash, programmed Raspberry Pi's Debug Probe v2.3.1, separately verified the written image and read USB version 2.31 after reboot. Read-only SWD identified both cores in the attached RP2350. XR2 identified the Pico accessory independently. The collection software received 24 of 24 advancing clock replies with 1.867–2.477 ms uncertainty; an earlier SSH-launched series had two replies outside the existing 10 ms gate.

With the timed Pico image installed and the accessory confirmed on XR2, the one-second all-up test completed 819 of 819 submitted USB reports. The ten-second test disarmed after 5.227 seconds with a late-report fault. The ledger contained 2,437 submissions and 2,436 confirmed completions. The remaining report was unconfirmed. Every submitted report had all three contacts up. The median interval between completions was 2 ms in both runs. The full 4 MiB target image was then restored, verified against its backup, and the disarmed target passed a fresh clock check. No gameplay recording was started. The operator paused collection pending further instructions. Evidence is in `software-recovery-3206/manufacturer-upgrade-01/`.

## Recent trained models

All models below learned one moving contact at a time, without spin or finger identity. Counts refer to separate clips in training, validation and test.

| Model | Train / validation / test | Parks | Modal training cost (USD) |
|---|---:|---|---:|
| September straight-line model, 64×144 | 9,170 / 1,965 / 1,965 | Workshop, Skateboard GB 2024, SLS 2013 Kansas City, SLS 2015 Los Angeles, SLS 2015 Super Crown | About $6.30 across three training runs |
| October expanded straight-line model | 18,394 / 1,965 / 1,965, plus 907 from separate recordings | The same five plus Inbound, SLS 2013 Portland and SLS 2016 Super Crown | About $12.46 across three training runs |
| October isolated curved pilot | 320 / 30 / 80 | Macba | About $0.30, estimated |
| October trick teacher, epoch 46 | 182 / 28 / 40 | Workshop | $0.85 winning run, $1.28 for the entire experiment |
| Five-park command teacher | 1,820 / 390 / 390 | Inbound, Macba, SLS 2016 Newark, SLS 2015 Super Crown, SLS 2015 Los Angeles | $13.49 training |
| Command teacher fine-tuned with Workshop | 2,184 / 468 / 468 | The same five plus Workshop | $4.73 additional training, including the interrupted attempt |

On the paired human replay comparison the original Workshop teacher reproduced the reference trick in six of six trials. The six-park fine-tune landed five of six and reproduced the reference trick in three. Keep the original teacher as the human-video comparison. See [the Workshop experiment](MODEL1-TRICK-MVP-20261016.md) and the evidence folders `LEARN-REPLAY-PILOT-20261013` and `M1-COMMAND-RECOVERY-20261027`.

## Storage at the previous yield

The last sequential Workshop movie produced three usable clips. Its native movie, timing evidence and other files occupied about 266 MB, plus 344 MB of decoded training frames. At that yield 50 clips take roughly 10 GB with the training frames. Ten thousand clips take roughly 0.89 TB for originals and evidence, or 2.03 TB including the decoded frames. Actual yield, scene detail and clip length affect these numbers.

The training Mac had 153 GB available on November 29. Eight Modal volumes measured 48.35 GiB in total. Its largest volume measured 360.6 GiB in the October audit and had the same top-level entries in November, putting the estimate of storage remaining under the free allowance at 615 GiB. For larger collections, archive and verify native movies, receipts, clocks and admission labels together. Decoded training frames can be rebuilt. A 293.6 GiB historical PNG session is the largest identified candidate for cold storage. Its original needs a verified independent copy before removal. [October inventory](../history/MODAL_STORAGE_20261001.md)

## Equipment and park menu preparation

The six active numbered skateboard cards (0, 1, 2, 3, 4, 6) were each equipped on XR2 and verified by the green SELECTED marker, with an actual gameplay screenshot retained. The deck in slot 05 differed from the operator's iPhone 11 description; its observed black grip, black logo deck, silver trucks and white wheels prompted the operator to exclude it as a sync issue. The catalogue retains the intended description with that slot disabled.

The selector homes horizontally from the Customize carousel and vertically from the park list. It uses the game’s SELECTED and Current Location indicators, exact park-title crops and verified red play triangles. The other four requested parks were each loaded and visually identified. The Workshop was initially foreground, but could not be found after two full All-list scans and an Installed-list scan. The user reviewed five overlapping screenshots showing the uninterrupted top sequence immediately below Skateboard GB 2024.

The originally proposed full qualification was 108 ordered skateboard transitions and 75 ordered park transitions (three per pair, including self), plus four combined checks. After 50 verified transitions the operator reduced the target to 91 cases across 61 pairs: 30 randomly selected pairs twice and 31 once, using seed 20261129. Prior additional passes remain in the evidence. The six-board test uses Skateboard GB 2024 as its fixed park while Workshop route recovery is pending. A partial profile cannot authorize collection. Evidence: rig `M1-SELECTORS-20261129/`, including numbered discovery runs, reference screenshots, the private selector profile, and transition reports. Collection remains paused.

The final selector’s first complete 36-pair board pass and 14 further transitions passed consecutively. The 15-minute developer tunnel lifetime required bounded sessions; the reduced runner was started detached on the training Mac, with 33 accessible and 13 Workshop-dependent cases remaining and three available integration checks. `matrix-visual-03/qualification-reduced.json` retains the original report identity and every pass. `reduced-detached.log` and `reduced-summary.json` record its outcome. No gameplay collection was resumed.


## Fixed-coordinate replacement

The operator specified calibrated inputs without machine vision. The old recognizer's detached run ended at 59 successes and was stopped. The new profile records six rightward homing swipes and 230-point leftward swipes at 0.8 s per card, with a fixed SELECT position. Ten downward swipes returned the All park list to the top from beyond the deepest supported destination. Four park routes were measured, including two identical first swipes and successful loading of SLS 2016 Super Crown; Workshop was absent in the repeated top sequence. Slot 05 remains excluded. The two-hour window begins 08:23 UTC. Raw calibration and new qualification evidence live in the rig's `M1-SELECTORS-20261129/fixed-coordinate-01/`. Old passes do not qualify the new selector.


The fixed profile completed at 10:03:52 UTC, about 100 minutes after the start. Manual inspection confirmed 55/55 board and 23/23 accessible park transitions, all 52 accessible ordered pairs, 14/14 source setups and 3/3 combined checks. The report's 280 screenshot receipts matched their saved bytes. Median transition durations were 42.5 s for boards and 60.6 s for parks. The rig-local detached runner renewed its developer sessions, ended cleanly, and passed its disarmed Pico postflight. The lease was released and the tracked state invalidated until the next exclusive session. `fixed-coordinate-01/qualification.json` and `verified-summary.json` retain the results; the full campaign gate rejects this partial profile because Workshop is not available. Restore Workshop access, recalibrate the list if its order changes, and verify the remaining 13 cases and combined check before collection.


## Inbound replaces Workshop

The operator independently checked XR2 and confirmed Workshop remained missing after a game restart. The replacement is the existing installed UI name `Skatepark: Inbound`. This is now the first park in the five-park lineup and the proposed 50-clip pilot; no old Workshop data are renamed. The fixed route repeats the established home sequence, then performs the measured slow first upward swipe and six 540-point upward swipes, followed by PLAY at (357, 372). Inbound loaded with the black-grip slot 06. The four previous park routes, six board routes and selector implementation are unchanged. Carry forward the 78 passed transitions and three combined checks after verifying the old report and its 280 screenshot receipts; the new matrix is identical except for the replacement park. Evidence: `M1-SELECTORS-20261129/fixed-coordinate-inbound-01/`. Collection remains paused; the new park needs its own timing/admission evidence.


All 13 additional Inbound transitions, three extra source setups and the remaining combined check passed by 11:00 UTC. In total, the fixed selector has 55/55 board and 36/36 park transitions (61 ordered pairs), 17/17 source setups and 4/4 combined checks, with 331 screenshot receipts matched to their saved bytes. The full qualification gate accepts the profile. Median selection time for Inbound was 81.4 s. The Pico postflight passed and the rig was released, left in Inbound with skateboard 00. The original 78-case report remains intact. The five-park qualification is complete; no collection resumed.


## November 30 Inbound run

The operator authorized a bounded overnight campaign of 600 independently admitted clips across the 30 cells (five parks, six active skateboard slots), 20 per cell. No additional manual review is needed. Train only when the full new corpus qualifies; keep original human source families and recording descendants in one split. The earlier 2,625-clip proposal and 50-clip review are not the current booking.

The opt-in Pico candidate skips only already-completed redundant all-up repeats, retaining every active report, lift, required safety release and deadline. At the original brightness, a full Inbound attempt stopped on a USB report for an active contact that completed 4.265 ms after submission. The strict late-report guard remained in force. After the operator lowered XR2 brightness, a fresh attempt completed all 8,240 reports and verified all 6,360 expected state changes, with maximum lateness 2 µs. This is an observed improvement between runs, not a controlled conclusion about brightness.

The original native movie and display timing trace independently established the clock from distinctive held display swaps within the authenticated rolling re-entry and foreground game interval, then extended the match only to unique, ordered physical frame timestamps. They matched 2,923 fresh game frames, excluded one duplicate native-frame match and measured a maximum discrepancy of 1.390 ms. The game interval used for labels still begins at the guarded dispatch. The timing exporter admitted 23 contacts. Disjoint 300- and 120-frame windows qualified, but there was no eligible 600-frame window. The evidence is valid for those shorter windows; the first three-length smoke remains incomplete.

Continue at the tested 2 ms cadence, retry the smoke with fresh plans under the bounded booking, then collect toward the 600-clip quota; allow up to four disjoint clips per capture when eligible. The separate 5 ms physical-cadence fallback passed offline tests but has not been deployed or physically qualified. Model 1 still uses a 2 ms query grid. Rig evidence: `M1-RECURSIVE-PILOT-20261129/inbound-load-and-pilot-01/pilot-captures/recursive-05000/`; the earlier rejected attempt is retained separately.
