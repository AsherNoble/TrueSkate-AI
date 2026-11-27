# Timed touch paths on XR2

**Question.** Does sending original timed vertices restore the flick that the Mac's 60 Hz playback clipped, and how does it affect the six-contact Workshop routine?

**Result.** XR2's UIKit logger received all 1,620 distinct timed positions in order across 20 contacts. Four requested 78 ms flicks lasted 77.840–77.991 ms and visited 39 positions each. In Workshop, timed playback landed upright 5/5, all HUD HARD FLIP. Legacy landed upright 4/5, including two HUD KICKFLIPs.

**Decision.** Use the timed executor as the phone reference for known gestures and hand calibration. Preserve the landed legacy control for plain Workshop kickflips and keep historical recordings under their original execution contract.

**Next step.** Hold every other contact fixed and compare only the old and full-span flicks. A dedicated timed collector and label reader are needed before generating training examples.

**Project link.** Known gesture → labelled recording, Model 2 → executor → phone, and phone → Workshop verdict. [Original sampling study](PATH-SAMPLING-20261127.md)

## Implementation

The Mac retains each finger's timed segments, quantizes coordinates to the existing HID units, and sends short overlapping windows with a distinct motion packet version. The Pico uses its own 2 ms slots, preserves original vertices, sends the last position before lift and fills intermediate slots at their time midpoint. It rejects colliding same-finger vertices, gaps in coverage, and continuations that disagree with the frozen prefix. Independent fingers can overlap. Watchdog, USB timing, cancellation and protected-control checks remain active. The existing 60 Hz model and its command format remain available.

The known-gesture player accepts `--trajectory timed --baud 1000000`. Its evidence output records authored gestures, issued windows, actual submissions, completions and raw lift coordinates. The physical helper trials also retained both original schedules, the player summaries, independent serial/phone clock exchanges and UIKit's coalesced touch log.

Across five archived recordings (275 gestures), Python and the compiled C++ renderer agreed on all 228,000 report comparisons across overlapping windows. Against the earlier floating-point prototype, 206 of 41,983 in-contact positions differed by at most one HID unit per axis. The Pico 2 image built against Arduino-Pico 4.4.4 and TinyUSB 3.4.2. The original 4 MiB flash image was read and verified before programming. The new image passed eight disarmed clock exchanges and a one-second neutral diagnostic with 824/824 successful USB completions and zero finger-down reports.

## Measured on XR2

The signed UIKit app ran four traces in legacy/timed/timed/legacy order. Each format played the reference flick, an earlier audited bend, a hold and two overlapping fingers at four offsets to the Mac grid. The two new USB runs completed 7,356/7,356 reports. The two old runs completed 6,794/6,794. No submission interval fell below 2,000 µs. The largest changing-state submission delay from its scheduled board slot was 1 µs for timed and 6 µs for legacy. This measures board submission. The independent clock fit for the timed phone samples allowed down relative to USB completion between −3.34 and +3.62 ms across those contacts.

| Offset | Old UIKit contact | Old positions / path span | Timed UIKit contact | Timed positions / path span |
|---:|---:|---:|---:|---:|
| 0 ms | 65.866 ms | 4 / 64.1% | 77.937 ms | 39 / 100% |
| 4 ms | 65.963 ms | 4 / 64.1% | 77.909 ms | 39 / 100% |
| 8 ms | 83.961 ms | 5 / 85.5% | 77.840 ms | 39 / 100% |
| 12 ms | 84.026 ms | 5 / 85.5% | 77.991 ms | 39 / 100% |

UIKit recorded every down and lift in both modes. The position counts were 198/198 old and 1,620/1,620 timed, matched in order within 0.1331% in normalized XY (half a logical point per axis). For timed playback the largest phone-to-nearest USB position distance was 0.0653%. The completion path reached every timed endpoint exactly. These were observations in the helper app. Input consumption inside True Skate and a physical fingertip touching glass remain unmeasured.

| Gesture | Largest same-time source-to-completed-USB distance, old | Timed |
|---|---:|---:|
| Reference flick | 6.88% | 1.20% |
| Audited bend | 27.92% | 2.72% |
| Hold | 0% | 0% |
| Overlap, first finger | 1.64% | 0.20% |
| Overlap, second finger | 1.04% | 0.13% |

Each percentage uses Euclidean distance in unit-width, unit-height coordinates on the common contact interval. The 2 ms hold still introduces error during fast motion. The first helper startup sent zero touches. Reopening the signed app with a fresh launch fixed the clock handshake. A later Wi-Fi tunnel loss delayed export of the first timed trace. The exact 525,207-byte original was recovered, matched to its run ID and scored. The runner resumed with the two remaining traces.

## Workshop

The paired experiment uses the same reset, settle interval and six-contact recipe for ten attempts, alternating order within five pairs at 0/4/8/12/0 ms. The camera view after reset is compared across attempts. Saving the video frame arrival times alongside receipts allows review of the first catch and the landing tail. The game HUD identifies a named trick; grip-side versus trucks-side orientation and roll-away are judged from the video.

The start guard saw the launch fly-through and sent zero touches. After the ordinary gameplay view matched the known Workshop reference, all ten planned attempts completed. All ten clips decoded, all ten settled starts were retained, and the nine comparisons to the first settled view matched. I read the HUD and inspected the catch and roll-away frames, using earlier operator-scored clips to check the reading method. The operator previously disagreed with the HARD FLIP HUD on another batch. The table gives both my judgement of board orientation and the game's displayed name. [Ten reviewed attempts](../evidence/TIMED-PICO-PATHS-20261127/workshop-attempts.csv) · [Catch, roll-away and HUD frames](../evidence/TIMED-PICO-PATHS-20261127/workshop-review.jpg)

| Mode | Upright | HUD KICKFLIP | HUD HARD FLIP | Other | USB reports completed |
|---|---:|---:|---:|---|---:|
| Legacy | 4/5 | 2/5 | 2/5 | 1 OLLIE, upside down | 19,845/19,845 |
| Timed | 5/5 | 0/5 | 5/5 | — | 21,482/21,482 |

Both legacy plain kickflips used four flick positions and 64.1% of the requested travel. All five timed flicks delivered the full distance across 39 positions in 77.979–78.004 ms. The successful legacy trials had pop-to-flick gaps of about 118 ms. The timed trials ranged from about 108 to 110 ms. The pushes, pop and catch changed too. The observed outcomes establish a reproducible input difference and leave its cause open.

Use the timed player for execution diagnostics and as the hand's phone-received calibration target. Preserve legacy attempts 04 and 09 as plain-kickflip controls. The rig's original flash was restored and verified against the 4 MiB backup, eight disarmed clock exchanges passed, and the rig booking and temporary Wi-Fi services were released. Collection remains paused. The historical reader now explicitly rejects conflicting trajectory versions instead of silently interpreting a timed capture as 60 Hz.

## Prepared flick comparison

Attempt 09 supplies an upright HUD KICKFLIP control. Offline, the timed executor reproduced all 4,168 recorded board slots and all 98 state changes. A second schedule changes only the flick. It starts 18 ms earlier, lasts 78 ms instead of 66 ms, and covers the full path in 39 positions. Every slot outside that flick matches the control. Both schedules fit the packet limit at the saved board-clock phase (942 µs modulo 2,000). These follow-up schedules have only been tested offline.

Proposed next rig run: three interleaved pairs, about 15 minutes, from the same saved Workshop start. Score the HUD and catch orientation on all six attempts. If the control reproduces and the full flick changes the trick consistently, separate flick timing from distance next. If the control reproduces and both arms behave alike, isolate the pop next. If the control itself fails to reproduce, check the settled start and receipts before interpreting the flick comparison.

Private source data and per-contact results are in `TIMED-PICO-PATHS-20261127/` on the rig and evidence laptop. The helper runs are in `helper-abba-02`, with the complete scores in `comparison-final.json` and `source-outcomes.json`. The paired game capture is in `workshop-pairs-02`. The prepared schedules and their offline checks are in `isolate/` on the evidence laptop.
