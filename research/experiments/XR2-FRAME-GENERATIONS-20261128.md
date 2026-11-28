# XR2 frame timing during stock gameplay

**Question.** Can the native Workshop movie be placed on the phone clock accurately enough to label timed Pico gestures?

**Result.** In a real XR2/Pico Workshop recording, 2,694 game presentations matched native frames. All 26 training contacts received labels. The largest one-sided timing uncertainty was 1.779 ms.

**Decision.** Use the three disjoint episodes from this recording to train the next Model 1. The 600-, 300- and 120-frame episodes passed the production loader.

**Next.** Run the prepared validation schedule, seed 18, with held-out human sources and fresh random paths. A second recording will test whether this timing transfers.

**Link.** Known gesture → timed gameplay pixels → Model 1 labels → Model 2 control.

## Two timing effects

The paired Workshop diagnostic in run 08 showed older images in later ReplayKit packets. Some distinct game images appeared twice, two refreshes apart. Repeated observations removed a two-refresh ambiguity within a known marker period. The opening and closing physical presentation clocks still allowed two answers one refresh apart in gameplay. At native PTS 10.233 s, each answer agreed with its own bookend extrapolation to within 0.04 ms when calculated on integer refresh steps. Smoothly interpolating both clocks appeared to pass the 5 ms limit even though the interpolated answer lay between the physically measured candidates. The raw evidence is indexed under `repeat-frame-phase-08`.

In run 10, the ReplayKit extension recorded the backing IOSurface ID and its change counter before and after each pixel read. The output timestamp matched the original timestamp for all 3,574 received videos. Two surfaces provided 3,572 of them. The counter changed during 107 reads. For each surface the difference between twice its counter and the packet sequence distinguished two states. On 236 stable samples with regularly presented surrounding Metal frames, these states accounted for the observed image time to within 0.132 ms in the opening marker period. The saved waypoint view had moved nearer the door, so the scene guard stopped the push and there was no closing calibration.

Run 12 returned once to the existing Workshop waypoint. The original scene reference passed both before opening the picker and at dispatch. WDA acknowledged one 130 ms push. The rig retained 3,576 video samples. The counter changed during 146 reads. Across the full minute, 16 nominally identical surface generations produced inconsistent fingerprints and were excluded from the generation comparison. On each of the four calibrated surface states, the offset between source PTS and the phone's logged marker presentations changed by approximately 16.6 ms between opening and closing. The native marker fit had a maximum held-out error of 0.540 ms. Using only states calibrated during both native marker periods, 65 distinct game-image observations matched native pixels in order, including 38 adjacent pairs. None met the 5 ms combined timing limit.

The marker helper itself changed presentation latency. In the opening period, 295 of 296 logged Metal frames appeared two refreshes after their display-link target. All 298 closing presentations appeared one refresh after that target. This accounts for the size and direction of the shared shift at the endpoints. Its position within the gameplay interval is unknown. The next helper build requests a specific presentation time and retains the actual drawable presentation callback. [Apple Metal presentation timing](https://developer.apple.com/documentation/metal/mtldrawable/present%28at%3A%29)

## On-screen clock during gameplay

Run 11 tried a separate native-only measurement with a small Metal timing video in a Picture in Picture window over Workshop. The host requested PiP 37 ms before becoming active. It received no PiP-start delegate event and no Metal presentation callbacks for the window. No complete tag was visible in 990 native frames or in any of the three full-size screenshots. Ordinary foreground Metal markers remained measurable to 0.045 ms maximum held-out error. Retry once from an active, visible control. [Apple's supported iOS 18 Metal view](https://developer.apple.com/documentation/avkit/adopting-picture-in-picture-for-video-calls)

## Paced markers and true gameplay

Run 13 requested explicit Metal presentation times. All 270 opening and 304 closing markers appeared two refreshes after their display-link target. Two stable buffer states transferred across both native marker periods. All 25 adjacent image pairs from the interval between helper visits agreed within 0.486 ms. Inspection of the native movie showed why this alone cannot qualify game timing. Twenty-three pairs came from iOS switch animations. Only two remaining pairs were close to the end of the coast. The stock verifier now restricts both frames to a measured interval of foreground gameplay, tied to the original recording and checked against its pixels.

Run 14 started the Metal PiP view from its active, visible button. The native movie contained the overlay on 1,028 of 1,105 frames. Marker 185 then stayed in the game screenshot. The phone logged no positive PiP presentation for 11.316 s, through the return to the helper. The suspended marker cannot time gameplay.

Run 15 retained one 130 ms WDA push, two Workshop screenshots, 24 foreground checks over an 18 s coast, both source reads and the original 1,883-frame native movie. A 7 ms absolute wake target and an optimized pixel read gave 3,538 paired observations inside the 12 ms callback budget, compared with 138 on the prior 10 ms target. The same early reads reversed nine times at opening and six times at closing. The later reads never reversed. Their maximum held-out error was 0.552 ms under a single sloped fit. Applying each end’s measured offset to the other gave 16.717 ms maximum error. The native recording also failed that check at 17.440 ms. The opening helper presented all 289 markers three refreshes after their display-link target. All 310 closing markers arrived two refreshes after it. The requested presentation time alone did not prevent a queue-depth change.

## True Skate’s actual presentation timing

A short Apple Instruments trace linked 203 positive game drawable timestamps to 203 hardware display swaps in standalone Workshop play. The kernel trace record arrived 0.049–0.210 ms after the game’s recorded presentation time. The game callback itself ran 0.274–6.104 ms later. Retain its reported presentation timestamp for comparisons.

During the separately recorded run 15 coast, the same trace recovered 202 game presentations and 202 display swaps. All 201 intervals were 16.652–16.680 ms. The native movie had a 31.65 ms gap while the game continued refreshing. Of the 200 overlapping movie frames, 133 had no measured game presentation within 5 ms of the native clock predicted from the helper markers. The nearly regular cadence allowed different whole-refresh assignments to fit after shifting the intercept. The archive records the game, display and ReplayKit buffers as three separate surface pools.

The next camera-free test uses an ordinary pre-encoded PiP video, whose playback can continue in the media service when the helper is suspended. A native screenshot at each end bounds the genuine game interval. The accompanying Instruments observation covers the app switches and gameplay. A playback schedule is evidence about the player. Training still requires a unique association with the actual presented game image.

## A camera-free clock for the moving game

Run 16 verified that a finite coded video keeps playing in ordinary PiP while True Skate is foreground. It decoded 625 sequential codes in the conservatively bracketed game interval. The player schedule could miss the other bookend by 15.303 ms. The actual board sat still, so internal game hitches could not identify the displayed game picture. Run 17 checked the attachment keys on the extension’s own video buffers in both helper and game. The 17 exposed fields were constant and provided no advancing frame identity.

Runs 18 and 19 started native video on the Workshop game and sent one guarded 130 ms WDA push before briefly activating the ordinary marker helper. When the game returned, the board was still rolling. The phone’s display driver reported instances when it repeated exactly the same physical swap. The original video encoded each hold as a longer frame duration. Matching the lengths and spacing of two different holds gave a unique answer while the floor moved in four widely separated image regions. Fixed-position controls matched the authenticated game screenshot at both ends of each hold. Competing alignments, a static game and app-switch snapshots are rejected.

| Measurement | Run 18 | Run 19 |
| --- | ---: | ---: |
| Distinctive native holds, 18 decoded images apart | 50.000 and 66.667 ms | 50.000 and 100.000 ms |
| Consecutive native images assigned to game presentations | 675 | 918 |
| Longest uninterrupted span inside verified foreground screenshots | 500 frames | 752 frames |
| Maximum discrepancy including physical clock check | 1.5793 ms | 1.1008 ms |
| Continuous window lengths available | 120, 300 | 120, 300, 600 |

The first recording had two and three consecutive repeat refreshes at the respective holds. The second had two and five. Each assignment predicted the opposite hold within 0.035 ms before checking every other image against the game clock. The software breaks support at mismatched refresh counts, cuts gaps out of training windows and independently verifies the original movie, display trace, screenshots and timestamps.

Nine driver records during each push also carried an input-event timestamp on the same display swap. Input-event to on-screen presentation was 41.044–41.444 ms in run 18 and 57.238–67.234 ms in run 19. Median input-to-driver-queue time changed from 26.10 to 44.30 ms. The trace has no contact identity or touch phase. Use the Pico’s own completed reports and UIKit anchors for those labels. Both recordings were WDA diagnostics and produced zero Pico training examples.

## Forecast for the first Pico recording

We moved the actual USB contact trajectories from the earlier 52-second seed-44 replay onto the proposed 42-second schedule. The forecast used that movie’s 3,507 original frame times, its measured transport clocks, the four receiver calibrations and run 19’s 1.1008 ms display bound. The maximum held-out moving-sample errors were 0.122 ms for index and 0.402 ms for middle. We assumed the new display trace covers both training blocks and tested four offsets across the 2 ms label grid. The new recording must establish its own clock and timing coverage.

With an assumed 0.402 ms maximum error at the new stock touch anchors, the production exporter retained all 26 training contacts at every tested offset. The production selector found three disjoint windows of 600, 300 and 120 frames. At the first offset, 0.75 ms retained 24 contacts and all three windows. At 1.00 ms, 22 survived and the three windows no longer fit. Removing one native frame at the centre of either training block still allowed all three lengths at 0.402 ms. Removing one there in each block left all 26 contacts but prevented a 600-frame window. Run the unchanged schedule and inspect the measured touch residual and continuous gameplay intervals if admission fails. The executable forecast and results are in the evidence folder under `stock-pico-ready-20/forecast-first-stock-smoke.{py,json}`.

## First admitted Pico gameplay

Run 22 used the existing 10-port USB hub. The sender ran from a fresh desktop launch with its reservation timestamp taken after reading receipts. The rig verified the Pico accessory and eight same-boot clock replies before arming. All 20,274 stock USB reports completed, and all 5,894 scheduled state changes matched the receipts. The largest delay against the Pico's 2 ms playback grid was 1 µs. The rig restored and verified the original firmware after the recording, checked the disarmed board and left the recorder idle.

Four helper taps before and four after gameplay bracketed the movie on the same Pico boot. One opening tap and one closing tap fitted the mapping from completed USB time to phone-assigned touch time. The other six supplied 12 withheld press and lift edges across 74.315 s, with 0.0962 ms maximum residual. Earlier moving-contact qualifications supplied the individual finger path and time errors. Across 2,250 path samples in the new movie, the largest one-sided label timing uncertainty was 1.779 ms. The worst combined position and timing bound was 1.676% in normalized screen coordinates.

The 52.06 s movie contained 3,110 native frames. Four rolling display holds uniquely placed 2,694 game presentations on native frames 313–3006. The verifier uses the guarded prelude screenshot for those early holds and the separate dispatch screenshot for the player interval. Nine pairings of unrelated recordings failed to reproduce the multi-hold match. Within the guarded gameplay interval, two consecutive spans of 1,320 and 1,273 frames each verified to a maximum 1.2663 ms discrepancy, including the physical clock check.

The 42-second plan contained five human-derived sequences and five random sequences, comprising 21 human-derived and five random contacts. All 26 training contacts qualified with finger assignments, nine index and 17 middle. The exporter withheld all 18 calibration sweeps. The three training episodes are disjoint within this one recording. Frame numbers start at zero.

| Native frames, inclusive | Frames | Complete contacts | Human-derived / random |
| --- | ---: | ---: | ---: |
| 866–1465 | 600 | 11 | 8 / 3 |
| 1905–2204 | 300 | 9 | 9 / 0 |
| 2205–2324 | 120 | 3 | 3 / 0 |

The laptop and training Mac each rebuilt the labels and bundle from raw evidence. Both production loaders read nine batches and 8,472 distinct 2 ms queries. All contact targets, usable intervals, native frame times and selected episodes agreed exactly. An ordinary CPU forward pass and loss on the laptop’s first batch were finite. This check performed zero parameter updates.

The independent bundles had different file digests. Their fitted timing residuals agreed to better than a nanosecond. Across all 343,941,120 decoded RGB values, the mean absolute difference was 0.435 on a 0–255 scale. In 98.94% of values the difference was at most one level. The maximum was 22. Copy the complete bundle when an experiment needs identical image bytes. The cross-host comparison and both bundle digests are in the private index.

During the 42-second schedule, 791 driver samples identified an OS input timestamp and the corresponding panel presentation. Median elapsed time was 37.621 ms, with 5th–95th percentiles of 35.281–53.755 ms. The individual stage medians were 23.486 ms from input to driver queue, 1.689 ms from queue to display programming and 13.233 ms from programming to panel presentation. Each median summarizes its own distribution. The trace provides neither a finger identity nor the game's simulation tick.

Bulk evidence is in `XR2-INVERSE-CORPUS-20261128/stock-pico-display-clock-22/` on the laptop and training Mac. The private index maps the original movie, receipts, phone and display clocks, labels, packed episodes and loader audit. The other recordings described here remain diagnostics.
