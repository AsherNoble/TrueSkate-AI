# XR2 frame timing during stock gameplay

**Question.** Can the native Workshop movie be placed on the phone clock accurately enough to label timed Pico gestures?

**Result.** XR2 now exposes True Skate’s actual drawable presentation times. Delaying the ReplayKit pixel read removed reversals. An independently measured one-refresh ambiguity still prevents a precise link between each game image and its presentation.

**Decision.** Keep native video as the reference. Use game-owned drawable timestamps and physical display swaps to check the native video. Retain the delayed read for source images. Test a coded media layer while the game is in the foreground.

**Next.** Require agreement on moving stock frames before the first timed-Pico admission.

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

Bulk recordings and signed material are in `XR2-INVERSE-CORPUS-20261128` on the laptop and training Mac. The per-run folders retain source packets, native exports, phone logs and restoration evidence. None of these diagnostics admitted Model 1 examples.
