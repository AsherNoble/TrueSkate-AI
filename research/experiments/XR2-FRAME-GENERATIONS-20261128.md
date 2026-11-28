# XR2 frame timing during stock gameplay

**Question.** Can the native Workshop movie be placed on the phone clock accurately enough to label timed Pico gestures?

**Result.** The surface generation identifies when ReplayKit sampled pixels two refreshes old. A further one-refresh ambiguity survived an actual Workshop push.

**Decision.** Keep native video as the reference. Test scheduled marker presentations, two timed reads of the same source buffer, and an independently visible Metal clock during gameplay.

**Next.** Require agreement on moving stock frames before the first timed-Pico admission.

**Link.** Known gesture → timed gameplay pixels → Model 1 labels → Model 2 control.

## Two timing effects

The paired Workshop diagnostic in run 08 showed older images in later ReplayKit packets. Some distinct game images appeared twice, two refreshes apart. Repeated observations removed a two-refresh ambiguity within a known marker period. The opening and closing physical presentation clocks still allowed two answers one refresh apart in gameplay. At native PTS 10.233 s, each answer agreed with its own bookend extrapolation to within 0.04 ms when calculated on integer refresh steps. Smoothly interpolating both clocks appeared to pass the 5 ms limit even though the interpolated answer lay between the physically measured candidates. The raw evidence is indexed under `repeat-frame-phase-08`.

In run 10, the ReplayKit extension recorded the backing IOSurface ID and its change counter before and after each pixel read. The output timestamp matched the original timestamp for all 3,574 received videos. Two surfaces provided 3,572 of them. The counter changed during 107 reads. For each surface the difference between twice its counter and the packet sequence distinguished two states. On 236 stable samples with regularly presented surrounding Metal frames, these states accounted for the observed image time to within 0.132 ms in the opening marker period. The saved waypoint view had moved nearer the door, so the scene guard stopped the push and there was no closing calibration.

Run 12 returned once to the existing Workshop waypoint. The original scene reference passed both before opening the picker and at dispatch. WDA acknowledged one 130 ms push. The rig retained 3,576 video samples. The counter changed during 146 reads. Across the full minute, 16 nominally identical surface generations produced inconsistent fingerprints and were excluded from the generation comparison. On each of the four calibrated surface states, the offset between source PTS and the phone's logged marker presentations changed by approximately 16.6 ms between opening and closing. The native marker fit had a maximum held-out error of 0.540 ms. Using only states calibrated during both native marker periods, 65 distinct game-image observations matched native pixels in order, including 38 adjacent pairs. None met the 5 ms combined timing limit.

The marker helper itself changed presentation latency. In the opening period, 295 of 296 logged Metal frames appeared two refreshes after their display-link target. All 298 closing presentations appeared one refresh after that target. This accounts for the size and direction of the shared shift at the endpoints. Its position within the gameplay interval is unknown. The next helper build requests a specific presentation time and retains the actual drawable presentation callback. [Apple Metal presentation timing](https://developer.apple.com/documentation/metal/mtldrawable/present%28at%3A%29)

## On-screen clock during gameplay

Run 11 tried a separate native-only measurement with a small Metal timing video in a Picture in Picture window over Workshop. The host requested PiP 37 ms before becoming active. It received no PiP-start delegate event and no Metal presentation callbacks for the window. No complete tag was visible in 990 native frames or in any of the three full-size screenshots. Ordinary foreground Metal markers remained measurable to 0.045 ms maximum held-out error. Retry once from an active, visible control. [Apple's supported iOS 18 Metal view](https://developer.apple.com/documentation/avkit/adopting-picture-in-picture-for-video-calls)

Bulk recordings and signed material are in `XR2-INVERSE-CORPUS-20261128` on the laptop and training Mac. The per-run folders retain source packets, native exports, phone logs and restoration evidence. None of these diagnostics admitted Model 1 examples.
