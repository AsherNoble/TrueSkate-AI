# How much of a gesture survives the Mac's path sampler?

**Question.** Do the timing and position errors seen in XR2 audits begin when the Mac converts the authored path into Pico commands?

**Result.** Yes for the clipped paths. The 60 Hz sampler turned a 78 ms flick into four distinct positions spanning 64.1% of its distance. XR2 received it as a 66 ms contact. Two saved Workshop schedules lost over 2% at a start or end in 28/99 contacts.

**Decision.** Preserve the source timestamps, both contact edges and every authored vertex in a versioned Pico command. Evaluate the path against the Pico's 2 ms clock. Keep separate records of the requested path and the path that reached the phone.

**Next step.** Implement the offline-tested rounding rule, then compare it with the existing executor in the XR2 touch logger before judging Workshop landings.

**Project link.** Known gesture → labelled recording and Model 2 → phone/hand. This gives the rolling policy and future hand a measured execution target. It also prevents a review overlay from treating commanded but unsent motion as a training label.

## Where the loss occurs

On `codex/scene-policy` at `cd521741`, `pico_gestures.position()` evaluates straight segments between stored, timed vertices. Curves have already been represented as polylines by this point. Both the collector's `knots()` and the kickflip player's `routine_knots()` evaluate positions only at 60 Hz. A contact beginning between ticks first appears partway along the path. A contact ending between ticks keeps its last sampled point until lift. The Pico receiver assigns each successive knot its implicit 60 Hz time, rounds that up to a 2 ms report slot, and repeats the previous state between knots. The historical coordinates themselves have four decimal places.

In XR2 helper flick 13, the source moved from (0.5605, 0.4946) to (0.8318, 0.5314) over 78 ms. The first Mac sample was 16.33 ms into the stroke at (0.6173, 0.5023). The last was 11.67 ms before the end at (0.7912, 0.5259). The completed USB reports spanned 66.00 ms from down to first neutral. UIKit measured 66.03–66.10 ms across four repeats. The phone reproduced all 200 successive distinct positions in the twelve moving strokes in order. [XR2 measurement](INPUT-TIMELINE-20261127.md)

The November 11 physical replay provides an independent clock-phase test on the same flick. With 0, 4, 8 and 12 ms phase offsets, first-down to first-up USB durations were 66.0, 66.0, 84.0 and 84.0 ms, with 4, 4, 5 and 5 distinct positions. Earlier 62/80 ms figures used the last repeated down report as their endpoint. Compiling the retained original 2 ms fixed-routine code on the laptop produced 39 distinct positions and a 78 ms contact. That compiled result is an offline control.

I also swept 1,000 placements of the 60 Hz grid within a tick. Even the placement with the fewest endpoint misses left 15/53 on Nov 18 and 4/46 on Nov 26 outside 2%. On Nov 18 even ideal interpolation between consecutive old samples missed 28 of 353 bracketed interior vertices by over 2%, across 14 gestures. Nov 26 had zero of 272. Retiming the whole recording or smoothing existing points cannot restore the missing information.

## Alternatives replayed on original commands

I reconstructed all 3,186 scheduled states in each of the Nov 18 and Nov 26 XR2 Workshop recordings. All 927 and 1,168 changing states matched Pico submissions, with at most 6 µs of timing discrepancy. Candidates below are offline on the same board clock. Two additional previously audited recordings and the 20-contact native helper recording were checked separately.

| Command supplied to the Pico | Contacts with a start or end error >2% | Contacts with a same-time position error >2% | Worst same-time error |
|---|---:|---:|---:|
| Current 60 Hz positions, held between updates | 28/99 | 62/99 | 28.01% |
| Interpolate those same positions every 2 ms | 28/99 | 31/99 | 10.54% |
| Pin the endpoints on the old 60 Hz grid | 0/99 | 63/99 | 32.33% |
| Evaluate the original path at each 2 ms report | 0/99 | 7/99 | 3.48% |
| Preserve endpoints and bends, round touch-down and lift to nearest 2 ms slot | 0/99 | 5/99 | 2.58% |

The last row emitted *exactly* the stored start, bends and last position on all 99 paths. For each interior vertex, reserve the report interval containing it. Elsewhere, report the source position at the middle of that interval. Send the final position in the last down report and lift separately. Rounding contact edges to the nearest slot keeps each edge within 1 ms on a prequeued path. Contact-duration error on those recordings went from −15.83…+14.77 ms to −1.71…+1.54 ms. Helper flick 13 becomes 39 positions, full travel, 78 ms, and at most 0.96% same-time position error in simulation. USB and UIKit delivery of this candidate still need measuring.

I also tested the edge-placement tradeoff. Requiring both edges to occur on or after the request left 8/99 over 2%, with a worst error of 3.48%. Enclosing the whole request between down and lift left 1/99 over 2% but lengthened contacts by up to 3.82 ms. Use nearest-slot edges for preplanned playback first. A live action may only use slots it can still reach.

Distance is Euclidean in normalized x/y coordinates, each axis scaled by its own screen dimension. The exact same-time comparison covers every interval in which the source and candidate are both down. The intended path is linear and the reported position constant between boundaries, so checking both ends of each interval gives its largest error, including immediately before a change. Down/lift and duration are scored separately. The five misses were one straight, two curves and two waypoint paths from Nov 18. They remain in the result. Two percent is a diagnostic scale informed by the earlier WDA experiment on a different recipe and phone. The XR2 landing tolerance is open. [Earlier outcome test](KICKFLIP-TOLERANCE-20261015.md)

## Which audit observations this explains

| Audited gesture | Requested start to first transmitted point | Requested end to last transmitted point | Worst same-time path error, current → prototype |
|---|---:|---:|---:|
| Clip 01, gesture 6 | 23.07 logical points | 74.84 logical points | 24.15% → 2.99% |
| Clip 10, gesture 73 | 22.70 points | 61.17 points | 9.82% → 1.34% |
| Clip 10, gesture 74 | 41.38 points | 10.59 points | 9.12% → 1.23% |

The gesture IDs above are the audit's original zero-based indices. Distances in points use XR2's 414 × 896 logical coordinates. Across the two complete recordings the nearest-slot candidate reduced same-time misses from 60/74 to 4/74 and from 65/82 to 8/82. These two recordings were selected because they had reported faults.

The review overlay dropped a further 70.82 and 37.56 points from the starts of clip 10 gestures 73 and 74 *after* the Pico had sent them. Refitting the video clock on unchanged clip 01 reduced one measured lead from 84.41 to 9.32 points. The slow-start glow effect also survives measuring from the actual board down. The 77.1% median flick span in the Model 1 teacher audit came from the separate 2 ms fixed routine. These observations need their own explanations. See the Nov 16 label-cause and Nov 17 timing-recovery records on `codex/scene-policy`, and the [teacher audit](PIPELINE-READINESS-20261124.md).

## Proposed implementation and decision

1. **Known paths first, 1–2 engineering days, offline.** Add a versioned command carrying per-finger timed vertices, down and lift in one board-clock epoch. Implement a reference encoder and run identical traces through the C++ receiver/executor. Use the existing 2 ms reporting opportunity and nearest-slot rule. Include two-finger overlap, holds, spin, short taps, corners, cancellation, watchdog release and rolling-plan replacement. Detect same-finger requests that cannot fit distinct reports and expose the conflict. Check safety bounds, deadlines and the locked portion of each live plan. Keep the old protocol, decoder and recorded schedules readable. Retain a separate original-firmware control.
2. **Bounded XR2 helper comparison, proposed 20 minutes of rig time.** Alternate current and new playback at four clock phases. Include the reference flick, an audited fast bend, a hold and a two-finger overlap. Use recordings under one minute. Compare desired vs scheduled slot, completed USB state and coalesced UIKit samples on the existing calibrated clocks. Check for every expected down/lift, the distinct positions in order, both endpoints, and any missed deadlines. If USB disagrees with the simulator, fix the encoder/receiver. If USB matches and XR2 merges positions, quantify what XR2 actually receives before using it as the hand target.
3. **Workshop consequence, proposed 20 minutes of rig time.** From the same saved start, alternate five matched pairs of the existing and new six-contact routine with order balanced as closely as five pairs permit. Keep the untouched 2 ms reference available. Count every outcome, including unreadable clips. Compare plain kickflips and catch orientation beside the command discrepancies. If the new path reaches XR2 and preserves or improves landings, use it for known-gesture collection and run the existing admission checks. If landings worsen despite better fidelity, preserve the landed control and isolate pop/flick timing before changing collection. If outcomes are mixed, keep both versions and use the verified path for calibration only. No paid training or external camera is needed for these checks.

On adoption, store original commands, versioned scheduled reports and returned execution traces separately. Replay old labels under the version they actually used. A live 60 Hz checkpoint outputs only frame states. It can use the new transport, but recovering subframe intentions requires timed action targets or another source of timing information. Use phone-received paths when comparing the physical hand.

Private reproducible comparison, per-gesture results, phase checks and flick plot are in `PATH-SAMPLING-20261127/` under the laptop evidence root. The input archives stay in place. The design's separation of target position, action duration and executor interpolation also has a precedent in [W3C WebDriver pointer move](https://www.w3.org/TR/webdriver2/#dfn-perform-a-pointer-move).
