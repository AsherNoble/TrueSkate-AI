# Validating the finger trail against native video and a camera

**Question.** Can the first visible finger glow give the Pico a reliable starting estimate for aligning gestures to XR2 video?

**Result.** A background-relative colour change hit all 26 marked starts. The existing orange threshold hit five inside their visible intervals, was late on 15 and missed six.

**Decision.** Use the background-relative onset as the experimental clock initializer. Keep the independent moving-trail requirements for training data.

**Next.** Add isolated, straight calibration sweeps throughout the proposed Workshop schedule and check their geometry offline before booking one phone smoke.

**Pipeline link.** Known Pico gestures → checked video labels → Model 1. The study used three saved XR2 Workshop recordings, in Explore mode.

## What the detector measures

True Skate draws a local glow at the finger position. On a moving stroke that glow leaves a fading trail. For this task the Pico already supplies an approximate time and screen location. The detector finds the first native video frame on which the glow appears there. A separate measurement compares the predicted path with the travelling front edge. Physical contact and the game's first input receipt remain unmeasured.

We compared two methods on the same decoded frames and nominal search windows, using the same clearance rule for the other finger.

- The existing rule counts saturated orange pixels within 12 logical pixels of the reported start and fires when the count rises by three above its baseline.
- The candidate measures average red minus blue inside the same circle, subtracts the surrounding 16–24 pixel ring, and compares the result with its own eight preceding frames. A rise of at least six intensity units or four scaled median absolute deviations, whichever is larger, must persist for two frames. The timestamp belongs to the first of the two. These constants were chosen before comparing with any marked frames.

The candidate and existing detector shared the current whole-recording coarse search window. The clock estimates and end measurements were made on disjoint gestures. Normal recording admission also has a first-frame brightness rule. The comparison fits both measurement methods with the same median estimator to isolate the effect of the onset timestamp.

## First visible frame

Two Codex visual observers reviewed the original pixels with the detector overlays hidden. They marked the last clearly absent and the first clearly visible native frames. A prediction counts from the frame after the last certainly absent frame through the first certainly visible frame, inclusive. Twenty-five intervals contained two possible frames and one contained three. These judgements are agent readings of a faint visual boundary. The operator did not label the frames.

| Native XR2 recording | Reviewed starts | Existing rule, within / late / missed | Background-relative, within / late / missed |
|---|---:|---:|---:|
| Nov 17 optical pilot | 10 | 2 / 6 / 2 | 10 / 0 / 0 |
| Nov 18 Workshop | 8 | 2 / 4 / 2 | 8 / 0 / 0 |
| Nov 26 Workshop | 8 | 1 / 5 / 2 | 8 / 0 / 0 |
| Total | 26 | 5 / 15 / 6 | 26 / 0 / 0 |

Neither method produced an early timestamp in the 26 examples. The existing rule missed all four reviewed stationary taps. On the 11 starts that stayed within the 12-pixel circle for the first 50 ms or until lift, it missed five and was late on the other six, by a median 67 ms beyond the latest visual bound. For the 15 starts that left the circle, five were within the interval, nine late and one missed. The candidate was within all 11 and all 15. A Nov 26 hold illustrates the difference. Frame 1730 was clear of glow, 1732 had a visible glow, the candidate selected 1731 and the existing rule selected 1738, 100 ms after the clearly visible frame.

Both methods emitted zero events across 13 visually clear no-touch windows. Four were quiet pre-gesture windows, three were gaps between pilot sweeps and six contained gameplay scenery in motion, including a rotating deck, wheels and yellow markings. The orange rule skipped one of the 13 for pre-existing orange. These short, selected controls exercise the known-location search.

Across every scheduled gesture in the three films, the two methods returned 106 and 127 timestamps respectively out of 129. Only the 26 marked starts have independent visual onset scores. The existing local decode reproduced all archived detection decisions for Nov 18 and Nov 26. Three of 38 Nov 26 timestamps differed from their archived frame by one. Using the archived timestamps gave the same within/late/missed counts on the 16 reviewed Nov 18/26 starts.

## Does the clock put a new gesture where it appears?

In the Nov 17 pilot, the observer marked the leading edge crossing screen centre on six complete horizontal sweeps. They covered 100, 300 and 600 ms in both directions. All six sweeps and four other marked gestures were withheld from the clock fit. The source was the successful Pico USB report at screen centre. We used the existing drift and half-frame convention. A separately estimated native-to-camera shift used 12 different moving trials. On the six held-out trials, the native/camera content registration differed from that estimate by 2–8 ms. Stationary taps were scored on native frames only.

| Held-out moving-edge measure | Existing orange onset | Background-relative onset |
|---|---:|---:|
| Crossing within the observed time interval, native and 240 fps camera | 0/6 on each | 6/6 on each |
| Absolute error to midpoint of camera interval, median / maximum | 31.2 / 42.5 ms | 5.0 / 9.3 ms |
| Absolute error to midpoint of native interval, median / maximum | 42.2 / 50.4 ms | 9.1 / 17.3 ms |
| Horizontal distance to the middle of the visually marked edge range, median / max across 12 native frames | 7.16% / 15.42% of width | 1.59% / 2.42% of width |

The candidate remained better when both methods used exactly the same 12 moving gestures as anchors (camera midpoint median 5.2 versus 31.2 ms). For all 12 native edge positions, a point within the visible edge range lay within 2% of screen width of the candidate prediction. Nine of 12 predictions were within 2% of the midpoint, versus zero of 12 for the existing rule. The range widths prevent a guarantee at 2% on any of these frames. The six sweeps are the independent units and the camera brackets span 12.5–37.5 ms. These comparisons support the choice of initializer on this footage. They do not establish an absolute physical-touch delay or accuracy on a new recording.

## Training-data decision

The Nov 18 run had passed the original onset initialization. The Nov 26 run had recorded four qualifying isolated bright onsets, below the eight required. In this paired comparison the candidate's onset offsets across the non-review, isolated starts had standard deviations of 9.2 ms on Nov 18 (30 starts) and 7.6 ms on Nov 26 (29). This describes the candidate's starting estimate. Independent moving evidence is still needed for every accepted region.

With the same whole gestures withheld from both methods, the existing rule and the candidate yielded respectively **1 and 3** agreeing moving tracks on Nov 18, and **0 and 2** on Nov 26. Eight are required. On the Nov 17 optical pilot the candidate supplied eight, but the opening third consisted of stationary taps and lacked moving coverage. None reached the pipeline's regional spatial admission. The six manually marked crossings above were a separate diagnostic. Collection remains paused.

We checked where the scheduled paths even allowed the moving-edge measurement. A track needs at least three geometrically eligible native frames spanning 31.3 ms before its colour or progression can qualify. At both measured clock estimates, each Workshop schedule offered only seven such gestures across the full recording (two in the first third, two in the middle, three in the last). After reserving the common evaluation gestures, five remained on Nov 18 and four on Nov 26. Varying the candidate clock by −8 through +8 ms in 1 ms steps left at most six and seven respectively after withholding. A more sensitive colour measurement alone cannot supply the required eight on these comparisons.

Preflight the next schedule offline with isolated, near-constant-speed sweeps in the first, middle and last third. Count the sweeps that still have enough eligible frames after reserving whole gestures for checking, and leave room for some edges to be unreadable. Keep the irregular gestures as training targets. If the schedule clears that check, the proposed rig step is one bounded recording to test moving fit, independent spatial accuracy and packing all three episode lengths (120, 300 and 600 frames).

Source revision was `codex/scene-policy` at `cd521741`. Source movies remain in the laptop evidence folders `PICO-TRACE-DELAY-20261117`, `PICO-CAMPAIGN-20261125` and `PICO-TIMING-REVIEW-20261126`. The `TRAIL-DETECTOR-20261127` evidence folder contains the visual marks, raw frame crops, paired scores, detector scripts and per-gesture clock and spatial checks.

## November 28 moving sweep confirmation

One stock Workshop sweep reached the warmth threshold at its origin for a single frame. Checking the following frame 8.625 logical pixels forward along the authored path recovered the onset at native PTS 4.606667 s. At the origin the second frame scored 5.00 against a threshold of 5.86. Forward it scored 28.85 against 5.68. The same-distance check in the opposite direction missed.

Allowing the second frame at the origin or the predicted point recovered 12/12 fit sweeps and 6/6 held-out sweeps, versus 11/12 and 6/6 at the origin alone. The other 17 frame decisions stayed identical. Across the historical November videos the combined rule retained all 26 marked visual intervals. Forward-only confirmation lost one overlapping curve. The 18 stock and 13 archived quiet windows produced zero alarms. None crossed the first-frame threshold, so these negatives give little information about how often a one-frame background flash could pass the new confirmation. Use both locations for exploratory visible-onset measurements. Private evidence and replay script are in `XR2-INVERSE-CORPUS-20261128/motion-glow`.

A separate stock-02 stress test chose 15,442 off-path windows from a deterministic time and position grid, using the issued schedule and a 96-logical-point clearance from all plausible recent paths. Of 124 windows with a first-frame crossing, 115 produced a false fixed-origin confirmation and 116 produced a false fixed-or-forward confirmation. The single added event was a visible door edge moving past the probe at 34.603 s. The overall per-window rates were 0.7447% and 0.7512%. The 116 flags clustered in ten of 23 two-second blocks. These overlapping windows describe one movie. Keep the detector tied to known command positions and approximate times. Selection, block denominators and checked native crops are in `motion-glow/control-stress`.

The exploratory detector is available as `trueskate_ai.collection.trail_glow.first_visible_glow`. Supply native PTS, a search window with eight baseline frames, the timed path and a callback that measures each logical-size BGR frame using `patch_warmth`. It returns the onset frame, the previous and first positive native timestamps, and which location confirmed it. Running the helper directly on frames from all four original recordings reproduced all 88 stored decisions. Training admission uses its existing methods.
