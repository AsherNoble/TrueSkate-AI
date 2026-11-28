# Human replay sources and timed XR2 labels

**Question.** Can varied human play supply replay paths for a three-track Model 1, and how closely do the recorded frames and touch samples agree on XR2?

**Result.** Recovered 68 varied-play originals with their previous labels. The first reviewed solo-finger replay paths reached XR2 with all 571 position changes across nine receiver probes. All six three-finger orders cancelled.

**Decision.** Include previously reviewed, usable excerpts of varied play in the sampler. Keep a separate record of which finger performed a gesture. Require evidence from inside a stock-game recording before admitting a timed training clip.

**Next.** Use the reviewed solo-finger replay schedules in Workshop. Measure stock-game frame time independently and investigate the two-finger release defect and three-finger cancellations.

**Link.** Expert video → timed human replay → recorded game frames and input targets → inverse Model 1 → Model 2.

## What was in the footage

The October 26 Workshop intake in `SCENE-PLAYER-20261018` retains 68 distinct original human videos, 95 groups of consecutive actions and 1,402 proposed gestures. The previous review marked 59 groups usable, 33 unchecked, two incorrect and one incomplete. The old smaller selection covered 30 of these movies and 112 gestures. The other 38 movies contribute 1,290 proposals. Five of the 1,402 proposals lack coordinates. Review verdicts and earlier split assignments travel with the originals. A previous usable path still needs a separate anatomical label if the performer’s finger matters.

The live reviewer includes those 68 movies alongside 168 routine originals and one separately archived, operator-checked Workshop 360 flip. The 360 flip has eight reconstructed strokes on its original 265-frame timeline. Its training split is unknown, so it is available for review only. The operator's middle–middle–middle–index–middle–middle rule applies to the identified three-push kickflip sequence. Mixed-play footage starts with its historical path labels and open finger assignments. The reviewer saves direct choices separately from inferred roles. It can loop a single gesture or play the whole original for context.

In five prepared training schedules, 40 sequences are random and ten are human-derived. Six of the ten use varied play, two come from nominal routines and two from previously failed routines. The six varied excerpts contain 20 distinct gestures from five original movies. For example, gestures 14–16 of `workshop-clip-0042` occupy 8.16–9.37 s of the original. A second set of five training schedules tested the requested 50:50 mix. All five passed offline safety, timing and window checks. They contain 25 random sequences and 25 human excerpts from 23 distinct originals. Fifteen excerpts come from varied play (12 previously rated usable and three unchecked), five from nominal routines and five from failed routines. The planner now defaults to 50% at the command line. Both sets await game capture.

The operator's screen recording showed clip 0042 stuck at frame 477 with a green overlay over an empty stage. The reviewer now displays JPEGs decoded from each original at its native frame times. It holds the last displayed image when paused and uses the full-resolution frame for stepping. A separate Chrome test profile displayed the board and park and advanced through the original clip even with native video playback disabled. A second regression compares the rendered pixels with individually identifiable source frames through pause, resume and stepping.

## What the phone received

Two bounded XR2 measurements used the signed input helper and native video. Each sent nine contacts and completed all 4,146 USB reports. Both reference flicks reached UIKit with 39 distinct positions, lasting 77.993 and 77.897 ms. Both moving fingers could press and lift together, and the fixed spin contact worked on its own. On one slow stroke the phone reported 117 distinct positions for 190 tiny position changes sent. Keep source, completed USB and received path distinct.

Adding the fixed spin while both moving contacts were down cancelled both active UIKit touches in each run. UIKit delivered eight starts, six normal ends and two cancellations per run. Turning off the helper's standard three-finger editing interaction for the second run produced the same result. The cause and the stock game's own handling remain open. The rig's original firmware was restored and checked after each run.

A visible marker identified the actual presented Metal frame. Across both native movies, all 1,218 frames decoded to a unique marker and all 1,250 measured UIKit samples matched one captured helper frame. Held-out presentation-time fit errors reached 0.013 and 0.0221 ms in these movies. Using only USB completion and the independent clock exchanges, 624/972 and 583/972 position or contact changes could be assigned to one native helper frame even assuming zero extra delay between USB and the touch sample. Absolute uncertainty is larger near frame boundaries. Applying Instruments over the existing Wi-Fi connection yielded zero stock-game runs. A helper's presented frame has known content and time. A training label for stock gameplay needs separate evidence tying its native image to device time and an uncertainty interval for the completed input.

The offline training path preserves independently timed moves and press/lift edges on two moving finger tracks and a fixed spin. A 2 ms target grid preserves subframe edges and can export the three tracks to the rolling policy. Forty recorded control gestures round-tripped through this target representation. Learned performance on stock gameplay is unmeasured. No new bulk collection or paid training ran.

An offline check on two archived 25 fps Workshop review movies searched the entire recording for each frame during the two seconds before its first trick score. The existing image matcher uniquely recovered all 102 queried frames and all 100 adjacent pairs. These were exact copies of decoded frames. The next timing experiment needs independently acquired, phone-timestamped images of moving gameplay in the same native recording.

## Reviewed replay and contact-order measurements

The operator assigned 13 varied-play gestures to middle and five to index. Two detections in clip 0068 (gestures 3 and 7, one-based) were invalid. All 18 confirmed originals appear in five training plans, alongside routine excerpts using the operator’s three-push kickflip rule. Each plan has five human-derived sequences and five random sequences. Together they contain 105 human-derived and 27 random training contacts. Eight scheduled varied contacts come from groups whose original segmentation is still marked unchecked. The first plan, seed 44, uses nine distinct manually assigned gestures. The plans preserve the original split.

A nine-second signed-helper test sent each finger’s fastest reviewed path from seed 44, slower strokes, faster probes, a moving pair and a solo spin. XR2 matched all 571 completed position changes, including 50/50 on the actual index path and 60/60 on middle. Both solo fingers also reproduced probe speeds above 19 normalized units/s. Measured UIKit sample time minus USB completion lay within −2.59 to +3.38 ms across the solo probes. The largest spatial deviations were 0.00063 and 0.00065 in normalized coordinates for index and middle. These are receiver results. Stock gameplay has a separate video clock.

All six ordered pairs ended normally in a separate 25-second run. In the two pairs with index held first, UIKit reported the held finger at (0,0) for one 2 ms report just after the other finger lifted. In all six three-finger orders the third down cancelled the first two. UIKit delivered the third finger’s begin callback 512–515 ms after its sample timestamp, then also cancelled that contact. The Pico completed all 12,068 HID reports and all 60 specified edges. This rules out arrival order as a fix and leaves the cause of the triple cancellation open. Use sequential contacts for the first stock-game run.

## First robot-hand reference

The signed XR2 helper registered the reviewed index path over 99.909 ms and the middle path over 120.015 ms. The index traversed 166.5 × 38 logical points and the middle traversed 54 × 357.5 points. At the XR display’s nominal pixel pitch, their sampled paths cover about 26.8 and 56.4 mm. The qualification combined excerpts from two different source movies with 898.011 ms between index lift and middle press. [Apple XR display specifications](https://support.apple.com/en-au/111868)

`hand-calibration-044/reference.json` in the evidence folder retains all 112 UIKit samples, the issued waypoints, completed USB positions and source identities. Its two-gesture recipe loads in the hand repository. The uniform waypoint timing in that API approximates the received timestamps to within 0.107 ms. To compare a physical replay, record the same two contacts in the signed helper and run `python -m xr2_timed_paths.hand_reference compare` with their known finger IDs. The report measures duration, inter-contact timing, endpoint and path discrepancies. An independent contact sensor or optical clock reference is needed to measure actuator-to-glass latency.

## Evidence

Laptop evidence folder `XR2-INVERSE-CORPUS-20261128` contains both native movies, input logs, USB receipts, clock exchanges, the analyses and prepared plans. `HUMAN-FINGER-ROLES-20261128` contains operator review progress, role assignments and original source identities. See each folder's `INDEX.md`.
