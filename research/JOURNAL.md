# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

## 2026-12-29 — Two-finger touches: unsure answers pointed between the fingers (IDM-V5-DATA-20261229)

- **Ran** built the V3 + V4 training set with the new labels (369 recordings, 7.1 training hours; 1,000 two-finger moments against 166). On the laptop, trained the video network a little further from its best epoch and scored 376 two-finger validation touches in 168 windows. No cloud spend.
- **Result** when unsure, an output averaged both fingers' places and pointed at the space between them. Answering with the one neighbourhood that holds the most weight needs no training: good enough to replay rose from 38 to 65, and time on the right path from 79% to 90%. One-finger touches did not change (491 and 492 of 627).
- **Result** more practice helps: 48, 65, then 75 of 376 after none, 1,500 and 3,000 short laptop steps (the last gain may be chance); one-finger 488 to 499 of 627. A per-finger position memory and an extra place loss added nothing and were removed.
- **Decision** ask to train once on the full set from the current best epoch. What remains is brief jumps to the other finger mid-gesture; extra data comes before any further design change.

## 2026-12-28 — XR2 follows the Pico at 8 screens/s, so most fast gestures get labels (IDM-FAST-LABELS-20261226)

- **Ran** the receiver tests at 6 and 8 screens/s on XR2 (test Pico image, then the original restored and verified), relabelled 12 recordings with both results and the speed-scaled rule, and played the known kickflip routine 20 times.
- **Result** both tests passed: position within 0.06% of the screen, timing within 0.2 ms. Labelled moving gestures rose from 250 to 562 of 676 (37% to 83%); 85 of the rest are still too fast. All 20 plays delivered every touch, timing within one 2 ms report. Resets left the board in different spots, so what the board did is not comparable.
- **Decision** the operator watched 20 of the new labels over the video and called them highly accurate. Relabel all V3 and V4 recordings this way, then train the video network once on everything, after approval of the cost.

## 2026-12-28 — The video network beats V3, except with two fingers down (IDM-VIDEO-ATTENTION-20261227)

- **Ran** 30 epochs on an L4 (3.9 hours); epoch 25 is kept. Scored on V3's 34 validation recordings, fingers ignored, and around the 301 touches the operator labelled on their own footage.
- **Result** with spin it finds 412 of 423 touches with 18 extra (V3: 305 with 572) and event F1 is 0.966 (0.469). Good enough to replay: 331 (80). One finger down: 271 of 304. Two down: 3 of 58; paths change fingers in 12 of 29 such moments, never near a section join. Only 166 training moments have two fingers down.
- **Result, own footage** it reports a touch at 131 of 136 real touches. Drawn over the video, its paths follow the trail better than V3's in most of eight examples; two end early. It also reports a touch at 128 of 165 flunked labels, which may be real touches V3 drew badly.
- **Decision** use it in place of V3 for one-finger touches. Next, teach two fingers with the V4 recordings already made (490 more moments), then recordings with varied landing gaps: nearly all so far are 140 ms.

## 2026-12-28 — The first cloud run of the video network never looked at the video (IDM-VIDEO-ATTENTION-20261227)

- **Ran** three epochs (about 3,600 steps, about 30 minutes) on an L4, then stopped it. Repeated the fault on the laptop with 48-frame clips, scored on recordings held out of training.
- **Result** it reported no touches, and swapping the video for noise changed its answers by under 0.004. A touch covers a few places in 576, so its signal was averaged away. The four-clip check missed this: a network can memorise four clips. Also teaching where a finger is in each frame fixed it: touched against untouched moments 84-86% on held-out clips (50% is guessing), after about 700 steps.
- **Decision** train again with the extra loss, once approved. A run that reports nothing for three epochs now stops itself. New designs must pass a check on held-out clips before paid training.

## 2026-12-27 — V3 memorised where touches happen instead of learning to see them (IDM-LIFT-STUDY-20261227)

- **Ran** V3's raw output on all 167 validation regions; joined its fragments; measured the touch glow in its input; recoloured and nudged 40 regions it trained on.
- **Result** of 926 reported touches, 186 are nowhere near a real one; 394 are extra fragments or doubles of real ones. It misses 35% of touched time on validation, 55% while a finger rests, and 3.5% on training. The glow stays bright throughout a rest. Moving a training clip by 4% of the screen cuts its event F1 from 0.85 to 0.32; recolouring, to 0.65. Joining fragments on held-out halves cut reports to 507 and raised event F1 from 0.45 to 0.62, but replayable touches stayed at 63 of 422.
- **Decision** likely cause: the encoder averages the picture into an 8 by 4 grid, then learns each cell separately, and sees only about 0.2 s either way. Recommend an IDM that looks for the glow the same way everywhere and sees further in time, before any V4 training. Awaiting the operator.

## 2026-12-27 — One line sets the allowed label error from finger speed (IDM-FAST-LABELS-20261226)

- **Ran** measured label error and speed on 672 moving touches in 12 recordings, and speed on 4,610 distinct moving touches from the operator's footage. Fitted a line through 2% at the middle of their slowest quarter (1.03 screens/s) and the error 90% of recorded touches in their fastest-quarter range meet, 3.63%, at its middle (4.88).
- **Result** allowed error = 1.56% + 0.42% per screen/s, with no written minimum or maximum. It would label 43% of moving touches at today's proven speed, 69% at 6 screens/s, 83% at 8 and 95% with no speed limit, against 37% now. Existing exports reproduce unchanged. On V3 validation, 64 of 422 index and middle touches are good enough to replay; it reported 926. Late or early lifts are the main fault.
- **Decision** operator asked for a sliding scale; it is opt-in (`--position-rule speed-scale-v1`) until the phone tests at 6 and 8 pass. The replay score (start 17 ms, lift 33 ms, path 2.5 times the line, right finger where labelled) is reported every epoch. It replaces the flat 2% and 8 ms idea below.

## 2026-12-27 — A video attention network replaces the V3 design (IDM-VIDEO-ATTENTION-20261227)

- **Ran** built the network the operator asked for: long clips in, attention across the whole clip, two unnamed board fingers and spin out, each independent. No rules about the touch trail. Trained it on four short training clips on the laptop.
- **Result** it learned them: 8 of 8 touches, none extra, median path error 0.8% of the screen (800 steps on the CPU). Two earlier checks on the laptop's graphics chip don't count: it computes wrong gradients for clips over 56 frames, so training there is now refused. This shows it can learn, not that it works on new recordings.
- **Decision** train it from scratch on V3's existing recordings once the operator approves the cost. 17 excluded recordings are skipped. V3's score to beat on the 34 left, fingers ignored: 256 of 362 board touches found, 784 reported, board event F1 0.447 (0.469 with spin). Index and middle come later.

## 2026-12-27 — A speed-scaled position limit would keep the operator's fast gestures (IDM-FAST-LABELS-20261226)

- **Ran** offline on 676 moving touches in 12 rig recordings: allowed position error at each point is the larger of 2% of the screen or finger speed times a fixed time, instead of 2% at any speed.
- **Result** today's rules label 37%. With 8 ms the formula labels 69% if the Pico's timing is proven to 6 screens/s and 83% to 8. With no speed ceiling and the error capped at 8% of the screen, 92%. With 5 ms it stalls near 50%. Above 3.6 screens/s the timing itself is still unproven.
- **Decision** operator: fast gestures must be learnable, at some cost in accuracy. The formula and its 8 ms await their OK; the 6 and 8 screens/s phone tests still have to run.

## 2026-12-27 — V3 memorised its training recordings (IDM-HUMAN-LABELS-V3-20261212)

- **Ran** V3 epoch 15 on random samples of training and validation regions, then checked start, lift and path on every index and middle touch in validation.
- **Result** event F1 0.87 on training (58 of 916 regions), 0.38 on validation. Typical lift error 9 against 175 ms. Of 422 validation touches, 304 were found but only 2 passed the strict check; with 17 ms, 33 ms and the larger of 5% or speed times 17 ms, 51.
- **Decision** operator: record both scores every epoch and vary the training images, both now in the code and on by default for V4. Don't double the model until the gap shrinks. Landings are not the measure of success.

## 2026-12-26 — PyTorch stays below 2.16 (POLICY-WITHOUT-JIT-20261226)

- **Ran** the live policy with and without `torch.jit.trace`, which 2.16 removes, on the laptop and the rig.
- **Result** no difference on the laptop (19.6 against 19.5 ms). On the rig's Intel processor, dropping it took a decision from 24.4 to 28.8 ms. The rig can't go past 2.2.2, the last release with Intel Mac builds.
- **Decision** operator: keep `torch.jit.trace` and the `<2.16` limit on the laptop, the rig and GitHub.

## 2026-12-26 — V3 replay pool rebuilt with the corrected smoothing (IDM-REPLAY-MOVING-20261226)

- **Ran** offline: rebuilt the 25 December pool from `main` with the same seeds, re-verified every plan, then simulated labelling on every plan of both pools.
- **Result** 128 training and 32 validation plans. The labeller would refuse 21% of moving training replays (51% before) and 13% of validation ones (48% before). 61% of training touches move, as before. The cost is a looser fit: the line leaves V3's path by 0.5% of the screen (median) and 4.5% at worst, against 0.2% and 3.6%. No repeated excerpt, split leak or excluded footage.
- **Decision** use this pool in place of the 25 December one. It is not wired into the collector and has not been played on the phone; V4 collection stays off.

## 2026-12-26 — Leftover branches folded into main or archived

- **Ran** compared every local and remote branch with `main` and the archive tags.
- **Result** most were already merged. Kept from the rest: the seeded clip reviewer the V4 guide needs, the hand-filming tools with [their results](experiments/HAND-KICKFLIP-20261204.md), and three October research notes ([touch capture](protocols/direct_touch_telemetry.md), [imitation options](protocols/imitation_learning_options.md), [selected options](protocols/imitation_learning_selected.md)).
- **Decision** [the held-frame filter](experiments/HELD-FRAMES-20261207.md) and the Open Skate transfer pilot are archived, not merged (ARCH-023, ARCH-024). Only `codex/assure-trial` and `research/colab-model1-benchmark` stay as unmerged branches, on GitHub only.

## 2026-12-26 — V4 collection code reviewed and merged; not ready to restart ([V4-REVIEW-20261226](experiments/V4-REVIEW-20261226.md))

- **Ran** eight reviewers over the whole stack before merging, then compared both timing methods on 429 accepted recordings on the rig.
- **Result** No route loses a recording or trains on a refused one. Ordinary stops too often strand a run. The timing methods agree within 1.0 ms. The 25 December smoothing kept V3's stops and jumps, so the labeller would refuse 51% of moving replays; a 34 ms vertex gap cuts that to 19%. Across all 429 recordings, 62% of moving board gestures (11,860 of 19,022) have no label because they are too fast; still ones, 6%.
- **Decision** Seven defects fixed in the merge; the rest are listed in the record and must be fixed before collection restarts. Rebuild the V3 replay pool. Settle fast-gesture labels before V4 training. Merge the finger-label line before training or labelling.

## 2026-12-25 — V3's confidence is too weak to filter its touches (IDM-CONFIDENCE-20261225)

- **Ran** V3 again on the stretches around the 301 touches the operator judged in finger batch 1, keeping its raw scores. Measures were fitted on 201 training touches and checked on 100 validation touches.
- **Result** the operator found 38% of the validation touches usable. V3's confidence ranks usable above unusable 62% of the time (95% range 51-74%; 50% is chance), or 68% with duration and path added. The most confident 30 were 53% usable. With its guess hidden, V3 named the right finger on 28 of 30 middle and 5 of 8 index touches. The batch favoured V2/V3 disagreements, so 38% is not V3's overall rate.
- **Decision** as agreed beforehand: don't build the rough policy on filtered V3 labels. Bring the operator the cost of training V4 on the clips already recorded.

## 2026-12-25 — One side-camera recording ruled out of every corpus

- **Ran** traced `RPReplay_Final1692488183.mp4` (an in-game replay filmed from the side) through labels, plans and datasets.
- **Result** the V3 dataset holds one short rig sequence replayed from it, filmed with the normal camera. The rebuilt V3 replay pool never used it.
- **Decision** operator: keep the file, never use it. `excluded_footage.py` recognises it by content; labelling, finger labels, replay planning and policy data all check it.

## 2026-12-25 — V3 replays now keep the operator's movement (IDM-REPLAY-MOVING-20261225)

- **Ran** offline: smoothed V3's decoded paths before planning, rebuilt the V3 pool, and re-verified every plan. No phone run yet.
- **Result** 1,971 of 3,119 replayed touches move (63%, as in V3's labels), against 453 of 2,010 before, and their lengths match the labels' spread. 128 training and 32 validation plans, no repeated excerpt or split leak. The line leaves V3's path by 0.2% of the screen (median), 3.6% at worst. A first version bounded same-instant error at 5% and rejected 56% of the longest gestures, because V3 moves in per-frame jumps.
- **Decision** Retire the V2 and old V3 pools; the planner and tranche builder now refuse them. Next, with approval: one recording on the phone, then point the collector at the new pool and settle the mix without V2.

## 2026-12-25 — Why IDM-derived replays are nearly all taps (IDM-REPLAY-TAPS-20261225)

- **Ran** offline: tested V3's touches from 60 operator videos against the planner's per-touch checks, then ran the real planner on 10 templates with and without path smoothing.
- **Result** recorded so far, 2,318 of 2,340 IDM-found replays move under 3% of the screen. V2 plans have no movement at all (IDM-PATH-DECODE-20261210): 0 of 4,165. V3 paths are decoded as a staircase of small holds, and the planner copies each step within 0.2% of the screen, which needs more vertices than the 5 ms report grid holds. It accepts 1 of 5,476 touches moving over 10%, and 81% of still ones. Fitting a line within about 1%, vertices at least 12 ms apart: 5,473 of 5,476. On the templates, moving touches rose from 4 of 22 to 43 of 66 (median fit error 1%, worst 3.6%).
- **Decision** proposed, awaiting the operator: add the fit, rebuild the V3 pool, retire unused V2 plans, and refuse a pool whose movement does not match its source labels. Not yet tested: joining into 155 s plans, or the phone.

## 2026-12-25 — Fingers are now labelled per touch, not per recording (IDM-FINGER-LABELS-20261225)

- **Ran** Traced all 10,042 board touches in the 387 V3 and V4 recordings to their plans, and wrote one finger file beside the unchanged labels. V3 epoch 15 was rescored on its 38 validation recordings.
- **Result** The old recording-wide flag enforced 2,121 random fingers and 182 IDM guesses, and ignored 1,921 of the operator's own. Now 4,181 touches are known (60 distinct index, 325 middle), 3,521 random are undefined and 2,340 await labels. V3 finds touches at event F1 0.473 with the finger ignored (0.418 before). On reviewed touches it picks the right finger 157 of 159 times, but only 2 of those are index.
- **Decision** V4 training requires the finger file. The operator labels batch 1 (307 touches) next.

## 2026-12-19 — A park stop sat 7 hours behind a sleeping laptop (V4-147-20261214, run 2a1eca56)

- **Ran** Run 2a1eca56's cycle AM kept two takes and one awaiting admission, then the fourth failed its park check after one detour (00:02 AEDT). Closed as preflight-stopped with the existing route; relaunched at 17:56 as run 1590a709 (3 h, to the end of rig time).
- **Result** The laptop was lid-closed on battery: it slept, the 2.1 GB backup copy broke at 42 MB, and watcher notices ran about an hour late. A rig-side tar and a resumed, SHA-checked copy worked once it was open on power. Full suite: 4342 passed; 3 load-sensitive failures pass alone.
- **Decision** Unattended runs need the operator loop (closure, relaunch, watcher) off the laptop. Propose moving it to the rig.

## 2026-12-18 — Cycle AM stopped after exporting its first take; new closure route (V4-147-20261214, run 8f194e51)

- **Ran** Run 8f194e51 verified AL (365 clips, 214/h). AM's first take played and exported a verified movie (10,082 frames), then WDA answered HTTP 400 when the marker export returned True Skate to the front. Retry recovery refused: the helper was still in front. First such 400 in any round-4 log.
- **Result** No route closed a later cycle without kept takes. Added `export-stopped` (5187c1fe): the exact movie exported, decoded and deleted from the phone, withheld, never admitted; all 9 plans spent. Applied; AL received.
- **Decision** Relaunched from round4am as run 2a1eca56 (16 h, the ntfy budget). If the 400 recurs, read WDA's reply body before changing the activation.

## 2026-12-18 — The iOS update prompt returned; automatic download switched off (V4-147-20261214, runs cc89d8f5, ddc25a95)

- **Ran** Run cc89d8f5's heal found SpringBoard in front: "iOS 18.7.12 is ready to install". Dismissed with Later, then Remind Me Later. Run ddc25a95 verified AJ (365 clips, 234/h) and AK (73), then stopped at its time limit before AL booked anything.
- **Result** Automatic install of iOS updates was already off; automatic download was on. Switched it off (operator OK), screenshots in `V4-OPERATOR-wifi-20261216/phone-settings/auto-updates/`. AL's unbooked folder moved into the run's `limit-close/` so round4al could be allocated again.
- **Decision** Relaunched as run 8f194e51 (18 h, to the ntfy budget). The downloaded update may still prompt; dismiss it the same way.

## 2026-12-18 — A Wi-Fi drop stopped cycle AJ after its opening calibration (V4-147-20261214, run 4b887fa1)

- **Ran** Cycles AG, AH and AI verified 1,095 clips (1,092 trainable) at 216–242/h. Cycle AJ's first take selected its scene and calibrated, then the helper did not return to the foreground while pings to XR2 and the router were both dropping.
- **Result** No recorder started, so no closure route matched. Added one (db0edf72) that reuses the reviewed withheld-calibration check; it passed on the real take. Closed as `setup-stopped`: 9 IDs retired, nothing recorded.
- **Decision** Relaunched as run cc89d8f5 (3 h, to the end of the rig grant) from round4aj.

## 2026-12-18 — A white banner wall tripped the Bolt-modal check in cycle AG (V4-147-20261214, run 11f29d66)

- **Ran** Cycles AC–AF verified 1,460 clips at 205–238/h. Before cycle AG's fourth take, the board sat beside a white "True Skate" banner: 22.4% of the centre was near-white, over the Bolt-modal limit of 15% (a real modal is about 60%).
- **Result** A false stop in normal gameplay. Closed as `preflight-stopped`: two takes kept (146 clips), one awaiting admission, 9 IDs retired.
- **Decision** Detector unchanged pending operator OK. Relaunched as run 4b887fa1 (6 h, to the ntfy budget) from round4ag.

## 2026-12-17 — The heal refused a Reset menu seen over another park (V4-147-20261214, run 4a078e37)

- **Ran** Cycle AC's Wi-Fi stop left XR2 on the Reset menu. The next run's heal compared it with the reviewed screenshot and stopped within a minute: the option rows show the park through the panel.
- **Result** Over 3,650 scene screenshots, 408 of 443 real Reset menus failed the raw match. Comparing only the options' light text passes all 443 (at most 0.384 mismatch) and refuses options moved by 6 px (at least 0.68). The close glyph and title still match exactly.
- **Decision** Shipped (d6d5a1e4); the setup-stopped cycle retired 9 IDs. Run 11f29d66 healed the same screen live and is collecting from round4ac.

## 2026-12-17 — A phone Wi-Fi drop stopped cycle AC before a take (V4-147-20261214, run 631adb7d)

- **Ran** Cycles Y, Z, AA and AB verified 1,460 clips at 228–235/h. In cycle AC, after two finished takes, a WDA request timed out during the third take's scene selection, in the same second the rig's ping to XR2 went unanswered.
- **Result** Closed as `preflight-stopped`: 9 IDs retired, one take kept (73 clips), one awaiting admission. Missed pings to XR2 fell from about 63/h before the phone settings change to about 31/h after, still in bursts; the router leg stays near 3/h.
- **Decision** Relaunched as run 4a078e37 (13 h, to the ntfy budget) from round4ac. The phone's Wi-Fi leg remains the main stop cause.

## 2026-12-17 — A wooden wall tripped the park-editor check in cycle Y (V4-147-20261214, run df06591c)

- **Ran** Cycles V, W and X verified 1,095 clips at 197–220/h. In cycle Y, after one finished take, the next take's scene check reported "menu or editor visible" and the cycle stopped before any recorder.
- **Result** False alarm: the screen was normal gameplay with the board facing an orange wooden wall in shadow. The editor detector found 9% red and 21% dark in its toolbar band (0% in the take before). Closed as `preflight-stopped`, which the laptop now accepts for a later cycle (e6891c8e): 9 IDs retired, the finished take kept awaiting admission.
- **Decision** Relaunched as run 631adb7d (20 h, to the ntfy budget) from round4y. Tightening the detector needs real park-editor screenshots to test against, so it waits for operator review.

## 2026-12-17 — Run d4115eeb reached its 7-hour limit mid-copy; cycle U finished by hand (V4-147-20261214)

- **Ran** Six cycles, P to U (round4p–u), took 1,241 clips with no fault stop. Cycle U released 219 clips 3 min before the deadline, so the deadline arrived during its Drive copy. The copy finished cleanly; the frozen controller then refused verify.
- **Result** After a full backup, a one-off script ran the run's own remaining steps with its frozen code: Drive verify and reclaim, then the completion receipt. All 1,241 clips were received into the plan pool. The monitor was closed with the closure tool's checks once the stop alert was confirmed delivered.
- **Decision** From 2d85da6f a run's last cycle stops recording 45 min before the deadline, enough to pack, copy and verify (U needed 36 min). Relaunched as run df06591c (24 h, 12 cycles) from round4v, after turning off XR2's Bluetooth, AirDrop, Handoff, Ask to Join and Auto Join Hotspot.

## 2026-12-16 — Cycle O counted; an XR2 link drop timed out cycle P's second take (V4-147-20261214, run c12b4927)

- **Ran** Cycle O was received: 365/365 clips, 173.9/h including its 36-min Drive stop. In cycle P the XR2 tunnel and WDA connection dropped 78 s into take 100468, so a foreground read went unanswered and the collector could not export the stopped movie.
- **Result** By hand: a fresh tunnel found exactly that one attachment. The movie was pulled (5,351 HEVC frames, decoded cleanly) and deleted by its UUID. Closed as a guard timeout with 9 IDs retired. Take 100463, which passed timing, keeps its verified movie.
- **Decision** The closure accepts that operator export (1cabc5b5) and a partial cycle with no admitted take yet. The three XR2/rig network drops today are the main stop cause; a wired rig link would remove the rig's half of them.

## 2026-12-16 — A DNS outage stopped cycle O's Drive copy; an operator rerun saved the cycle (V4-147-20261214, run c12b4927)

- **Ran** Cycle O took 365 clips in 60 min, then at 18:03 UTC rclone failed with "lookup www.googleapis.com: no such host". Its alert failed for the same reason. DNS worked again by 18:36.
- **Result** The strict classifier treated exit 1 as permanent. Rerunning the run's own released copy worker by hand verified all 5 recordings and a 189-clip sample. On resume the runner reused that receipt and went on to verify.
- **Decision** From 87d4c289, rclone exit 1 is retried when rclone could not reach Drive at all (DNS lookup, unreachable network, no route). All other exit-1 failures still stop the run.

## 2026-12-16 — A lost XR2 tunnel stopped cycle O after five kept takes (V4-147-20261214, run 4b4d6d20)

- **Ran** Cycle O recorded six takes in 68 min, then the seventh batch's tunnel reported transport-lost. Ten link copies through it over 9.5 min found no route to host while XR2 answered ping, and the run stopped as "slow link".
- **Result** Closed as the new `link-stopped`: 5 takes kept (365 clips, outside the run's count), 1 withheld by timing, 9 IDs retired. Two takes the stopped label worker had already admitted still read "waiting" in the ledger, which updates at the next batch.
- **Decision** A failed link copy now opens a new tunnel, at most three per batch, inside the same 10-min budget. Relaunched as run c12b4927 (8 h, to the ntfy reset) from round4o.
