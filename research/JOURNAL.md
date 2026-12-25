# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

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

## 2026-12-16 — A board left mid-trick hid the park button (V4-147-20261214, run e024ec9b)

- **Ran** Cycle N verified 365/365 clips in 93 min (234.8/h). Cycle O's heal then stopped before any take: cycle N's last take left the board balanced on its edge with its trick text showing, and the game kept the navigation bar hidden. Closed as `setup-stopped` (9 IDs retired); the setup closure now accepts a later cycle.
- **Result** One tap on the game's reset button returned the board and the bar. Of 30 retained heal entry screens, only this one has a hidden bar.
- **Decision** The heal now makes that one tap when the bar is hidden; the tab check still judges the result. Relaunched as run 4b4d6d20 (10 h, to the ntfy reset) from round4o.

## 2026-12-16 — Three stops after the relaunch, one cycle at 235.6 clips/h (V4-147-20261214)

- **Ran** Runs 733889bf, 6dbe85b5 and c0c2e6ca from 09:57 UTC; each stop closed with `v4_failed.py`, adding a route where none fitted (stop before any take; timing-withheld take in a partial cycle; monitor stop, released first by `--release-lost-supervisor`).
- **Result** 733889bf: my link-check helper hid the disk-room count, so batch 1 crashed before recording (fixed, test added). 6dbe85b5: 2 takes kept (146 clips), then a park-selection foreground loss. c0c2e6ca: cycle M verified 365/365 clips in 93 min (235.6/h); in N the scheduled ntfy alert could not be renewed for 2 min, so the runner stopped; N's one take awaits admission.
- **Decision** Clean cycles beat 147/h; stops are the loss. Heartbeat failures now log their reason; if ntfy renewal fails again, propose refreshing earlier (same message count). Relaunched as e024ec9b from round4n.

## 2026-12-16 — Cycle M closed after its foreground timeout (V4-147-20261214, run 15a9f326)

- **Ran** New closure case for a later cycle that kept takes, then stopped on a foreground timeout (`v4_failed.py`, `v4_exclusions.py`); it also accepts a last read that never connected. Dry run, then applied.
- **Result** Receipt `guard-timeout`: 100368 and 100372 kept (73 clips each); 200506 withheld by display timing; 70288's 5,240-frame movie withheld and deleted from the phone; all nine booked IDs retired.
- **Decision** Cycle M contributes 146 kept clips outside the run's count. Next: a pre-batch transfer check so a slow link pauses collection instead of spending takes.

## 2026-12-16 — The rig-to-XR2 Wi-Fi link slowed 3.5× at 06:05 UTC (V4-147-20261214)

- **Ran** Lined up every take's foreground reply times (26 takes with timings, 8 timeouts campaign-wide) against movie pull speed, XR2 battery and heat, and rig load. Evidence: `V4-147-20261214/guard-timeouts/`.
- **Result** At 06:04 UTC pulls fell from 5–6.5 to 1.5–1.9 MB/s and stayed there; from that take on, nearly every take had 1–1.5 s foreground replies, and two hit the 2 s limit. Earlier today, 13 takes had none over 0.35 s. XR2 was full, on power, cool; the rig was idle. Slow pulls also added about 170 s per take.
- **Decision** Cause: at 05:59 UTC the rig roamed to a distant access point (−48 → −63 dBm) and stuck there. Rejoining the rig's Wi-Fi put it back beside XR2 (channel 108, −50 dBm); a 40 MB copy from XR2 then ran at 5.4 MB/s. Next: a pre-batch transfer check, since idle foreground polls do not separate good and bad links.

## 2026-12-16 — Foreground read timeouts now the main loss (V4-147-20261214, run 15a9f326)

- **Ran** 3 h from cycle L. Added a bounded XR2 tunnel retry (8871b09b) and a reviewed SLS park-list close in the heal (b2ec7377); both start with the next launch.
- **Result** Cycle L: 146 clips in 76 min (115/h). Its Berrics take lost one foreground read (no reply within 2 s) 78 s into playback and was withheld; the cycle then closed early. Cycle M kept 2 takes, then the same failure at 76 s stopped the run (pending export present). Campaign total: 8 such timeouts, 11–151 s into playback, one unanswered read in ~130.
- **Decision** Cycle M held for a closure extension next session (evidence backed up). Propose finding why a single WDA foreground read stalls before any change to the guard.

## 2026-12-16 — First full cycle above the goal, two early stops closed (V4-147-20261214)

- **Ran** Run db936618 stopped before any take: the earlier foreground loss had left XR2 on the SLS park list, and the heal refuses a menu. One close tap returned it to gameplay. Run 79becdb7 then completed cycle K and stopped at cycle L's start when the batch's Wi-Fi tunnel to XR2 timed out (first such timeout seen); XR2 answered normally right after.
- **Result** Cycle K: 365 clips verified and archived in 1 h 43 min, **212 clips/hour**. New closure for a later ordinary cycle stopped before any take (connection stop; 20bf6081). Its first receipt used the run start and overlapped cycle K on the service clock; corrected to the cycle's own start, old files kept under `superseded-start`.
- **Decision** Relaunched 3 hours from cycle L as run 15a9f326. Proposed: let the heal close a reviewed SLS park list itself, and retry a timed-out tunnel open a bounded number of times.

## 2026-12-16 — Park-selection stop closed, Pico route documented (V4-147-20261214)

- **Ran** Run 9d26f72d admitted 200241, 200245 and 70220 (219 clips) and recorded 100575, then stopped when True Skate briefly lost the foreground while 100317 selected New Jersey, before any recorder. XR2 answered over its per-batch Wi-Fi tunnel afterwards with True Skate in front.
- **Result** I misread the normal Pico-route state (no USB phone, root tunnel 404) as a disconnect. AGENTS.md and DEPLOYMENT.md now say the Pico route is the standard; XR1 is unplugged until its own Pico. The partial closure now also accepts a take stopped in park selection, and a waiting take that display timing withheld (100575). Receipt `preflight-stopped`; all 9 plans spent.
- **Decision** Relaunched 5 hours as run db936618 on 6e32ccdf, ending inside the rig window.

## 2026-12-16 — Board check made record-only, partial-cycle closure (V4-147-20261214)

- **Ran** Run 7def4a95 admitted 200227 and 200232 (146 clips) and recorded 70204, then refused board 2 at New Jersey: the same checker-plate grip, respawned turned and further away. Tested a feature match and a texture fingerprint on 196 saved takes plus this one; neither separates board 2's repeating grip safely.
- **Result** Every board refusal so far (3 runs, 196 takes) was the right board. Closed the run with a new partial-cycle receipt that lists the kept takes and 70204 awaiting admission; all 9 plans spent, run counts zero.
- **Decision** Operator: the board comparison is record-only (82477ad3); manage wear by repairing after a per-board gesture count the operator sets by eye. Relaunched 6 hours as run 9d26f72d on b97d2d7f. Next: archive the kept bundles and admit 70204.

## 2026-12-16 — Light-read runner promoted, park route fix, 6-hour run (V4-147-20261214)

- **Ran** Promoted the XR2 runner with the light foreground read (fork e638c8da) in place of the temporary-swap route; service check passed. The first 6-hour run (f943f055) stopped selecting its park: the phone already showed Newark, the route's first stop, so selecting it did not reload and its check refused. Closed it with all 9 booked IDs spent. Relaunched as run 7a3b2880 on commit 55e82e26, which skips an unverified intermediate park and still requires the target's check.
- **Result** On relaunch Newark refused as expected, Double Infinity verified on its first check and recording began. Its first take then refused board 1 before motion: the same drip grip, turned 180° and worn, scored 13.9 against 12. Approved under the standing deck fallback, shipped in every release (no wear ceiling, operator); closed with 9 IDs spent and relaunched as run 7def4a95 on bdbe6afb.
- **Decision** Operator: exclude from training the 18 recordings with more than half a second of three-buffer state (kept on file, listed in each combined bundle) and record replacements; the 10 with under half a second stay. The 18 held 479 of IDM v3's 5,455 clips, plus one round-4 recording.

## 2026-12-16 — Pilot 3 closed, fresh pilot on the overlay reset (V4-147-20261214)

- **Ran** Closed pilot 3 (run db96b386), which stopped selecting Paris because the media offload had deleted two reference screenshots. A new `setup-stopped` closure verified that no recorder had started, retired IDs 100249, 100253 and 100258 and closed its alert. Launched run 759e691c on commit 5a92c2c1 with the overlay reset and tolerant display timing log reader.
- **Result** Both cycles released: Paris 100266 and Newark 100278 each passed first time, 146 clips in 81 minutes, 0 of 19,379 game frames in three-buffer state, 10 of 10 overlay resets. The first app swap lost its Wi-Fi tunnel and was given back unchanged; a fresh stage worked. Original app restored.
- **Decision** Keep the reset. Next, a longer approved run with larger cycles to measure the steady rate.

## 2026-12-15 — Source of late frames on XR2 (V4-147-20261214)

- **Ran** Isolated XR2 trials with the game idle: display timing logs, all-process scheduling logs, phone system logs, recordings of 55 s or less, WDA start/stop cycles and resets of iOS's automation overlay.
- **Result** Each WDA launch leaves the overlay a stuck input connection that the phone's input and display process keeps servicing. Late frames rose with the count, from 0 a minute at one to 17–19 at 23–27, and recorder three-buffer share from 0 to 0.87. Ending the overlay cleared both. V4 launches WDA 3–4 times per recording. [Evidence](experiments/V4-147-20261214.md#source-of-the-late-frames)
- **Decision** Propose ending the overlay before each fresh WDA launch and shipping the tolerant display-timing-log reader with it. Cutting three-buffer stretches is the fallback.

## 2026-12-15 — Marker-confirmed timing on saved movies (V4-147-20261214)

- **Ran** Replayed the new fallback rule on all 129 saved movies with a display timing log, each also with markers moved ±1, ±2 refreshes and at random. A first pass lacked the round-4 park list and was rerun for 17 movies.
- **Result** All 555 shifted replays refused. On accepted movies it gave the same timing within 2 ms or none. It recovered 41 of 97 failures, including all 19 likely V4 ones, at 1.0–4.8 ms. Shifted end markers came from a three-buffer display state that also covers 4.1% of accepted gameplay, where the movie stops tracking the panel. [Evidence](experiments/V4-147-20261214.md)
- **Decision** Cut three-buffer stretches from training windows before the pilot. Exclude 70000 after 65 s. Training data waits for the operator.
