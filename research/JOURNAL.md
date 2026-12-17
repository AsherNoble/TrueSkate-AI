# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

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

## 2026-12-15 — Old rig media moved to Drive (RIG-MEDIA-OFFLOAD-20261215)

- **Ran** `drive_media.py` hashed media under 57 rig folders, uploaded what Drive lacked and relisted every object before deleting.
- **Result** 210,142 files (253.5 GB) left the rig; free space rose from 102 to 314 GiB. Eight sample restores matched. V4 inputs and timing-test folders stayed.
- **Decision** Restore from the catalogue in the evidence folder. A second pass covers the kept timing-test folders.

## 2026-12-15 — Marker check on failed timing (V4-147-20261214)

- **Ran** Compared start and end marker offsets with the game display holds on 216 passing receipts and 129 saved movies. Read only.
- **Result** The start markers agreed with all 216 accepted offsets within 1.02 ms. In the failed movies the video often kept recording game pictures while the panel repeated one, which the matching rule treats as impossible. Nineteen of 29 failed V4 movies have agreeing markers at both ends and at least two matching holds. [Evidence](experiments/V4-147-20261214.md)
- **Decision** Propose a marker-confirmed profile within the same 5 ms limit. Change no admission until the operator approves it and it passes on fresh recordings.

## 2026-12-15 — Faster app check during play (V4-147-20261214)

- **Ran** One Paris recording on XR2 with the tested app and its shorter check. The rig then restored and verified the original app by itself.
- **Result** All 285 checks during play returned, the slowest in 62 ms. The complete movie still failed display timing: four game holds, 13 video gaps and one contradicted match. Disk space allowed no second attempt. Zero clips, 79.7 per service hour. [Evidence](experiments/V4-147-20261214.md)
- **Decision** Keep the faster check as the candidate. One recording does not prove it. Free rig space before another pilot and treat display timing as the main blocker.

## 2026-12-14 — XR2 foreground comparison (V4-147-20261214)

- **Ran** Compared a shorter app check with the usual one on XR2. The robot and recorder stayed off. Restored the original signed runner and checked its live version.
- **Result** All 215 idle replies named the game. Median time fell from 230 to 129 ms. Both methods stayed within two seconds. Including the earlier Paris stop gives 80.42 verified clips per service hour. [Evidence](experiments/V4-147-20261214.md)
- **Decision** Keep collection off and the original runner installed. Test the shorter check under recording load only with separate approval. Keep the 5 ms and two-second limits.

## 2026-12-14 — Paris connection failures (V4-147-20261214)

- **Ran** Retried the empty scene setup via Inbound and ran three fresh Paris schedules. Replayed historical costs at two simultaneous Drive uploads.
- **Result** Two foreground checks timed out during play and the last screenshot timed out before play. The controller released the rig with zero clips. The estimated clean rate rises from 106 to 160 per hour when two recordings share an archive. [Pilot and assumptions](experiments/V4-147-20261214.md)
- **Decision** Leave the stopped packet closed to dispatch. Measure connection delays without recording. Keep the original timing and safety limits.

## 2026-12-14 — V4 service clock (V4-147-20261214)

- **Ran** Replayed the eight releases and three zero-yield attempts, excluding only the 69,934.609908 seconds between H02 release and H03 start.
- **Result** The 2,705 archived clips took 32.806 service hours at 82.45 per hour. Resampling the eleven attempts puts the middle 80% at 149–226 hours for the remaining 14,656 clips.
- **Decision** Keep 147 verified clips per hour fixed. Count failures and recovery. Preserve original calendar clocks and prior launch scores.

## 2026-12-14 — V4 handback pricing and restart checks (V4-RELIABILITY-20261214)

- **Ran** Priced storage for C–H and replayed the six overlapping release pairs B–C through G–H using only earlier history. Interrupted the two-cycle offline runner from launch through alert cleanup.
- **Result** Keeping full storage time cut median absolute error from 20.75 to 17.07 minutes. The six pair forecasts missed by a median 3.32 hours at launch and 2.64 at the second start. Four of six fell inside each range. Failed alert registration blocked dispatch. [Evidence](experiments/V4-RELIABILITY-20261214.md)
- **Decision** Keep measured storage time for new campaigns. Preserve recorded forecasts, suspend unsupported estimates and leave collection off. Two consecutive live releases remain unproven.

## 2026-12-14 — Time between bookings explains much of V4 variability (V4-RELIABILITY-20261214)

- **Ran** Reconciled 23 collector bookings for D–H with the five archive releases, then checked the interruption clocks for three stopped blocks.
- **Result** Between-booking gaps inside D–H totaled 23.48 hours. The three stops added 1.72 interrupted hours. Together they account for 48.26% of the 52.23 campaign hours. The longest single gap was 19 hours 26 minutes before H03.
- **Decision** Keep these costs in the estimate. Measure the transition from collection to storage on future releases. Do not assume that every gap can be removed.

## 2026-12-14 — Newark validation spent the remaining three schedules (V4-RELIABILITY-20261214)

- **Ran** Checked all three withheld movies and matched 30,185 native timestamps. Replayed the four completed Paris and Newark timing refusals from laptop backups.
- **Result** One Newark fit missed 5 ms on all 67 held-out codes. The other two had no distinctive game display pattern. All four original refusals reproduced. The new early check found the three impossible alignments in about a second each. [Results](experiments/V4-RELIABILITY-20261214.md)
- **Decision** Keep collection off. Both validation blocks yielded zero and the rig is released. Keep the nine spent IDs excluded. Resolve the timing and foreground issues before another launch.

## 2026-12-14 — Paris validation withheld at the independent clock gate (V4-RELIABILITY-20261214)

- **Ran** Checked all three stored movies against the released rig receipts. Independent decoding matched all 14,570 presentation timestamps. The final 168.365-second recording had three eligible holds and nine native gaps.
- **Result** Twelve candidate pairs gave no qualifying pattern for an absolute display phase. Withholding the entire 73-clip block cost 41.14 minutes including 9.22 minutes interrupted. The hardware cap was clear. No archive was published. [Timing and recovery](experiments/V4-RELIABILITY-20261214.md)
- **Decision** Keep all three movies and exclude all three schedules. Limit the remaining validation to the three original Newark schedules. Keep the 5 ms rule and count this time against throughput.

## 2026-12-14 — XR2 foreground timeouts during Paris validation (V4-RELIABILITY-20261214)

- **Ran** Used one persistent connection for the first scheduled Paris playback. The next fresh take used the original client. Both used the same two-second guard.
- **Result** The first client completed 41 of 42 reads, with 178 ms median and 1,253 ms maximum completed latency. The two playbacks stopped after 34.54 and 11.00 seconds. Both exports cleared and remained withheld. The second stop recovered automatically.
- **Decision** Leave the persistent client disabled for V4. An offline replay showed that two short reads could return a valid reply after 2.255 seconds. Check total elapsed time and keep the same limit and fault cap. Phone and link latency remain unresolved.

## 2026-12-14 — Opening V4i attempt preserved after three stops (V4-RELIABILITY-20261214)

- **Ran** Renewed the existing XR2 builds after a WDA refusal. Resumed twice after inspected opening calibrations. Verified disarm and stock firmware after each attempt.
- **Result** Two schedules stopped before recording. The third failed all ten deck checks before gameplay. Export and cleanup passed, and an independent decode found 1,194 frames. The 114.91 minutes included 94.14 interrupted, with zero yield. Four separate incidents reached the notification provider.
- **Decision** Preserve the blocked run, including the movie, and exclude all three IDs. With operator review, validate two 73-clip cycles on previously successful Paris and Newark boards within the original cutoff.
