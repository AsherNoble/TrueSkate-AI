# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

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

## 2026-12-14 — V4h settled offline and archived (V4-RELIABILITY-20261214)

- **Ran** Reconciled H03 without a new take. Reopened the closed bundle, restored 169 files for 70168, repeated deep admission and checked all 27 cloud objects from the laptop and rig.
- **Result** Two recordings contributed 146 clips. The reversed deck, timing failure and pre-dispatch menu refusal contributed zero. Reclaiming four verified originals left 73.09 GiB free. A–H reached 2,705 clips in 48.87 active campaign hours including recovery.
- **Decision** Keep the protected evidence. Run the controller from the rig with the 155-second V4 profile, three-minute recording cap, one take per tunnel and separate storage release.

## 2026-12-13 — Reusing the WDA connection during one playback

- **Ran** Sent 300 fresh foreground reads through each client to a local mock server. Checked broken connections, late replies and app changes.
- **Result** One connection carried all 300 replies with reuse enabled, versus 300 connections before. The first failed poll still cancelled playback. Rig latency and admission rates remain unmeasured.
- **Decision** Keep the original client by default. Allow an exact recording name to opt in on a future batch and record only counters and maximum reply latency.

## 2026-12-13 — Original and compact restore coverage (offline)

- **Ran** checked E and G admission and training indexes against the saved sample receipts. Ran 52 isolated staging and verification tests.
- **Result** the samples shared only labels and the skateboard catalogue with their respective compact bundles. Neither restored any compact frame or timestamp array. Both receipts failed the compact proof check as expected.
- **Decision** restore each compact archive once in private scratch after ordinary verification. Recheck the staged bytes and source listing, reconstruct links and verify the loader before any separately reviewed cleanup.

## 2026-12-13 — Verified V4g archive and fresh schedules (M1-RECURSIVE-ROUND4-PLAN-POOLS-20261212)

- **Ran** Matched the four V4g admissions to the storage receipts and checked 426 more schedules offline against the existing plan pool.
- **Result** All 47 archive objects matched. A 189-file restore passed ordinary admission. The 1,039 schedules use 4,156 unique parent seeds. All 72,702 same-finger gaps were at least 25 ms.
- **Decision** Keep V4h's 15 plans fixed. Use the expanded pool from V4i. Recheck free space and include verification and cleanup in the rate.

## 2026-12-13 — Compact metadata timing and R2 inventory (offline)

- **Ran** checked F receipt times, replayed all ten metadata reads per pair against simulated storage and reconciled 112 legacy R2 receipts with removal and audit records.
- **Result** F averaged 86 seconds per pair. Its recorded 13–16 second gap between names includes local checks. With 20 ms simulated delay per read, paired checks took 138 ms median versus 257 ms serial. All 218 storage tests passed.
- **Decision** leave serial reads as default and measure both dry runs under a future reviewed lease. The five shortlisted R2 pairs are 2.33 GiB logically and contribute zero capacity until independently cleared and verified.

## 2026-12-13 — V4g foreground stop and idle decode handoff (M1-RECURSIVE-ROUND4G-20261213)

- **Ran** Reconciled two interrupted attempts. Preserved the six setup files for 70152 after True Skate left the foreground before recording. Closed the paused ledger with zero pending exports.
- **Result** Four complete takes yielded 292 trainable clips. V4a–f have 2,267 verified clips. Across 190 offline tests the collector kept the two-thread ceiling, strict native decode, admission checks and single-take tunnel.
- **Decision** On fresh park and board blocks, allow a fully transferred movie to finish decoding in the next tunnel only if the previous labels and packs are complete. Drain normally after a fault or withhold. Count time through storage release before judging the gain.

## 2026-12-13 — R4g verified handback and F compact recovery (IDM-DRIVE-TRANCHE-ROUND4G-20261213)

- **Ran** archived four G takes and the 292-clip bundle, restored 189 files through ordinary admission and checked 47 cloud objects independently. Restored F separately and matched the original loader and all 15 hard-link pairs.
- **Result** A–G reached 2,559 verified clips. Releasing eight G originals left 72.29 GiB free. Five reviewed F frame pairs raised it to 75.17 GiB. Total elapsed time to release was 48.16 minutes.
- **Decision** size future windows from actual disk readings. Keep E and G compact data, all sidecars, withheld movies and audit evidence. The E–G mix projects about 92 GiB more retained evidence after compact rotation.

## 2026-12-13 — R4f verified handback (IDM-DRIVE-TRANCHE-ROUND4F-20261213)

- **Ran** verified five recording archives and the training bundle, restored a full 189-file recording through ordinary admission and checked the protected evidence after reclaiming ten inactive original pixel files.
- **Result** all 58 cloud objects matched, bringing A–F to 2,267 clips. Active work took 29.64 minutes. A service restart delayed independent checks and total elapsed time reached 54.46 minutes. The rig released with 75.35 GiB free.
- **Decision** resume interrupted handbacks from receipts. Keep withheld movies and compact data. The proposed G release passed 541 offline tests and still needs a matching closed handoff.

## 2026-12-13 — Double Infinity marker stop and V4f closure (M1-RECURSIVE-ROUND4F-20261213)

- **Ran** Recovered 70136 after WDA dropped out following disarm. Decoded all 10,481 frames, verified attachment cleanup and withheld the 180.298 s movie. Reviewed only the deck on 70120. Settled 70124 with capture paused.
- **Result** V4f closed at 365 eligible clips from five takes. The first 73 Double Infinity clips bring all ten parks into the corpus. Preflight 70468 stopped before dispatch on a disabled marker option, as in V4d.
- **Decision** Preserve the unused attempt. On a moved Double Infinity view with board 0, take the same guarded detour used for New Jersey board 2. All 79 collector tests passed offline. Confirm on a future repeat visit.

## 2026-12-13 — R4e handback and earlier compact recovery (IDM-DRIVE-TRANCHE-ROUND4E-20261213)

- **Ran** archived five E recordings, restored one through the original admission checks during training bundle publication, then independently restored A–D and verified their original loader digests.
- **Result** all 58 E objects matched. A–E total 1,902 clips. E verification and original cleanup took 32.08 minutes. Reclaiming 24 older compact pairs added 84.18 minutes. The rig released with 80.09 GiB free.
- **Decision** keep the 50 GiB floor and all withheld footage. Test batching read-only preflight checks offline while retaining fresh per-file checks, receipts and exclusive rig ownership.

## 2026-12-13 — First saved movie overlap (M1-RECURSIVE-ROUND4F-20261213)

- **Ran** Started the second Newark recording 44 seconds after the first transfer finished. Kept one recording per tunnel and two decode threads. Checked all 58 Drive objects for V4e through the storage handback.
- **Result** The second recording overlapped 167 seconds of the first decode. Both native files were decoded and both phone attachments cleared after 1,029 seconds. The first recording lacked a supported display phase. The second passed for 73 clips. The five closed archives total 1,902 clips.
- **Decision** Keep the first recording withheld. This pair alone does not establish a throughput gain. Continue the ordinary sequence and include storage and recovery time in estimates.

## 2026-12-13 — Scoped compact recovery and withheld movie review (IDM-DRIVE-RETENTION-20261212)

- **Ran** tested the E-only booking check on disposable campaigns, reproduced both historical loader builds and matched all four private A–D compact scopes. Tested lossless recovery for independent timing and recovered fault examples.
- **Result** the older loader passed 122 tests and matched 17 pairs. The E and prospective F builds passed 368 and 397 tests and matched seven pairs. Active reservations, changed sources and uncertain movie evidence stopped the affected operation.
- **Decision** consider only the reviewed compact pairs after E releases and its own archive passes. Require fresh proof and a live plan. Keep all withheld movies pending individual review at later handoffs.

## 2026-12-13 — New Jersey preflight and V4e closure (M1-RECURSIVE-ROUND4E-20261213)

- **Ran** Reviewed the two reversed checker-plate deck appearances separately. Reloaded each scene, verified the original guards and settled all pending exports with capture paused.
- **Result** Five takes supplied 365 training clips, including 73 from New Jersey. Five failed timing and three failed capture. The final New Jersey preflight stopped before recording after a short reset put the bright stripe under the board.
- **Decision** Keep that failed preflight intact. On a moved New Jersey view with board 2, use the fixed alternate park route after the idle check. Keep the same menu, scenery, board and timing checks.

## 2026-12-13 — Stock Paris timing (M1-RECURSIVE-ROUND4E-20261213)

- **Ran** Used the same BT.709 brightness conversion for the qualified Paris diagnostic and stock recording checks.
- **Result** Two board 0 recordings passed timing and admission for 146 clips. A board 1 timeout left a 196.597 s movie. Its saved export and recorder cleanup verified, and it failed duration as expected.
- **Decision** Keep the Paris conversion and 5 ms gate. Retain the failed movie as evidence only. Resume after a fresh scene check and settlement of the earlier admission.

## 2026-12-13 — Offline R4e verification and disk budget (IDM-DRIVE-RETENTION-20261212)

- **Ran** tested the storage verifier against the E collector, including changes to the booking, closure, locks and timing evidence. Checked the A–D recording indexes and clip review inputs on the laptop.
- **Result** all 327 tests passed. The 24 indexes matched 1,537 source windows. The largest sample needed 2.595 GiB including packs. D's board showed a deferred scratch task that yields to the physical lock.
- **Decision** recheck the exact terms and live ownership after E releases. Reserve about 53 GiB free and check the actual sample size. Test CPU admission during compact upload only under exclusive storage control. Keep all cleanup gates.

## 2026-12-13 — Verified R4d archive and rig release (IDM-DRIVE-TRANCHE-ROUND4D-20261212)

- **Ran** archived six admitted recordings and 438 clips. The laptop matched all 69 Drive objects. A full 190-file restore reproduced the admission digest on the rig. No model was scored.
- **Result** publication took 20m23s at 41.4 GB/h of source data, deep restore took 12m23s, and handback took 44m18s overall. Reclaiming the 12 verified inactive original pixel files freed 6.36 GiB. The final check found 73.08 GiB free and matched all 13 preserved preflight files for 70464.
- **Decision** use actual free space for the next batch. Keep the compact recording bundles, timestamps, proof files and withheld recordings. The October reservation blocked the optional overlap, so the sample check ran separately.

## 2026-12-13 — Double Infinity preflight and V4d archive (M1-RECURSIVE-ROUND4D-20261212)

- **Ran** Reviewed a reversed deck and a later Reset menu refusal. Preserved the entire preflight and closed the paused batch through ordinary offline admission.
- **Result** Six recordings yielded 438 usable clips. Five failed timing, two failed capture and one stopped before recorder start. Drive checks covered all 69 objects. The restored recording reproduced its admission digest.
- **Decision** Use one take per tunnel. Count recovery and the 44-minute archive in the forecast. Keep the rejected recordings excluded and the three-fault cap unchanged.
