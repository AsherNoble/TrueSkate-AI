# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).

## 2026-12-14 — V4 handback pricing and restart checks (V4-RELIABILITY-20261214)

- **Ran** Priced storage for C–H from earlier releases. Interrupted the two-cycle offline runner during launch, booking release, upload, verification and alert cleanup.
- **Result** Scaling storage by clip count underestimated all six intervals. Keeping full storage time reduced median absolute error from 20.75 to 17.07 minutes. The controller recovered completed bookings. Failed alert registration blocked dispatch. A process ID alone no longer confirms a launch. [Evidence](experiments/V4-RELIABILITY-20261214.md)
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

## 2026-12-12 — Paired recording stop at The Berrics (M1-RECURSIVE-ROUND4D-20261212)

- **Ran** Checked two saved movies after a foreground check timed out and blocked the earlier cleanup. Reviewed the stale menu and repeated the fixed route from the visible tabs.
- **Result** Newark and The Berrics both matched, the equipment check passed and the receiver was disarmed. The interrupted movie remains excluded. The complete one had no supported absolute timing phase.
- **Decision** Return to one recording per tunnel with two decode threads. Two of the first three pairs stopped. Preserve all timing and fault limits.

## 2026-12-12 — Offline V4d storage timing check (IDM-DRIVE-RETENTION-20261212)

- **Ran** tested isolated admission during the compact upload with the ten-park collector and disposable copies. Checked the 18 saved recording indexes and 1,099 audit windows.
- **Result** all 256 combined tests passed. Lost leases, incomplete admission and changed inputs blocked the receipt. A retry checked the existing upload again. The projected 9–10 minute saving has no live measurement.
- **Decision** use the overlap only with a clear exclusive booking, adequate scratch and a settled collector. Keep separate laptop verification and exact review before reclaiming any inactive pixels.

## 2026-12-12 — Verified R4c storage handback (IDM-DRIVE-TRANCHE-ROUND4C-20261212)

- **Ran** archived the admitted take and its compact bundle, matched all 16 Drive objects from the laptop and restored all 267 source files on the rig under the ten-park collector.
- **Result** the original admission digest matched for all 73 validation clips. Upload and checks took 5m42s, restore and admission took 12m51s. The rig released 21m56s after the collector, with 79.76 GiB free. All four takes stayed local.
- **Decision** keep the two timing withholds and the recovered failed take outside training. Allow for the full restore even on short handoffs and size each recording group from available scratch space.

## 2026-12-12 — First two-take V4 tranche (M1-RECURSIVE-ROUND4C-20261212)

- **Ran** collected four attempts with two takes per tunnel and two decode threads. Storage verified the admitted recording, restored it and replayed admission.
- **Result** 73 validation clips passed. Two recordings lacked a unique supported timing phase and one hit a late USB completion. The first pair took 1,015 seconds. Closure through archive took another 21.9 minutes.
- **Decision** Keep the three withholds. Measure the longer run across the other four new parks. The 1,099 verified clips span 18 distinct recordings and the combined corpus would contain 6,554 clips.

## 2026-12-12 — Paris stock screenshot matching (M1-ROUND4-TEN-PARK-QUAL-20261212-R3)

- **Ran** checked 50 synthetic colour pairs from park previews and a complete tagged stock recording fixture, including a deliberately wrong dispatch image.
- **Result** The old conversion alone exceeded four intensity levels on all five Paris pairs. Matching BT.709 luma kept all five within 0.01. The wrong image still failed and both marker checks passed on the correct one.
- **Decision** For future captures choose the conversion once from the independent park diagnostic. Only Paris has the new tag. Preserve the current release, historical receipts and 5 ms limit.

## 2026-12-12 — Offline V4 recovery and native clip audits (IDM-DRIVE-RETENTION-20261212)

- **Ran** reconciled 17 compact pairs and 12 withheld paths, tested recovery across two windows and interrupted cleanup on synthetic fixtures, and checked native clip review against 254 saved recording indexes.
- **Result** each training member downloaded once. Recovery reproduced the loader digest, links and withheld bytes. The latest collector matched all 1,026 A+B windows. Storage passed 144 tests and the R4c overlay passed 216.
- **Decision** use one compact proof per cleared set and separate movie proofs. Keep the full restore, exclusive booking, exact plan approval and fresh cloud checks before removal. Use `clip-audit` with the collector's final episode list.

## 2026-12-12 — Verified R4b storage handback (IDM-DRIVE-TRANCHE-ROUND4B-20261212)

- **Ran** archived the 15 settled admits and 880-clip bundle in bounded exclusive windows, checked 172 Drive objects from the laptop, and reproduced the original admission digest on a full 188-file restore with the pinned collector.
- **Result** 13.25 GB in recording archives and 8.18 GB in the training bundle. Archive and commit checks took 40.66 min, restore and admission took 12.36 min, and total handback time was 60.35 min. Verified removal of 30 approved inactive pixel files raised free space from 72.08 to 86.16 GiB.
- **Decision** preserve the independent bundle index for direct Modal staging. Size later windows from measured free space and packing reserve. Measure combined and per-recording bundle retention by inode and keep withheld evidence pending separate authorization.
