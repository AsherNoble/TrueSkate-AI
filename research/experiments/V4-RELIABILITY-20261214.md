# V4 reliability and archive handoff

- **Question** Can a bounded V4 campaign survive a laptop disconnect and report its own progress or stop?
- **Result** H03 closed offline with 146 clips. The three later blocks stopped safely with zero. Two synthetic cycles finished through interruptions. Two consecutive live releases remain unproven.
- **Decision** Keep collection off between explicit launches. Count progress only at a verified storage release.
- **Next** Investigate missing gameplay timing patterns and foreground timeouts before another launch. Keep one take per tunnel and two decode threads.
- **Link** [Screen and gesture recordings for the IDM](../SYSTEM_MAP.md) · [Run and recovery procedure](../../docs/V4_CAMPAIGN.md)

## Ownership

The laptop worktree combines the collection and Drive branches. The private evidence folder `V4-RELIABILITY-20261214` contains the original Git references and a verified restoration of 956 files and 148 directories including the private cache. Its `PATCHES.md` gives a decision for every loose patch. Ten changes were integrated and tested. The other 26 include overlapping implementations, diagnostic tools and experiments with more concurrency. All 36 remain recoverable.

After the restore check, 433 redundant development files were removed from the rig. The rig retains versioned execution releases, private evidence, the required service builds and data. The file-based handoff does not require keeping the old interactive terminal open.

## Verified work

- H03 closed using the existing recordings. The independent laptop and rig listings matched 18 recording objects and nine training objects. Restoring a 169-file sample passed deep admission. Reclamation removed four inactive originals totaling 3,067,495,492 logical bytes. The rig reported 73.09 GiB free. The reversed deck, timing rejection and pre-dispatch menu refusal remain protected.
- The next Double Infinity block spent two schedules during calibration returns. On the third, all ten deck checks refused gameplay. The single exported recording reproduced 1,194 frames. Zero clips in 114.91 minutes, including 94.14 minutes interrupted. The three IDs remain withheld.
- On Paris, both HTTP clients encountered the same two-second foreground limit. The controller preserved the first movie after inspection and recovered the second timeout automatically. The third playback completed. Twelve candidate pairs from three eligible display holds and nine native gaps produced no qualifying phase pattern. The 5 ms requirement stayed in force. Independent decoding matched all 14,570 frame timestamps across the three withheld movies.
- Paris cost 41.14 minutes, including 9.22 minutes interrupted. On the final attempt, the native phase lasted 235.89 seconds and waiting for the label worker took 268.07 seconds. The monitor stayed quiet during automatic recovery and sent a separate alert at the final settlement stop.
- Newark completed three playbacks in 45.56 minutes. The first failed the helper marker fit. The others lacked a unique game display time. The laptop decoded 10,032, 10,090 and 10,063 frames and matched all 30,185 timestamps. The native export phase accounted for 672.4 seconds and the final label wait for 292.8 seconds. Cleanup, stock restore, disarm and booking release all checked out.

All three failed blocks have private pre-move backups. The rig and laptop agree on nine permanently spent IDs and zero pending exports. No failed attempt created a storage handback or moved the archive sequence beyond H. The two 73-clip validations used all six approved schedules. Both are closed to further use.

## Why the completed movies were withheld

| Take | Native frames | What failed |
| --- | ---: | --- |
| Paris 100200 | 10,095 | 3 physical holds and 9 native gaps gave 12 possible pairs, with no distinctive pattern. |
| Newark 100204 | 10,032 | The maximum held-out marker error was 7.788 ms. All 67 held-out codes missed the 5 ms limit. |
| Newark 100208 | 10,090 | 6 holds and 16 gaps gave 30 pairs, with no distinctive pattern. |
| Newark 100214 | 10,063 | 3 holds and 6 gaps gave 6 pairs, with no distinctive pattern. |

On the three gameplay failures the display clock itself was precise to within 0.08 ms. Before any motion or foreground filtering, no group of mutually connected possible offsets had more than two pairs, and both always had the same duration. Removing pairs cannot create the required signature. For three or more bounded holds the signature needs at least two different durations or at least three anchors with uneven spacing. The one- and two-hold exceptions remain unchanged.

On 100204 the phone logged 28 opening and 139 closing markers about two refreshes after the display-link target. Of those, 28 and 22 respectively appeared among the distinct matched movie codes. At movie frames 148, 176 and 10,010, the differences between movie and display intervals jumped by one refresh. The other three movies had no sustained two-refresh delay. All logged requests preceded their targets. This distinguishes the marker failure from the three missing game patterns. It does not locate the underlying cause. [Earlier XR2 runs](XR2-FRAME-GENERATIONS-20261128.md) also showed changes in presentation delay with explicit pacing.

On private training copies, the full verifier reproduced all four original errors. After verifying acquisition, the new check ruled out the three impossible game alignments in 0.39–1.20 seconds each on the laptop, including the movie hash. The marker failure still took the ordinary path. The shortcut can only withhold. Every potential admission still requires the full pixel, timing and foreground checks. A failed marker fit now reports phone and matched counts and interval jumps from the existing decode when available. Neither change has been measured on the rig.

## Reading the estimates

Through H, the eight releases contain 2,705 verified clips from 40 admitted recordings. They took 48.87 campaign hours through storage release, or 55.35 clips per hour. Including gaps between those releases gives 48.39 clips per hour. The three separately preserved failures add 12,096 seconds of service with zero credit. That brings the rate to 51.79 per hour over 52.23 campaign hours. Across the latest eight attempts the rate was 38.07. From A to the Newark stop, including launch gaps, it was 44.07.

Campaign time includes recovery and waiting inside each attempt. The 23 collector bookings in D through H show 23.48 hours between release and the next start within the same block. The longest was 19 hours 26 minutes between H02 and H03. The three failed blocks also include 1.72 hours of recorded interruptions. Together these account for 48.26% of the 52.23 hours. We have no equivalent complete booking history for A through C. These waits include operator review and cannot all be assumed avoidable.

H spent 52.72 minutes inside collector bookings and 79.15 minutes from collector release to storage release. That last interval included 39.55 minutes before the copy started, 8.01 minutes for the recordings, 18.16 minutes for sample verification and the bundle, 10.75 minutes before final verification started, and 2.68 minutes for verification and reclamation. The controller now passes work directly between roles after a verified release. Measure the effect on future actual releases before adding concurrency.

For each of B through H, we forecast its duration from earlier releases only. Pricing the full quota gave a median absolute error of 5.645 hours. Allowing earlier partial closures gave 3.069 hours. The corresponding 10th–90th percentile bands covered zero and four of the seven actual durations. A run can also stop without any archive. The controller suspends its finish estimate on an unresolved stop.

We also replayed all six consecutive pairs from B–C through G–H. Each pair used its two original ceilings and only observations available before the first launch. We measured from that launch through the second storage release, including the gap between bookings. Five pairs finished later than the median forecast. G–H took 28.01 hours against an estimate of 6.38. The pairs overlap and all ended in releases. They give no estimate of how often an unattended run will stop.

| Forecast | Median absolute error | Inside the 10th–90th percentile range |
| --- | ---: | ---: |
| Full clip ceiling at first launch | 10.05 h | 0 of 6 |
| Possible partial closures at first launch | 3.32 h | 4 of 6 |
| Revised at the start of the second booking | 2.64 h | 4 of 6 |

The revision improved four pairs. Both partial-closure estimates missed B–C and G–H. Keep updating after each release and show the full range. These were separate launches. Only the offline rehearsal below exercised two successive handoffs under one controller.

The original two-block estimate assumed two releases with 146 clips. Its median was 103.50 minutes and 15 of 64 historical scenarios exceeded the cutoff. The second block stopped 100.77 minutes after the first launch, including 14.08 minutes between blocks. Neither archive was released, so this observation has no release-time score. The full 146-clip shortfall remains.

For C through H, we also estimated storage from earlier handbacks only. Keeping the whole measured storage interval gave a median absolute error of 17.07 minutes and covered four of six actual times. Scaling it down with the clip count underestimated all six, gave 20.75 minutes of median error and covered two. New launches scale only collection when the clip limit binds and the storage interval is known. Both original validation estimates still reproduce exactly.

Applied retrospectively to the two 73-clip blocks, this change would raise the median release estimate from 103.50 to 201.98 minutes. The same 15 of 64 historical scenarios exceeded the cutoff. This assumes two releases. It does not predict the probability of a complete stop. The B–H coverage and errors above are unchanged. After an interruption the controller keeps the original start and reports the full elapsed cost. If the unfinished work has outlasted every applicable historical case, it withholds the finish time.

The current service estimate removes the operator pause between H02 and H03. The 2,705 clips then took 32.806 hours including all three failures. At 82.45 clips per hour, the remaining 14,656 would take 177.75 hours. The middle 80% of 1,000 resamples ranged from 149 to 226 hours. This history cannot establish the 147 per hour goal.

The earlier unadjusted estimate was about 283 campaign hours including the operator pause. In 1,000 resamples of the eleven attempts, the middle 80% ranged from 159 to 486 hours. At the latest eight attempts’ rate the same work would take about 385 hours. Both calculations depend on production resuming. Neither is a calendar commitment. Retained evidence still needs room above the protected disk floor. Free space at the final readback was about 69.5 GiB against a 63 GiB minimum for preflight.

## Failure and restart checks

The offline two-cycle rehearsal runs the real archive queue, receipt verification, sample restore, reclamation, release and independent readback using synthetic captures and a local store. One run lost an upload reply and restarted after each of the six worker exits across both cycles. It retained the original start and deadline. Each cycle produced one capture and one reclamation receipt covering two original files. Restart checks include a partially moved timeout audit. They verify the same original clocks, spent IDs, cleanup intents and booking releases before advancing.

Additional interruptions between a completed board entry and its marker rename recovered the original completion time in collection, copy and verification. A running storage booking stayed blocked. A missing controller exit could not hide either a permanent copy failure or a verification failure. Reclamation interrupted after either file removal could resume but could not be relabeled as retention.

An independent Worker and the rig share a single scheduled ntfy notice per incident. The provider acknowledged seven distinct incidents across the three stopped runs, four, two and one respectively. The last readback confirmed closure and no pending alert. The first WDA stop needed manual reconciliation after a provider failure. Later runs used the prearranged notice. A provider receipt cannot establish that the handset displayed the alert.

The Python client and JavaScript Worker passed offline tests for overlapping stops, a lost finish reply and a lost cancellation reply. A fresh capture needs a current alert reservation. An outage after confirmed closure can still let the notice fire before cancellation. The new idle check also measures each existing foreground reply separately and stops recovery above two seconds. We lack the corresponding setup measurements for the two Paris stops, so whether that check would have prevented a repeat is unknown.

In a local socket replay the ordinary client accepted a valid game reply at 2.255 seconds because each separate read finished inside two seconds. The corrected check rejected a 2.261-second reply and accepted one at 58 ms. A late wrong app or malformed reply remained ineligible for automatic recovery. Each case made one request. The check runs when a reply returns and cannot interrupt a series of slow reads at exactly two seconds. Future V4 takes report the guard's request windows after playback. The cause of the two Paris timeouts remains unknown.

A process ID alone previously counted as a launch even when a simulated controller immediately exited. Older releases could also publish an early running snapshot while replaying receipts. The laptop now checks the new child, campaign identity, fresh monitor acknowledgment and matching phone reservation before reporting a live start. A completed resume requires matching final evidence and closed alerts. An inconclusive launch stays unconfirmed and is never automatically reissued.

The post-run laptop changes, including the faster refusal, revised forecasts, alert handling and restart checks, are for the next reviewed release. The stopped rig packets remain pinned to the code they used. Use the private `INDEX.md` for packet identities, forecast inputs, full evidence, delivery records and backup recovery. Do not reuse a validation packet. No training, fleet restart or main-branch merge was part of this work.
