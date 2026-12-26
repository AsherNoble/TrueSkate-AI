# Bounded V4 collection on XR2

**Do not launch yet.** Fix the defects listed in [V4-REVIEW-20261226](../research/experiments/V4-REVIEW-20261226.md) first.

The operator approves the park pool, recording profile, cycle limits, time budget and storage mode. Automatic fleet collection stays off. One explicit launch runs a finite campaign on `training-server`. No laptop connection, interactive shell, training job or new fleet service is needed during execution.

## Before preparing a packet

- Develop and test in a laptop worktree. Commit the tested code. Keep private packets, credentials and evidence outside Git.
- Check the rig board, existing holds, power, Wi-Fi, XR2 and Pico connection. XR2 uses the Pico route (`DEPLOYMENT.md`): it is not on the rig's USB, and each batch opens its own Wi-Fi tunnel and WDA. The operator must resolve any system prompt. Keep an existing healthy WDA service running.
- Keep the reviewed ten-park selector, qualified display cadence, eligible V2/V3 and random plans and every preceding storage release. Never reuse a reserved recording ID. Use the approved 155-second profile with a three-minute recording limit, one recording per tunnel and two decode threads. Other profiles retain their own limits.
- Check free disk against the 50 GiB floor **plus** scratch, bundle and rejected recordings. Preflight requires at least 63 GiB free for a single plan, 66.6 GiB for two and 70.3 GiB for three or more, so a withheld first movie cannot use up the space for the next attempts. Before each tunnel the collector reserves the same 50 GiB floor, 8 GiB for the subsequent storage copy, 2 GiB for scratch and 3 GiB per new take. Pending exports and unbuilt compact files cost extra. A storage release cannot fund its own initial copy. Check the existing Drive authorization. `retain` skips reclamation. `reclaim` permits only previously approved inactive original files after proof. Both modes require archive verification.

## Prepare and check on the laptop

Use canonical absolute paths. Set `MAIN` to the main checkout, `WT` to the session worktree and `POOL` to the reviewed plan pool. Choose a new private laptop directory `EVIDENCE` and an unused path `PACKET` inside it. Set `MONITOR` to the existing private laptop directory containing `watch.json` and `phone.json`. Set `WATCH_DIR` to the monitor directory **name** under the rig releases.

Set `FIRST` to the next unallocated lowercase name without a date, such as `round4i`. Use the approved `HOURS` (1–24 whole hours) and `MODE` (`retain` or approved `reclaim`). Put the approved ceilings in the shell array `LIMITS`, one per cycle (1–12 cycles, 1–1,500 clips each). Never replay the December 14 validation packets.

```zsh
umask 077
mkdir -m 700 "$EVIDENCE"
PY="$MAIN/.venv/bin/python"
OPS="$WT/scripts/ops"
export PYTHONPATH="$WT/src:$OPS"
export TRUESKATE_PARK_PROFILE=round4
"$PY" "$OPS/v4_prepare.py" --pool "$POOL" --out "$PACKET" \
  --rig-evidence /Users/training-server/trueskate-evidence \
  --first "$FIRST" --limits "${LIMITS[@]}" --hours "$HOURS" --mode "$MODE" \
  > "$EVIDENCE/packet-receipt.json"
KEY=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$EVIDENCE/packet-receipt.json")
RUN=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run"])' "$EVIDENCE/packet-receipt.json")
v4_campaign() {
  "$PY" "$OPS/v4_launch.py" --packet "$PACKET" --key "$KEY" \
    --watch-directory "$WATCH_DIR" "$@"
}
v4_campaign install
```

Run `install` once. It places the pinned files in a new release before running `check` and starts no collection. After a missing reply or `ready: false`, run `v4_campaign check` against that packet. Confirm the run ID, `ready: true`, phone quota, free disk and the `launch_before` cutoff. The launch window is at most four hours. A fresh launch requires a free monitor. A replacement for a stopped setup requires the same incident to remain open.

## Start, observe and stop

Use `v4_campaign run` **once** for an approved fresh packet. The controller records the start and estimate in `started.json` before the first booking. The launch receipt includes the process ID, `status` and `preflight_eta`. The estimate covers expected archive release, full clip ceiling and deadline risk.

For both `run` and `resume`, the launcher waits up to 90 seconds after detaching. A `running` receipt requires the new child's state, the matching packet, a fresh independent acknowledgment and an active phone reservation. A `finished` receipt requires matching final totals and closed alerts. A timeout, early exit or lost SSH reply leaves the launch unconfirmed. The child may still be working. Use both checks below and inspect the launch log before doing anything else. Never dispatch again on a missing reply.

The first command reads the rig snapshot. Check the run ID, status and timestamp. Only the second checks the independent heartbeat and scheduled phone notice. Confirm a recent `age_seconds` and positive `alarm_in_seconds` and `phone_in_seconds` during work. This check can still work when the rig is unreachable.

```sh
v4_campaign status
"$PY" "$OPS/v4_heartbeat.py" --config "$MONITOR/watch.json" --status "$RUN" --phone
```

- `completed` counts verified releases. `eta.closure` estimates when the remaining archives can close, including possible shortfalls. Its three time and clip estimates are the 10th, 50th and 90th percentiles of historical scenarios. They assume an archive will close. Compare `exceeding_deadline` to `scenarios` for cutoff risk. New packets with `fixed_storage` reduce the collection portion when the clip limit binds and keep the full measured storage time. Older observations missing that interval scale as a whole. At collector release, use only measured storage intervals for that cycle.
- `eta.campaign` prices the full clip ceiling. `eta.target` prices the remaining overall V4 target at the measured rate. The `at_risk` flag applies to this full-quota calculation. Check `supporting_releases`, `interrupted_seconds` and `elapsed_seconds`. Each live estimate drops historical cases shorter than work already done. Where none remain, `over_observed_range` is true and the finish time is unavailable. An unresolved stop suspends the estimates.
- New packets with `exclude_h_pause` exclude the 69,934.609908 seconds between H02 release and H03 start from launch, live and per-cycle estimates. The packet and published start record carry the choice through restart and replay. Historical scores use the original pricing. Raw outcomes and calendar clocks keep the pause. Compare the fixed 147 clips per hour goal with service through verified archive release.
- `eta.service` also counts separately preserved failures with zero yield and all elapsed time on the current cycle. The service clock reports `unadjusted_service_hours` and `excluded_pause_seconds` separately. It always removes just that reviewed H pause when present. On new releases, `service.variability.remaining_hours` gives the 10th, 50th and 90th percentiles for the whole outstanding target. Each of 1,000 scenarios resamples complete attempts with their time and yield together. The current elapsed work counts once. `no_release` counts samples with no yield. A null percentile means no finite completion for that part of the range. A small history may miss rare failures. Check this rate when comparing campaigns. `eta.calendar` includes the additional time between launches.
- `eta.outcomes` shows all completed attempts and the most recent eight in time order. Each separately preserved failure counts as an attempt with zero clips. `zero_yield_streak` counts consecutive failures at the end of the history. The current open attempt only adds time to `eta.service` until its outcome is settled.
- `status` reads local rig receipts even if the monitor is unreachable. When the final snapshot is missing or stale, `recovered_from_receipts` means the controller verified every completed cycle and reconstructed the response without restarting work. Confirm the monitor separately. A missing handback, conflicting final totals or a newer unresolved collection incident prevents that reconstruction.
- The rig refreshes status roughly every 40 seconds. It checks for real worker progress separately. When stopping, leave the supervisor, workers, marker and firmware restore path intact. Place an operator hold at `/Users/training-server/trueskate-ai-runtime/tmp/PAUSE-v4` on the rig. Wait for a safe boundary and verified disarm. Never remove a booking based on its age.
- The controller settles all queues, reopens the immutable training bundle and releases the collector before the storage worker can take ownership. Storage keeps receipts for verified copies, a deep sample restore, fresh remote inventory and serial reclamation. The only original files eligible are the admitted synthetic `native.mp4` and matching original `frames.npy`. Keep compact frames, withheld recordings, labels, clocks, logs and expert data. A new cycle requires actual release of both bookings.

### Check progress from the laptop while the rig is offline

With the paths and environment above, rebuild the report from the last reconciled laptop receipts. The rig evidence path identifies the paths expected in those receipts. The command makes no remote connection or changes.

```sh
"$PY" "$OPS/v4_timing.py" --pool "$POOL" --rig-evidence /Users/training-server/trueskate-evidence
```

The fixed goal is 147 verified, archived clips per hour. Each 73 verified clips have 1,787.76 seconds including any failed takes, recovery, transfer, proof and reclamation. The `service.pace` history and the completed campaign’s `pace` each compare their own verified count with this budget. A positive `over_budget_seconds` means the work was slower than the goal. The completed campaign includes launch and between-cycle time under the controller. The historical comparison reports failures separately from releases and excludes the H pause. The 100-hour target window begins after ramp-up, so no time spent developing the software increases the required rate. `remaining_hours_at_goal` is arithmetic at 147 per hour, independent of the forecast.

Check `as_of` before relying on the report. It ends at the latest known storage release or preserved stop. `service` counts time from launch to release or stop, including breaks between bookings inside an attempt. `calendar` also includes gaps between separate attempts. Use the remaining hours as a capacity estimate conditional on resuming work. `backtest` compares release forecasts with later verified releases, using only earlier observations to predict each one. Stopped attempts have no release time to score.

### Early timing refusal

For a fresh 155-second stock recording the V4 collector can rule out an impossible display clock before a second pixel pass. The first full native decode, original timestamps, export hash, cleanup, scene prelude and same-recording display trace are still required. The check considers every possible timing match before motion or foreground filtering. If none of those groups could ever give the required pattern, keep the movie and withhold the entire recording. Uncertain cases and all possible admissions use the full verifier. The 5 ms limit, the one- and two-hold rules, old exports and Drive verification are unchanged.

### Marker-confirmed timing

New stock recordings use the `stock-absolute-held-swap-phase-v4-markers` profiles. The v3 rule runs first and is unchanged. Only if it finds no single timing, and neither its two-equal-holds nor its single-hold route applies, does the marker rule run. It takes the timing from the helper's start and end markers (at least 12 codes each). It then requires at least two separate held swaps that fit that timing, no held swap that fits one or two refreshes away, the screenshot scope check and the 5 ms marker bookend budget. Recordings made under the v3 profiles keep their own profile and are never re-accepted by this rule.

For a failed marker fit, inspect `marker_diagnostic` in the new `clock-evidence.json` when available. It separates the phone's positive presentations from distinct codes matched in the movie. It counts delays near two refreshes and reports up to eight transitions per marker period where the movie interval and observed display interval differ by over half a refresh. These are diagnostic measurements for a 60 Hz display. A requested display time cannot establish when a game frame appeared.

## Interrupted work

The rig stores the run record under `trueskate-evidence/V4-RUN-<run>/`. Inspect `state.json`, `events.jsonl`, the cycle directory, physical campaign ledger, restore receipts and storage receipts. Keep every attempt. A laptop disconnect alone needs no action.

- Use `v4_campaign resume` on the same packet only after reconciling the stopped work. An ambiguous dispatch stays reserved. A completed collector needs a verified result. A lost storage response reuses the same queue, inventory and deletion intents. Only known transport failures with a released booking receive automatic retries, at most three attempts per storage phase. These are rclone exit 5, its wall-clock limit, and exit 1 when rclone could not reach Drive to open the remote: a failed DNS lookup, an unreachable network or no route. An earlier release blocks on the last of these. After checking that every message in the attempt's `failures.json` is such a failure and that the rig can reach Drive again, an operator may rerun the identical `v4_storage.py copy` command from `storage_command` by hand. It writes `storage-result.json`, and `resume` then reuses it. A permanent worker failure stays blocked even if its controller exit receipt is missing. If the board recorded completion just before a crash, the controller can finish releasing the matching marker after checking the original ownership, evidence and locks. A running Drive booking needs operator review. Never switch to `retain` after reclamation starts.
- A proven WDA refusal before any scene action can use a newly committed packet with the original preparation arguments plus `--previous-setup "$PRIOR_PACKET" --previous-key "$PRIOR_KEY"`. For an inspected foreground interruption after opening calibration, also pass `--withhold-stop "$STOPPED_ID"`. The latter consumes the next ID and one fault permanently. It requires the original failure, no recorder intent, no gameplay, verified stock restore, live idle scene, empty attachments and disarm. Previous debits remain in force. Both routes require the prior booking to be released. Install and check the replacement, then use `resume`. The run, plans, quotas and campaign deadline stay fixed.
- During ordinary V4 playback a watchdog stops motion when the whole foreground request reaches two seconds. Individual socket timeouts still apply. A reply arriving later cannot cancel a stop. A wrong app, malformed response, incomplete payload or unresolved read requires review. Only a timeout before the first reply byte or a complete but late game response can qualify for the existing recovery checks. A recorder disarm retires the watchdog before switching apps. Earlier releases checked the elapsed time only after the reply. After playback and guard shutdown, `foreground-read-counts` records up to 360 request windows in `events.jsonl`. A missing end means no parsed reply was available. Each ordinary V4 request also has a matching `poll_http_host_monotonic_s` row giving connection completion, headers received and body read on the same host clock. A missing stage is null. Waiting for headers includes network and WDA latency. For newer clients, `poll_socket_host_monotonic_s` gives send completion and first response byte, and `poll_tcp_counters` gives local send-buffer bytes, unacknowledged segments, retransmitted bytes, received bytes and retransmitted packets where supported. Missing data is null. These observations cannot establish why a request stalled. Redirects stop the guard before a second request. A guard still running at shutdown has no summary.
- In a single 73-clip block, a foreground read timeout during motion still stops playback and the entire physical wrapper. The controller may continue only after a clean exact export, empty recorder, verified restoration and disarm, stopped workers, protected failure proof, zero pending work, zero admissions and released booking. A new lease must confirm the same idle scene and the unchanged three-fault cap. Each of the three existing recovery checks now requires the foreground app reply within two seconds. See `batch-01/inspection/guard-timing.json` for separate request and total times when available. If power is lost after the full stop receipt, `resume` can finish a partially saved recovery. It checks both original trees against the preservation intent and binds the spent ID to the unchanged cycle start. A changed debit or absent exit evidence stops the run. The next schedule is fresh. The original failure and movie stay in the run and the active ledger. Different foreground apps, unknown stops and a reached cap require review.
- For a previous release stopped at this exact verified timeout, install a replacement with the identical arguments plus `--previous-setup "$PRIOR_PACKET" --previous-key "$PRIOR_KEY" --guard-stop "$STOPPED_ID"`. Require a successful read-only check with one prior recorder start, then resume that run. This cannot extend its deadline.
- Never reissue a take to recover an ambiguous recorder start. Follow the [exact recording and settlement procedure](WORKFLOWS.md#v4-finite-collection-and-drive-handoff). Missing firmware or disarm proof requires keeping the rig reserved. Respect all fault caps and operator pauses.

### After operator review of an exhausted block

Leave the failed run stopped. A verified rejection can remain recoverable without creating an archive handback. For the known case of two withheld opening calibrations and ten rejected deck checks on the third schedule, use a private backup of **both** original directories. Set `RUN`, `PACKET` and `KEY` to the stopped packet. Set `SLUG` to the uppercase dated tranche from its manifest. Use a fresh private `FAILED` directory. Keep hard links when copying the owner and release marker.

```sh
mkdir -m 700 "$FAILED"
tailscale ssh training-server@training-server \
  "COPYFILE_DISABLE=1 /usr/bin/tar -czf - -C /Users/training-server/trueskate-evidence V4-RUN-$RUN M1-RECURSIVE-$SLUG" \
  > "$FAILED/before-preservation.tar.gz"
v4_preserve() {
  "$PY" "$OPS/v4_failed.py" --packet "$PACKET" --key "$KEY" --pool "$POOL" \
    --backup "$FAILED/before-preservation.tar.gz" --watch-directory "$WATCH_DIR" "$@"
}
v4_preserve
```

After explicit operator review, `v4_preserve --apply-reviewed` locks the campaign, verifies both trees, the exact exported video, empty recorder receipts, restoration, disarm, released booking and delivered stop. It saves `STOP` on the failed run, moves the original collector intact into `failed-cycle/collector`, closes the old monitor and records the three spent IDs in the laptop pool. The run stays blocked and contributes zero. Use the same command to reconcile a lost reply. Never resume this failed packet.

The December 14 two-cycle validation used a new packet with `--validation-after "$FAILED_RUN" --finish-by "$CUTOFF" --limits 73 73`. Use a timezone-aware cutoff no later than the original deadline. Set whole hours so the launch fits inside both the approval and cutoff. The first cycle specified Paris and the second specified Newark, both on slot 2. Each reserves at most three fresh schedules. The archive names still advance only on actual releases. Never reuse this approval for a further campaign.

If the first validation cell has two verified timeout debits and then a complete movie with rejected timing, the same preservation command can check that outcome. It requires zero admitted clips, no outstanding work, a clear hardware fault counter, matching original and deferred exports, disarm and full release. It independently derives the remaining plans from the original packet. A failed cycle never produces a storage handback or advances the archive name.

For that case alone, the original approval covered one unused Newark block. The continuation used `--validation-after "$WITHHELD_RUN" --finish-by "$ORIGINAL_DEADLINE" --limits 73`. Its plan IDs and bytes, board, park, storage mode and latest possible finish must match the unspent allowance. Reusing the first reference, requesting a new pair or extending the deadline fails. A rejected deck in either validation cell also closes the approval. Its receipt records the parent and spent plans. A live fault cap still requires operator review.

Both validation cells have now exhausted their schedules. For the Newark outcome the final preservation also requires three fully verified exports, three independent timing refusals, and the exact three original plan hashes. Its `spent_plans` closes the Paris allowance. All nine IDs across the original attempt and the two validations stay excluded. No December 14 packet has permission to resume. See the [results and limitations](../research/experiments/V4-RELIABILITY-20261214.md).

An exhausted rolling block can also end early because the collector's disk guard closed it after its last finished recording. `v4_failed.py` accepts that case only when the wrapper log holds exactly one disk-guard close, after the last finalized recording, with positive free space recorded. The unrecorded later plans must be a trailing run of the block. The receipt's `reason` is `disk-closed`, `recorders` and `gameplay` count the finished recordings, and `unrecorded_ids` lists the plans that never recorded. All three IDs are still spent. A partial block without that log line stays open for review.

### Rolling screenshot pilot

Use `--rolling-pair` only for an explicitly approved fresh pilot. It requires `--limits 73 73`, `--mode reclaim`, and at most four hours. Paris and Newark use board 2, in that order, with at most three unused schedules each. The pilot cannot inherit the December 14 cutoff or the prior six schedules. Leave any new unresolved failure stopped with its evidence in place. No earlier approval can release its IDs.

Before each reset, the unlabelled rolling interval gets one additional guarded screenshot. It has a three-second budget inside the existing dispatch deadline. A lost reply cannot trigger another screenshot attempt. The image and its timing record remain under `cadence-prelude/`. The original reset check, final scene, calibration, movie and physical display proofs are still mandatory. The controller must verify and release the first archive before starting the second. This test measures timing yield and handoff reliability. The per-archive verification cost is large relative to a single 73-clip cycle.

A single setup retry is available for the reviewed Newark menu refusal. The original seven images, failed selector state and scene record must match, with no wrapper, recording, calibration debit or gameplay dispatch. Prepare the same rolling pair with `--previous-setup` and `--previous-key`. Check the original deadline, zero recorder starts and open incident before resuming. The verified replacement enters Inbound before Paris so that selecting the current park cannot leave the same moved camera view. Both scenery checks and all final board checks remain mandatory.

A first rolling arm that stopped while selecting its park, before any recorder, take or restore transaction, closes the same way. The receipt's reason is `setup-stopped`, with zero recorders and all three IDs listed as unrecorded. The IDs stay spent. Any take folder, worker lock, recorder transaction, ledger entry, restoration or other error refuses it. An ordinary cycle closes the same way at any point in a run; a later cycle's receipt is timed from that cycle's own opening.

A cycle that stopped after earlier takes, on a deck refusal, a park-selection stop or a foreground timeout, closes as a partial cycle. Its earlier takes may be admitted, awaiting admission or withheld for timing. At least one must exist. Admitted bundles and verified movies are kept, and every plan stays spent. If the XR2 link drops with the timed-out read, the collector cannot export the stopped movie, and it stays on the phone. Before closing, open a tunnel without launching WDA and list `tmp/Attachments`. It must hold exactly that take's UUID. Pull the movie, decode it fully, then delete that exact UUID with `--saved-file`. Put `native.mp4`, `export.json`, `cleanup-intent.json` and `cleanup.json` in the take's `operator-recovery/` folder, then take the closure backup. `v4_failed.py` checks those receipts in place of the missing `verified-export` event.

An exhausted rolling cycle with three fully accounted schedules and no admissions can be reviewed using the failed-cycle backup and dry run above. Supply `--original-packet "$PRIOR_PACKET"` for the reviewed setup replacement. If the second cycle stopped, publish the first archive independently before adding `--stopped-tranche round4j` for that case. Match the actual second tranche name. Keep the original deadline, prior stop proofs and all three plan identities. This path requires a completed settlement with rejected independent timing and no outstanding hardware cap. It grants no further captures.

## Collect the receipts

After a verified release, set `LAST` to the lowercase, undated name of the last completed tranche and `RCLONE` to the absolute laptop executable. This command reads the rig, independently checks both Drive listings and only then publishes verified handbacks into the laptop pool. It can be repeated with the same inputs.

```sh
"$PY" "$OPS/v4_receive.py" --packet "$PACKET" --key "$KEY" --pool "$POOL" \
  --evidence "$EVIDENCE" --rclone "$RCLONE" --through "$LAST"
```

Read `<tranche>-archive/timing.json` for the wall-time partition, outages, interrupted calibrations, failed workers, physical substeps, Drive events, admission counts and forecast error. Substeps can overlap. Sum only the wall-time partition. Each movie's `measured.media` gives the decoded frame count and first-to-last timestamp span. The observer can stay open during a failed take's export, so its wall time can be longer. The final readback also saves `v4-run-<run>-performance.json` with the whole launch-to-last-release duration, original history estimate, yield, shortfall and each cycle’s forecast error. Its rate includes failed attempts, interruptions and the transitions between cycles. The report checks the recorded launch estimate against the original history. For releases that predate that field, `launch_recorded_by_runner` is false and the estimate is reconstructed. Use `eta.service` to count separately preserved failed campaigns as well. Confirm the final status is `finished`, the monitor is closed and the scheduled phone notice is gone before retiring the campaign.

## Independent incident delivery

The installed monitor uses one Workers script and a SQLite Durable Object. The rig only sends heartbeats and reads receipts. The service has no rig credentials or command channel. A new capture requires a fresh acknowledgment immediately before booking. An active worker retains its 150-second monitor grace period. Closure requires the Worker to confirm the exact finish before the controller cancels the notice. A network outage between those steps can still let the notice fire. Reconcile the pending cancellation with the same finish receipt. A stop replaces it with an incident under the same sequence ID. No periodic reminders are sent. For an outage the Worker checks after five minutes. The independently scheduled ntfy message remains valid even if both computers lose power. Its delay is 300 to 525 seconds from the last successful reservation, subject to the free quota. A provider receipt cannot establish handset delivery. If the notification acknowledgment was lost, reconcile the exact sequence with the provider and Worker before rearming. A delayed confirmation alone is no reason to send another alert. On an approved resume after the recent feed has expired, the controller can use the Worker's delivery receipt for the same run and exact sequence. This requires a positive delivery count, no outstanding alarm and no pending phone reservation. The next reservation must use a new sequence. If a crash interrupted registration, the controller first tries to reuse the live reservation. An expired, unregistered reservation requires proof of its exact delivery from the phone service.

Use the existing deployment. A new approved installation needs Wrangler on `PATH`, Workers Scripts write access (`workers_scripts:write`) and the existing `NTFY_TOPIC` from the private laptop environment. The installed OAuth grant also includes `offline_access` for renewal. It has no other optional Cloudflare scope. Supply the account ID only to the deployment command. The restricted login needs no account listing. Keep the bearer key and topic outside Git. For an in-place upgrade, use the existing private folder and append `--update`. Preserve the endpoint and key.

```sh
CLOUDFLARE_ACCOUNT_ID="$ACCOUNT" "$PY" "$WT/tools/v4-watch/deploy.py" \
  --private "$MONITOR" --env-file "$MAIN/.env"
"$PY" "$OPS/v4_heartbeat.py" --config "$MONITOR/watch.json" \
  --probe-folder "$EVIDENCE/new-silent-probe"
```

For a fresh installation, securely copy only `watch.json` and `phone.json` to a private `v4-watch-<release>` directory under the rig releases. Use mode 700 on the directory and 600 on both files. Keep the raw `watch-key` on the laptop. The silent probe exercises a separate alarm, repeat suppression, rearming and closure. It never sends a phone message. Verify the actual reservation with `--status "$RUN" --phone` after launch. A live run needs a current heartbeat and a single future alert. If cloud status is unreachable, inspect the rig before doing anything about the pending notice.

## Foreground check without recording

For an authorized maintenance check, run `v4_foreground_check.py` from a dedicated pinned release with `--ticket` (fresh 12 lowercase hex characters), `--commit` (full release revision) and `--cutoff` (absolute approved end with timezone). The exclusive ten-minute booking requires idle services, identity, signing coverage and the tunnel. An explicit connection refusal permits starting one owned runner. Ambiguous status prevents launch. It does not start a session, activate an app, send a gesture or start recording.

The sample checks the same app every half second after a reply. It ends after 250 reads, three minutes, a two-second read failure, a foreground change or a hold, whichever comes first. Confirm `receipt.json` and the matching released marker under `V4-FOREGROUND-<ticket>`. After a lost reply inspect evidence and the board first. A check of the runner alone is weaker evidence than a check during play. Neither clears a stop or authorizes another capture.

For a short control measurement, `--compare-health` alternates the normal foreground read with a static reply in the order app, static, static, app. Only the app reply identifies the foreground. A clean three-minute stop can have `complete=false` if fewer than 250 requests fit. Inspect the stop reason, counts and app match together.

### Temporary XR2 testing app comparison

This separate operation needs specific approval for an app replacement. It never starts a recording, sends a gesture, activates the game or changes the service pointer. Use a private versioned release and the original service record. Run `v4_identity_trial.prepare` under the controller with an empty new ticket, the exact unsigned library and an absolute deadline. Only signing uses the logged-in desktop. Independently read back both signatures, profile coverage, original app and stage receipt under the campaign lock. Pin its digest on the laptop.

Launch `trial` once on the rig with that digest, the same ticket and deadline, and the full release revision. A one-hour exclusive booking covers the original check, temporary install, idle comparison and restoration. The comparison itself ends at the first error, three minutes or 250 total reads. Each step verifies the paired phone and test profile. A running service or ambiguous connection prevents replacement. The short empty sessions identify each build and close before the timed requests. The original runner comes directly from the verified signed service folder. The timing helper stays installed throughout.

After a lost connection, inspect `V4-IDENTITY-<ticket>` and the board. Do not repeat a launch. A `restore-required.json` records the intent before the swap. Require `original-verified.json`, the original live revision, matching release marker and board and the unchanged service proof before declaring success. If the worker died with a pending restoration, `recover` can only use its existing unexpired booking. It checks the installed version without another install if an attempt to restore is already logged. An unverified restore keeps the booking for human intervention. A successful comparison never clears a collection stop.

### Promoted XR2 runner

Since December 16 the XR2 service runner is the build with the light foreground read (WebDriverAgent fork `e638c8da`). `v4_services.REVISION` names it and `PREVIOUS_REVISION` the runner it replaced. Every V4 booking uses the light read. To promote a staged app, run `v4_renew.py --promote TICKET` over SSH with the campaign lock free. It reuses the staged `V4-IDENTITY-<ticket>` app only if its helper and diagnostic revision match, takes the signing identities from the verified pair's own signatures, signs on the desktop session and reads provisioning profiles directly. Then `install-services` with `--service-folder` installs it and writes a fresh service receipt. An older receipt reads as not ready, never as verified. The temporary-app sections below apply only to the replaced runner.

If the phone already shows the route's first park, selecting it does not reload it and its start-view check fails. Scene selection then goes straight to the target, which must still pass its own check, and records `via_unverified` in `heal.json`. A first cycle of any size that stops selecting its park before any recorder closes through `v4_failed.py` as `setup-stopped`, with every booked ID spent.

Before choosing a park, the pre-batch heal closes two reviewed menus left over from an earlier stop: the Reset menu and the Skateparks list on its SLS tab. Each must match its reviewed screenshot twice, 0.4 s apart. The heal then taps only the close X, once, and requires gameplay. It never picks a menu item or a park. Any other menu, including the Skateparks list on another tab, still stops the heal. The references stay on the rig: `M1-RECURSIVE-ROUND4H-20261213/batch-03/never-dispatched/recursive-v2-3m155-100157/scene-selection/00008-session-marker-menu.png` and `V4-RUN-db936618c5336905f2331257795704e6/failed-cycle/collector/heals/before-batch/selector/00001-heal-before.png`. Put both in the media offload's keep list.

If gameplay hides the navigation bar instead, the heal taps True Skate's reset button once, at (207, 50), and looks again up to four times. A take can leave the board balanced on its edge, with its trick text still showing, and the game then never brings the bar back (run e024ec9b, cycle O). The tab check that follows is unchanged: a bar still hidden stops the heal.

Each batch opens its Wi-Fi tunnel to XR2 up to three times, 5 s apart, while it fails before reporting ready. `tunnel.log` records each failed try. A tunnel that reports a different address stops at once.

Once the tunnel is open, and before any recording, the batch copies 4 MB to XR2 and back (`scripts/ops/xr2_link_probe.py`, `scripts/ops/v4_device/link.py`). A healthy link returns it at 4.7–6.5 MB/s in about 2 s. Below 3 MB/s the batch retries at once, then every minute, for at most 10 minutes and only while a whole take still fits. `link-check.json` in the batch folder keeps every copy's timing. If the link stays slow, the batch stops before recording, the original app is restored and the alert reads "Wi-Fi link to XR2 stayed slow". Idle foreground polls look the same on a good and a bad link, so they are not used. The usual cause is the rig roaming to a distant access point. Rejoining its Wi-Fi fixed it on 2026-12-16. A copy that fails outright, rather than running slow, can mean the tunnel itself was lost: the batch then closes it and opens a new one, at most three per batch (`connection`, `connection-2`, `connection-3`), all inside the same wait budget. A stop here after finished takes closes as `link-stopped`: its last batch holds only tunnel logs and `link-check.json`. Admitted takes are kept, including any the stopped label worker admitted after the ledger last updated; the rest are withheld and every booked plan stays spent.

The board check is record-only (operator, 2026-12-16). The selector proves the board in the board menu, and nothing opens that menu before motion. Each take still photographs its board in the park after selection and compares it with the board before motion. A colour difference over 12 is saved as `deck_check: recorded-mismatch` with its score and screenshot, and collection continues. On 196 saved takes every mismatch was the right board, respawned turned, shifted or worn. Board wear is managed by repairing in game, not by this check. The earlier feature match and agent approval file are removed.

### Temporary XR2 testing app during one pilot

This needs its own approval. Stage the app as above with a fresh ticket and a deadline at least 75 minutes after the latest possible pilot end. Prepare with `--rolling-pair --identity TICKET PIN DEADLINE`, then `install`. `swap` starts one detached rig worker. It proves the original runner, installs the temporary one, releases the rig and waits. Then use the ordinary `run`. Neither the run nor any later cycle starts unless that packet's app is installed and its worker is alive.

When the controller exits for any reason, the worker books the rig again, restores the original runner and proves it live. If no run starts within 15 minutes it restores anyway. It waits through a held lock, another booking or an operator hold, and the laptop is not needed. `swap-status` is read-only. Require `restored: true`. If the worker died, `give-back` continues from its receipts. A failed restoration keeps the booking and sends no separate phone alert, so check `swap-status` after every pilot.

## Signing and service checks

Keep a healthy WDA service running. If readiness has expired, use the existing operator account in the signed-in Xcode session on the rig. Keep the same team, XR2 and app identities. The runner, its nested test and the timing helper all need coverage through the deadline. In the rig's desktop session, use the installed release path as `RIG_PACKET`, its packet digest as `KEY` and a fresh `V4-XR2-<date>-<attempt>` evidence folder name as `SERVICES`.

```sh
/Users/training-server/trueskate-ai-runtime/.venv/bin/python -IB \
  "$RIG_PACKET/release/scripts/ops/v4_renew.py" --key "$KEY" --service-folder "$SERVICES"
```

This stages signed copies of the last verified pair. It does not install apps. From the laptop, use `v4_campaign --service-folder "$SERVICES" verify-services` for already installed builds. Only after a proven WDA refusal, use `install-services` for the staged pair or `renew-test-profile` for the test profile alone. Keep the idle checks, tunnel, booking, five live clock replies, game foreground and released marker. Stop on any mismatch. Store each readiness receipt separately. An operator hold always takes precedence.
