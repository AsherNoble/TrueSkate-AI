# Rig deployment and rollback

The XR fleet is on `training-server`, normally checked out at
`/Users/training-server/trueskate-ai`. Reach it via
`tailscale ssh training-server@training-server`.
If it disappears, follow the [manual recovery procedure](docs/RIG_RECOVERY.md).
Preserve the active booking until the actual worker and its result are checked.

The stable path points to a clean committed release; `/deployment.json` on the
dashboard reports the loaded/disk revisions, and `readlink` shows its directory.
Runtime data/environment live separately at
`/Users/training-server/trueskate-ai-runtime`; release-local links select them.
The original dirty checkout and its original storage remain preserved separately.
See the [2026-09-08 rollout record](research/history/RIG_ROLLOUT_20260908.md) for exact
paths, loaded-service exceptions and rollback. Do not delete the preserved
directory or edit/pull into the active release. See
[storage separation and backup limits](research/history/RIG_STORAGE_20260909.md).

## Services

Collection is intentionally **off**. Both collector jobs and collection-only
watchdogs are persistently disabled. The laptop agent-based autofixer has been
removed. Maintenance checks must be bounded; do not enable ongoing collection
or interpret intentional inactivity as a fault without explicit authorization.
See [autostart investigation](research/history/COLLECTION_AUTOSTART_20260909.md).

An approved [finite V4 campaign](docs/V4_CAMPAIGN.md) runs under its own
versioned release and exclusive bookings. It leaves the fleet services and
the stable release untouched. A lost laptop connection leaves the detached
rig process in charge. After a rig reboot, inspect its durable receipts and
the independent monitor before any explicit resume. Never clear a rig marker
to make a check pass.

| Service | Purpose |
|---|---|
| `com.trueskate.services` | Appium/WDA/iproxy health monitoring |
| `com.trueskate.appium.xr1`, `.xr2` | Private Appium with XR control ownership discovery |
| `com.trueskate.control` | Private XR control web service on loopback 8401 |
| `com.trueskate.dashboard` | Corpus preview and progress on port 8400 |
| `com.trueskate.keepawake` | Persistent per-login AC/idle system sleep prevention; independent of collection |
| `com.trueskate.collect.xr1`, `.xr2` | Experimental mixed SLS collection, when enabled |
| `com.trueskate.watchdog.xr1`, `.xr2` | Fleet incident/recovery monitoring |
| `com.trueskate.autooffload`, `.storageguard` | Configured storage/offload operations |
| root `com.trueskate.remotexpc-tunnel` | Recording attachment cleanup prerequisite |

The user-approved keep-awake LaunchAgent runs `/usr/bin/caffeinate -i -s` with `RunAtLoad` and `KeepAlive`. Install its template in the rig user’s `~/Library/LaunchAgents` and bootstrap it in the GUI user domain. Verify `launchctl print gui/501/com.trueskate.keepawake` and `pmset -g assertions`; the service must own both system and idle sleep prevention assertions. This is not a collection job and must not enable collection. The November 30 outage also produced repeated GPU restarts, a WindowServer watchdog timeout and an Intel integrated-GPU firmware panic; sleep prevention cannot prevent such a kernel crash.

XR1 uses WDA 8100/Appium 4723 over USB. It is unplugged for now: it is not
useful for collection until it has its own Pico route. A second Pico 2 and debug
probe are planned; XR1 then joins the Pico route below. In the old USB route XR2 used 8103/4726. For a
USB-attached phone, confirm USB and WDA health and the tunnel daemon before
recording. XR2 uses the Pico route below.

### XR2 Pico route (standard)

This is the standard collection route; today only XR2 has one. XR2's cable goes
to the Pico, which plays touches into it. The Pico connects to
the rig by USB; the phone never does. All rig control of XR2 runs over Wi-Fi:

- Each V4 batch opens its own pymobiledevice3 tunnel through the sudo tunnel
  wrapper, using the phone address and `--tunnel-python` from the registered XR2
  command. It checks the tunnel's device against `/usr/local/libexec/trueskate/xr2.udid`.
- If WDA is not answering, the batch starts the registered runner with
  `pymobiledevice3 developer dvt xcuitest` on the phone's address, port 8100
  (`xr2_timed_paths/run_comparison.py` `connection()`, up to three attempts).
  Recording, export and cleanup also go through that tunnel.
- When the batch ends it stops WDA and the tunnel. Between runs nothing listens
  on the phone's port 8100.

Expected and harmless in this route: no iPhone in `system_profiler
SPUSBDataType`, both XRs `unavailable` in `xcrun devicectl list devices`, a 404
for XR2 from the root tunnel registry (`localhost:42314`), and the root
`com.trueskate.remotexpc-tunnel` logging "No USB devices found" on a loop. None
of these show a disconnected phone. To check XR2 itself, ping its address, then
open a tunnel and WDA the same way (`connection(args, out)`) for a read-only
`/wda/activeAppInfo` and `/screenshot`. A stop's own evidence is in the cycle's
`batch-01/restore-transaction/tunnel-batch-*/` logs (`wda.log`, `tunnel.log`,
`capture-ahead/campaign-*.log`).
Keep segments at one minute, two minutes with the continuous 95 s plan
profile, or three minutes with the continuous 155 s plan profile (operator
approval 2026-12-09; the 160 s smoke profile stays experimental). The recorder stops 1.5 s before the plan's recording
length. Recorder start-failure caps, exact-UUID pull/decode/delete and the
two-attachment cap are unchanged. Size wrapper batches with
`scripts/ops/round_batch_timing.py`. Service templates live in `scripts/ops`;
the pre-migration installed definitions are preserved in ARCH-004.

**Current XR1 exception (2026-11-01):** its instrumented WDA remains owned by
the existing single-device supervisor; `com.trueskate.services` selects XR2
only. See [XR control startup, ownership and recovery](docs/XR_CONTROL.md#phone-service-ownership-2026-11-01)
before restarting either. Duplicate XR1 supervisors compete and must not be enabled.
In the Pico route `com.trueskate.services` is not used: it looks XR2 up over
USB, so it exits with "Device not found … no device came up". That is expected
and does not affect V4.

## Sharing the rig between agent sessions

Claude and Codex sessions book the rig in `/Users/training-server/Desktop/RIG-BOARD.json`
(not in Git). Read it before any phone or service work. `now` says who holds the rig
and what may run alongside; `requests` holds bookings (`who`, `need`, `exclusive`,
`minutes`, `earliest`, `status`: pending, granted, scheduled, running, done). Edit only
your own entries, write times in UTC with Sydney time in brackets, and set `done` when
you release. Heavy or timing-critical work also holds
`trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording`; nothing else runs while it exists.

## Deploy a committed revision

1. Check the current SHA, tracked/untracked source changes, active jobs, USB,
   WDA endpoints and tunnel. Preserve any new source before deployment.
2. Stage the candidate in a separate worktree. Reuse the existing environment
   only when dependencies match; do not upgrade a live environment during a run.
3. For collection/device behaviour changes, run offline checks and one bounded
   collector segment per XR into `tmp/`.
   Use the actual park name, or explicitly label an unclassified validation
   scene. Verify calibration, decoded frame counts and strict loader admission.
   Documentation-only changes do not require phone activity. Runtime-path-only
   changes require link/import/HTTP checks, not a new collection run.
4. Switch operational callers only between collection segments. Preserve
   installed service definitions and the previous committed revision. Do not
   restart healthy WDA services just because Python files moved.
5. Record deployed SHA, source-tree status and which long-lived services have
   actually loaded that revision. Verify dashboard and collector output.

Old entrypoint paths remain compatibility launchers. Canonical paths live under
`scripts/collection`, `scripts/idm` and `scripts/policy`. Most legacy shell
wrappers still expect the stable rig root; do not launch them from a staging
worktree and assume they select that worktree. Invoke the Python collector
directly for staging checks.

### Idle navigation versus blocking menus

The neutral five-button bottom navigation can appear over usable idle gameplay
(operator confirmation, 2026-09-08). It is not sufficient evidence that gestures
are blocked. For an operator-confirmed scene, the collector's explicit
`--allow-idle-navigation` option ignores only that signature and records the
choice in the segment manifest. Replay/camera, editor and foreground checks
remain enabled. Do not substitute `--no-menu-guard`.

This option does not relax calibration or dataset admission and does not
reclassify existing `.menu` samples. Frame filtering remains conservative;
changing historical corpus labels requires a separate validated review.

**Screenshot menu checks are optional (operator decision, 2026-10-15).**
- **What the checks are:** `collection/gameplay_filter.py` holds colour rules
  for:
  - the bottom navigation sliver;
  - the Replay editor;
  - the park editor;
  - the Bolt Challenges pop-up.
- **Why they are no longer needed:** every one of those menus opens from a
  button inside the protected control map. Since linear gestures started
  avoiding the whole map on 2026-09-22, every recorded rejection has been a
  false alarm: the sliver sliding away, a red ledge, or the red progress strip.
- **What the trick-speed batch keeps instead:**
  - It runs no screenshot menu check.
  - The foreground guard runs before every run, and every path avoids the
    controls.
  - A full-screen menu would also fail the calibration markers, which rejects
    the whole recording.
- **Older collectors** keep their checks, and existing `.menu` markers stay as
  they are.

The foreground guard checks both Appium's True Skate process state and WDA's
frontmost bundle. iOS Control Center can cover the game while Appium still calls
True Skate foreground; WDA reports `com.apple.springboard` in that state. Treat
that as contamination, reactivate True Skate, and discard any instrumented
segment in progress.

`scripts/rig_collect.sh` now lets the collector's start-failure cap terminate
the process. It does not endlessly restart a wedged recorder or send repeated
notifications; resolve the tunnel/attachment incident before restarting it.

Notifications never repeat. `notify()` suppresses an alert whose title and
text (standalone numbers ignored) match one sent within the hour, across all
processes, and the next send reports how many were dropped. Every send and
suppression is logged to `~/.trueskate-notify/sent.log`; that file is the
notification history (ntfy keeps only ~12 h). Persistent per-device conditions
(collector storage low, repeated recording-start failures) alert once until they
clear, via latches in `~/.trueskate-notify/latches/`. The services agent alerts
once when a device fails and once when it has been healthy for five minutes; a
fault that returns within that window stays one incident. Delete a latch file to
re-arm its alert manually.

## Recovery

For a code regression, stop only the affected collector/dashboard at a safe
boundary and restore its previous code path and saved service definition.
Do not reset a dirty checkout or erase data. A tag can be inspected safely with
`git worktree add --detach /absolute/new/recovery-path <tag>`.

For recorder failures, confirm the root tunnel, then inspect
`scripts/recover_remotexpc_attachments.sh --help` and use its dry-run before
targeted cleanup. Do not restart healthy WDA: expired signing may prevent it
from rebuilding. Never broaden a source migration into phone reconfiguration.

### Renewing an instrumented WDA build

When an expired profile actually blocks launch, sign from an authenticated
desktop Terminal/Xcode session on the rig. SSH may lack access to the signing
key even after Xcode account authentication succeeds. WDA is an XCTest runner:
use **Build For Testing**, then launch the resulting test product.

The timing endpoint must identify the source that produced the binary. Check
the WDA source revision and cleanliness, then pass this build setting (replace
`SOURCE_SHA` with that verified revision):

```text
GCC_PREPROCESSOR_DEFINITIONS=$(inherited) WDA_TIMING_BUILD_REVISION=SOURCE_SHA
```

Use a separate DerivedData directory and retain the build log. A successful
default Xcode build can still report `unversioned`; verify the running timing
endpoint before recording. A launcher that rebuilds from source must retain the
same setting and DerivedData selection. Check signatures/profile/device
coverage before replacing only the affected runner; preserve healthy peers.

The root recording daemon discovers attached devices at startup. A reachable
daemon does not prove both device catalogs exist. If a newly reconnected device
is absent, first confirm recorders are idle, then refresh
`system/com.trueskate.remotexpc-tunnel` with administrator authorization and
verify each device's catalog. Do not loop recorder starts.

The 2026-10-26 isolated deployment is mapped in the private
`SCENE-PLAYER-20261018/timed-20261026/INDEX.md`: XR2 remains on the shared
launcher; XR1 uses the existing launcher with a process-local build wrapper
selecting the verified tagged product. Stable source and service definitions
are unchanged. Temporary diagnostic Appium instances must stop after testing.

### Stale XCTest attachment recovery

The normal cleanup RPC can report success while leaving an old attachment in
place. The repository wrapper therefore lists again after `--delete` and exits
non-zero if a UUID survives. Do not treat the first success message as proof and
do not loop recorder starts or cleanup calls.

Use this deeper repair only for a verified survivor and only on the affected
phone:

1. Keep collection off. Confirm the root RemoteXPC tunnel, adequate device free
   space, no Appium session, and `GET /wda/video` returning `null`.
2. Copy every surviving UUID from testmanagerd's `tmp/Attachments` app-data
   domain to durable host storage. Record its size, media duration and hash.
3. Stop only the affected prebuilt WDA test runner. Do not rebuild it, restart
   Appium, or disturb the other phone.
4. Replace `tmp/Attachments` with an empty host directory using `devicectl
   device copy to ... --remove-existing-content true`. For an empty source,
   CoreDevice removes the destination directory. Never recreate it with a
   placeholder: that produced `XCTDaemon.ScreenRecordingError Code=7`.
5. Find the affected phone's `testmanagerd` PID with `devicectl device info
   processes`, terminate that PID with `devicectl device process terminate`,
   and relaunch the same known-good prebuilt WDA command. testmanagerd must be
   restarted while the bad directory is absent; restarting WDA alone did not
   repair the incident.
6. Make one five-second, gesture-free recording attempt. If it succeeds, stop
   and retrieve it, confirm `/wda/video` is `null`, and verify zero attachment
   UUIDs. Make one second short recording to prove the cleanup lifecycle can
   repeat before considering collection.

The validated XR2 incident and exact evidence are recorded in
[XCTEST-ATTACHMENT-20260922](research/experiments/XCTEST-ATTACHMENT-20260922.md).

Keep `.env`, datasets, cloud volumes and checkpoints independent of source
deployment. No corpus migration or cloud retraining is required by this refactor.

## Private XR menu control

The independent [XR control service](docs/XR_CONTROL.md) binds loopback port 8401
and uses laptop SSH forwarding. Stage it separately from the rig release. It
requires Appium session discovery and existing WDA/MJPEG; it never starts or
restarts services. Roll back by stopping the control service and its tunnel.
Navigation checks use no recording or collector smoke segment.
