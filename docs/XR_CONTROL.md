# Private XR menu control

This standalone service mirrors XR1 and XR2 and sends a single gesture when you
let go of the trackpad. Tap, hold (up to five seconds), or draw a curved gesture with the laptop
trackpad. It does not record, calibrate, launch collection, or share dashboard
port 8400. Full normalized screen coordinates map through `scale_to_device()`
to 414×896 logical points; gameplay sampling exclusions do not apply to menus.

## Menu-bar launcher: start here

Choose **XR Remote Control** in the installed TrueSkate-AI-Dashboard menu app.
Its Python helper is tracked at `scripts/control/menu_open.py` and installed as
`Contents/Resources/open_xr_control.py` inside that app. It reads the private
laptop file `~/.trueskate_control.json`:

```json
{
  "ssh_host": "training-server@training-server",
  "launch_log": "/Users/training-server/trueskate-ai-runtime/tmp/xr-control-4e6a130b/control.log"
}
```

The helper reads the **last** launch URL in that log (launchd appends after a
restart), opens a loopback SSH forward and checks authentication before handing
the private URL to the menu app. Never print or commit the token. For a diagnostic
that prints no token, run with this checkout's Python:

```bash
.venv/bin/python scripts/control/menu_open.py --check
```

`connected=False` is normal before clicking Connect. `fresh=False` means the
phone's video feed is unavailable; a working web page alone does not prove touch
control works.

### “Could not open XR Remote Control”

Check these links in order:

1. **SSH:** `tailscale ssh training-server@training-server`. If this fails,
   resolve Tailscale/host access first.
2. **Web service:** on the rig, `launchctl print gui/$(id -u)/com.trueskate.control`
   and `lsof -nP -iTCP:8401 -sTCP:LISTEN`. To start a registered, stopped job:
   `launchctl kickstart gui/$(id -u)/com.trueskate.control` (no `-k`).
   Do not restart a running service with an uncertain gesture; follow recovery below.
3. **Phones:** both XRs must be powered, connected to training-server over USB,
   and unlocked. `idevice_id -l` should detect them. Keep identifiers private.
   Check WDA 8100/8103, Appium 4723/4726 and video 9100/9103. Do not restart
   healthy WDA to repair a stopped web service.
4. **Ownership discovery:** on the rig,
   `curl -s http://127.0.0.1:4723/appium/sessions` (4726 for XR2) must return a
   session list. A `session_discovery` error requires Appium maintenance with
   the flags in Prerequisites; never bypass the ownership guard.
5. **Stale token:** verify `launch_log` matches the running control service,
   then run `--check` again. A listener on laptop port 8401 alone proves nothing
   about the remote service or authentication.

The web service now runs as `com.trueskate.control`, independent of phone
services and collection. Its pinned source and private logs are under
`/Users/training-server/trueskate-ai-runtime/tmp/xr-control-4e6a130b/`.
The installed definition comes from `scripts/ops/com.trueskate.control.plist`;
copy it to the rig's `~/Library/LaunchAgents/` and register once with
`launchctl bootstrap gui/$(id -u) /Users/training-server/Library/LaunchAgents/com.trueskate.control.plist`.
It returns after login or process exit. Protect its log: it contains the launch
token. When changing staged source, update the plist and laptop `launch_log`
together. Stop the managed service with
`launchctl bootout gui/$(id -u)/com.trueskate.control`; killing it alone restarts it.
This job starts no WDA, Appium, collection, recording or gestures.

### Phone-service ownership (2026-11-01)

Appium now has separate jobs `com.trueskate.appium.xr1` and `.xr2`, from the
matching templates in `scripts/ops/`. They bind **127.0.0.1 only**, enable
recording and session discovery, and write private runtime logs to
`/Users/training-server/trueskate-ai-runtime/logs/appium-xr1.log` and `appium-xr2.log`.
Do not publish these logs: Appium includes device identifiers. The old service
launcher now uses the same flags when it must start Appium itself.

**XR1 keeps the instrumented October 26 WDA setup**, owned by its existing
single-device supervisor. Its prebuilt output is under
`/Users/training-server/trueskate-evidence/SCENE-PLAYER-20261018/timed-20261026/wda-instrumented/DerivedData`.
The standard `com.trueskate.services` job is deliberately restricted to
`iPhone_XR2`: letting both supervisors own XR1 caused competing restarts during
recovery. Do not restore `iPhone_XR,iPhone_XR2` while that instrumented supervisor
is in use. Its in-memory launch settings differ from the stable source on disk;
restarting it from the generic source does **not** preserve instrumentation.
The instrumented supervisor itself is not registered for autostart by this fix.

The previous standard job definition is saved privately as
`/Users/training-server/trueskate-ai-runtime/tmp/xr-control-4e6a130b/services.before-xr-control.plist`.
Rollback needs an idle maintenance window: stop the two managed Appium jobs,
resolve single ownership of XR1 first, then restore that definition if returning
to the standard build. Never run two WDA supervisors for the same phone.

## Prerequisites

- Existing healthy WDA/Appium and MJPEG forwarding on training-server:
  XR1 8100/4723/9100; XR2 8103/4726/9103. Nothing in this tool starts them.
- Collection and wrappers stopped. Any recognized collector process reserves
  both XRs conservatively, including between segments. No other Appium sessions.
- `.env` contains `IPHONE_XR_UDID` and `IPHONE_XR2_UDID`; identifiers stay on
  the server. Use the existing `.venv`; no new dependencies are required.
- Appium 3 must already expose `GET /appium/sessions` with
  `--allow-insecure='*:session_discovery'`. Older Appium 2 supports `/sessions`.
  Discovery denied/unavailable is a hard block, never interpreted as idle.
  This flag is a prerequisite for a separately scheduled Appium maintenance
  change, not permission for this launcher to restart Appium or healthy WDA.
  Keep Appium private. See the [Appium API](https://appium.io/docs/en/latest/reference/api/appium/).

## A phone with no USB link (Pico attached)

Launch with `--wifi XR2 <phone address> --pause-file <path>` and give the Pico
collector the same `--pause-file`. That phone is then reached through its own
WDA and video ports over Wi-Fi with no Appium. **Connect** creates the pause
file and succeeds once the collector has finished its current recording (up to
about a minute; press it again). The collector plays nothing until
**Disconnect** removes the file, so return to gameplay before disconnecting.
WDA on that phone is started by the collector, so it is reachable only while a
collector is running, and it restarts for a few seconds every 13 minutes.

## Launch

The manual launch below is an alternative to the managed service. Do not run
both on port 8401. The menu-bar launcher above needs no token pasting.

Use a separate committed checkout on the rig. Do not change its stable release
symlink. From the laptop:

```bash
tailscale ssh training-server@training-server
```

In that remote terminal, substitute the staged checkout's absolute path:

```bash
/Users/training-server/trueskate-ai/.venv/bin/python /absolute/staged-checkout/scripts/control/serve.py --env-file /Users/training-server/trueskate-ai-runtime/.env
```

Leave it in the foreground. It binds **only 127.0.0.1:8401**, prints a private
URL with a random per-launch token, and starts one shared MJPEG reader per XR.
Do not save the URL in shared logs. On the laptop, run from this checkout:

```bash
.venv/bin/python scripts/control/open.py
```

Paste only the part after `#` into its hidden prompt. The launcher uses OpenSSH
local forwarding through `tailscale nc`, because `tailscale ssh` does not expose
forwarding flags. SSH host-key verification remains enabled. It opens
`http://127.0.0.1:8401/` with the token in a fragment, then removes the fragment
from browser history. The token stays in tab-scoped session storage for reloads.
Keep this terminal open. All API reads require the token;
mutations additionally require the exact origin and a JSON body. No CORS access
or public hosting is provided.

Click **Connect** separately for each device, then **Open True Skate** if needed.
Connect attaches to running WDA with app launch, reset, force launch and app
termination disabled ([WDA attach guide](https://appium.github.io/appium-xcuitest-driver/latest/guides/attach-to-running-wda/)).
Only Open True Skate activates the game. **Home** presses the native home button
(exits the current app). **App Switcher** sends a gesture up from the home indicator that
ends in a pause; then draw a gesture up a card to close that app. **Control Centre** sends a gesture
down from the top-right edge. These are fixed system gestures with the same
fresh-video, ownership and no-retry guards as drawn gestures. Enlarge is
optional. Drawn paths appear before you let go. Escape, blur, resizing, pointer cancellation, leaving the screen,
or exceeding five seconds discards a captured path. Multitouch is unsupported.

One upstream reader feeds authenticated latest-frame responses to all browser
clients; `/api/XR1/stream` (and XR2) also provides authenticated multipart
MJPEG with a 60-second client lifetime. The UI refreshes at up to roughly 12 fps. Every displayed image carries
a server sequence; a gesture must reference a frame received within two seconds.
Browser decoding/network age, stale status, and hidden tabs also disable input.
A frozen image cannot be made fresh just by fetching it again.

Commands serialize per device; a connection epoch and increasing submission
number reject duplicates and old tabs. Failed commands are never replayed.
Session ownership is checked before each command. This is cooperative rig
operation: do not start an external collector/client while controlling a phone;
Appium has no cross-client atomic reservation API. The service does not take
sessions from other clients or delete them.

## Shutdown and recovery

Click Disconnect for both devices, close the browser, then Ctrl-C in the laptop
forwarder and remote service terminals. Normal service shutdown closes only its
own idle sessions and stops video readers. It leaves True Skate and WDA running.
A browser/tunnel close alone does not disconnect immediately; idle Appium
sessions expire after 300 seconds. Read-only status probes detect expiry without
renewing the session; a command racing expiry is rejected; Connect creates a new epoch.

- **Stale video:** inspect existing forwarding/WDA, foreground and portrait
  orientation. The control service retries video reads only, never gestures.
- **Busy/collector:** stop using the UI until the owner finishes. Do not delete
  its session or restart services to gain control.
- **Session discovery unavailable:** use the prerequisite maintenance change
  above. Do not bypass this check using WDA's status or stale heartbeat data.
- **Command outcome unknown:** control is quarantined for that service launch.
  Inspect Appium/WDA and the device; a timed-out gesture may have executed.
  Resolve only this service's orphan session after confirming command completion,
  or wait for its idle timeout. Restart the control service only after resolving
  that uncertainty. It intentionally sends no lift or replay on timeout.
- **Wrong geometry:** turn off Display Zoom and use portrait XR geometry;
  connection rejects other dimensions without applying offsets.
- **Tailscale “Failed to load preferences”:** in the agent sandbox this was an
  access restriction; the installed CLI worked outside that sandbox. Ordinary
  terminal `tailscale status` and `tailscale ssh` should succeed before launch.

Rollback: stop this standalone service and forwarding terminal. The rig release,
collector configuration, corpus, dashboard and WDA are unchanged. Remove only the
staged checkout if no longer needed; no migration is necessary.

## Verification and delivery evidence (2026-09-29)

```bash
python -m pytest -q tests/test_remote_control.py
node --test tests/remote_pointer.test.mjs
python scripts/ops/check_archive.py --base origin/main
```

Synthetic tests cover normalized/letterboxed coordinates, curved paths, taps,
holds, cancellation, validation limits, routing, busy ownership, timeouts,
duplicates, stale frames, reconnects and HTTP protections. No corpus or holdout is
used. The rig was reachable through Tailscale; WDA responded on both ports and
no collector process was found. Appium 3.3.1 denied session discovery on both
ports. The initial on-device validation was blocked by that prerequisite; no
service or gesture was deployed during that first verification pass. See the
subsequent authorized launch below.

For a complete navigation check on each XR: Connect,
Open True Skate, open the park menu, scroll its list once with one gesture, select a named installed
park, visually confirm its loaded scene, and Disconnect. Record the actual park
and results separately; never claim this checklist has run from offline tests.

Final verification: 367 Python tests passed, 2 skipped; all 3 Node pointer tests
passed; JavaScript syntax and archive integrity checks passed. Automated browser
visual verification was attempted against a synthetic local server but Chrome
computer access was not approved.

### Authorized launch (2026-09-29)

The operator requested launch and explicitly approved restarting only the two
Appium processes to enable touch control. Read-only checks confirmed all logged
sessions had ended and both recorders were idle. Appium was restarted with
`--address 127.0.0.1` and
`--allow-insecure=xcuitest:xctest_screen_record,*:session_discovery`; both discovery
endpoints then reported no sessions. Existing WDA remained healthy and was not
restarted. Collection stayed off.

Source revision `4380162` was staged at
`/Users/training-server/trueskate-ai-runtime/tmp/xr-control-4380162/source`.
The adjacent directory holds `control.pid`, private `control.log`,
`appium-XR1.pid`, `appium-XR2.pid`, their logs and `appium-rollback.json` with the
original Appium arguments/log paths. These runtime files are not source backups.
The control service and laptop SSH forward were started, the browser was opened,
and both panels connected. Final status showed each device available, not busy,
not quarantined, and receiving fresh video (40 ms and 2 ms frame age).

The operator reported the UI looked good and requested merge. No automated live
gesture or named-park navigation checklist result is claimed. The rig stable
release symlink was unchanged; the running UI remains on its staged source until
an explicit control-service restart. Stopping this UI does not undo the approved
Appium configuration; its saved original arguments are available for a separate
idle-time rollback if needed.

### System buttons release (2026-10-04)

Home, App Switcher and Control Centre were added in `4e6a130b` and staged at
`/Users/training-server/trueskate-ai-runtime/tmp/xr-control-4e6a130b/source`.
Read-only checks first confirmed the staged code imported with the rig venv and
neither XR had an Appium session. The `4380162` service was then stopped with
SIGINT and replaced; that directory's `control.pid` and private `control.log`
belong to the new launch. Appium, WDA, True Skate and the dashboard were not
restarted. The laptop `launch_log` now points at the new `control.log`. The
operator confirmed all three buttons work on device. Rollback: stop that service,
start `serve.py` from the `4380162` source, and point `launch_log` back.

## Agent menu navigation (2026-10-28)

For park switches without the operator, an agent drives the menus itself with
`scripts/control/agent_menu.py` (staged on the rig, default `/private/tmp/agent_menu.py`):
`shot` takes a WDA screenshot without a session; `tap` and `path` each start a
loopback Appium on 14723/14726, attach to the running WDA without launching or
resetting the app, send one W3C gesture and close. It refuses while the collection
lease exists or a collector runs, requires 414×896 portrait and never retries.

On the laptop, `scripts/control/menu_loop/` holds two temporary local pages served by
`server.py --run-dir RUN [--mjpeg-port 9100]` (loopback 8770):

- `/` — operator loop: latest screenshot; click for a tap or hold and move the pointer to draw a gesture,
  plus free text. Each Send prints one `INSTRUCTION` line for the agent.
- `/watch` — live low-res phone view, the agent's action log and a tip box
  (`TIP` lines). The live view needs a local forward of WDA's MJPEG, e.g.
  `ssh -f -N -o ProxyCommand='/usr/local/bin/tailscale nc %h %p' -L 127.0.0.1:9100:127.0.0.1:9100 training-server@training-server`.
  Close it before collection: streaming makes WDA encode video on the phone.

`act.sh RUN XR1 N "why" tap X Y|path MS JSON|look` logs the step for `/watch`,
performs it, waits 3 s and re-shoots with `shoot.sh`. Shots stay in `RUN/shots/`.

Observed navigation (XR1, 2026-10-28): SKATEPARKS in the bottom bar (0.304, 0.943)
toggles the list open and closed, and each tab keeps its scroll position. Macba is
on the **Real** tab (0.875, 0.172), second card. SLS parks are on the **SLS** tab;
a slow 1.0–1.2 s scrolling gesture moves about one card, while a fast one coasts several.
RESTORE PURCHASES floats over the lower right and can hide a card's ▶; scroll that
card clear first. Never tap padlocks, prices, SHOP, trash icons or the blue event PLAY.
