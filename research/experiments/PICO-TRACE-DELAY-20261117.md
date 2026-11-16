# Independent optical trace-delay pilot

Question: how long after a known input position does the XR show the trace there?
Result: two visible-onset windows are approximately 126–147 ms and 84–105 ms after successful Pico USB completion; n=2, not a universal delay.
Decision: camera method is usable; no label shifts from two stationary taps. Native export recovered; stopped Pico clock repaired and guarded.
Next step: measure the successful 30-gesture pilot against its original slow-motion camera movie; retain cleanup failure explicitly.
Link: establish the independent delay needed to interpret Model 1 trail labels, then label expert gestures for Model 2.

## Scope and interpretation

The operator proposed the iPhone 11 rear slow-motion camera and approved preparing
the pilot while positioning it over the XR and Pico. Existing equipment, $0;
bounded local/rig diagnostic, no autonomous collection. XR brightness was raised.
At 240 fps, adjacent samples are 4.17 ms apart; exposure, rolling shutter,
display scanout and ambiguous trace edges still contribute measurement uncertainty.
Keep the original high-frame-rate file and its timing, not an edited slow playback.

The Pico LED marks a **successful USB completion callback**, not physical finger
contact or guaranteed exact USB bus arrival. Submission/completion receipts and
GPIO timestamps bound that reference. This first pilot measures that reference
to visible trace. Physical finger/digitizer latency remains a separate question;
do not apply a Pico result to finger input without evidence.

## Prepared implementation

- `PICO_STREAM_OPTICAL_MARKER=1` opts into GP25 on non-wireless Pico/Pico 2.
  Normal builds retain the disabled path. The LED is on when the completed
  first-finger report is down at x >= 0.5; otherwise off. Failed or mismatched
  callbacks do not produce reference edges.
- A fixed 128-edge SRAM log records callback time, timestamps bracketing the
  actual GPIO write, report token, position, down state and LED level. Overflow
  is explicit. No callback serial logging, allocation or waiting is added.
  Read only while idle with `read_pico_optical_log.py`: two matching running reads, never halt/resume. Clock progress checked before playback.
- `record_pico_optical.py` defaults to preparing a schedule only. Execution needs
  an explicit flag and a fresh camera-ready file, expires after three minutes,
  checks the recording daemon/foreground and uses the existing guarded player.
  There is one recording attempt, no automatic retry or attachment-wide cleanup.
- Framing: two centre taps. Pilot: ten centre taps, twelve horizontal sweeps at
  three speeds, four pauses and four reversals, all at y=0.5, under 45 seconds.
  No reset/menu taps. Actual 60 Hz source knots and full USB receipts are saved.
- Native 60 fps recording is stopped in `finally`; the pulled movie must decode,
  have monotonic timestamps and sufficient frames/duration before deleting its
  exact phone attachment. This diagnostic is not admitted training data.

## Preparation evidence

Evidence root on rig: `~/trueskate-evidence/PICO-TRACE-DELAY-20261117/`.
`INDEX.md` lists build, original full flash backup, install/rollback and probe logs.
RP2350 build uses the deployed Arduino-Pico 4.4.4/TinyUSB profile at 1 Mbaud.
Initial serial/network attempts failed; exact original flash was restored and
verified before retrying. Operator reconnection and current Wi-Fi address then
restored access. Bulk logs and original flash remain in the evidence root.

Compare early/late gestures and speeds against LED-clock anchors, retaining
ambiguous observations. Never fit absolute delay from the trace itself or assume
one delay if measurements vary by event/speed. Collection and training stay off.

## Connection recovery and live preflight

The operator supplied the XR’s current Wi-Fi address (retained privately, not in
Git). The tunnel connected; Developer Mode was enabled but no developer image
was mounted. Mounting it restored the installed WDA runner; Workshop foreground
and native screenshot were checked. No healthy WDA service was restarted.

The original Pico image answered four pings at 1 Mbaud. A check at the older
2 Mbaud setting stalled serial access; owned diagnostic processes were stopped.
The operator reconnected the Debug Probe USB cable. The marker then flashed and
verified, passed four pings at 1 Mbaud, and completed 757/757 neutral reports
with zero down reports. Idle SWD readback returned the expected 5,136-byte log
with version 1, zero edges and no overflow. Stay at the verified 1 Mbaud.

The two-tap `framing3` session reached its explicit camera gate; no automatic
release. Preserve failures alongside this recovery, rather than attributing all
earlier failures to firmware.

## Two-tap framing result

The operator confirmed recording before the camera gate was released. Player
passed: 1,898 submissions/completions, 95 down reports, 13 planned down ticks;
only expected cancel reason 1. The operator confirmed both LED flashes and
orange touch marks were clearly visible, then offered the original camera file.

Four SRAM edges match unique successful completion receipts exactly. GPIO writes
follow callbacks by 2–4 microseconds; writes are bracketed within 1–2 microseconds.
Submission-to-callback intervals are 929–966 microseconds. These are reference
timing checks, **not** input-to-trace latency measurements.

Native recording was recovered after identifying the newer developer-image path
`tmp/Attachments/<UUID>` in installed Appium. The helper tries only the two known
XCTest layouts through the normal authenticated service. Full decode passes:
359 frames, 6.017 s. The exact-UUID deletion RPC returns success but the file
remains listed; cleanup is unresolved and must not be reported as complete.

Evidence: `framing3/{plan,player,receipts,marker-edges,recording}.json`, raw
`marker-log.bin`, readback log and `pull-recovery.log` in the rig evidence root.
A local analysis copy lives under `/private/tmp/pico-trace-delay-20261117/rig/`.

## Camera measurement: two stationary taps, provisional

The supplied `IMG_9647.mov` was moved from the accidentally chosen SCENE-ROUTINE
review folder to `/private/tmp/pico-trace-delay-20261117/IMG_9647.mov`, as requested.
A retained copy is in the laptop evidence root at `camera/IMG_9647.mov`. Its
5,900 decoded images play at 30 fps; the timestamps are slow playback times.
The actual Pico LED (not Debug Probe activity LEDs) is visible at the right edge.

Green-pixel thresholds 20/50/100/150 all locate LED pulses at zero-based frames
2775–2802 and 2966–2989. Their known board-time edges fit a local sample spacing
of 4.190 ms, consistent with approximately 240 fps capture within edge-sampling
uncertainty. This calibrates the neighbourhood of these taps, not the whole movie.
There are no identical adjacent decoded frames in the 300-frame event excerpt.

| Tap | Last indistinct → clearly visible mark | Frame-derived delay from LED |
|---|---|---|
| 1 | 2805 → 2809 | approximately 126–147 ms |
| 2 | 2986 → 2990 | approximately 84–105 ms |

These are manually inspected visibility windows, not confidence intervals or
accuracy guarantees. Exposure, rolling shutter, display scanout and the dimming
Automation Running overlay are not calibrated. The roughly 40 ms difference
does not support one universal constant; its cause is not established. This is
**Pico USB completion → visible stationary trace**, not physical-finger latency
or moving trace-head lag. Native-video time conversion remains unmeasured.

Reproduce with `scripts/analysis/measure_pico_optical_framing.py`, the retained
video, `rig/marker-edges.json`, and onset windows `2805 2809` / `2986 2990`.
`analysis/measurement.json`, `scan.npy` and the two onset/contact sheets retain
the numerical and visual evidence; `INDEX.md` maps the scratch paths. No labels,
checkpoints, splits, corpus or training changed.

## Moving pilot failure and repair

`pilot1` rejected its first all-up REPLACE; no execution receipts or touches.
Its short native recording was recovered. A one-second neutral diagnostic
reproduced it: ARMED, RESERVE and REPLACE all reported board time 2,319,228,185 us
while host time advanced. REPLACE source was 4,083 us ahead of that stopped clock;
the receiver correctly refused it. Synthetic C++ regression reproduces rejection
and accepts the same plan once the board clock advances; limits unchanged.

After cable reconnection, the timestamp remained identical. SWD read-only core
status showed core 1 halted; both timers showed debug-pause active. The earlier
halt/dump/resume extraction left that core stopped. Direct resume failed; idle
`reset run` restored clock progress without changing flash. The new running SRAM
reader returns two identical valid logs without halt/resume. Before/after it,
eight spaced pings pass (~87 ms advancement), and one-second neutral runs deliver
757/757 and 761/761 reports, zero downs. The recording runner requires this
spaced liveness check before its camera gate. Failed playback still exports its
partial native capture and raises the original failure. 37 focused checks pass.
Evidence: `pilot1/`, `neutral-audit-1.json`, `debug-*.log`, `clock-*.json`,
`neutral-{reset-before-read,after-running-read}.json`, `running-read-test.*`.

## Successful moving retry

After fresh camera confirmation, `pilot2` completed all 30 gestures: 14,750/14,750
reports, 4,456 down reports, 606 planned down ticks; only expected cancel reason 1.
All 64 LED edges match unique successful completion timestamps and expected
positions (lifts retain the last down position). Callback→GPIO 2–9 us, GPIO
brackets 1–2 us; submission→callback 51–659 us. Running SRAM reads match, no
overflow. Native movie fully decodes: 2,135 frames, 35.597 s, largest gap 33.334 ms.
Exact-UUID cleanup still fails; attachment retained. Rig/laptop evidence `pilot2/`;
original camera movie pending. No measured moving delay or label shift yet.
