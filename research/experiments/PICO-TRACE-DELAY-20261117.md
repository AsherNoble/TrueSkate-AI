# Independent optical trace-delay pilot

Question: how long after a known input position does the XR show the trace there?
Result: optical-marker prototype compiles and passes 30 offline checks; live preparation blocked by missing serial replies and an unavailable phone tunnel.
Decision: no gestures, native recording, label correction or training until the connections pass preflight.
Next step: check wiring/phone connectivity, then film two framing taps before the 30-gesture pilot.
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
  Read it through SWD only after playback; this live readout is not yet qualified.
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
The first compiler failure was a stale temporary directory; explicit `/private/tmp`
builds successfully. Marker flash verified. Both SSH and GUI disarmed probes
received no challenge. The default phone name failed DNS; the retained explicit
address timed out. Neither prepared session reached its camera gate or recorder.
The exact original 4 MiB flash was restored and verified after the failed checks.
A final GUI disarmed probe on the restored original also received no challenge.
The connection failure therefore persists without the marker image; its cause is
not established. The operator was asked to check moved cables and XR Wi-Fi/foreground.
Collection, corpus rebuilding and training remain held.

## Next measurement

Once preflight passes, frame the screen and Pico LED together, preferably on the
same camera-image row as the measurement region. Confirm a short recording shows
both before running the larger sequence. Match camera LED edges to SRAM/receipt
events, measure trace onset and centre crossings as intervals, and retain every
failed/ambiguous observation. Compare early/late gestures and speeds, alongside
native recording frames. Do not fit absolute delay using the trace itself as the
clock anchor, or claim a single delay if the measurements vary by event/speed.
