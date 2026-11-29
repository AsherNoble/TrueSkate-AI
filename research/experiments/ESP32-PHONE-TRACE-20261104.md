# ESP32 phone trace: downstream scheduling is visible

Question: where does timing vary after a digitizer report reaches the phone software?
Result: one trace dispatches all 60 ramp positions; some delay appears between backboard destinations.
Decision: stop treating an uneven trail as proof of radio loss; retain stage-separated diagnostics.
Next step: compare phone dispatch timing with the same gesture's board telemetry and capture, at low logging load.
Link: predictable executor delivery → repeatable board motion → reliable Model 2 catch timing.

Offline Explore analysis of Claude's existing `SCENE-ROUTINE-20261102/esp32-trace/`
folders `syslog-1`, `syslog-2`, `syslog-3`, and `run-1`. No new phone access.
Raw logs contain private identifiers and remain outside Git. The analyzer emits
only counts, coordinate indices and relative timing, without raw identifiers.

## What can be matched, and what cannot

The saved ramp program commands 20 warm-up reports, then 60 positions along
x=0.8, y=0.30→0.88 at 15 ms spacing, implicit lift and a final empty frame.
`syslog-3` has 82 bluetoothd GATT-dispatch logs and 82 BTLEServer input-report logs,
consistent with that schedule. BTLEServer payloads are `<private>`; `ID #1` is the
HID descriptor's report ID, not a sequence number. Exact payload matching is unavailable.

Backboard logs two destination streams for the same contact: coordinates around
x=662 in pixels and x=331 in logical points. Each contains all 60 commanded ramp
positions in order plus lift; coordinate rounding error is at most one pixel.
These are duplicate destinations, not 122 independent finger samples. Destination
names such as "logical" describe coordinates, not verified application consumption.

Bluetooth→BTLE→backboard timing below assumes ordinal correspondence under the
82-report schedule. Counts plus all 60 coordinates strongly support that alignment,
but cannot rule out balanced missing/duplicate private reports. The coordinate match
between the two backboard streams itself does not require private BTLE payloads.

## Timing of trace 3

| Log-stage comparison | n | Median | 95th percentile | Maximum |
|---|---:|---:|---:|---:|
| BTLE→pixel-coordinate down/move dispatch, conditional alignment | 60 | 4.11 ms | 17.82 ms | 21.08 ms |
| BTLE→logical-coordinate down/move dispatch, conditional alignment | 60 | 5.20 ms | 19.39 ms | 26.65 ms |
| Same coordinate: pixel→logical dispatch marks | 60 | 1.12 ms | 2.11 ms | 15.40 ms |

Fifteen of 60 logical down/move delays exceed 10 ms; seven exceed a 16.7 ms frame.
The same-coordinate pixel→logical separation exceeds 3 ms at three positions:
k=15 (15.40 ms), k=18 (6.37 ms), k=20 (9.33 ms). Some variation therefore appears
between downstream dispatch marks after that coordinate is already present upstream.
This does not prove when the game consumed the event or which function caused delay.

The first down is a different path from steady moves. Relative to its conditionally
matched BTLE log, touching presence is logged at +8.17 ms, first-down touchstream
sending at +20.85 ms, pixel dispatch at +21.08 ms and logical dispatch at +21.39 ms.

Final down and the next BTLE report are 1.068 ms apart. Yet logical final-move and
lift dispatch marks are 38.90 ms apart. Contact presence becomes `none` 6.65 ms
after the candidate implicit-lift BTLE record; pixel/logical lift dispatch follows
36.22/37.64 ms after that presence change. This locates much of that gap after
backboard contact state changed. The lift's BTLE→logical delay is 44.30 ms if it
corresponds to implicit lift, or 31.68 ms if it corresponds to the subsequent empty
frame. Private payloads prevent choosing uniquely between those two candidate reports.

This trace is a counterexample to the claim that submitting final down and a separate
lift almost together must discard the final position: both positions appear downstream.
It does not establish reliability for a short pop or say whether the game renders both.

## Reception and instrumentation caveats

During the 60 down reports, BTLE inter-log gaps have median 15.11 ms and range
8.49–25.03 ms; two exceed 20 ms. "Clean 15 ms reception" means broadly one report
per nominal interval here, not exact air-interface timestamps. Ordinal bluetoothd→
BTLE log differences range −1.58 to +1.92 ms, with 23 of 82 negative. The log marks
cannot be interpreted as strictly ordered physical pipeline timestamps below that scale.

The backboard trace is very verbose: 32,379 lines across 8.575 s, including 28,705
low-level unresponsive-property messages, 254 high-level changes from AutomationModeUI,
and 109 `msg too large` messages. Three client IDs and 113 service IDs occur in the
property messages. This is a logging/automation-load confound, not proof of a cause.
Do not restart a healthy WDA to investigate it. Measure diagnostic overhead first.

Trace 1 is sparse for stage matching: 49 bluetooth dispatches, 47 BTLE reports,
31 pixel-destination and 28 logical-destination records. It cannot establish report
loss versus sparse logging or destination coalescing. Trace 2 has 82 bluetooth logs
but no downstream stages. Neither supports the complete ordinal stage matching above.

## Separate slow-ramp capture result

All 45 `run-1` trials map to frame PTS within 1 ms, with no counter gaps. A fixed-speed
model on the middle of the path (y=0.40–0.75) gives per-trial median apparent-delay
SDs of 4.94 ms (base), 5.85 ms (300 ms stationary dwell), 3.06 ms (another finger
already resting), n=15 each. Absolute delay is unavailable because clock/glow offsets
are uncalibrated. These middle-path summaries average frames and do not describe
single-report tail latency; first-glow SD for base is 8.75 ms.

Dwell produces glow near the stationary starting position before movement. First
glow relative to movement is consequently often negative; it is not a universal
touch-down or movement-onset marker. Across several path thresholds, dwell and the
second resting finger show no consistent onset improvement worth adopting yet.
Peak edge→last frame with >30 glow pixels ranges 0–67 ms across these conditions.
That is a whole-trail threshold measurement, not decay of one pixel; these files do
not independently establish an 80–200 ms single-pixel fade or received-report timing.

## Recommendation and reproduction

Keep board submission, phone contact-state change, destination dispatch, rendered
trail and board outcome as separate observations. A useful next diagnostic records
the same short gesture through all these stages with coordinate/sequence identity,
and compares sparse targeted logging with logging off. If downstream jitter remains
while ingress is regular, investigate phone-side phase/dispatch; if ingress itself
varies, investigate board/radio scheduling. Avoid a global latency correction from
first glow: which move becomes drawable and first-down routing both vary.

Run the main checkout's venv Python with `scripts/inspect/analyse_esp32_syslog.py`
and the retained `SCENE-ROUTINE-20261102/esp32-trace` directory. The derived output
is `ESP32-LATENCY-AUDIT-20261104/phone-trace-analysis.json`. A November 29
replay reproduced the 60 matched down/move positions and the listed stage timings.
