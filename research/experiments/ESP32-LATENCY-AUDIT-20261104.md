# ESP32 latency: audit the delivery measurement first

Question: what still prevents predictable gesture execution after board playback?
Result: onset spread survives a clock check; cadence trials also changed the gesture and hid non-crossers.
Decision: keep warm board playback; isolate lift spacing and instrument notification errors before more cadence sweeps.
Next step: proposed bounded XR1 comparison below, coordinated through RIG-BOARD.json.
Link: executor → phone touch timing → reliable Model 2 kickflip in Workshop.

Offline Explore audit, no new rig tests or training. Inputs are in the laptop evidence
root under `SCENE-ROUTINE-20261102/`: `INDEX.md`, `determinism-xr1-board/`
and `esp32-timing/run-7/`. Source inspected at `f81d6921` on `codex/scene-policy`;
this branch starts from origin/main and does not change that session's executor.

## What the evidence establishes

The board determinism run has 29 visible pops and six no-touch controls. Its saved
human outcomes, rather than the faulty trick reader, are authoritative. Similar
visible inputs usually produce the same trick. That supports deterministic-enough
gameplay for exploration, not proof of identical hidden game state or physics.

Run 7 contains 14 trials per cadence. Every saved frame maps to `frames.tsv`
within 1 ms of its arrival. Recalculating visible onset with one common clock offset
and with a global affine fit leaves the reported spread essentially unchanged:

| Board cadence | Original per-trial clock-offset SD | Common-offset SD | Global affine SD | Board lateness |
|---|---:|---:|---:|---:|
| 15 ms | 11.03 ms | 11.26 ms | 11.02 ms | 47–49 µs |
| 20 ms | 10.79 ms | 10.87 ms | 10.86 ms | 47–52 µs |
| 30 ms | 15.23 ms | 15.01 ms | 15.58 ms | 47–51 µs |

The global fit differs from unit rate by −9.05 ppm over 354 s. It is a sensitivity
check using frame arrivals, not independent phone/host clock calibration. Absolute
command-to-touch delay remains unmeasured; host RUN send time is not board receipt.

## The cadence comparison also changes the gesture

The source pop lasts 118 ms. Both trial callers sample through
`floor(duration / step) * step`, without the exact endpoint. The firmware then calls
`liftAll()` immediately after submitting that final down frame, not one step later.

| Cadence | Last sampled down time | Missing source tail | Trials reaching glow edge y=0.735 |
|---|---:|---:|---:|
| 15 ms | 105 ms | 13 ms | 13/14 |
| 20 ms | 100 ms | 18 ms | 2/14 |
| 30 ms | 90 ms | 28 ms | 2/14 |

The original report's path-duration mean/SD silently excludes every trial that
does not reach 0.735 in the 12-frame window. Thus its board20 and board30 duration
statistics describe only two trials each. Its stall count also treats an unchanged
display frame as a delivery stall, even when a slower report cadence permits that.
These are not clean tests of radio phase or identical delivered paths.

Immediate down/lift submission is a confirmed code behavior; whether the phone
merges or discards either report is a hypothesis. The audit does not measure packets.

## The board's success report stops before delivery

`late_max_us` is measured before `sendFrame()`. The firmware calls the void
`input->notify()` and returns connection/subscription health, ignoring notify errors.
In the locally installed Arduino ESP32 core 3.3.8, the Bluedroid implementation
reports immediate send errors through `BLECharacteristicCallbacks::onStatus`.
Its `SUCCESS_NOTIFY` follows successful stack submission, without waiting for the
phone to acknowledge or consume a notification. Instrument that as submission status,
not received-touch time. See the [official source](https://github.com/espressif/arduino-esp32/blob/3.3.8/libraries/BLE/src/BLECharacteristic.cpp)
and [ESP-IDF GATT API](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/bluetooth/esp_gatts.html).
The installed core was inspected; the running binary's library version was not verified.

Remaining variation may include stack queuing/errors, radio events, iOS input
processing, game sampling and rendering. Warm-up reduces it; a precise board timer
alone cannot guarantee the phone consumes each sample at its intended time.
The often-quoted ~6.5 ms SD is a model of independent uniform 15 ms and 16.7 ms
quantization, not an established lower bound. Phase alignment remains untested.

## Proposed next check — requires operator approval, then a rig slot

Question: does back-to-back final-down/lift submission contribute to the spread?
Link: executor delivery; repeatable pop inputs let Model 2's catch react to a
predictable board trajectory rather than compensate for transport variation.
Box: at most 45 minutes engineering, 20 minutes XR1, no paid compute; 24 pops
(12 interleaved pairs) plus four no-touch controls in Workshop, reset and settled.

A replays the existing 15 ms schedule exactly. B sends identical down positions
at identical times through 105 ms, then queues an explicit up frame at 120 ms.
Only lift spacing changes; B still does not claim to replay the source's full tail.
Keep the same warm-up, add notification-submission status and call-duration telemetry,
and retain every trial with missing threshold crossings counted explicitly.
Stop on existing safety/foreground guards or notification errors; do not restart WDA.

If B reduces irregular progress and outcome spread, keep spaced lift and next test
exact endpoint/time preservation. Otherwise stop tuning terminal spacing and propose
an isolated timestamped HID / connection-phase experiment; iOS support for timestamp
reconstruction is unverified. Do not assume a descriptor change solves delivery.

XR1 booking: read `/Users/training-server/Desktop/RIG-BOARD.json`, add only our own
pending request, wait for coordination with the running Claude latency session, and
mark our request done afterwards. An offline finding was posted there; no slot taken.

Reproduce with the main checkout's venv Python and
`scripts/inspect/analyse_esp32_timing.py RUN_DIR --gesture GESTURE_JSON`.
Use run-7 and the saved `determinism-xr1-board/gesture.json`. JSON goes to the evidence
folder `ESP32-LATENCY-AUDIT-20261104/run-7-audit.json`, with `INDEX.md` mapping
the former scratch path. All 42 frame mappings passed; no counter gaps near onset.

## Related November 4 analyses

- [Rendered progress](ESP32-PROGRESS-20261104.md) matches the final commanded position to the visible trail.
- [Phone trace](ESP32-PHONE-TRACE-20261104.md) compares the phone's Bluetooth and touch-dispatch records for one ramp.
- [iOS dispatch](IOS-DISPATCH-AUDIT-20261104.md) measures the time between two destinations for the same touch.
- [Transport options](ESP32-TRANSPORT-OPTIONS-20261104.md) records the alternatives considered at the time.
