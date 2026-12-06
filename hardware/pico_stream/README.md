# Pico UART streaming candidate

**Not ready for phone playback.** The successful replay source and production
Model2 player are preserved. The operator approved the UART/TinyUSB implementation
and a bounded all-UP Mac-host bench after the offline block.

The prototype separates observation identity, policy ticks, future admission,
USB submissions/completions and uncertain phone effect. It does not fix the
current160ms live compensation by changing a constant.

- `protocol.h` and `control/pico_protocol.py`: matching bounded COBS/CRC32C codecs.
- `executor.h`: portable C++17 queue, reservations,2ms local zero-order-hold
  reports, cancellation and explicit last-coordinate lifts; injected USB backend.
- `receiver.h`: packet→queue binding with bounded byte service, one-credit
  admission, session/revision checks and explicit source-clock wrap handling.
- `model2/execution_trace.py`: immutable source/decision metadata and receipt
  history, with callback age and receipt knowledge cutoffs (not phone image age).
- `model2/pico_adapter.py`: offline plan validation and explicit2ms quantization.
- `link_protocol.h` / `control/pico_link_protocol.py`: challenge/clock/ARM and events.
- `runtime.h` / `control/pico_transport.py`: session gate and causal receipt consumer.
- `usb_backend.h` / `pico_stream.ino`: single-core UART/TinyUSB adapter and XR guard.
- `hardware/pico_uart_bridge/`: classic WROVER/WROOM USB-UART bridge, no Bluetooth.

## Wire v1, experimental and unreleased

All integers little-endian. Common header: version:u8,type:u8,session:u64,seq:u32.
CRC32C covers decoded bytes, initial/final xor0xffffffff, reflected polynomial
0x82f63b78. COBS framing ends with zero. Max12 knots, each mask:u8 +6 uint16
coordinates in0..10000. Three fixed contacts: two fingers and labelled spin.

|Type|Payload after common header|Maximum wire bytes|
|---|---|---:|
|REPLACE1|source_us:u32,start_tick:u32,expected_revision:u32,count:u8,knots|189|
|CANCEL2|none|20|
|ACK3 / STATUS4|device_us:u32,committed_until:u32,stored_until:u32,queue_revision:u32,credit:u8,flags:u8|38|
|RESERVE5|frozen_tick:u32,expected_revision:u32|28|

Sizes include CRC and COBS/delimiter. Older185-byte scratch proposal omitted the
reservation revision; it is superseded by189 here. One maximum data+CANCEL is
209 bytes, fitting an explicitly configured256-byte usable RX ring.20Hz maximum
REPLACE is3780B/s,32.8% of115200/8N1. This is bandwidth arithmetic, not a latency
bound for OS/bridge/USB service. The live host must obey one end-to-end credit;
A successful serial write is not admission. ACK means admission, never phone effect.
The physical candidate uses2,000,000baud:1,000 submit/completion events/s at80B
consume80KB/s,40% of8N1 capacity;115200 cannot carry these full receipts.
SubmitStarted is omitted from wire telemetry; accepted/rejected attempts remain
explicit, with contiguous transmitted event sequence numbers. Missing events fail
host context. RX is256 usable bytes, runtime TX16 frames; TX stalls at20ms disarm.

Link types16–23 share framing: HELLO28B, CHALLENGE53B, PING44B, PONG60B,
ARM44B, ARMED53B, EVENT80B, NEUTRAL45B. A hardware-random boot challenge and host
nonce gate a monotonically advanced session. ARM requires a fresh ping and an
actual completed neutral USB report, plus no in-flight transfer/lift obligation.
Clock exchange yields an offset interval, without assuming symmetric delays.
This does not calibrate phone/video effect or bound long-term oscillator drift.

## Timed source paths

A version 2 `TimedReplace` uses the same session, 60 Hz reservation boundaries
and credits as the original player. Its window spans one to six ticks.
The bounded board queue accepts 128 timed actions. Original 60 Hz replacements
retain their 32-action limit. Replies, cancel, watchdog and completion events
keep their existing wire representation.

After the common header, the payload is source time (u32), first tick (u32),
expected revision (u32), tick span (u8), segment count (u8), and up to nine
17-byte segments. Each segment carries flags (finger in bits 0–1, first and
last in bits 2 and 3), two signed i32 microsecond timestamps relative to the
first 2 ms board slot, then x0, y0, x1 and y1 (u16 HID units). The motion
header is version 2/type 6. CRC32C, COBS and the existing 189-byte frame cap
apply. Supply each finger's intersecting segments in source order, including
bracketing vertices when a contact spans two windows. Timed replacements must
overlap or abut the previously covered interval. For a finger that crosses a
replacement boundary, the candidate's preceding slot must match the retained
path. Each armed session uses one motion format.

The board rounds press/lift to the nearest report slot, with ties rounded up.
It reports source XY at press, each interior vertex's containing slot and the
last down slot. Other reports use the source position halfway through the
slot, rounded to the nearest HID unit with ties to even. Distinct contacts on
one finger require a separating up report. A stationary single-slot tap is
representable. Geometry, freshness and deadlines are checked before execution.
The opt-in build flag `-DPICO_STREAM_OMIT_NEUTRAL_REPEATS=1` omits
only local timed-plan ZOH repetitions of a successfully completed zero-contact
HID report. It preserves all admitted first/last window reports, every
moving or held down report, every lift and its first subsequent empty report,
and all safety release obligations. The next admitted action reports aggregate
omitted slots; actual USB tokens and success/failure receipts stay contiguous.
Watchdog, underrun, source freshness, completion timeout, and the 2 ms grid plus
500 µs physical lateness cap are unchanged. The default is disabled. This
candidate still requires receiver and real USB-load testing; it does not make
active-state USB host stalls safe.

An **offline-tested, not hardware-qualified** timed-only fallback build uses
`-DPICO_STREAM_REPORT_STEP_US=5000`: wire version 3, 5 ms active report
cadence and unchanged 500 µs lateness cap, freshness, watchdog and receipt
checks. Version 2 timed commands and legacy motion are rejected by this build;
version 3 commands are rejected by the default 2 ms image. Select fallback
only explicitly via a newly retimed manifest, never by changing a capture
threshold. The helper qualification and same-boot touch anchors must use the
same 5 ms renderer. Model 1 still queries every 2 ms from the actual completed
report timestamps; it does not invent unexecuted positions.

Delivery keeps 2 ms minimum spacing from an actual submission. A bounded
32 µs timer check before the next timed action reduces cumulative scheduling
error. A missed action still faults at the configured lateness cap. Actual
sustained performance depends on board service, USB completions and UART load.


## Core contract

Caller supplies monotonic64-bit board microseconds and a pure protected-region
validator that checks each state/path from the retained predecessor. Null
validator rejects down states. No interpolation or gesture shortening is added.
RESERVE freezes timestamps strictly beforeF; F itself is replaceable. Replacements
check revision, guard, complete bounds/path and source freshness before mutation.
Live12 states are NEW after lag10, not inclusive of it. Keep the session's policy
grid origin and calibration version fixed; report every quantization explicitly.

Backend `ready()` and `try_submit(token,Report)` must return in bounded time.
The core publishes a token/snapshot before submitting because completion can
preempt submission return. One outstanding transfer; callback only writes a
fixed mailbox. `complete(token,success,completed_at_us)` preserves callback time;
omitting time marks completion timestamp unknown. A real adapter must filter
interface, reportID1 and20-byte transfer length. Known callback time later than
the service entry time stays in the mailbox until a fresh foreground time reaches
it; unresolved transfers still time out. A late callback drained after a foreground
stall also faults, while an on-time timestamped callback drained late stays valid. Normal report payload is19 bytes; reportID is separate.

Busy/fault/expiry cannot resurrect future down states. Lift obligations retain
last possibly submitted coordinates until resolved; endpoint recovery alone
does not rearm. Receipts are bounded: telemetry backpressure disarms rather than
silently losing execution evidence. Cancellation cannot retract an in-flight
report or guarantee phone lift while USB is unavailable. Configured timing limits
are offline choices, not measured hardware guarantees.

## Checks and unfinished work

From the worktree root, using the main checkout's `.venv/bin/python`:

```text
python -m pytest -q tests/test_execution_trace.py tests/test_pico_policy_adapter.py \
  tests/test_pico_stream_protocol.py tests/test_pico_stream_executor.py \
  tests/test_pico_stream_receiver.py tests/test_pico_stream_baseline.py
```

151 prototype/adapter checks pass, including host-compiled C++ with warnings as errors.
The unchanged successful replay sketch is retained as an offline reference from
commit48f2a9bfea1dff7d8b2716a8e937a6a094525bb8. All1,342 reports (0–2,682,000us)
match payload, reportID and submission time, including6 presses and6 last-position
lifts. This covers its gesture routine, not physical USB timing or reset-button use.
49 existing capture, touch-safety and Model2 checks also pass.

Combined checks exercise packet fragmentation/budget, CRC/oversize faults, stale
sessions/revisions, divergent retries, source expiry, credit violation, busy USB,
cancellation with pending down, source32 wrap and moving immutable frontiers.
Python receipt history ingests cancellation as a fault: confirmed lifts do not
repair invalid context. Missing submission receipts and token gaps remain unknown;
backend non-submissions have their own receipt type. Calibration must cover the
whole admitted horizon, and queued observations cannot renew source freshness.

The real targets build with Arduino-Pico4.4.4/TinyUSB3.4.2 and Arduino-ESP32 3.3.8.
Pico FQBN: `rp2040:rp2040:rpipico:usbstack=tinyusb`.
Bridge FQBN: `esp32:esp32:esp32wrover:DebugLevel=none`.
No library/core upgrade is needed. The physical edge-lateness cap is provisionally
500us; this is a bench choice, not a measured game tolerance. No catch-up bursts.

## Wiring and bounded Mac-host bench

Unplug BOTH boards before wiring. Classic WROVER IO25(TX)→Pico GP1(RX,pin2),
IO26(RX)←Pico GP0(TX,pin1), GND↔Pico GND(pin3). No3V3/5V/VBUS/VSYS wire:
each board is USB powered. Pico pin1 is upper-left with USB at top, component
side facing you. GPIO16/17 are not used. Both USB cables go to the rig hub for
this bench; the Pico must stay off the phone. Preserve full flash readbacks before
replacing either board; restoring retained BLE/replay builds is a separate option.

Isolated staged driver, using the rig's existing environment plus staged pyserial3.5 and `PYTHONPATH=src:vendor`:

```text
python bench_pico_stream.py --port "$PICO_BRIDGE_PORT"
python bench_pico_stream.py --port "$PICO_BRIDGE_PORT" --all-up
```

Each invocation is bounded to5s (+1s ESP32 startup wait), never flashes, and sends
no down contacts. All-UP arms5 neutral knots and cancels after75ms; future knots
prevent an accidental queue underrun before cancellation. No recording/services.
Clock-only first; if that fails, inspect the link rather than attempting motion.
ACK flags: bit0 rejected/error status, bit1 disarmed, bit2 in flight, bit3 lift due.

Still required: physical2Mbaud reliability and sustained receipt/service checks,
route-specific video/effect calibration, clock-drift allowance and controlled phone
coexistence. Model2 live integration remains held. See the adapter experiment
record for actual bench results; builds/offline tests alone are not hardware proof.

Actual Mac-host bench: backups and both uploads verified; wiring is bidirectional.
Clock-only intervals9.884–18.022ms; the unchanged10ms gate is intermittent. A fresh
qualifying sample armed the all-UP test, which stopped on received-frame corruption.
Disarmed bursts reproducibly lose16B reply tails. Lowering ESP UART2 interrupt
threshold did not fix it; USB-only echo passed8/8, UART error callbacks reported0.
Normal bridge is restored; Pico remains unarmed on Mac. Do not attach to phone for
playback yet. [Bench record](../../research/experiments/PICO-STREAM-ADAPTER-20261105.md).

Checked boundary follow-up: all33 Pico responses reach ESP intact. Local UART0
TX readback matches all1973B, but Mac gets1129B at2M/1829B at1M;115200 is exact.
This isolates the current fault to the CH340/AppleUSBCHCOM USB host path, not
Pico response encoding.115200 cannot carry80KB/s full receipts without exact
batching. No driver change installed. See [boundary result](../../research/experiments/PICO-BOUNDARY-COUNTS-20261105.md).

## XR2 inactive contact IDs

The default HID payload leaves unused six-byte finger collections zero-filled.
In the stationary pair receiver test, lifting slot 1 or 2 while slot 0 remained
down produced one UIKit sample for slot 0 at the screen origin. The next sample
returned to the held location. Both reverse orders preserved the held position.
An unused collection carries contact ID 0 and coordinates (0,0), which could
explain that extra sample. The USB receipts show the held index position was
constant.

The opt-in C++ build flag `-DPICO_STREAM_DISTINCT_INACTIVE_IDS=1` writes each
unused collection's slot number into its ID byte. All coordinates, flags, active
IDs, lift reports and the reported count follow the same encoding rules. The
host regression checks the full report before, at and after peer lift in both
builds. The phone comparison uses the fixed `xr2_timed_paths.contact_order`
plan and its `score_contact_order` report. Compare the off-path samples in
orders 01 and 02 with the two recorded in the original candidate, and check
all other pairs and the triple outcomes separately.
