# Offline Pico streaming prototype

**Not installed or ready for phone playback.** The successful fixed replay and
production Model2 player are untouched. No serial, Arduino or TinyUSB adapter is
provided here. User approved the offline block in MODEL2-EXECUTION-CONTRACT-20261105.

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
CDC write success is not admission. Current codec supplies no physical ARM/clock
handshake or execution-receipt transport. ACK means admission, never phone effect.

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

90 prototype checks pass, including host-compiled C++ with warnings as errors.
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

Still required before live use: Arduino UART/TinyUSB binding; a fresh-session ARM
and clock handshake; execution-event telemetry and receipt-loss handling; hardware
protected-region/spin profile; measured UART/USB service limits and route-specific
video/effect calibration. The fixture's explicit begin() is not an ARM protocol.
ACK flags: bit0 rejected/error status, bit1 disarmed, bit2 in flight, bit3 lift due.
No hardware timing guarantee or phone-effect claim follows from these checks.
Next: propose a bounded bench after completing/reviewing that physical binding;
do not attach to phone or flash this prototype merely because offline checks pass.
