# PICO-UART-SCHEDULER-AUDIT-20261105

Question: does the USB sender's wait conflict with receiving live rig commands?
Result: confirmed integration hazard; the current fixed replay has no UART receiver, so no UART loss has been observed.
Decision: preserve the working replay; a live receiver needs bounded service, buffering/credit and nonblocking USB scheduling.
Next: implement a separate streaming executor only after its short proposal is approved; bench validation follows offline checks.
Link: Model 2 → rig command ingress → Pico timed execution → phone; preserve the proven USB output stage.

Explore. Source audit and host-native fault injection, no phone playback, flashing,
serial access, wiring, model work, spend or collection. One independent agent
audited the UART driver while the parent tested the actual replay send path.

## Actual version and scope

The retained rig kick-replay ELF contains an Arduino-Pico **4.4.4** core path;
that is also the sole installed core directory observed in a read-only file audit.
The earlier 6.2.0 build record belongs to an older isolated mouse experiment.
Current online 6.3.2 documentation is not the kick replay's build pin.
This was not a flash readback or a device operation.

The baseline sketch is the successful unshifted replay source. The subsequently
added alternating coordinate experiment did not change its blocking send path.
Neither sketch initializes UART or accepts live commands. The earlier wording
"concrete firmware issue" overstated this as a current measured serial failure.
The correct finding is a real source-level hazard when adding that missing link.

## UART findings, pinned 4.4.4 implementation

- [SerialUART.h](https://github.com/earlephilhower/arduino-pico/blob/4.4.4/cores/rp2040/SerialUART.h)
  defaults to a 32-entry software ring, with one entry reserved: **31 usable bytes**.
  Explicit `setFIFOSize(32)` allocates an extra entry and gives 32 usable.
- [SerialUART.cpp](https://github.com/earlephilhower/arduino-pico/blob/4.4.4/cores/rp2040/SerialUART.cpp)
  uses interrupt reception by default. A busy application loop does not disable
  reception: the handler drains hardware and discards new bytes once software is
  full, setting a sticky overflow flag. Hardware FIFO space is not another 32-byte
  cushion for an application that never drains its software ring.
- Automatic RTS observes the peripheral FIFO, not this software occupancy.
  `overflow()` reports/clears software rejection, not a complete hardware error count.
- Pinned `yield()` services TinyUSB, not the UART parser. Automatic serial-event
  callbacks run after `loop()` returns. The actual send loop calls neither yield
  nor a parser. Defining a serial event alone would not service it inside that loop.

At 115200 baud/8N1: 11,520 bytes/s, so **31 byte-times = 2.691 ms**; 32 would be
2.778 ms. These are continuous unconsumed burst budgets from empty, not measured
periodic losses or routine USB send latency. Byte phase, IRQ batching, initial
occupancy and sender pacing affect exact overflow time.

The agent compiled the **unchanged 4.4.4 IRQ-handler body** with fake hardware:

| Software allocation | Usable capacity | 230 incoming bytes admitted / rejected |
|---|---:|---:|
| Default 32 entries | 31 | 31 / 199 |
| Explicit size 32, allocation 33 | 32 | 32 / 198 |
| Explicit size 256, allocation 257 | 256 | 230 / 0 |

All 230 fake hardware bytes were drained in each case. This proves the code's
capacity/drop behavior, not real UART interrupt timing or observed physical loss.

## What the actual replay does under injected USB stalls

The parent compiled the original `send()` and extracted original playback loop
with fake USB readiness and a fake advancing clock. Only the test replay's end
time was shortened. No production source was modified.

| Injected condition | Observed code behavior |
|---|---|
| Healthy readiness | Intended 2 ms samples; maximum fake lateness 20 µs |
| Ready becomes true at 5 ms | `send()` returns only at 5 ms; application cannot parse/cancel inside it |
| Endpoint blocked from 2 to 8 ms | Intended samples 2/4/6/8 ms submit at 8/9/10/11 ms, catching up at 1 ms spacing |
| Ready unavailable for 30 ms | Timeout sets `failed`, with no submission; this fake clock reaches 21 ms because the test is `>20` on integer milliseconds |
| Lift submission fails, then hypothetical retry | `wasDown` was already cleared; retry emits an empty contact list rather than the explicit last-position lift |

The last row probes a **future streaming retry**, not a retry made by today's
replay. Today failure terminates playback. State is updated before USB acceptance,
so that code cannot simply be reused as a retryable sender. A mounted-but-busy
fault also has no subsequent explicit-lift retry in the terminal replay loop;
the phone's actual fault response was not tested.

These scenarios were injected. They do not establish that the successful phone
run experienced 5/20 ms stalls, catch-up bursts or stuck contacts. Endpoint
acceptance/completion also does not prove game consumption.

## Minimal live-executor requirements

1. Service receive/parser, expiry and cancellation in short bounded steps even
   when USB is busy. A nonblocking readiness check must return control rather
   than spin for 20 ms. Blocking delays elsewhere in the replay are unsuitable too.
2. Explicitly size receive storage from encoded burst/in-flight bytes and maximum
   no-drain interval; advertise bounded admission credit. A bigger ring alone
   delays overflow and does not fix cancellation latency or sustained overload.
3. Parse/validate complete frames into a separate timestamped action queue.
   Reject damaged, old-generation, out-of-order or late motion; never execute a
   partially received gesture. Keep queue admission separate from execution.
4. Keep desired, USB-accepted and completed state distinct. Advance submitted
   contact state only after successful submission; preserve each contact's last
   submitted coordinate for explicit lifts. Faults disarm future down events.
5. Use a declared missed-deadline rule rather than replaying stale positions in
   a catch-up burst. Do not casually skip press/lift transitions or an entire
   gesture. Safe release/recovery and current contact state must remain explicit.
6. Pico generates local USB reports; the rig sends lower-rate state knots/chunks.
   A bounded receiver can fit on one core; DMA, RTOS or another MCU is not shown
   necessary. Keep counter/telemetry writes bounded and outside critical work.

## Recommendation and bounded next step

Preserve the successful compiled replay as the output reference. Next proposed
work: **0.5–1 offline day**, no spend/rig/training, for the transport-neutral
receiver/queue and host adapter, with fragmented/burst input, exhausted credit,
USB busy, cancellation, queue replacement and disconnect tests. If healthy-path
commands stay identical and every fault has explicit rejection/release behavior,
propose a **≤30 min wired bench test**; otherwise resolve the offline failure.
The same rules apply to UART or Wi-Fi ingress. No firmware flash is authorized
by this investigation, and the held live Model 2 changes remain on hold.

Evidence under `SCENE-ROUTINE-20261102/pico-uart-scheduler-audit/`: pinned driver
source and IRQ test, original replay snapshot, fake-USB harness and five-case
numeric output. Worktree scratch: `tmp/investigate-uart-rx/` and
`tmp/investigate-pico-send/`. The older 6.2.0 audit is retained as superseded
version work; 4.4.4 is the reference used for the corrected conclusion.
