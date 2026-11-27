# Existing-hardware bandwidth and slow-host audit

Question: can the existing WROVER/Pico pair support honest execution receipts without a new bridge?
Result: raw traffic needs84,720B/s; isolated exact compression fits declared60Hz loads at9.1–9.7KB/s, but115200 clock exchanges fail the existing gate and grouped-burst robustness is unresolved.
Decision: independent bridge remains the least software-change recommendation; do not integrate the compression sketch or relax the clock gate to force a pass.
Next: qualify clean command/receipt transport before phone replay; use software BOOTSEL for future Mac-attached Pico updates instead of asking for a button press.
Link: Model2 → admitted commands → scheduled USB output → trustworthy own-action history; video remains separate.

Operator authorized autonomous work first, leaving physical help until necessary. Explore, $0, disarmed HELLO/PING diagnostics; no phone touches, collection, model runs, service restarts or orders. Pico application was not flashed. ESP normal bridge was restored with verified flash hash after each comparison.

## Actual uncompressed traffic and finite queues

The new native C++ fixture compiles the actual Runtime, executor and codecs. Synthetic60Hz neutral knots,20Hz RESERVE+REPLACE,2ms USB report cadence with immediate callback, and independent8N1 UART byte clocks. Host sends each next command only after decoding the previous ACK. This is a software queue measurement, not USB/RTOS/driver timing.

In the steady200–1200ms window at2M:500 Submitted +500 Complete +20 Reserved +20 Admitted, each80B, plus40 ACKs at38B = **84,720B/s**. Runtime intentionally excludes SubmitStarted/session0 events before numbering transmitted events.500Hz is the retained executor profile, not a newly measured game minimum.

Raw115200 cannot carry this:11,520B/s per direction. In this fixture it cancels at147.3ms even though pending TX makes progress every≤90us. Runtime's16-frame TX queue fills; one control ACK is not retained (6 commands,5 ACKs), while all24 submission/completion pairs later drain with contiguous event sequence. Do not quote147.3ms as a physical-device prediction: ESP/driver FIFOs are absent.

Separate25ms zero-progress test cancels after a queued frame waits20ms (246ms in this synthetic clock). Core ring128 events and Runtime16 frames are finite buffers; progress alone does not prove sufficient sustained bandwidth. This audit deliberately records the lost overloaded control reply instead of declaring all traffic lossless.

## Isolated exact compression experiment

`scripts/analysis/audit_pico_receipt_bandwidth.py` is OFFLINE ONLY. It changes neither Runtime/HostSession nor installed firmware. Stateful blocks preserve every field of each currently forwarded Event, including actual timestamps, all coordinates even when lifted, fault/omission flags, tokens, message sequence and event sequence. Compact references are used only when exact; a full Event escape handles other values. CRC/block/event gaps latch the decoder; only a fresh externally validated session can reset it. Missing final tail requires a later watermark or host timeout; silence cannot establish completion.

Each declared6s profile round-trips6,241 Events exactly:6,000 submission/completion records,240 reserve/admission records,one Armed. Totals below include40 uncompressed38B ACKs/s; they are measured encoded sizes, not a firmware benchmark.

| Synthetic profile | Bytes/s |115200 line load |
|---|---:|---:|
| All-UP,60Hz action updates |9,056.333|78.6%|
| Three contacts changing at60Hz |9,716.333|84.3%|
| Arbitrary contacts changing each2ms report |15,814|137.3%: does not fit|

Blocks wait at most10ms before emission in this simulation and stay≤256B. That is **not** end-to-end receipt latency: serializer plus clustered ACK bursts reaches26.736ms from packet availability, before adding batching/USB/OS. Startup full-context seeds matter. A C++ port must handle extreme64-bit deltas with full escapes rather than narrowing Python's65-bit ZigZag values. Rate bounds, overload disarm and bounded memory would still need an implementation. This is a feasibility result for particular loads, not a general115200 solution.

## Physical slow-host / fast-Pico comparison

Both boards stayed on the Mac. Bridge diagnostic makes UART0 host baud independently configurable; UART2 toward Pico remains2M, avoiding Pico reflash/BOOTSEL. GPIO wiring unchanged. Both comparison images built on the currently installed Arduino-ESP323.3.12; original retained normal2M bridge is3.3.8. The compiler initially failed because its temporary directory was stale; setting TMPDIR for this build fixed it. Serial FIFO API source checked; no package upgrade performed by this session.

Diagnostic only sends HELLO/PING and rejects unexpected replies. Sequence/nonce/CRC, complete byte counts and asymmetric clock bounds are retained. First traffic shape wrote individual requests with short gaps and interleaved reads:

| Host baud / test | Result |
|---|---|
|2M,32 PINGs, newer bridge build|33 valid replies,1,973B exact; clock width3.332–6.096ms|
|115200,32 PINGs|33 valid replies,1,973B exact; clock width18.954–104.940ms|
|115200,80 PING/s ×4s|321 valid replies,19,253B exact;320/320 clock widths10.948–14.628ms, none meets10ms gate|
|115200,32 PINGs with application reads paused through burst +250ms|33 valid replies,1,973B exact; not a claim that OS USB fetching stopped|

Stronger test coalesced all32 PINGs without application sleeps/interleaved reads. Original2M bridge returned only7 of32 PONGs (473B incl challenge); newer2M build returned4 (293B incl challenge). Both timed out. These captures do not include simultaneous UART boundary counters: unlike the earlier retained source/TX-readback reproducer, they cannot isolate missing requests versus missing replies. The paced pass therefore does not clear the high-rate path. The subsequent115200 grouped test got no challenge and stopped; it is **not** a successful grouped-burst slow-link comparison. No repeated gate widening or ARM attempt followed.

Original normal bridge restored and hash-verified; reservation released. Later single-PING checks on original2M passed before and after the Pico reboot below. The transient missing slow handshake remains unexplained; do not call115200 production-reliable.

## Software BOOTSEL: operator assistance avoided

Installed Pico exposes native CDC (Adafruit VID/PID239a:cafe) on the Mac alongside HID. Inspected installed TinyUSB's CDC1200/DTR-disconnect hook and RP2040 EnterDFU implementation. With one matching Mac-attached Pico, a1200-baud touch entered BOOTSEL. `picotool save -a` preserved its current flash; `picotool verify` matched the retained streaming-candidate UF2. `picotool reboot -a` restored native USB, and a disarmed single-PING exchange passed. **No Pico firmware change.**

This establishes autonomous BOOTSEL/readback/reboot for this connected candidate. It does not promise recovery if firmware stops servicing USB or after its cable moves to the phone. The original ESP bridge is active, Pico is disarmed on Mac, and no user involvement has yet been required.

## Validation and recommendation

176 targeted tests pass, including real-sketch USB bindings, queues/transport,1,342-report exact replay reference, bridge variants, disarmed diagnostic partial I/O, load arithmetic and compression corruption/extreme-value cases. These checks do not establish phone-visible delay or loaded replay outcomes.

Keep the independent bridge recommendation. Exact compression could avoid a purchase for suitable traffic, but it adds a new stateful firmware codec and still leaves the slow clock gate/robustness issue; it is not the easiest near-term integration. Software BOOTSEL removes the immediate manual-flashing dependency while the Pico remains Mac-attached. Any phone comparison still requires moving its cable and confirming the game/settings.

Evidence on rig: `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/slow-host-20261106/INDEX.md`; child `coalesced/` and `software-bootsel/` indexes retain all outcomes, restores and readback. Local offline audit output uses the matching laptop evidence subfolder. Raw clock/USB/device identifiers stay out of Git.
