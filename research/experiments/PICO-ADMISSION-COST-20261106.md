# Isolated Pico packet-admission cost

Question: does moving two-finger/spin validation exceed the750us receive allowance measured with all-UP traffic?
Result: two hardware queries,16 repetitions per case each, pass all functional checks; maximum indivisible delimiter work516us, maximum moving-case403us.
Decision: retain750us exploratory guard; these measurements do not establish worst-case interrupt/load cost or qualify phone output.
Next: qualify independent UART receipt transport, then simultaneous phone output/video; identify the owned Pi when available.
Link: Model2 plan → bounded admission work → scheduled USB reports → receipt-backed history.

## Method and safety

Flag `PICO_STREAM_ADMISSION_BENCH=1` requires native-CDC diagnostics; default0 excludes the probe. Request `!` is handled only while the global executor is disarmed, has no in-flight/release work, confirms neutral and has no pending reply. It creates a separate in-memory Runtime/Executor using the production XR validator/configuration. Its backend cannot send USB/UART reports. No global ARM or moving reports were sent. Each independent case performs synthetic HELLO/PING/ARM/Reserve and a12-knot Replace; only that Replace's CPU work is measured with the Pico clock. Packet encoding is excluded. A static arena avoids putting another executor/event ring on the8KB stack.

Five cases: all-UP; moving one finger; moving two fingers plus held spin; valid alternating left-edge crossings; a deliberately invalid final diagonal crossing. Each valid case must admit; the invalid case must reject without disarming; no isolated backend submission is allowed. Sixteen fresh scenarios per case, two CRC-checked215B query results. Idle Mac USB interrupts remain enabled. There is no concurrent500Hz output load or actual UART arrival in the measurement; logical receiver times are synthetic. This is neither WCET nor end-to-end timing evidence.

## Results

| Plan shape | Query1 delimiter / packet(us) | Query2 delimiter / packet(us) |
|---|---:|---:|
| All-UP |516 /824|427 /734|
| One finger |358 /664|357 /663|
| Two fingers + spin |353 /660|351 /656|
| Valid edge crossings |403 /709|402 /708|
| Invalid last crossing |368 /674|362 /667|

The whole-packet maximum824us exceeds750us, but the live receive guard checks before EACH byte; only delimiter admission is indivisible. The guard is not a claim that a complete packet must fit750us. Moving plans did not expose a greater CPU cost than the earlier all-UP allowance in this small sample. Retain the allowance rather than tuning it down from idle measurements. The large post-query foreground gap is expected: this deliberately blocking diagnostic is permitted only after the global executor is neutral/disarmed and is absent from normal builds.

Both normal and diagnostic builds succeed on installed Arduino-Pico4.4.4/TinyUSB3.4.2. Normal remains88,968B flash/30,176B globals; diagnostic94,568B/49,360B. Sketch tests cover checked output, no physical submission, global disarmed state and refusing the request while globally armed. Saved baseline first passes a disarmed113B UART exchange, then is restored, readback-verified and rebooted after the probe. ESP bridge unchanged; reservation released; collection OFF.

Evidence on rig: `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/packet-admission-cost-20261106/INDEX.md` retains source/build/UF2, raw checked exports, JSON results, baseline exchange and restoration logs. No phone outcome or independent transport reliability claim follows.
