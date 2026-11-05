# Mac-only receipt-route isolation

Question: does the Pico execute neutral commands when receipts bypass CH340, and where does sustained load stop?
Result: native CDC short smoke15/15 submissions/completions; matched UART smoke corrupts receipts; longer CDC load stops with Late.
Decision: two issues remain: high-rate receipt transport and an unlocalized local deadline miss. Do not widen the500us cap or call the3s load a pass.
Next: profile foreground service/packet-decode/USB-flush gaps with post-test counters; hardware alone is not established as sufficient.
Link: Model2 → command ingress → timed USB execution → trustworthy history; Mac diagnostic, not phone/video coexistence.

Operator authorized autonomous work. Mac-attached Pico only, all contacts UP, no phone actions, collection, model run, purchase or WDA/service restart. Diagnostic image restored to the original verified Pico candidate; original normal ESP bridge also restored. Software CDC1200 BOOTSEL worked throughout; no operator intervention.

## Diagnostic and matched control

Compile flag `PICO_STREAM_CDC_TELEMETRY=1` leaves UART command ingress, HID descriptor, validator and executor unchanged; it returns existing receipt frames through native CDC instead of UART0. It checks CDC connected/free space, copies≤32B/loop and calls TinyUSB's nonblocking endpoint-submit flush. No polling wait or Serial.write full-FIFO loop. Default0 remains the UART phone profile.

Both builds use Arduino-Pico4.4.4/TinyUSB3.4.2 and the same source: CDC88,016B flash, UART87,976B, both30,176B globals. CDC diagnostic requires Pico USB on the Mac and cannot return Mac receipts while attached to the phone. Reusable bench accepts separate command/receipt ports. Neutral load uses one ACK credit,20Hz reserve/replace,12 all-UP60Hz knots per plan,3s maximum, existing source/clock/admission gates, explicit CANCEL and bounded teardown.

## Correct the host timing before interpreting hardware

Initial SSH CDC clock widths were10.039ms, then10.277/12.458/12.270ms: all stopped before ARM. A200-sample microbenchmark found a requested0.5ms sleep took median4.573ms (p954.685ms). Per-thread user-interactive QoS did not fix it. The same script through existing `scripts/ops/gui_run` took median0.656ms, p950.690ms. This confirms the already-documented rig timer coalescing applies here too; the initial bench should have used GUI context.

The host bench also unnecessarily split a44B PING into32B +12B across sleeps. It now offers one bounded≤256B packet per write opportunity while retaining OS short-write suffixes, and reads≤1024B/loop. The native partial7B-write fixture still passes. Both GUI context and host packet pacing changed before the matched route comparison; do not attribute all clock improvement to one factor. Gates were unchanged.

## Results in GUI context

| Profile | Clock width | Execution result |
|---|---:|---|
| Native CDC short all-UP smoke |3.612ms|15 Submitted,15 timestamped Complete; one plan ACK, explicit cancellation, no missing receipt|
| Native CDC3s neutral-load attempt |3.729ms|Stopped early:22 submission/completion pairs, then Fault::Late(4); did not complete3s|
| Matched default UART short all-UP smoke |4.581ms|Clock passed; corrupt/oversized receive-frame fault stopped the host|
| UART return through slow-host115200 bridge, four clock-only sessions |13.495/13.347/13.322/13.541ms|All stopped before ARM at unchanged10ms clock gate|

The clean CDC load's last submission was at board3,508,285us, completion3,508,699us; Late fault3,512,741us. This establishes an executor deadline miss in the diagnostic path, not its exact cause or the overshoot of the due action. The current cap is provisional500us, not measured outcome tolerance. CDC USB traffic/interrupt work, packet decoding and other foreground gaps remain possible contributors. Do not infer a slower MCU or the phone is at fault, or assume the same miss occurs with default UART telemetry.

The first GUI wrapper incorrectly classified the load as passed because a partial clock summary was nonempty. Its stderr and ledger unambiguously show failure. Evidence summary corrected with the original classification retained; bench JSON now has explicit passed/failed status and error. No successful loaded-execution claim rests on launch exit status.

## Large bursts are not the live credit contract

An earlier32-PING coalesced test with native CDC returned only3/32 PONGs (233B including challenge), even though CH340 return was bypassed. This cannot identify loss solely in CH340 output: command ingress/Pico processing/native CDC under overload are not counted at boundaries in that run. The1408B request burst exceeds the Pico256B software RX buffer if not serviced fast enough, and differs from the live one-command/ACK credit contract. Do not confuse it with the earlier checked4-PING176B bursts where all33 Pico responses and physical TX were verified. A separate later single PING still passed; no permanent firmware corruption was established.

## State and next decision

Original Pico and ESP images restored and verified, native Pico USB returned, all rig reservations released.180 targeted tests pass before timing-instrumentation work, including all-UP one-credit load against compiled Runtime, split receipt I/O, CDC backpressure/32B budget and original exact replay reference. These tests do not establish phone timing or game outcomes.

Independent bridge remains the simplest transport candidate, but buying it alone is not yet demonstrated to solve the local Late fault. Profile that miss first, keep the successful fixed replay and500us admission unchanged, then choose between an independent bridge and further bounded firmware work. Wired video remains separate.

Evidence: rig `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/cdc-isolation-20261106/` and children `fresh-clock/`, `gui-comparison/`; each INDEX maps sources, UF2s, build/upload/restore logs, per-run clock/receipt JSON and host timer measurements. All bulk/device identifiers remain private.
