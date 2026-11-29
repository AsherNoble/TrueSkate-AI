# Packet-processing candidate and recovery boundary

Question: which measured packet-processing costs can be removed without weakening validation or retiming gestures?
Result: CRC lookup helps but does not clear Late; an exact timestamp-math variant did not help. A candidate removes the redundant byte-parser pass;186 tests/builds pass, physical qualification pending.
Decision: keep CRC and direct decoded-command candidate, remove ineffective math/finer instrumentation, and recover the Pico before another bounded test.
Next: operator BOOTSEL reconnect → restore saved image → watchdog-protected Mac all-UP0.3s/3s validation; keep500us/10ms gates unchanged.
Link: Model2 → packet admission → timely USB service → own-action history; independent receipt-link qualification/video still required.

**State at this record’s cutoff:** a later Mac-only substage diagnostic stopped servicing USB; original Pico image was not restored and physical BOOTSEL was requested. **Resolved in the follow-up:** operator supplied BOOTSEL; saved image restored/verified and disarmed PING passed. Subsequent bounded candidate tests also restored that saved image. WROVER retains normal UART bridge; no phone actions or other-device resets. Follow-up [UART overflow guard](PICO-UART-OVERFLOW-20261106.md) produces the first3s Mac diagnostic pass; a second run still stops Late, so sustained qualification remains open.

## Measured steps, including negative results

[Foreground timing](PICO-FOREGROUND-TIMING-20261106.md) found1.317/1.319ms Runtime.feed calls in two Late cycles, inside2.476/2.330ms loops. The protocol's reflected CRC32C used eight bit steps per byte, with three CRC passes on valid motion packets.

Replacing only CRC calculation with a compile-time256-entry table preserves the polynomial, initialization, final XOR and every wire byte. It adds1KB flash and no CRC-table RAM. The matched instrumented image grew89,120→90,128B with globals unchanged30,960B. Both runs still reached Late: fault-cycle feed983/984us, loop1,853/1,832us. This is a useful reduction, not a demonstrated fix or an isolated measurement of CRC CPU time independent of interrupts.

Disassembly showed two64-bit division helper calls per60Hz→2ms timestamp conversion. An exact decomposition/cache variant passed6,344 synthetic residue/phase/overflow cases, but fault-cycle feed957/959us and loops1,857/1,837us remained Late. The small difference does not justify its complexity; removed. Timestamp conversion and all action times remain original.

## Why remove the second parser pass

Source inspection found Runtime fully decodes a motion Command, then appends its delimiter and feeds the entire packet through StreamReceiver's byte parser again. Each byte parser call returns a ReceiveResult containing a full Command, initialized even when no complete packet exists. A maximum189B packet therefore causes repeated large result initialization as well as another complete decode/CRC. This is unnecessary work, but its isolated hardware cost has not yet been measured.

Candidate changes:

- Runtime passes the already decoded immutable Command to a **private**, Runtime-friend admission entrypoint. CRC/COBS/length/version/type validation occurs before entry; fields are checked again. Source age, session lifetime, revision/freeze guards, one credit, duplicate replay, protected-state validation and actual USB receipts remain on the same acceptance path.
- Bad-CRC/semantic packets still fault before admission; stale well-formed sessions remain ignored. Cached decode errors replace repeated decoding of the same immutable bad packet. The standalone byte-stream API remains available and unchanged.
- Shared CRC uses the equivalent lookup table. No descriptor, coordinates, report cadence, action timestamps, clock gate, source lease or lateness cap changes.
- The Mac-only CDC diagnostic includes a1s hardware watchdog, refreshed by the main loop. A stalled diagnostic can reboot into a fresh **unarmed** boot challenge; a reset invalidates the host session rather than turning a failed test into a pass. Normal UART/phone build does not enable this diagnostic watchdog. Physical watchdog recovery itself is not qualified yet.

## Why physical qualification stopped

A finer instrumented build attempted separate decoding/admission spans. One run timed out after421 completed report pairs and a further submission without its completion; no checked substage export was obtained. The subsequent1200-baud software-BOOTSEL restore failed because USB no longer responded. Device-specific IOKit re-enumeration returned0 but native CDC disappeared; no BOOTSEL device/drive appeared. This resets the USB connection, not necessarily the microcontroller CPU. Cause of the diagnostic hang is unresolved; do not attribute it to the normal firmware or the redundant parser from this evidence alone. Unhelpful substage hooks were removed from the candidate.

Linker StackSize=2KB alone was not treated as proof of overflow: inspected Arduino core `getFreeStack` uses the8KB scratch region for a single-core sketch. No stack-overflow diagnosis is claimed.

The physical reconnect instruction is: unplug **both boards' USB cables**, hold Pico BOOTSEL while reconnecting Pico to the rig hub, release it, then reconnect WROVER; leave jumpers attached. This avoids powered UART TX back-power during reconnect. Restore uses retained `pico-stream-20261105/build/pico_stream.ino.uf2`, not the new candidate, before further experiments.

## Completed offline and prepared on rig

186 targeted tests pass: known CRC32C vector/golden bytes, prefix comparison against independent bitwise Python, all existing corruption/fragmentation cases, valid-CRC invalid masks/coordinates/types, stale-session/revision/duplicate behavior, real Runtime/load, exact1,342-report reference and diagnostic recovery configuration. Hardware binaries build on Arduino-Pico4.4.4/TinyUSB3.4.2:

| Candidate | Flash | Globals |
|---|---:|---:|
| Normal UART |88,816B|30,176B|
| Mac-only CDC + coarse timing + watchdog |90,120B|30,968B|

These builds are staged, not loaded. Next test after recovery: explicit all-UP0.3s smoke through native CDC, then≤3s neutral one-credit load only if it passes, with complete receipts and checked timing export. Any clock/deadline/CRC/reset failure stays a failure. If packet gaps shrink and load passes, qualify the independent physical receipt bridge next; otherwise continue measured firmware work. Buying a faster board is not yet justified by a proven CPU limit.

Evidence: rig hardware-adapter `cdc-isolation-20261106/{timing-fast-crc,timing-fast-slots,timing-substages}/INDEX.md` retains all results/source/images/restores including failure. New source/binaries/build logs are under `packet-candidate-20261106/`. Public repo contains no bulk captures or device identifiers.
