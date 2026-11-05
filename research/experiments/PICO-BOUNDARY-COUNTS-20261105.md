# PICO-BOUNDARY-COUNTS-20261105

Question: where do the wired bridge's reply bytes disappear?
Result: Pico→ESP arrives intact; ESP physical TX readback is intact; high-rate USB host reception loses data.115200 matched control passes.
Decision: stop changing Pico delivery for this fault; fix or bypass the CH340/AppleUSBCHCOM host path before phone use.
Next: compare the vendor driver or an independent USB-UART route with the same checked payload; compact exact receipts are the slower-link alternative.
Link: executor receipts → truthful Model2 action history; gestures and model checkpoints unchanged.

Explore. Operator said Continue after boundary byte counters were recommended.
Box:≤30min Mac-host disarmed diagnostics,$0. Released after1726.9s measured with
project Python's monotonic clock. No phone downs, Pico reflash, recording/service
changes, driver install, training or purchase. Normal UART bridge restored.

## Measurement design

Compile-out bridge observers record bytes actually returned by reads and accepted
by writes, using fixed4096B captures. Checksums/export happen after forwarding stops.
A new native test checks partial writes, zero writes, capture saturation and CRC32C.
All151 prototype/adapter checks pass; both target compiler/toolchain pins unchanged.

The first snapshot export lost bytes too. Its unverified host_read hex is not
trusted. The repeat paced ONLY the post-test dump and checked each snapshot's
length/CRC32C. The disarmed PING/PONG traffic and software buffers stayed unchanged.

Verified repeat:1436 host-input bytes matched1436 UART2-write bytes. Pico responses
arrived as1973 bytes, containing33 complete CRC-valid frames (one CHALLENGE and
32 PONGs). ESP UART2-read and UART0-write streams match byte for byte; the Mac
received1861 bytes. This clears the Pico response encoding and Pico→ESP hop for
this load. Write API success alone still does not prove a physical transmission.

## Physical transmit readback

A temporary WROVER diagnostic locally generated the exact1973-byte clean Pico
stream:53B challenge, then eight240B bursts at the same coarse spacing. It sent
nothing through UART2/GPIO25 toward the Pico. The GPIO matrix passively routed
UART0 TX GPIO1 into UART2 RX; GPIO1's existing output stayed enabled. UART2's
sniffer used a16B interrupt threshold. Snapshots froze before paced/checked export.
This is internal UART readback, not an external oscilloscope baud measurement.

| Test baud | ESP accepted | TX pin readback | Mac received | Exact match |
|---|---:|---:|---:|---|
|2,000,000|1973|1973|1129|TX readback yes; Mac no|
|1,000,000|1973|1973|1829|TX readback yes; Mac no|
|115,200|1973|1973|1973|Both yes|

Each accepted/readback stream had identical CRC32C dbbf6ac8. The230400 control
also corrupted its diagnostic report, so no trusted snapshot/result was accepted.
A successful8-burst115200 control is not a sustained transport reliability claim.

The rig's observed active driver is Apple's `AppleUSBCHCOM` DriverKit driver for
the WROVER's CH340-family USB adapter. The failure is downstream of ESP UART0 TX
readback, in this USB host path (adapter, hub, driver/host reception). This does
not isolate the exact silicon/driver defect. Do not claim the CH340 chip alone
is defective, or that the vendor driver is proven to fix it.

The earlier USB-only echo pass did not clear this path: its input paced its output.
Locally generated full-speed bursts are a stronger return-path test and fail.
The earlier UART2 threshold120→16 hypothesis remains rejected as a fix.

## Recommendation and open decision

Preferred next check: controlled driver/host comparison, then an independent
USB-UART adapter if needed, keeping the known payload and passive readback. WCH
publishes a [macOS driver](https://github.com/WCHSoftGroup/ch34xser_macos); no install
or security/reboot changes were made. Raspberry Pi's [Debug Probe documentation](https://www.raspberrypi.com/documentation/microcontrollers/debug-probe.html)
confirms a3.3V USB-UART/SWD route on macOS; its required throughput still needs
qualification. Neither option is an approved purchase or a measured fix yet.

115200 alone cannot carry current full receipts:80KB/s for500Hz submit+complete
versus11.52KB/s8N1 capacity. A no-purchase alternative is bounded exact batching
of states/completion timestamps; do not silently discard repeats or pretend ACKs
are execution evidence. That is a protocol implementation decision, not a baud fix.

The WROVER currently runs UART bridge firmware. Restore the full saved BLE image
before using the old BLE live player. Pico streaming firmware is unarmed on Mac;
phone/Model2 integration stays held. Video/Ethernet decisions are unchanged.

Evidence: rig `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/boundary/`.
`INDEX.md` maps exact sources, images, raw captures, checked JSON and upload logs;
`SUMMARY.json` holds the verified totals. Previous full flash readbacks remain in
adjacent `bench/`. No diagnostic bulk output was added to Git.

Follow-up: [WCH-DRIVER-COMPARE-20261105](WCH-DRIVER-COMPARE-20261105.md)
confirmed actual vendor binding but reproduced high-rate loss; driver switch is not the fix.
