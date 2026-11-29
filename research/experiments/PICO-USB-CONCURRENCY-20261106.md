# Mac-only USB concurrency and reset diagnosis

Question: do redundant parsing and foreground/USB-IRQ exclusion explain the native-CDC diagnostic failures?
Result: parsing removal reduces measured feed spans; guarded short smoke passes, but longer load still hits Late and batched CDC can disconnect. No complete cause or fix established.
Decision: preserve saved Pico output firmware; retain candidate guards and byte-exact batching as unqualified changes, not a phone deployment.
Next: follow the [UART overflow localization/fix](PICO-UART-OVERFLOW-20261106.md); its first3s pass does not clear the remaining Late fault.
Link: Model2 → command admission/USB service → trustworthy executed-action history; independent receipt bridge and wired video remain separate blockers.

## Bounded Mac results

All commands are all-UP, Pico USB attached to Mac, UART ingress unchanged; no phone actions. Existing500us lateness and10ms clock gates remain unchanged. Test firmware is restored to the saved streaming image after each comparison.

| Candidate | Short0.3s | Longer≤3s | Evidence |
|---|---|---|---|
| Fast CRC + direct decoded admission | pass86 submitted/completed pairs | USB disconnect after465 pairs; no checked reset cause | packet-validation-20261106 |
| Above + short IRQ guards, one-byte CDC writes | pass85 pairs | checked Late: feed525us, service311us, loop1452us; remained responsive | packet-usb-guard-validation-20261106 |
| Above +≤32B CDC writes | USB disconnected during short test; clock bound3080us | not run | packet-cdc-bulk-validation-20261106 |
| Above + reset-provenance export | pass85 pairs | USB disconnect; checked watchdog-enable-caused reset | packet-reset-provenance-20261106 |

Feed/service/loop spans include interrupts; their maxima are not isolated CPU times. One guarded long run remaining responsive does not prove the historical hang fixed. A native USB disconnect does not alone prove watchdog reset. Restoring via BOOTSEL destroys distinguishing watchdog provenance, so earlier failures cannot be retrospectively attributed.

The operator supplied the requested BOOTSEL reconnect. Original saved image was first restored/verified/rebooted and one disarmed PING returned113/113B. Each comparison finally restored/verified that same image. WROVER remains its normal UART bridge; no other USB device or phone service was reset.

## Source mechanism and limits

Installed Arduino-Pico4.4.4/AdafruitTinyUSB3.4.2 runs tud_task in a same-core soft IRQ under __usb_mutex. Foreground HID/CDC calls omit this outer mutex; both can reach the TinyUSB endpoint-claim mutex also used in CDC completion. Preemption while foreground holds that mutex is a concrete deadlock hazard, not proof that it caused these captures. Source inspection was against the installed versions; public upstream sources corroborate the architecture:

- [Adafruit RP2040 port](https://github.com/adafruit/Adafruit_TinyUSB_Arduino/blob/master/src/arduino/ports/rp2040/Adafruit_TinyUSB_rp2040.cpp).
- [Pico SDK USB implementation](https://raw.githubusercontent.com/raspberrypi/pico-sdk/master/src/rp2_common/pico_stdio_usb/stdio_usb.c) uses outer exclusion for foreground and IRQ task processing, with explicit retry scheduling.
- [SDK interrupt API](https://www.raspberrypi.com/documentation/pico-sdk/hardware.html#hardware_sync) saves/restores the calling core interrupt state.

Candidate masks interrupts only around bounded low-level HID submission, raw CDC write/read and flush. It never pumps tasks, waits for the host or wraps Arduino Serial.write, whose wrapper can yield while waiting. This single-core mechanism is not an upstream-endorsed Adafruit patch; it does not protect another core. It also delays UART interrupts:32B FIFO at2Mbaud8N1 represents160us of ingress. Maximum masked duration still needs measurement, comfortably below that bound.

Follow-up retained progress located a watchdog stall at Serial1.overflow, exposing a separate UART interrupt exclusion gap. [Focused guard](PICO-UART-OVERFLOW-20261106.md) then passed1,275/1,275 in3s, while a second run stopped Late without reset. USB guards alone were not the demonstrated fix.

Native CDC adds84,720B/s on the same USB device as500Hz HID. A32B loop drain requires≥2648 iterations/s (mean≤378us apart). Raw batching reduces API calls but does not change that bound. TinyUSB auto-flushes at64 queued bytes and continues from completion; explicit32B flushes can increase short-packet/completion overhead ([CDC source architecture](https://raw.githubusercontent.com/hathach/tinyusb/0.17.0/src/class/cdc/cdc_device.c)). Actual packet lengths/IRQ time were not captured. Normal UART/phone firmware lacks this bulk CDC traffic, and Mac HID scheduling differs from XR2. These failures cannot establish a phone-side CPU ceiling or justify a faster board.

## Reset provenance

The diagnostic captures raw watchdog reason, scratch[4] and watchdog_enable_caused_reboot at first setup entry BEFORE watchdog_enable changes the marker. A post-disarm CRC-checked PICO-REBOOT frame exports that immutable boot snapshot alongside timing/cycle frames. A new boot remains unarmed; no automatic ARM or successful-test inference follows recovery.

[SDK watchdog implementation](https://raw.githubusercontent.com/raspberrypi/pico-sdk/master/src/rp2_common/hardware_watchdog/watchdog.c) checks reason plus marker0x6ab73121. Generic watchdog_caused_reboot also includes forced resets. SDK-requested BOOTSEL/UF2 paths clear the distinguishing marker. Read the saved snapshot before requesting restoration, not after it.

Physical result: before load, reason1/scratch4=0/enable-caused=false. After3s-test disconnect, re-enumerated automatically with reason1/scratch4=0x6ab73121/enable-caused=true, empty fresh-boot timing and no armed session. This proves the diagnostic watchdog reset the MCU after its loop stopped updating it; it does not identify the blocking call or prove a particular mutex deadlock. Clock width3866us was admitted before execution. Saved original restored/verified afterward.

223 related Pico/execution-trace tests pass. Hardware builds pass: normal88,840B flash/30,176B globals; diagnostic90,400B/31,248B. Tests include a negative-control same-core endpoint-mutex preemption, restored incoming interrupt state, bounded partial CDC writes and saved reset provenance despite watchdog initialization overwriting scratch4.

Evidence folders are under hardware-adapter in the rig SCENE-ROUTINE-20261102/model2-execution-contract evidence tree; each INDEX maps retained source, binaries, complete receipts, logs and restore checks. No bulk capture or device identifiers enter Git.
