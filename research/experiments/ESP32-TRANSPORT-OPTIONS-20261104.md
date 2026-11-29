# ESP32 transport options: use phone delivery logs before changing transport

Question: which accessible controls can make the phone consume a repeated gesture predictably?
Result: the parallel session has phone delivery logs; a phone HCI CLI is available as a fallback.
Decision: exploit existing per-stage logs before more firmware changes; notification callbacks do not acknowledge delivery.
Next step: align received coordinates and backboardd events, then examine delay outliers and sampling phase.
Link: executor → received touch timing → reliable Model 2 pop and catch in Workshop.

Historical Bluetooth options considered on 2026-11-04; no phone access, flashing or profile installation.
Local checks inspected Arduino ESP32 3.3.8 and libimobiledevice 1.4.0; neither establishes the rig's versions.

## Start with the phone logs already collected

The November 4 phone trace was subsequently reproduced from the private log archive.
The [phone trace results](ESP32-PHONE-TRACE-20261104.md) give its timing and
the limits of matching the Bluetooth records to downstream coordinates.
Match each coordinate/state through board submission → phone Bluetooth receipt →
backboardd event → game frame. Measure intervals within one clock first, preserve
every outlier, and avoid interpreting a faded glow's edge as packet receipt.

Apple documents that [UIKit normally delivers touches around 60 Hz](https://developer.apple.com/documentation/uikit/getting-high-fidelity-input-with-coalesced-touches),
coalescing faster samples into the latest location unless an app requests the extra
touches. **Inference:** clean 15 ms reports can still produce unequal game samples
as their phase drifts against ~16.7 ms updates. This is a plausible mechanism, not
proof of True Skate's implementation. Align event timestamps/coordinates with frame
PTS and test for phase-associated skips before adjusting Bluetooth again.
A regular 15 ms stream alone cannot leave a whole interior 16.7 ms sampling interval
empty: true repeated-position frames require additional delay, filtering or measurement effects.

## Phone HCI capture is a fallback if existing logs cannot match reports

Apple's [WWDC19 session](https://developer.apple.com/videos/play/wwdc2019/901/), around
28:07, documents live iOS Bluetooth capture: install its developer Bluetooth logging
profile, connect iPhone to Mac, launch PacketLogger, choose File → New iOS Trace.
It supports ATT filtering, protocol decoding and raw export; a phone indicator shows
logging is active. PacketLogger ships in Additional Tools for Xcode's Hardware folder.
The old session's developer-beta requirement is historical, not an instruction to update iOS.
Apple still lists the [current iOS profile and instructions](https://developer.apple.com/feedback-assistant/profiles-and-logs/?name=bluetooth&platform=ios).
Both download links redirected to Apple account sign-in during this investigation;
the current instructions PDF and profile contents were not accessible or inspected.

**A GUI download may be unnecessary.** The laptop already has
`/opt/homebrew/bin/idevicebtlogger` 1.4.0. Its `--help` was checked without accessing a
device. [Upstream documentation](https://github.com/libimobiledevice/libimobiledevice/blob/master/docs/idevicebtlogger.1)
requires the Bluetooth logging profile and iOS 13+, and supports native PKLG or PCAP,
USB or network transport. A booked, bounded run could use:

```sh
idevicebtlogger -u "$XR1_UDID" -x -f pcap /absolute/evidence/phone-hci.pcap
```

Obtain the UDID from `.env`; stop the process explicitly at the qualification bound.
`-x` only exits on disconnection and is not a time limit. Do not start it merely to
check installation while another session owns XR1. No PacketLogger app was found
in the laptop's Applications, Downloads or Xcode Applications, or by Spotlight.

The [upstream implementation](https://github.com/libimobiledevice/libimobiledevice/blob/master/tools/idevicebtlogger.c)
reads timestamps already present in the phone's records and preserves their seconds
and microseconds in PCAP; it does not replace them with host USB arrival time.
PKLG records contain length, seconds, microseconds and packet type; received ACL
data is type 3. The [service API](https://github.com/libimobiledevice/libimobiledevice/blob/master/include/libimobiledevice/bt_packet_logger.h)
names `com.apple.bluetooth.BTPacketLogger` and exposes a streaming receive callback.
The same CLI's source does not robustly check every service-start failure, so a
qualification needs an outer time limit and positive evidence of decoded HID packets.

LE encryption happens in the controller ([Bluetooth Core architecture §5.4.3](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-54/out/en/architecture%2C-mixing%2C-and-conventions/architecture.html)).
Thus, **inference:** a phone HCI ACL trace should expose clear ATT notifications from
the bonded digitizer without an RF decryption key. Match the input characteristic's
handle and exact 19-byte payloads to board sends before trusting packet counts.
Capture connection discovery or retain the characteristic-handle mapping. Decode
ACL/L2CAP fragmentation rather than assuming every ACL packet is one HID report.

This is an HCI trace, not an RF sniffer. Device-provided timestamps may include
controller-to-host/logging delay; no inspected Apple source guarantees their RF
arrival accuracy or their relation to video PTS. First use **inter-report intervals**
and exact sequence matching, which need no host/phone absolute clock alignment.
Smooth HCI reports plus uneven glow implicate the path after HCI. Uneven HCI reports
put the variation before or at that boundary, without separating radio from controller batching.

No primary source found guarantees simultaneous PacketLogger and QuickTime capture.
Both retain iPhone's USB-device role, so there is no obvious physical role conflict;
actual service coexistence, overhead and frame gaps require a bounded qualification.
Start ioscap first, as its existing workflow requires, then qualify logging. Do not
restart healthy WDA or shared services to force coexistence. If simultaneous capture
fails, an HCI-only repeat still measures received report spacing, but loses paired video.

## Board telemetry is useful, but its names can mislead

Arduino 3.3.8's [BLECharacteristic implementation](https://github.com/espressif/arduino-esp32/blob/3.3.8/libraries/BLE/src/BLECharacteristic.cpp)
calls `SUCCESS_NOTIFY` after `esp_ble_gatts_send_indicate(..., false)` returns success.
That covers API submission, not phone consumption. `onStatus` catches immediate errors.
`BLEDevice::setCustomGattsHandler` can additionally record CONF and congestion events
without replacing Arduino's main GATT callback. Buffer telemetry and print it after
playback; serial logging inside a timing callback can change the process being measured.

The IDF [BTA notification path](https://github.com/espressif/esp-idf/blob/v5.5.1/components/bt/host/bluedroid/bta/gatt/bta_gatts_act.c#L613-L677)
immediately generates `BTA_GATTS_CONF_EVT` after handling a notification because
`need_confirm` is false. Therefore **notification CONF is not a peer ACK or radio
completion**, despite that event's generic documentation. Its status and delay after
API submission can expose host-stack processing failures/queuing. Do not phase-lock
playback to it as though it marked a BLE connection event.
`esp_ble_get_cur_sendable_packets_num` reports host ATT-buffer headroom, not a packet
delivery timestamp ([L2CAP source](https://github.com/espressif/esp-idf/blob/v5.5.1/components/bt/host/bluedroid/stack/l2cap/l2c_api.c#L2144-L2223)).
Those source traces are IDF 5.5.1; local 3.3.8 headers identify IDF 5.5.4. Verify the
deployed build and exact source before treating details as a running-binary claim.

## A cheap isolated control: disable ESP32 modem sleep

Local classic-ESP32 3.3.8 `esp32-libs/.../sdkconfig` enables
`CONFIG_BTDM_CTRL_MODEM_SLEEP` and `...MODE_ORIG`; the inspected digitizer never
calls `esp_bt_sleep_disable()`. [Current IDF documentation](https://docs.espressif.com/projects/esp-idf/en/v5.5.4/esp32/api-reference/bluetooth/controller_vhci.html#_CPPv420esp_bt_sleep_disablev)
says this call, after controller enable, prevents modem sleep. This leaves the HID
descriptor and report schedule unchanged, making a warm-link A/B easier to interpret
than a transport rewrite. Log the return code and build identity; keep it reversible.
The expected tradeoff is power use. Whether it improves these already-warm trials is
unmeasured. Requested peripheral latency 0 and controller modem sleep are separate knobs.

## Lower-priority options and constraints

- **HID Scan Time:** [USB HID Usage Tables §16.5](https://usb.org/sites/default/files/hut1_5.pdf)
  defines relative sample time, 100 µs by default. It is not future execution scheduling.
  No primary evidence found that iOS's Zoom digitizer path reconstructs sample timing
  from it. Apple's public generic IOHIDEventDriver has no ScanTime handler; this does
  not establish what iOS's private path does. Adding a 16-bit timestamp grows the current
  report from 19 to 21 bytes, beyond default ATT_MTU 23's 20-byte value capacity. Log
  actual negotiated MTU and data length; avoid conflating timestamp support with fragmentation.
- **Native USB digitizer:** existing Pico hardware is a plausible diagnostic; the
  classic ESP32 has no native USB ([Espressif support table](https://docs.espressif.com/projects/esp-iot-solution/en/latest/usb/usb_overview/usb_overview.html)).
  However, ioscap uses iPhone as a USB device attached to the rig; a phone-hosted HID
  adapter changes that role. An ordinary hub cannot retain both roles on one Lightning
  data port. Apple's [camera-adapter guide](https://support.apple.com/en-gb/111811)
  describes the extra Lightning socket as power input. Existing repo USB tests already
  used Wi-Fi XCTest recording instead. USB is not a drop-in live-capture replacement.
- **Shorter connection interval:** Apple's [QA1931](https://developer.apple.com/library/archive/qa/qa1931/index.html)
  says 11.25 ms HID may be accepted, not guaranteed. XR refusal was already measured;
  do not repeat blindly. Its supervision-timeout numbers are historical; use current ADG.

Recommendation: use existing phone receipt/backboardd logs to locate the varying
stage first. Keep buffered board submission/error telemetry as a cross-check. If
those logs cannot match full reports, qualify HCI capture; if reports already arrive
cleanly, prioritize post-receipt event sampling over modem sleep. Defer ScanTime and USB redesign.
