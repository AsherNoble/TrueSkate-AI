# USB-HARDWARE-LINKS-20261105

Question: what complete hardware setup lets the rig command USB touches and receive live video?
Result: direct 3.3 V USB-UART preserves the working Pico; Debug Probe additionally permits programming without disconnecting phone USB.
Decision: recommend wired ingress into the existing Pico first; wireless and a replacement MCU remain options, not prerequisites.
Next: confirm physical headers/parts and choose video; then propose the bounded receiver/queue implementation.
Link: live frames → Model 2 → executor → intended outcome, with programming and recovery access kept practical.

Explore hardware/source research, plus read-only inventory of the idle rig.
No wiring, flashing, device control, purchase, model training or collection occurred.
Previous cause/video findings: [USB-CAUSE-AND-LIVE-PATH](USB-CAUSE-AND-LIVE-PATH-20261105.md).

## Recommended command connection

```mermaid
flowchart LR
    R[Rig Mac] -->|USB| B[3.3 V USB-UART / Debug Probe]
    B -->|UART commands and telemetry| P[Existing Pico]
    B -.->|Optional SWD programming| P
    P -->|USB HID| A[Powered Lightning camera adapter]
    A --> X[XR2]
    C[Existing charger] --> A
    X -->|Separate Wi-Fi video route| R
```

This is a proposed live connection, not implemented functionality. Pico remains
the phone's USB device. The bridge is the Mac's USB device: independent USB buses,
joined by UART application data. No two-host USB cable or larger hub is required.
Pico still needs a receiver, bounded deadline queue and cancellation handling.

| Command hardware | What changes | Current recommendation |
|---|---|---|
| Existing WROVER → UART → Pico | Forwarding firmware on ESP32 plus Pico receiver; verified free pins/wiring | Known no-purchase route if jumpers/headers exist |
| Dedicated 3.3 V USB-UART → Pico | Only Pico receiver; no forwarding MCU application | Fewest runtime software components |
| Raspberry Pi Debug Probe → Pico | Same UART route; optional independent SWD connection | Particularly useful small purchase if no bridge is on hand |
| Pico W | Replace Pico with same RP2040 family plus Wi-Fi/BLE | Closest one-board wireless option; validate under radio load |
| Pico 2 W | RP2350, more CPU/RAM, same radio-service concerns | Useful if already available; extra compute is not shown necessary |
| S3 DevKitC-1 | Replace Pico with native USB plus independent USB-UART port, optional radio | Good one-board wired packaging, but revalidate the USB implementation |

The existing original ESP32-WROVER is a useful UART/network bridge; it has no
native USB HID controller. USB-Serial-JTAG on C3/C6 is also not a programmable
HID substitute. An nRF52840 can combine BLE command ingress and USB output, but
adds a new SDK/Mac GATT path with no demonstrated benefit for this thin slice.

## Debug Probe: programming access as well as commands

[Raspberry Pi documents](https://www.raspberrypi.com/documentation/microcontrollers/debug-probe.html)
a 3.3 V USB-UART bridge on macOS and a separate SWD interface. Ordinary serial
commands do not require OpenOCD. Optional SWD can flash an ELF without BOOTSEL or
disconnecting phone USB; its pins are separate from UART. This could remove the
operator's repeated unplug/hold/replug cycle. Halt/reset/programming must first
disarm playback and release contacts; it is not an action to perform mid-gesture.

[Core Electronics CE09592](https://core-electronics.com.au/raspberry-pi-debug-probe.html)
lists **A$17.30 inc GST**, excluding delivery, checked 2026-11-05. It includes a
case, USB cable and breakout cables. Physical Pico headers/debug-pad access still
need inspection; this is not necessarily solderless on the existing non-H board.
No purchase was made. A loose known-voltage UART adapter could serve instead.

Keep the phone-side powered adapter supplying Pico and the Mac supplying the
bridge. The intended UART harness has signals and common ground, no added power
rail connection. A cable labelled 3V3 may still expose **5 V power**: both FTDI's
[TTL-232R-3V3](https://ftdichip.com/products/ttl-232r-3v3/) and Adafruit's
[CP2102N Friend](https://www.adafruit.com/product/5335) illustrate that distinction.
Confirm exact hardware before wiring; Freenove revision/pin availability is not
established, and WROVER GPIO16/17 cannot be assumed free of PSRAM use.

## Timing and software consequences of that hardware

At 115200 baud/8N1, raw capacity is 11,520 bytes/s. An illustrative 60-byte state
at 60 Hz uses 3.6 KB/s; do not send/acknowledge all 500 local USB reports over UART.
Send short future chunks; Pico supplies the 2 ms reports locally. This decouples
ingress variability from already-buffered execution, while leaving a real deadline
for new plans. More buffering also postpones reactions to fresh frames.

The [actual kick-build audit](PICO-UART-SCHEDULER-AUDIT-20261105.md) identifies
Arduino-Pico4.4.4: default software allocation32, **31 usable bytes**, about2.69 ms
of continuous unconsumed115200-baud traffic. The sender can busy-wait about20–21 ms;
there is currently no UART receiver or observed serial loss. This is a future
integration hazard, requiring bounded receive service, admission credit and USB
scheduling rather than just a bigger buffer. Five host-native fault checks pass.
Debug Probe forwarding needs host DTR asserted; the old WROVER DTR-low reset
workaround is not a drop-in host configuration for it. USB completion remains
different from a touch received or used by the game.

For Pico W, the default Arduino bare-metal Wi-Fi **and USB service use core 0**;
moving networking to core 1 is not an automatic supported fix. Official SDK/library
support establishes concurrent ingredients, not 2 ms timing under radio load.
Pico 2 W adds headroom but does not remove that shared service path. S3 has official
concurrent Wi-Fi/native-USB examples and configurable TinyUSB task placement;
this still does not validate the custom iOS digitizer. Retain a local watchdog and
priority all-contact lifts independent of network callbacks and queue fullness.

## Video hardware and confirmed rig inventory

Idle read-only inventory: **MacBookAir9,1, macOS 14.8.5**; attached RP2 Boot,
CH340 USB Serial and Genesys USB hubs. No Debug Probe, spare FTDI/CP210 bridge or
HDMI capture device was enumerated; unplugged physical inventory is unknown.
No serial port was opened and no phone/service was controlled.

Existing XR hardware can use separate Wi-Fi MJPEG/AirPlay video; native recording
already works offline. The Mac model/OS meet AirPlay platform eligibility, not a
measured frame-age/cadence guarantee. A wireless MCU does not solve video itself.
No manufacturer proof was found for a Lightning combo adapter simultaneously
supporting this HID device, HDMI and charging; marketplace listings are insufficient.

For a fully wired video alternative, a compatible iPhone 15-family phone and
[Apple HDMI/USB/charging adapter](https://www.apple.com/au/shop/product/mw5m3za/a/usb-c-digital-av-multiport-adapter)
can host Pico while outputting HDMI to a Mac USB 3 capture card. Borrow before buying.
Original [AVerMedia BU113](https://www.avermedia.co.jp/product-detail/BU113) documents
Intel Mac/UVC/1080p60 ingredients, but the Air's actual capture-plus-model load is
unmeasured. Vendor recording-app requirements and basic UVC acquisition are not
identical workloads. A 1080p landscape HDMI raster may contain a roughly 499×1080
portrait game image plus bars; crop it rather than stretching the whole frame.

## Proposed next box, not performed

**Question/link:** can the rig fill the Pico's queue without disturbing USB output,
while the separate video route leaves enough reaction time for a catch?
**Box:** ≤30 min physical header/parts inspection; 0.5–1 day offline receiver/queue,
host adapter and safety tests; ≤1 h bounded rig validation; no training. New parts
require the operator's choice, with Debug Probe the costed optional purchase.
**If** a known 3.3 V bridge is available, use it; **else** choose existing WROVER for
zero purchase or Debug Probe for fewer firmware components and optional programming.
First compare identical preloaded unshifted replay with ingress idle/loaded; only
then test live refill, replacement, cancellation and late packets. If load affects
USB, fix scheduling/buffering; if only refill misses deadlines, fix ingress/lead.
Keep Pico W as the single-wireless-board option and USB-C/HDMI as a loan-first
video fallback. Do not buy an SBC or large capture setup before the existing feed
has been measured alongside Pico.

Evidence: `SCENE-ROUTINE-20261102/research-hardware-wired/`,
`research-hardware-wireless/`, `research-hardware-capture/` and
`research-hardware-inventory/` in the designated laptop evidence folder.
