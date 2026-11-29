# Hardware options after the USB return-path diagnosis

Question: which command link or replacement board offers the best chance of reliable live XR2 play?
Result: retain Pico + independent USB-UART, integrated Pico/Ethernet, and native dual-USB P4 as three distinct contenders; no replacement has passed the phone test.
Decision: recommend preserving the successful Pico USB backend first; Ethernet is a useful alternative, not a drop-in timing fix. P4 merits a bounded port only if replacing the board is preferred.
Next: compare an independent bridge against the retained burst diagnostic, then loaded scheduling; keep wired video as a separate acceptance test.
Link: SYSTEM_MAP Model 2 → executor → intended kickflip; phone → fresh video must coexist.

Research only, at the operator's request for a broader review before recommending a purchase. No rig access, flashing, driver changes, phone touches, orders or collection in this pass. Findings distinguish local measurements, source inspection and untested hardware claims. Listed prices exclude delivery and are not checkout quotes; cached availability/ETAs disagree.

## What is established

- Existing RP2040 USB fixed replay on XR2: 20/20 upright, 16 kickflips/4 hard flips, resets20/20. Preserve its descriptor, last-position lifts and unshifted coordinates ([cause record](USB-CAUSE-AND-LIVE-PATH-20261105.md)).
- The UART streaming candidate has151 offline checks. Physical Pico→ESP responses and ESP UART0 TX readback are exact; Mac high-rate reads lose bytes with both Apple and confirmed WCH drivers.115200 is exact. This isolates the failing boundary, not the particular chip/hub/driver defect ([comparison](WCH-DRIVER-COMPARE-20261105.md)).
- Current Submitted+Complete receipts cost80KB/s at500Hz.115200 8N1 carries11.52KB/s per direction;2M carries200KB/s. Exact batching could reduce overhead but is a protocol change, not permission to discard completion evidence.500Hz is the candidate's preserved replay cadence, not a proven minimum game requirement.
- A USB hub cannot give the Pico's one USB peripheral controller two hosts. The rig's Simplecom CHU810 remains Mac-owned, on its one non-charging USB-C port. XR2 stays Lightning. None of these MCUs obtains iPhone screen frames by itself.

## Comparison

| Route | What it preserves/removes | Main remaining work or risk | Listed incremental board cost |
|---|---|---|---|
| Existing Pico + Raspberry Pi Debug Probe | Preserves phone USB firmware; replaces ESP/CH340 with native RP2040 CDC↔UART | Stress forwarding, DTR, host stalls, receipts and USB timing; probe firmware can drop on overflow | A$17.30 CE09592 |
| Existing Pico + genuine Adafruit FT232H | Preserves phone backend; removes ESP forwarding and CH340 | Verify actual Intel macOS14.8.5 driver binding/2M operation; solder/header fit and cable | A$27.80 ADA2264 |
| W5500-EVB-Pico RP2040 | Same MCU/toolchain family, integrated RJ45; removes UART bridge | Bounded network implementation, phone USB recheck, network/power setup | A$19.65 CE08654 + Mac NIC/switch if absent |
| Pico2W/WH | Same USB software family; native Wi-Fi command path | Radio/USB contention, reconnects and bounded scheduling unmeasured; video still separate | WH A$14.30; bare W A$12.48 |
| ESP32-S3 native USB + Wi-Fi or external CP2102N | One board possible; bypasses current WROVER/CH340 | New HID/backend validation; normal Arduino HID calls wait; two connectors are not two native device controllers | Exact AU SKU/total not established |
| Espressif P4/P4X Function EV board | Native Mac Serial/JTAG + independent phone OTG; Ethernet option; no UART bridge | Port descriptor/completion/backend; exact board/chip revision, supply and actual iPhone acceptance | P4X AU listing A$124.60; orderable stock unclear |
| Teensy4.1 + Ethernet kit | Native Ethernet without W5500 SPI; separate phone USB | Custom USB descriptor/report/completion port; default touchscreen differs materially | A$52.95 + A$16.10 kit = A$69.05 |
| RP2040 PIO second USB | Could keep native USB for Mac, PIO USB for phone | Second stack/backend, connector/host-power separation and timing; custom wiring | Board-specific; assembly not priced |
| STM32H7 dual USB | Vendor demonstrates concurrent CDC and HID devices | Affordable board exposing both target interfaces, PHY/power and new USB/HAL port | Not established |
| Linux Pi USB gadget + network | Native Ethernet on Pi4/5; configurable HID gadget | Power/boot/kernel scheduling; ordinary hidg write is not a completion receipt | Whole powered system not priced |

## Why the cheapest bridge is still a contender

[Debug Probe documentation](https://www.raspberrypi.com/documentation/microcontrollers/debug-probe.html) specifies3.3V UART, macOS support and included breakout cables. Its [v2.3.1 forwarding source](https://github.com/raspberrypi/debugprobe/blob/debugprobe-v2.3.1/src/cdc_uart.c) applies the requested baud, requires asserted CDC DTR, and discards UART RX when USB output lacks room. Inspection found4096B target→host CDC buffering;20kHz RTOS ticks and bounded16B UART TX /32B RX work per pass. This is a testable independent implementation, not a lossless guarantee. A second Pico running that firmware uses the same forwarding engine.

[Adafruit UART instructions](https://learn.adafruit.com/adafruit-ft232h-breakout/serial-uart) identify D0 TX/D1 RX, UART mode and Mac VCP support. [FTDI](https://ftdichip.com/products/ft232hl/) specifies high-speed USB and UART up to12MBaud. Those ratings do not establish the current Mac's driver behaviour. Do not follow unrelated MPSSE/Blinka driver changes to use ordinary UART. Only signal TX/RX/common GND join the separately powered boards.

Retail references: [Debug Probe CE09592](https://core-electronics.com.au/raspberry-pi-debug-probe.html), [FT232H ADA2264](https://core-electronics.com.au/adafruit-ft232h-breakout-general-purpose-usb-to-gpio-spi-i2c.html). Probe search results show supplier lead time while earlier page views showed stock: confirm checkout dispatch before choosing it for the deadline.

## Ethernet preserves more firmware, but software determines timing

[WIZnet's board](https://docs.wiznet.io/Product/Chip/Ethernet/W5500/w5500-evb-pico) integrates RP2040, W5500 and RJ45. USB remains the phone connection; Ethernet carries Mac commands/receipts. GPIO16–21 serve Ethernet. Its stated VSYS range4.3–5.5V differs from the original Pico's wide-range regulator; check the complete powered phone/hub load.

Pinned Arduino-Pico4.4.4 [network documentation](https://github.com/earlephilhower/arduino-pico/blob/4.4.4/docs/ethernet.rst) defaults to20ms polling and4MHz SPI, warns about polling too aggressively, and offers IRQ operation. Inspected `Wiznet5500::sendFrame` masks its Ethernet GPIO interrupt and spins for TX space and SENDOK/TIMEOUT; its MACRAW mode uses lwIP rather than W5500's hardware TCP/UDP sockets. The advertised8 sockets/32KB alone therefore do not describe that implementation.

Nor does choosing hardware UDP automatically fix it: [WIZnet socket.c](https://github.com/Wiznet/ioLibrary_Driver/blob/master/Ethernet/socket.c) still has send completion waits. A bounded register-level state machine or audited stack is required: cap SPI/RX work, return while TX/ARP is pending, retain receipts or disarm on capacity failure, and keep touch deadlines independent. Engineering estimate1–2 days plus bench, not a measured duration.

[CE08654](https://core-electronics.com.au/wiznet-w5500-evb-pico-with-rp2040.html) is the specific RP2040/W5500 choice. Generic “Pico2 Ethernet” listings include W5100S and W6100; they are not interchangeable. The4.4.4 board list has W5500/W5100S variants, not W6100. A current Pico + SPI module preserves the exact board but adds wiring compared with this inexpensive integrated board.

For video and Ethernet control together: Mac → CHU810 → USB-A NIC → switch; XR2 → powered Lightning USB branching → compatible USB Ethernet → switch; MCU RJ45 → switch and MCU USB → XR2 hub. Allow a switch if none exists. CHU810 cannot also be phone-owned. See [wired parts](XR2-WIRED-PARTS-20261105.md); adapter compatibility, broadcaster and frame freshness remain untested.

## Genuine dual-native-USB P4 is different from an S3

[Espressif v1.5.2](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32p4/esp32-p4-function-ev-board/user_guide.html) exposes Serial/JTAG, full-speed OTG and high-speed OTG device connectors; its high-speed Type-A and Type-C share one controller. The [schematic](https://dl.espressif.com/dl/schematics/esp32-p4-function-ev-board-schematics_v1.52.pdf), sheet6, visually shows three separate USB VBUS nets feeding ideal-diode circuits into board power. This supports simultaneous Mac/device-host topology; physical power behaviour is not measured here.

The [P4X guide](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32p4/esp32-p4x-function-ev-board/user_guide.html) retains these interfaces and specifies chip revision3.1+. Its separate reference design has not been inspected; do not transfer the older schematic's power conclusion blindly. [MLAB](https://www.mlab.com.au/products/espressif-esp32-p4x-function-ev-board) lists A$124.60 with conflicting sold-out/in-stock text; no guaranteed delivery. Old v1.4 substitutes USB-UART. Waveshare P4-NANO's USB-C uses CH343 ([manufacturer FAQ](https://docs.waveshare.com/ESP32-P4-NANO/FAQ)); Olimex's €16 board exposes only one USB-C connector in its [feature list](https://www.olimex.com/Products/IoT/ESP32-P4/ESP32-P4-DevKit/open-source-hardware). Neither name proves the needed two sockets.

[Native Serial/JTAG](https://docs.espressif.com/projects/esp-idf/en/stable/esp32p4/api-guides/usb-serial-jtag-console.html) avoids a UART chip, but its console path may wait50ms when the host stops reading. Use bounded binary-driver I/O, separate logs and explicit overflow/disconnect handling. The phone backend and completion receipts still require a port. P4's camera/H264 peripherals do not supply access to the iPhone screen.

## Other routes reviewed

- **Teensy:** [PJRC](https://www.pjrc.com/store/teensy41.html) documents native Ethernet and separate host/device USB. Its [stock touchscreen](https://github.com/PaulStoffregen/cores/blob/master/teensy4/usb_touch.c) sends one contact per packet with different contact/coordinate handling; preserve our19B whole-state report through a custom backend instead. [QNEthernet](https://github.com/ssilverman/QNEthernet) disallows concurrent calls; IP-based `connectNoWait` avoids connect waiting, hostname lookup can still block. Inspected `write` returns partial counts but calls `Ethernet.loop`; audit RX work too, rather than calling it timing-safe. [Board and kit prices](https://core-electronics.com.au/teensy-4-1.html).
- **PIO USB:** [dual-device example](https://github.com/sekigon-gonnoc/Pico-PIO-USB/tree/main/examples/usb_device) enables native USB stdio while core1 runs PIO HID. Real capability, but no ready cable/power/backend solution established for this rig. A host-labelled USB-A socket is not automatically device-safe.
- **STM32H7:** ST ships [DualCore_Standalone](https://github.com/STMicroelectronics/STM32CubeH7/tree/master/Projects/STM32H743I-EVAL/Applications/USB_Device/DualCore_Standalone) CDC+HID on separate controllers. TinyUSB multi-instance limits do not rule out this vendor stack. Many inexpensive boards expose one target USB plus ST-Link, not two target interfaces.
- **Linux:** [official gadget support](https://www.raspberrypi.com/news/usb-gadget-mode-in-raspberry-pi-os-ssh-over-usb/) includes Pi4/5 and Zero2W. Pi4/5 Ethernet is useful; Zero2W's one OTG port cannot simultaneously host a USB NIC and be the phone gadget. [Linux f_hid](https://github.com/torvalds/linux/blob/v6.12/drivers/usb/gadget/function/f_hid.c) write acceptance is not an application-visible USB completion receipt. Separate adequate power and VBUS isolation remain design work.
- **Wi-Fi/S3:** native USB phone + Wi-Fi commands is plausible and independent of wired video. Neither radio contention nor iPhone output is established for a replacement. S3 Serial/JTAG and OTG share its internal PHY; two board connectors commonly mean an external UART chip plus native OTG, unlike P4. Existing Arduino-ESP32 HID waits/callback ownership require a nonblocking binding.

## Recommendation and bounded next action

For the November20 milestone, **preserve the successful Pico USB backend and test an independent bridge first**. Debug Probe is the most documented inexpensive package; FT232H is a credible alternative if local availability wins. This is a recommendation about lowest migration risk, not evidence that either beats the failed route yet. Keep integrated W5500-Pico as the inexpensive wired-network alternative; do not buy a more expensive MCU merely for CPU speed. P4/P4X is the strongest reviewed way to remove the serial bridge entirely, but currently costs a new USB port/revalidation and revision-sensitive procurement.

Proposed next box, requiring operator acceptance before rig time/spend: one documented bridge, ≤A$35 parts before delivery; ≤1h bounded disarmed burst/full-duplex/host-stall comparison, then separately bounded ≤1h loaded phone replay if link passes. If bytes/CRC and receipt continuity pass, integrate the existing queue and check fresh wired video concurrently. If loss follows the new bridge, isolate CHU810/host topology before blaming another MCU; if scheduling fails with a clean link, fix the executor budget. If the operator prefers replacing the board, scope W5500 bounded I/O first or P4 native USB port separately. Do not spend the remaining fortnight validating every platform.

Source copies: laptop evidence `HARDWARE-OPTIONS-20261106/INDEX.md` under the SCENE-ROUTINE-20261102 hardware-adapter folder. USB and network capability are source findings; reliability and landed outcomes require the bounded tests above.
