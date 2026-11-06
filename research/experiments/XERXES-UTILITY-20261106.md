# Owned Xerxes carrier and full Raspberry Pi utility

Question: can the operator's existing Xerxes and full Raspberry Pi unblock command transport or wired video?
Result: Xerxes is a Compute Module carrier, not a HAT for a full Pi; operator likely has no module. Separately owned full Pi (possibly3B+, unconfirmed) offers native GPIO UART and GPIO SWD.
Decision: identify/use existing full Pi for an independent UART bench before buying a compute module; keep Pico as phone executor. No setup, flashing, purchase or rig changes performed.
Next: confirm Pi model, available boot storage/power and SSH; propose a bounded UART integrity/clock test, with GPIO SWD if accessible. If it passes, consider network forwarding; otherwise use an independent USB-UART bridge.
Link: Model2 → command/receipt transport → Pico timed USB → phone. Video transport remains a separate link.

## What is owned versus what is required

Operator owns linked Xerxes carrier, thinks no compute module is supplied/fitted, and separately owns a full Raspberry Pi thought to be3B+. No physical revision, module, Pi model, OS or reachable host was verified. Marketing module pictures and schematic module symbols do not establish an installed CPU.

Xerxes supports CM4/CM5-family modules through board-to-board connectors. A CM4/CM5 contains CPU and RAM, with optional storage/wireless. An ordinary Pi3B+ does not attach to this carrier as a HAT. The current store options select PoE/heatsink, not module CPU/RAM/storage. Treat the carrier as incomplete pending physical confirmation; do not buy a module solely for a command bridge.

## Published Xerxes wiring

[Manufacturer repository](https://github.com/rapidanalysis/xerxes/tree/43abf5730d092358bc6d10e9faa7233818b5412e), pinned43abf5730d092358bc6d10e9faa7233818b5412e, calls the design Rev2. S-expression inspection of its actual schematic confirms:

- J2 is USB-C USB2 data/power, with USB2_P/N reaching the module connector.
- GPIO15/UART0_RX and GPIO14/UART0_TX reach three-pin J8: schematic pins1RX,2GND,3TX.
- RJ45 Ethernet and M.2 expansion are present. Accessible debug UART is not automatically SWD/JTAG.

[Shop](https://store.rapidanalysis.com/product/xerxes/) says separate microUSB data/USBC power, while [hardware docs](https://rapidanalysis.github.io/xerxes-pi-hardware-setup.html) and Rev2 source use USB-C OTG/data/power. Physical revision/connector orientation and power provisioning MUST be checked before wiring. These pin facts are not instructions for an unidentified unit.

With a working module, a plausible role is network→native UART→Pico. It avoids ESP/CH340 and retains the existing phone HID implementation, but adds Linux/network buffering that must pass the same integrity and clock checks. USB Ethernet gadget to Mac could preserve the Mac's one spare USB-C through its hub, while Xerxes RJ45 routes phone network video. This is an engineering proposal, not demonstrated routing/power/video performance.

[Raspberry Pi OS gadget documentation](https://www.raspberrypi.com/news/usb-gadget-mode-in-raspberry-pi-os-ssh-over-usb/) supports macOS CDC-ECM networking, CM5 and manually configured CM4. Custom carrier wiring/power still needs checking; Radxa software support cannot be inferred from Raspberry Pi OS. One OTG port in gadget mode cannot also host USB peripherals. Normal Linux HID gadget is possible ([kernel docs](https://docs.kernel.org/usb/gadget_hid.html)), but replacing Pico requires descriptor, timing, power and completion-receipt work already identified in HARDWARE-OPTIONS-20261106. Defer that migration.

## Existing full Pi: more immediate independent test

If it is3B+, [official specs](https://www.raspberrypi.com/products/raspberry-pi-3-model-b-plus/) give40-pin GPIO, fourUSB2 host ports, Ethernet (~300Mbps ceiling), microSD and5V/2.5A power. Its ports cannot act as a USB gadget; its microUSB connector is power. Do not promise MacUSB→Pi network or PiUSB→phone HID with this board ([official OTG note](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009276-WP-1-Using%20OTG%20mode%20on%20Raspberry%20Pi%20SBCs)).

The useful route is Mac/network→Pi→GPIO UART→Pico→USB/Lightning→XR2. First test UART locally on Pi; SSH can manage it without carrying phone video. No Mac Ethernet dongle is needed for that local integrity test if Pi is reachable over existing networking. An entirely wired final Mac link still needs Mac NIC/LAN access; Pi's RJ45 does not add Ethernet to Mac by itself.

Use the PL011 UART, not an assumed default miniUART. [Official UART configuration](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts) covers moving Bluetooth off PL011 and disabling serial-console ownership.2Mbaud forwarding, receipts, buffering, host stalls, clock bounds and actual latency remain to test. A network bridge is not a scheduling fix; Pico still owns report timing.

Full Pi GPIO can also drive Pico SWD with OpenOCD. [OpenOCD adapter guide](https://openocd.sourceforge.io/doc/html/Debug-Adapter-Configuration.html) and [native Pi configuration](https://github.com/openocd-org/openocd/blob/master/tcl/interface/raspberrypi-native.cfg) support BCM GPIO SWD. This could provide remote firmware recovery/debugging without another probe, but requires actual Pico SWD-pad/header access and wiring. No always-running debugger or timing claim implied.

Neither board automatically obtains phone screen video. Phone Ethernet NIC/hub and a working MJPEG/AirPlay/broadcaster feed are still required. Pi can potentially relay/record compressed video; latency/frame continuity must be measured. Keep Model2 inference on the working Mac until hardware-specific benchmarking justifies a move. For two phones retain one Pico per phone; only one readily exposed Xerxes UART was verified, and dual-phone forwarding is not a ready feature.

Evidence: laptop /Users/ashernoble/TrueSkate-evidence/XERXES-UTILITY-20261106/INDEX.md retains unmodified pinned953KB schematic and upstream tree outside Git. No screenshots, device identifiers or bulk captures committed.


## Prepared while operator is away

[Pi bench runbook](../../docs/PI_PICO_BENCH.md) and stdlib-only scripts/ops/pico_pi_preflight.py are ready. Inventory reads model, UART node/config/console/service/pin-mux state without opening ports or changing settings; Mac execution correctly identifies no Pi, and a synthetic Pi inventory verifies private cmdline/config fields are excluded. Native Pi behavior/wiring/2Mbaud remain untested. Project bench dependencies require Python3.11+; no SD formatting, OS upgrade or daemon install authorized by this preparation. Existing protocol/bench scripts are reused after model/UART selection rather than creating a second transport protocol.


## Two collection phones, one Model2 test phone

Operator clarification: TWO phones are required for DATA COLLECTION. Model2 live testing needs only ONE phone. The earlier dual-inference interpretation was the agent's mistake. Target one shared existing Pi for command/receipt forwarding, one Pico per collection phone, and Mac collection orchestration/recording retrieval. Model2 inference stays on Mac for its single-phone test. A second full Pi is outside budget. This is an architecture recommendation, not a demonstrated dual-collection pass. Preserve the Pico USB recipe/local timing and exact gesture/receipt records for both phones.

Pi3B+ has fourUSB2 host ports, but its SoC has one full PL011 and one miniUART; the primary header TX/RX pair selects one. It does not offer two equivalent independent full UART header channels. [Official UART documentation](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts) and [board specifications](https://www.raspberrypi.com/products/raspberry-pi-3-model-b-plus/). Proposed first channel: header PL011→Pico1. Proposed second: Pi USB→independent3.3V UART bridge→Pico2. Existing WROVER/CH340 can be tested on Linux first; its observed Mac loss does not prove Linux failure or success. A small USB-UART adapter/bridge Pico is an alternative, still needing the same integrity/load tests. No miniUART/software-serial reliability claim at2Mbaud.

Two maximum-rate declared receipt streams total about169.4KB/s before network overhead. One Pi plausibly has enough aggregate transport capacity, but per-link integrity, Linux scheduling, bounded network forwarding, independent stop handling and simultaneous load remain to measure. Keep phone HID scheduling on each Pico. No dual Model2 inference benchmark is required. Qualify two concurrent collection command/receipt streams and both recording paths instead. Known collection gestures can be scheduled ahead; the present source lease/watchdog/receipt obligations still apply and cannot simply be removed for offline collection.

Collection needs faithful recorded frames with defensible gesture/video alignment; two low-latency live screen feeds are not a requirement. Prioritize on-phone native recording with subsequent file retrieval, verifying Pico coexistence, bounded recorder operation, frame count, timestamps and calibration independently on both phones. Do not promise that this path is already qualified. Keep the operator's wired-video preference: Ethernet may still provide recorder control/file transfer without AirPlay/MJPEG or Pi video decoding. Entirely wired networking would use two compatible phone NICs/host arrangements, one shared Mac NIC through CHU810, and sufficient LAN ports. Confirm the recording/control path before duplicating phone video adapters. Low-latency coexisting live video remains a separate SINGLE-phone Model2 requirement.

Recommendation: tomorrow test owned Pi PL011 first, then existing WROVER via Pi USB. If both pass, a second phone-side Pico may be the only additional control board needed. Otherwise procure one independently qualified bridge; do not assume another expensive SBC or a replacement ESP family is required. Phone/recording networking parts are additional to this control-board count if the chosen recording/control path requires them.
