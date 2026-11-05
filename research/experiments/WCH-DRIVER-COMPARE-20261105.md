# WCH-DRIVER-COMPARE-20261105

Question: does WCH's vendor driver fix the measured CH340→Mac return-path corruption?
Result: no in this reproducer; confirmed WCH binding still loses data at2M/1M, while the115200 control is exact.
Decision: stop treating vendor-driver installation as the fix; qualify an independent USB-UART path before phone use.
Next: bypass the CH340 path for the same checked burst test; exact batched receipts are the no-purchase slower-link alternative.
Link: serial receipts → trustworthy Model2 history; Pico delivery and gesture/model parameters unchanged.

Explore. User explicitly authorized the comparison and proceeding without repeated
confirmation. User then approved WCH locally after SSH UI authorization failed.
No phone downs, service restart, reboot, collection, training or purchase.

## Install and actual binding

Official2.1 package from [WCH's repository](https://github.com/WCHSoftGroup/ch34xser_macos):
installer signature/notarization and target Intel app signature verified. Only the
DriverKit app was installed; legacy scripts/kext payloads were not executed.
The rig is Intel macOS14.8.5. No security protections or developer mode changed.

Initial SSH Apple Events failed(-1743), and Accessibility was false from SSH and
`gui_run`. The user clicked Install locally, possibly several times. Inventory
showed one enabled/active vendor extension, not four active copies. The currently
attached device initially remained owned by AppleUSBCHCOM despite activation.

A small public IOKit helper selected exactly one VID1a86/PID7523 device, opened
its device interface and called USBDeviceReEnumerate. The first call before open
returned not-open; the corrected call succeeded. Only that WROVER re-enumerated,
not the hub or phones. New BSD port and IORegistry confirmed actual ownership by
`cn.wch.CH34xVCPDriver`; application success alone was not accepted as evidence.

## Same-binary comparison

Reused the exact retained local-transmit images from PICO-BOUNDARY-COUNTS-20261105.
Same1973B payload,53B challenge plus eight240B bursts, same passive UART0 TX
readback and checked/paced post-test export. Host probe changes were limited to
port discovery and separate evidence output names. No Pico reflash or UART2
transmission toward Pico during these local diagnostic images.

| Nominal baud | Source/TX readback | Apple: Mac bytes | WCH: Mac bytes |
|---|---:|---:|---:|
|2,000,000|1973|1129|1119|
|1,000,000|1973|1829|1743|
|115,200|1973|1973 exact|1973 exact|

Source/readback CRC32C remains dbbf6ac8 in every checked case. These small traces
show both drivers fail the required high-rate integrity check; they are not a
statistical ranking of which driver is worse.115200 control is useful but does
not establish sustained link reliability or carry the current80KB/s receipt load.

## Result and recommendation

The vendor driver does not solve this reproducer. Keep the fault localized to the
CH340/hub/USB-host return path; do not blame Pico response encoding or assert a
specific chip/driver defect without further isolation. The earlier matched
Pico→ESP capture contains33 complete CRC-valid responses.

Next recommendation: run the same payload over an independent USB-UART route,
preferably bypassing the CH340 entirely. A different host/hub comparison could
further separate those shared factors. Avoid more Pico/gesture tuning.115200
would need bounded exact batching of execution receipts, not silent omission.

Normal UART bridge image restored and verified after tests. WCH remains active;
re-discover its serial device name before future runs. Pico stays unarmed on Mac.
The WROVER is in UART bridge mode; using the old BLE player first requires the
saved BLE firmware. Full original board readbacks remain preserved. No healthy
WDA service was restarted for this work. A final read-only check found8100
unreachable and8103 resetting the HTTP connection; no immediate pre-comparison
endpoint baseline was taken, so timing/cause is unknown. No recovery attempted.

Evidence: rig `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/driver-comparison/`.
`INDEX.md` maps the installer, activation inventory, re-enumeration helper, exact
probes, raw captures, upload/restore logs and `DRIVER_AB_SUMMARY.json`. Apple
baseline sources/raw captures remain in adjacent `boundary/`. Bulk stays out of Git.
