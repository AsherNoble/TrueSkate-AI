# WCH-DRIVER-COMPARE-20261105

Question: does WCH's vendor driver fix the measured CH340→Mac return-path corruption?
Result: official2.1 Intel DriverKit app installed/opened; activation blocked by remote UI permissions. No vendor-driver measurements obtained.
Decision: do not call app installation a driver comparison; AppleUSBCHCOM remains the active serial path.
Next: local Install/Allow or legitimate existing Accessibility authorization, then verify WCH binding and replay the same1973B payload/readback test.
Link: serial receipts → trustworthy Model2 history; Pico delivery and gesture/model parameters unchanged.

Explore. User asked to compare now, explicitly authorized proceeding without
re-confirmation, then requested SSH-only execution. Preparation and installation
completed through SSH. The remaining block is OS UI authorization, not missing
user task permission. Rig reservation released after recording the state.

## Prepared and verified

- Official package downloaded from [WCH's repository](https://github.com/WCHSoftGroup/ch34xser_macos).
 Installer signature and Apple notarization pass. Version2.1 supports the rig's
 Intel macOS14.8.5; target x86_64 app signature verified before installation.
- Only `/Applications/CH34xVCPDriver.app` was copied/opened. No existing app was
 overwritten; no legacy installer scripts/kext payloads executed. No sudo/admin
 password was collected, no SIP/developer mode or security database changes.
- Fresh WCH system-extension and serial-port inventory: no WCH extension active;
 Apple USB serial device remains. No WROVER/Pico flash, reboot, service restart,
 collection, phone down, training or purchase in this work block.

## Actual blocker

SSH Apple Events to System Events failed with authorization error-1743. Direct
`AXIsProcessTrusted()` returned false from both SSH and the existing `gui_run`
desktop launcher. Opening the vendor app through Launch Services succeeded, but
these contexts cannot press its Install button. `systemextensionsctl` exposes
list/developer/reset/uninstall, not a supported headless activation command.
Vendor instructions document app Install followed by OS authorization.

The signed app remains open and ready. A local user can click Install and approve
WCH/Nanjing Qinheng under System Settings→Privacy & Security if prompted. Any
restart request remains a separate rig decision; healthy WDA must not be casually
restarted. No security bypass attempted and no successful driver change claimed.

## Exact comparison waiting to run

Use the retained local-transmit diagnostic from PICO-BOUNDARY-COUNTS-20261105:
1973 source bytes,53B challenge plus eight240B bursts, passive UART0 TX readback,
checked snapshots. Verify WCH actually owns the CH340 port before measuring; an
installed/approved extension alone does not prove device binding. Re-discover the
port because the vendor device name can differ. Keep the Pico off the phone.

Apple-driver baseline: TX readback1973 in all checked cases; Mac1129 at2M,
1829 at1M,1973 exact at115200. Do not compare different data or change wire timing
while switching drivers. If WCH fixes it, qualify sustained receipt load; otherwise
try an independent USB-UART route rather than changing Pico gestures.

Evidence: rig `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/driver-comparison/`.
`INDEX.md` maps installer, GUI-permission checks and activation inventory; baseline
sources/raw captures remain in adjacent `boundary/`. Bulk installer stays out of Git.
