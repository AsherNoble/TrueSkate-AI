# Existing Raspberry Pi → Pico bench

Purpose: compare a native GPIO UART with the failed ESP/CH340 receipt path while
keeping the successful Pico USB phone backend. This is preparation, not evidence
that the operator's unverified Pi is a3B+ or that2Mbaud works on it.

## Read-only first step

`scripts/ops/pico_pi_preflight.py` is stdlib-only and can run before installing the
project. Copy it to the Pi or send it through an existing SSH connection:

```sh
ssh <pi-host> 'python3 -' < scripts/ops/pico_pi_preflight.py
```

It reads model, serial-node names, selected UART boot settings, serial-console
ownership, relevant service state and pin mux where tools exist. It never opens a
serial port, installs packages, edits boot settings or enables/disables services.
It excludes hostnames, IP/MAC addresses and board serial numbers. Config lines
alone do not establish active settings: sections, included files and pin mux matter.
Running on the laptop intentionally reports that no Pi hardware was identified.

Keep any existing SD installation. Do not format/reimage it or reset networking
just to obtain this inventory. Confirm power/boot/SSH before changing anything.

## Wiring, after model and UART selection are checked

For a confirmed standard40-pin Pi3B+ header, the intended UART connection is:

| Pi signal | Pico signal |
|---|---|
| GPIO14/TX, physical8 | GP1/RX, physical2 |
| GPIO15/RX, physical10 | GP0/TX, physical1 |
| GND, physical6 | GND, physical3 |

Use3.3V logic and separate verified power. No5V/3V3 power-pin jumper. Power both
boards down before changing wires. Remove WROVER's UART signal wires before
connecting Pi signals; two TX outputs must not drive the Pico RX wire together.
Physical orientation/labels must be checked on the actual boards first.

Pi3 normally assigns PL011 to Bluetooth and exposes miniUART on the header.
Select PL011 and release serial-console ownership deliberately; do not assume
`/dev/serial0` means the desired hardware. [Official UART configuration](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts)
describes the relevant overlays and console setting. Choose changes after the
inventory, preserve originals, and account for the required reboot. No changes
are performed by the preflight.

## Bounded qualification order

1. Keep Pico USB attached to the rig Mac, not the phone. Run the existing disarmed
   HELLO/PING byte-integrity probe on Pi UART at the declared baud. Check complete
   response identities/CRC and exact byte counts. Preserve any failure.
2. Check local host timer behavior and clock interval using the normal handshake;
   Linux/SSH timing must be measured, not assumed to match Mac GUI behavior.
3. Only after those pass, run the existing explicit all-UP0.3s then≤3s neutral
   bench on Pi with normal UART receipts. Keep10ms clock/500us action limits;
   verify exact matched submissions/completions and only explicit cancellation.
4. A Pi-local pass qualifies that UART route only. Mac→network→Pi forwarding adds
   buffering and a clock/handoff contract, and needs its own bounded comparison.
5. Phone output, video coexistence and actual trick outcomes come later. Restore
   the known saved firmware and release the rig reservation after target tests.

Reuse `bench_pico_disarmed_link.py` and `bench_pico_stream.py`; do not create a
second protocol or a special driver that bypasses HostSession/receipt validation.
Their dependencies/project source and Python3.11+ environment must be staged on
the Pi first; preflight has none of those project dependencies. Use the existing profile's one-credit and reserved
CANCEL bounds. Raw receipts need~84.7KB/s at the declared maximum;115200 is not a
substitute for qualifying2Mbaud. GPIO/native Linux UART can still lose data under
load. Collector stays OFF and all target tests require the rig reservation.

## Debug access and network/video limits

A Pi3B+ can also use GPIO with OpenOCD for Pico SWD recovery/debugging; actual Pico
SWD pads/header and additional wires must be checked first. UART and SWD are
separate interfaces. Do not guess connector orientation or leave a debugger
halting an executor during a timing run. [OpenOCD native Pi configuration](https://github.com/openocd-org/openocd/blob/master/tcl/interface/raspberrypi-native.cfg).

Pi3B+ USB is host-only and its microUSB connector is power. It cannot provide the
USB network-gadget route available on an appropriate Compute Module carrier.
Its Ethernet port does not add a NIC to the Mac: a fully wired Mac path still
needs Mac Ethernet access/LAN equipment. Maintenance SSH over existing networking
does not imply Wi-Fi phone video. Video still needs a compatible phone Ethernet
NIC/hub and usable screen feed; the Pi does not automatically capture the phone.

Reference: [owned hardware review](../research/experiments/XERXES-UTILITY-20261106.md).
