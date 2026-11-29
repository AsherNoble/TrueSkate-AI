# UART overflow-check interrupt exclusion

Question: which foreground operation stopped servicing the Mac diagnostic watchdog?
Result: checked post-reset scratch2=0x54530005: last progress marker was Serial1.overflow; installed core exposes a same-core FIFO-mutex/level-interrupt starvation window there.
Decision: guard only UART0 IRQ around overflow(), preserving its incoming enabled state and every overflow fault; compare before broader architecture changes.
Next: keep the IRQ fix; measure deadline-aware foreground work before live integration. Independent receipt bridge still required.
Link: Model2 → UART receive → scheduled executor → truthful executed-action history. This targets hangs, not label quality or video.

## Physical localization

The Mac-only watchdog snapshot first confirmed reason1, scratch4=0x6ab73121 and watchdog_enable_caused_reboot=true ([USB diagnosis](PICO-USB-CONCURRENCY-20261106.md)). No reset cause was inferred from disconnect alone.

A single retained MMIO progress write before/after foreground operations now uses watchdog scratch2; first setup snapshots it BEFORE any new marker. Installed core/libraries/bundled watchdog source has no conflicting watchdog scratch2 use; SDK uses4..7, ROM BOOTSEL uses0..1. This profile remains single-core and normal UART build compiles progress writes away.

Unchanged instrumented candidate:0.3s passed85 submitted/completed pairs. One3s trial stopped Late (fault4); the next disconnected and rebooted. The CRC-checked first-boot snapshot reported reason1/scratch4=0x6ab73121/enable-caused1/scratch2=0x54530005. Stage5 is **Overflow**, with no following OverflowDone. Saved image was then restored/verified/rebooted. Source/binary/complete receipts are in hardware-adapter/packet-progress-capture-20261106 in rig evidence.

This is the last recorded foreground operation, not an instruction pointer. An interrupt could stall after the marker. However, source inspection gives a specific mechanism at the same operation, rather than a generic USB or CPU guess.

## Installed Arduino-Pico4.4.4 mechanism

SerialUART::overflow calls _pumpFIFO, then takes _fifoMutex to read/clear _overflow. _pumpFIFO disables/restores its UART IRQ around the mutex, but overflow's SECOND critical section does not.

UART _handleIRQ(true) uses mutex_try_enter. If the mutex is unavailable it returns immediately, before reading data or clearing UART interrupt sources. The comment assumes the owner runs on another core. In this sketch overflow can hold it on the SAME core with the UART IRQ enabled. A pending level interrupt can then repeatedly run the handler, which cannot progress or let the interrupted owner release its mutex. The diagnostic watchdog eventually reboots.

Candidate uart_overflowed disables ONLY UART0_IRQ, calls the existing overflow method, then restores its previous IRQ enable state. USB/global interrupts remain available. It uses the same exclusion pattern already used by core _pumpFIFO, and retains overflow admission/fault handling. No buffer, pacing, report bytes, timestamp, source-age,500us lateness or10ms clock bound changes.

Tests inject IRQ arrival during the modeled overflow mutex window: the unprotected negative control records starvation; the guarded sketch does not. Already-disabled UART IRQ state stays disabled. These tests establish wrapper exclusion, not hardware race frequency. Existing FIFO overflow still cancels an armed executor.

## Focused comparison

With only UART overflow exclusion added to the instrumented candidate:

-0.3s passed85 submission/completion pairs.
-First3s passed1,275 submissions and1,275 completions,59 planACKs/60 reserveACKs, then explicit cancellation; clock width3790us.
-Second3s failed with checked Late, remained responsive, and had no watchdog reset. Final device fault time10,726,521us; host subsequently rejected an unexpected command reply. Do not count that run as a pass.
-Both checked exports retained original boot reason1/scratch4=0/enable-caused=false. Saved image restored/verified/rebooted; rig lock released.

This supports the localized FIFO/IRQ mechanism and is the first full3s Mac diagnostic pass. One pass plus one Late failure is not sustained qualification or proof every historical hang had that cause. The guard addresses a real driver exclusion gap; high-rate return loss and remaining timing are independent.

223 Pico/execution-trace tests pass after the fix. Normal build88,864B flash/30,176B globals; diagnostic90,632B/31,256B. Evidence: hardware-adapter/packet-uart-overflow-guard-20261106, including exact installed driver source, source/binaries, checked reset/timing frames, all receipt failures and final restore logs.

## Scope

This mechanism exists in normal UART receive code too; its observed manifestation was on Mac-only native CDC diagnostics. The exact historical hangs cannot all be attributed retroactively. A comparison that merely stops Late before a hang is not sustained qualification, and fixing this window does not solve the independent CH340 high-rate return loss or separate video coexistence.

Primary source: installed cores/rp2040/SerialUART.cpp for version4.4.4, retained in evidence. [Upstream source path](https://github.com/earlephilhower/arduino-pico/blob/4.4.4/cores/rp2040/SerialUART.cpp); [RP2040 UART register definitions](https://raw.githubusercontent.com/raspberrypi/pico-sdk/master/src/rp2040/hardware_regs/include/hardware/regs/uart.h). Source version is pinned; no claim about newer releases.

## Read-only follow-up: where to probe the remaining Late

SSH inventory still sees native Pico CDC and WROVER, no busy lock/active reservation; no port was opened or device/service changed. Retained final guarded failure gives:

- Fault-cycle loop begins10,725,925us; longest feed span ends10,726,506us after253us.
- Device Late event is10,726,521us,15us after that feed span ends. Longest service span ends10,726,742us after222us.
- CDC flush ends10,726,794us after26us: it starts10,726,768us,247us AFTER the fault. That flush cannot cause the earlier fault in this loop; earlier flushes/USB interrupts are not excluded.
- Last prior completed report is10,722,194us. Host's unexpected-command-reply error follows the device Late event; it is not evidence that the host reply error initiated the device fault.

Next probe should separate UART receive/per-packet admission and executor-service gaps, with timing still including IRQ effects. This can use retained/offline traces and Mac-only all-UP work without connecting Pico to a phone. Exact queued action timestamp/individual substage cost was not retained here, so do not infer the precise lateness amount from timestamp modulo alone. Phone outcome and video coexistence still require later physical setup.


## Upstream source follow-up

Read-only review of Arduino-Pico master pinned at ca7b727df0e1b4266d6e09f93800ac839c2f4052 still finds overflow's separate FIFO-mutex window and IRQ early-return-before-clear pattern. The newer outer CoreMutex(_mutex) does not hold a blanket interrupt mask in the non-FreeRTOS implementation; it is not exclusion against the UART handler's separate FIFO mutex. A newer lockless RX queue alone does not establish that this window is fixed. No newer SDK binary was built/flashed or physically reproduced. Keep4.4.4 plus the focused wrapper; do not assume a core upgrade is the remedy. No exact upstream issue/fix release was established or external message sent.

[Pinned UART source](https://github.com/earlephilhower/arduino-pico/blob/ca7b727df0e1b4266d6e09f93800ac839c2f4052/cores/rp2040/SerialUART.cpp), [CoreMutex implementation](https://github.com/earlephilhower/arduino-pico/blob/ca7b727df0e1b4266d6e09f93800ac839c2f4052/cores/rp2040/CoreMutex.cpp). Exact public sources/commit metadata retained in laptop PICO-UART-UPSTREAM-20261106/INDEX.md evidence.
