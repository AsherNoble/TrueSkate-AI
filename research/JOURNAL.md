# Recent research and engineering journal

One entry per result, newest first: **Ran**, **Result**, **Decision**, at most
six lines. Keep 30 entries and drop the oldest freely; main's history keeps
them. Link a record only when one exists. Current state lives in
[SYSTEM_MAP.md](SYSTEM_MAP.md).


## 2026-11-06 — Offline replanning loop exposes replies and source-clock bounds (PICO-MODEL2-LOOP-20261106)

- **Ran:** actual Runtime/XR-profile synthetic warmup, six overlapping replans, two-finger/spin, rejected-path/watchdog/lift and uncertainty cases; full replies + monotonic revision/source bounds added.287 related checks pass.
- **Result:** admitted future remains separate from actual history; rejection neither rewrites it nor renews lease. Lower-bound source accepted where old point stamp is future/rejected; source-age includes full clock width. No inferred physical clock/latency profile.
- **Decision:** keep isolated glue prerequisites; coordinator/live calibration and independent physical transport still required. No model/checkpoint/device changes. [Record](experiments/PICO-MODEL2-LOOP-20261106.md).

## 2026-11-06 — Receipt indexes remove growing own-history cost (MODEL2-RECEIPT-COST-20261106)

- **Ran:** local arm64/Python3.11 synthetic500Hz6s/30s receipt workload before/after ordered indexes; differential historical/current/uncertainty/ordering tests pass.
- **Result:**30s append3.463→0.079s total; six current-history queries34.974→0.038ms. Historical cutoffs retain original causal scan; no receipt/history semantics relaxed. Not Intel rig/live timing evidence.
- **Decision:** retain indexed current path, finite capacity and sticky invalidation; measure on execution host during integration. No rig/model/holdout changes. [Record](experiments/MODEL2-RECEIPT-COST-20261106.md).

## 2026-11-06 — Pi preflight prepared; SDK upgrade not an established UART fix (PICO-UART-OVERFLOW-20261106)

- **Ran:** stdlib read-only Pi inventory/runbook and synthetic privacy/ownership check; pinned upstream UART/CoreMutex source review. No Pi/rig mutation or SDK upgrade.
- **Result:** preflight opens no ports; actual Pi still unavailable. Newer non-FreeRTOS source retains relevant FIFO IRQ exclusion gap; no newer binary reproduction/fix-release claim. Existing scene CPU optimization already measured, left intact.
- **Decision:** use inventory before Pi wiring; retain tested local UART wrapper/SDK pin. Native UART→network→phone qualification remains staged. [Pi preparation](experiments/XERXES-UTILITY-20261106.md), [UART follow-up](experiments/PICO-UART-OVERFLOW-20261106.md).

## 2026-11-06 — Host adapter now matches immutable receiver time grid (MODEL2-PICO-TIMING-20261106)

- **Ran:** synthetic grid/epoch/source-age audit, shared receiver-exact host mapping and explicit immutable SessionTiming;30,000 plans/360,000 slots checked against compiled C++,255 related tests pass.
- **Result:** fixes spurious2ms slot mismatch and accepted same-session origin drift; source lease now checked separately from first-slot feasibility. Firmware/model/live player unchanged.
- **Decision:** future coordinator must ARM with bound origin and measured ingress/clock calibration; no silent retiming or prefix trimming. Offline integration fixes, not physical latency evidence. [Record](experiments/MODEL2-PICO-TIMING-20261106.md).

## 2026-11-06 — Keep release receipts after device stop; harden bench verdict (PICO-STOPPED-RECEIPTS-20261106)

- **Ran:** compiled Runtime Late→pending STATUS→release reproduction, terminal host receipt-drain fix, strict bench outcomes and retained-pass revalidation;83 combined checks pass.
- **Result:** exact device Fault4 survives while matching reply/lift evidence drains; no new authority/context. Fault/cancel races and mismatched report IDs cannot pass. Saved84/1274/1272-pair successes still pass stronger checks.
- **Decision:** keep stopped drain and strict outcome check; no rig changes/new hardware tests. Unknown model history stays unknown until fresh session. [Record](experiments/PICO-STOPPED-RECEIPTS-20261106.md).

## 2026-11-06 — Receive guard handles synthetic arrival-phase sweep (PICO-DEADLINE-SERVICE-20261106)

- **Ran:** actual sketch with fake UART/USB clock;40 arrival phases per2ms interval,10us/byte and300/600us delimiter work;23 USB binding tests pass.
- **Result:**80 guarded cases keep the original action on time and consume all189B. Earlier byte-only driver fails some600us cases. This validates scheduling logic under stated synthetic costs, not hardware worst-case time.
- **Decision:** retain guard; no extra physical runs or phone inference claimed. Broader arbitrary-load/IRQ/phone qualification remains open. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — Deadline-aware receive passes matched Mac loads (PICO-DEADLINE-SERVICE-20261106)

- **Ran:**750us receive-work guard around queued actions; matched RAM observer,0.3s and two3s all-UP loads;224 related tests and both builds pass.
- **Result:**3s runs1,274/1,274 and1,272/1,272 submissions/completions,60+60 ACKs each; no Late/reset. Feed still581/593us: scheduling, not faster decode.500us lateness/10ms clock caps unchanged.
- **Decision:** keep candidate; independent bridge/Pi then phone/video qualification next. Saved baseline restored/verified, normal ESP retained, lock released. Two short Mac passes are not phone/worst-case qualification. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — Packet handling crosses queued action deadlines (PICO-DEADLINE-SERVICE-20261106)

- **Ran:** RAM-only packet-stage + pre-fault deadline observer,0.3s/3s Mac-only all-UP loads;223 related tests and both builds pass.
- **Result:** two Late faults567/515us past known queued deadlines;639/815us between executor services. Reserve280us/Replace523us stages overlap due time; no watchdog reset.
- **Decision:** test deadline-aware RX admission, preserving timestamps, CRC/receipt contracts and500us/10ms caps. Saved original restored/verified, ESP retained, lock released. [Record](experiments/PICO-DEADLINE-SERVICE-20261106.md).

## 2026-11-06 — SSH trace review narrows Late before same-loop flush (PICO-UART-OVERFLOW-20261106)

- **Ran:** read-only rig USB/reservation inventory and guarded failure trace/source review; no ports opened, flashing, service changes or phone actions.
- **Result:** Pico/WROVER present, no active lock. Fault-cycle feed ends15us before device Late; CDC flush starts247us afterward. Host reply error follows device fault; exact queued deadline/substages absent.
- **Decision:** investigate receive/admission→executor service gap next on Mac/offline, keeping IRQ effects distinct; same-loop flush is not the initiating operation. No operator reconnection needed. [Trace analysis](experiments/PICO-UART-OVERFLOW-20261106.md).

## 2026-11-06 — Owned Pi offers UART/SWD; Xerxes needs Compute Module (XERXES-UTILITY-20261106)

- **Ran:** manufacturer shop/docs/pinned KiCad wiring and official Pi UART,OTG,OpenOCD review; user reports likely bare Xerxes and full Pi(possibly3B+).
- **Result:** carrier accepts CM4/CM5, not full Pi; exposed UART/USB verified in Rev2 schematic, shop USB description conflicts. Full3B+ can bridge GPIO UART/debug SWD but cannot USB gadget. No physical model/runtime verified.
- **Decision:** confirm/try existing full Pi before buying a module; preserve Pico phone output, qualify UART/clock first. Wired phone video and Mac NIC/LAN still separate. No rig/spend changes. [Record](experiments/XERXES-UTILITY-20261106.md).

## 2026-11-06 — UART overflow IRQ gap localized; first3s pass after guard (PICO-UART-OVERFLOW-20261106)

- **Ran:** retained foreground marker/reset capture, installed4.4.4 UART-source audit, focused UART0 IRQ exclusion around overflow;223 related tests and both builds pass.
- **Result:** watchdog-reset marker stops at overflow; same-core mutex/level-IRQ starvation window in source. Guarded3s passes1,275/1,275; next run clean Late, no reboot. Sustained/phone timing unqualified.
- **Decision:** keep focused guard, preserve Pico; next deadline-aware work measurement, independent bridge/video still open. Saved Pico restored/verified, normal ESP retained, lock released. [Record](experiments/PICO-UART-OVERFLOW-20261106.md).

## 2026-11-06 — Short admission passes; longer diagnostic watchdog-resets (PICO-USB-CONCURRENCY-20261106)

- **Ran:** operator BOOTSEL recovery, saved-image verification, direct-admission/IRQ-guard/CDC-batch comparisons and first-boot reset export;223 related tests/builds pass.
- **Result:**0.3s smoke85–86 report pairs; longer guarded run Late, other runs disconnect. New export proves watchdog-enable-caused reboot after loop stalls; exact blocking call unknown. CDC adds traffic absent on phone.
- **Decision:** retained progress marker next; no faster-board conclusion or phone deployment. Saved Pico restored/verified, normal WROVER bridge retained, reservations released. [Record](experiments/PICO-USB-CONCURRENCY-20261106.md).

## 2026-11-06 — Packet-admission candidate ready; Pico recovery needs BOOTSEL (PICO-PACKET-PROCESSING-20261106)

- **Ran:** matched fast-CRC and exact timestamp-math profiles; finer diagnostic; prepared direct decoded-command admission + diagnostic watchdog,186 tests and both hardware builds pass.
- **Result:** fast CRC reduces fault-cycle feed1.32→0.98ms but Late persists; math variant ineffective/removed. Finer diagnostic stalled USB; softwareBOOTSEL/targeted USB recovery did not restore Pico. New candidate remains unqualified.
- **Decision:** physicalBOOTSEL then saved-image restore before bounded candidate test. No gate weakening or phone downs. ESP normal bridge retained; full-rig lock released. [Record/current state](experiments/PICO-PACKET-PROCESSING-20261106.md).

## 2026-11-06 — Local Late cycles include1.32ms packet handling (PICO-FOREGROUND-TIMING-20261106)

- **Ran:** two GUI/Mac all-UP loads with in-RAM foreground spans; post-disarm CRC-checked maximum/fault-cycle exports.181 targeted checks pass.
- **Result:** both Late cycles contain1.317/1.319ms Runtime.feed and2.476/2.330ms loop; CDC flush37us. Timing includes interrupts; source validates motion CRC three times bitwise.
- **Decision:** test faster bit-identical CRC without dropping checks or changing500us cap. Original Pico verified/restored; ESP unchanged; no operator help or phone downs. [Record](experiments/PICO-FOREGROUND-TIMING-20261106.md).

## 2026-11-06 — Native CDC separates receipt corruption from a local Late fault (PICO-CDC-ISOLATION-20261106)

- **Ran:** Mac-only UART ingress/native CDC receipt image and matched UART control; fixed bench packet pacing and used existing GUI runner;180 tests pass. No phone downs.
- **Result:** requested0.5ms sleep median4.57ms overSSH vs0.66msGUI. GUI CDC smoke15/15 completes; UART smoke corrupts. Longer CDC run stops after22 report pairs with Late; slow GUI clock13.3–13.5ms still fails10ms gate.
- **Decision:** profile local service/decode/USB gaps before choosing hardware; no gate weakening. Original Pico/ESP firmwares verified/restored; reservations released. [Record](experiments/PICO-CDC-ISOLATION-20261106.md).

## 2026-11-06 — Slow-link audit exposes clock/burst limits; software BOOTSEL works (PICO-SLOW-LINK-20261106)

- **Ran:** actual Runtime paced-UART load fixture, isolated exact-compression prototype, disarmed split-baud WROVER/Pico tests, native CDC1200 BOOTSEL readback/verify/reboot;176 checks pass.
- **Result:** raw84,720B/s; declared60Hz compact loads9.1–9.7KB/s, per-report changes do not fit115200. Slow paced replies exact but320/320 miss10ms clock gate; grouped2M replies incomplete, slow grouped handshake failed.
- **Decision:** preserve independent-bridge recommendation; no clock-gate weakening or codec deployment. Software BOOTSEL avoids manual help while Pico USB responds. Original ESP bridge restored, Pico unchanged/disarmed, locks released. [Record](experiments/PICO-SLOW-LINK-20261106.md).

## 2026-11-06 — Broader hardware review separates link replacement from USB backend migration (HARDWARE-OPTIONS-20261106)

- **Ran:** primary-source review of independent USB-UART, W5500/Pico, wireless MCU, P4 dual USB, Teensy, PIO USB, STM32 and Linux gadget routes; inspected P4 schematic and network source. No rig changes.
- **Result:** stock networking can block; probe forwarding can overflow; genuine P4 dual-native-USB exists but needs a new phone backend. No replacement has passed XR2 replay or video coexistence.
- **Decision:** recommend independent bridge while preserving successful Pico output; retain Ethernet-Pico/P4 alternatives, exact SKU/stock and bounded validation unresolved. [Comparison](experiments/HARDWARE-OPTIONS-20261106.md).

## 2026-11-05 — Confirmed WCH binding does not fix high-rate USB return loss (WCH-DRIVER-COMPARE-20261105)

- **Ran:** user approved driver locally; targeted USB re-enumeration bound WCH; same retained1973B transmit/readback diagnostics at2M/1M/115200, no Pico reflash or phone downs.
- **Result:** WCH Mac receives1119/1743/1973B versus Apple1129/1829/1973B; all physical TX readbacks1973B and115200 exact. One vendor extension active. Both high-rate paths fail; no driver-ranking claim.
- **Decision:** independent USB-UART route next, or exact receipt batching for slow serial. Normal bridge restored; WCH remains active; no reboot/services changed. [Record](experiments/WCH-DRIVER-COMPARE-20261105.md).

## 2026-11-05 — Vendor-driver app prepared; OS activation blocks SSH-only comparison (WCH-DRIVER-COMPARE-20261105)

- **Ran:** user-authorized official WCH2.1 package/signature inspection, Intel DriverKit app install/open, SSH and existing GUI-helper authorization checks.
- **Result:** app ready, vendor extension inactive; Apple path remains. Apple Events denied(-1743), Accessibility false from both contexts; no supported headless activation found. No comparison, reboot, service or firmware change claimed.
- **Decision:** local Install/Allow or authorized Accessibility is required; then verify actual WCH binding and replay retained1973B test. Reservation released. [Record](experiments/WCH-DRIVER-COMPARE-20261105.md).

## 2026-11-05 — Byte captures isolate high-rate loss to USB host return path (PICO-BOUNDARY-COUNTS-20261105)

- **Ran:** checked boundary captures, local known-burst generator and passive UART0 TX readback; same1973B payload at2M/1M/115200, no phone downs;151 offline checks pass.
- **Result:**33 CRC-valid Pico responses reach ESP intact. TX readback matches1973B; Mac receives1129B at2M,1829B at1M,1973B exact at115200. Active driver AppleUSBCHCOM; exact chip/driver defect not isolated.
- **Decision:** stop Pico/gesture changes for this fault; compare driver/independent USB-UART route, or implement exact batched receipts for slow serial. Normal bridge restored; live held. [Record](experiments/PICO-BOUNDARY-COUNTS-20261105.md).

## 2026-11-05 — Wired Pico candidates build; return-packet loss blocks playback (PICO-STREAM-ADAPTER-20261105)

- **Ran:**150 offline checks, both target builds, full flash backups, verified uploads and bounded all-UP/disarmed Mac-host probes via operator-wired WROVER; no phone downs.
- **Result:** bidirectional link/ARM works; first neutral run stops on corrupt receipt. Disarmed bursts lose16B reply tails. UART2 threshold120→16 did not fix it; USB-only echo8/8 exact; UART error callbacks report0.
- **Decision:** normal bridge restored, Pico unarmed on Mac, live integration held. Next boundary byte counters/checksums, not gesture/baud tuning. [Record](experiments/PICO-STREAM-ADAPTER-20261105.md).

## 2026-11-05 — Offline Pico queue and truthful execution history pass integration (MODEL2-EXECUTION-CONTRACT-20261105)

- **Ran:** user-approved offline Python/C++ packet→receiver→queue→USB-backend→history prototype and unchanged replay reference; no rig/flash/training/spend.
- **Result:**90 prototype +49 existing checks pass; all1,342 unshifted replay reports match bytes/ID/time,6 presses/6 last-position lifts. Faults invalidate context; stale/late plans cannot trim or rewrite submitted history.
- **Decision:** preserve prototype, leave live player/checkpoints/replay intact. Next physical UART/HID binding with ARM/clock/receipts, then propose a bounded bench. [Record](experiments/MODEL2-EXECUTION-CONTRACT-20261105.md).

## 2026-11-05 — Model2 execution/history audit identifies work independent of Ethernet parts (MODEL2-EXECUTION-CONTRACT-20261105)

- **Ran:** actual player/runner/flow source audit, unchanged Timeline synthetic replacement probe and retained live14/15 timing recalculation; no model or rig actions.
- **Result:** live12 means12 new states after10-prefix; current160ms compensation leaves23.333ms ideal first-state budget versus35.149ms inferencep95 (1214logs). Source identities are overwritten; mutable forecast can disagree with sender-selected history. Not a measured phone failure.
- **Decision:** propose0.5–1 offline day queue/trace/ledger and fault checks before Pico streaming; preserve checkpoints/replay and held lead changes, no spend. [Record](experiments/MODEL2-EXECUTION-CONTRACT-20261105.md).

## 2026-11-05 — Mac-side Ethernet must use rig hub: both USB-C ports occupied (XR2-WIRED-PARTS-20261105)

- **Ran:** operator port-layout clarification and current USB-A UE300 manufacturer/retailer check.
- **Result:** Mac has two USB-C ports: charging and CHU810 upstream. Previous UE300C buy recommendation did not fit. UE300 USB-A can connect via CHU810; listedA$19, stock varies.
- **Decision:** replace Mac-side recommendation with USB-A UE300; preserve charging/hub, update parts/map. Modular subtotalA$67 before shipping; compact dual-USB optionA$38 plus Lightning adapter/shipping. No purchase.

## 2026-11-05 — Existing hub identified: CHU810 belongs to rig; separate phone hub needed (XR2-WIRED-VIDEO-20261105)

- **Ran:** searched current/archived journals and research records; checked exact manufacturer specs and current retailer pages/product data.
- **Result:** HID-USB records Simplecom CHU81010-port48W data hub, upstream reserved for rig, Ethernet cables already owned. Prior spare-hub assumption was wrong. A1277refurb19 + UE300C22 + poweredCH345C29 = A$70 before shipping.
- **Decision:** keep CHU810 on rig; separate phone hub or tested dual-USB Lightning adapter. Operator links resolved: Sharllen integrated Ethernet/USB/HDMI, WASRUYI dual-USB+charge. Simultaneous Pico/Ethernet untested; no purchase. [Parts](experiments/XR2-WIRED-PARTS-20261105.md).

## 2026-11-05 — Retain XR2: wired Ethernet can share a phone hub with Pico, pending parts test (XR2-WIRED-VIDEO-20261105)

- **Ran:** three parallel primary-source threads, read-only rig Ethernet/USB inventory, retained MJPEG payload calculation; no device or purchase actions.
- **Result:** Apple supports Lightning iPhone hubs/selected NICs; full Pico+NIC setup untested. Prior MJPEG used~22.5/6.9Mbps at~28fps. AirPlay can use Ethernet; existing screen apps avoid custom-build-first, but buffering/overlays remain.
- **Decision:** user retains XR2 and has powered hub, no NICs. Choose compatible phone NIC plus Mac NIC, then bounded coexistence/video check. Belkin Lightning Ethernet-only adapter loses Pico; no purchase or new phone. [Record](experiments/XR2-WIRED-VIDEO-20261105.md).

## 2026-11-05 — Pico live-video probe prepared; phone readiness/authentication pending (PICO-LIVE-VIDEO-20261105)

- **Ran:** approved read-only rig preflight and bounded MJPEG logger synthetic socket check; no phone gestures, recordings, flashes or service changes.
- **Result:** XR2 RemotePairing reachable; WDA/MJPEG unavailable, no active tunnel. Existing tunnel environment works but needs administrator authentication; phone/Pico topology unconfirmed.
- **Decision:** release booking while awaiting setup; rebook and capture moving baseline after readiness. Logger passed fragmented/repeated/changed-frame smoke; no video freshness result yet. [Record](experiments/PICO-LIVE-VIDEO-20261105.md).

## 2026-11-05 — Pico wait/receive conflict confirmed as a live-integration hazard (PICO-UART-SCHEDULER-AUDIT-20261105)

- **Ran:** retained kick-build metadata audit, pinned4.4.4 UART IRQ-handler tests and five host-native tests of actual unshifted replay send/loop code; no device actions.
- **Result:** default31 usable RX bytes (~2.69 ms at115200); full ring drops incoming bytes despite IRQ service. Injected USB busy blocks app service, produces catch-up submissions and advances contact state before acceptance. No current UART receiver or measured serial loss.
- **Decision:** preserve replay; propose separate bounded receiver/credit, timestamped queue and nonblocking USB state machine with explicit faults/lifts. Larger buffer alone is insufficient. Corrected prior32-byte/current-failure wording. [Record](experiments/PICO-UART-SCHEDULER-AUDIT-20261105.md).

## 2026-11-05 — Direct UART and Debug Probe simplify Pico-to-rig hardware (USB-HARDWARE-LINKS-20261105)

- **Ran:** three hardware research threads, manufacturer schematic/SDK checks, AU price checks and idle read-only rig inventory; no device/serial actions.
- **Result:** 3.3 V USB-UART directly into Pico removes ESP32 forwarding; Debug Probe adds SWD flashing while phone USB remains attached (A$17.30 before shipping). Rig is Intel Air/macOS14.8.5. Pico W is closest wireless option; live video remains separate/unmeasured.
- **Decision:** prefer preserving existing Pico output; use an available bridge, existing ESP32 for zero purchase, or optional Debug Probe. Inspect headers then propose bounded queue/receiver work. No wiring, flashing, purchases or training. [Record](experiments/USB-HARDWARE-LINKS-20261105.md).

## 2026-11-05 — Large trail offset is mostly a colour-mask artifact; USB live links separated (USB-CAUSE-AND-LIVE-PATH-20261105)

- **Ran:** reproduced Claude's estimator on existing USB footage; saturation-only sweep, native/bright-core checks on three attempts; expert-label comparison; double-reset/history audit; primary-source video/MCU research.
- **Result:** same first flick changes −7.62→−0.95 pt by changing only saturation cutoff120→100. Bright-core checks agree. Historical replay lies ~4 pt below expert visible glow; yaw cause unresolved. Double reset was an old workaround; second contact has no separate visible restart in three pairs.
- **Decision:** defer7 pt shift, preserve unshifted replay. Prefer existing ESP32→UART→Pico for ingress; video is separate (native offline recording works, MJPEG/AirPlay live need measurement). No rig/firmware/player changes. [Record](experiments/USB-CAUSE-AND-LIVE-PATH-20261105.md).
