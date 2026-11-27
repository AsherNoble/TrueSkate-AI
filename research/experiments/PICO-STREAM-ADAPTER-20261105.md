# PICO-STREAM-ADAPTER-20261105

Question: can the approved offline queue run over the existing WROVER→Pico wire with honest clock/receipt history?
Result: firmware builds/flashes and bidirectional wiring work, but serial receipt corruption blocks playback; USB-only echo passes8/8.
Decision: leave the normal bridge/executor unarmed on Mac; reject the ineffective FIFO-threshold fix and locate byte loss before phone use.
Next: count bytes at Pico TX, ESP UART2 RX and UART0 TX, then repeat the same disarmed bursts.
Link: Model2 → UART ingress → timed USB executor → own-action history; video coexistence remains separate.

Explore. Operator approved adapter/clock/receipt work, identified the existing
classic WROVER, wired IO25/26/GND to Pico GP1/0/GND, and returned Pico in BOOTSEL.
Bound:≤30min,$0, no phone gestures, model/training/collection or service changes.
If clock/admission/receipts pass, retain firmware and propose the next bounded
physical-service check; otherwise fix the link/adapter rather than retune gestures.

## Implemented and checked

- `pico_stream.ino` + `usb_backend.h`: pinned successful USB product/descriptor,
1ms endpoint polling; no blocking readiness loop. Fixed token mapping is published
 before submit, completion checks instance/ID/20-byte payload and callback time.
 Disconnect/suspend disarm and retire uncertain transfers; explicit last-coordinate
 lift obligations remain. A separate completed neutral report is required for ARM.
- `runtime.h`: bounded RX/TX, random boot challenge, host nonce and monotonically
 advanced session; explicit origin and clock handshake. Stale/replayed ARM fails.
 Ingress overflow/corruption and20ms TX stalls disarm. RX32bytes/loop, TX32bytes;
 one-credit queue admission stays distinct from serial-write acceptance.
- `pico_link_protocol.*` and `pico_transport.py`: matching link types, clock offset
 interval without symmetry assumption, contiguous execution receipts. Missing or
 contradictory evidence invalidates context; USB completion is not phone effect.
- `pico_uart_bridge.ino`: classic ESP32 only, GPIO25TX/26RX,2Mbaud both ways,
 RX4096 per UART, bounded64B staging and256B/loop/direction. Hardware TX buffer
 disabled so FIFO free-space checks cannot fall through to a blocking ring write.
 No Bluetooth, logging or automatic gesture source.

150 tests pass, including the bench driver against the compiled runtime with
 partial7-byte writes and an advancing fake clock. The previous1,342-report exact
 unshifted baseline comparison still passes. Review caught a stale host timestamp
 passed to ARM, conservative source time preceding the ARM epoch, and cancellation
 scheduled after a two-knot underrun; the driver now refreshes time, respects the
 ARM epoch, and retains5 future all-UP knots before75ms cancellation.

Real builds: Arduino-Pico4.4.4, bundled TinyUSB3.4.2,
`rp2040:rp2040:rpipico:usbstack=tinyusb`:87,976B flash/30,176B globals.
Arduino-ESP32 3.3.8, `esp32:esp32:esp32wrover:DebugLevel=none`:
293,836B flash/22,292B globals. No dependency upgrade. Generic WROOM also builds.

## Physical assumptions still to measure

Full500Hz submit+complete receipts are80KB/s at80B/event, exceeding115200baud.
Candidate uses2Mbaud8N1 (200KB/s nominal), with other events/control traffic extra.
This is not proof that CH340/Mac/drivers or the ESP32 forwarding task sustain it.
Pico's256-byte usable RX ring is only1.28ms of continuous2Mbaud traffic; credit,
 regular service and sticky-overflow→disarm remain necessary. Source forecasts
 expire without fresh decisions; ACK or noise does not renew them.

The physical lateness cap is provisionally500us, not a measured game tolerance.
Clock ping bounds apply to that exchange; long-term drift, USB/game delay and
 video source freshness require calibration before live Model2 integration.

Wiring: WROVER IO25→Pico GP1(pin2), IO26←GP0(pin1), GND↔GND(pin3).
No power wire; both USB cables attach to the rig hub for this all-UP bench.
Operator confirmed power-off wiring and BOOTSEL. No phone is attached to Pico.

Evidence: `SCENE-ROUTINE-20261102/model2-execution-contract/hardware-adapter/`:
local bridge and retained BLE build fallback; rig Pico target artifacts and
`bench/` full-flash backups/logs. Nested INDEX files map original staging paths.

## Physical Mac-host bench result

Both boards were fully backed up before overwrite: Pico all-flash UF2 and WROVER
4MB readback. ESP readback at460800 failed with serial corruption;115200 succeeded.
Bridge and Pico candidate then flashed/verified successfully. All USB connections
stayed on the rig Mac; every admitted gesture state was all-UP, never down.

Initial clock gate stopped before ARM at14.823ms uncertainty. Eight disarmed
exchanges measured9.884–18.022ms (median13.363ms);2/8 met the unchanged10ms gate.
These conservative intervals include host queueing, UART/bridge and receive/parse
batching; they do not isolate clock drift or CH340 latency. No symmetry assumption.
During bounded calibration for one neutral run,3 fresh exchanges exceeded the gate;
then an8.728ms exchange passed. ARM succeeded, but a received frame failed decoding;
execution stopped before any successful submitted/completed history was recorded.
Raw data was absent from that first failure, so a disarmed capture followed.

Matched load:8 bursts of4 PING packets (176B per request burst), yielding4 PONG
packets (240B replies). Baseline capture:21 valid frames and6 damaged frames.
Every damaged frame was103 encoded bytes, with PONG headers at offsets0 and44:
first60B-wire reply lost its final16B (including delimiter), merging with the next.
This is observed framing/data loss, not evidence of changed touch coordinates.

Controlled hypothesis: change ONLY UART2 RX-full threshold120→16; keep2Mbaud,
software buffers, probe and packet timing. Result19 valid/7 damaged frames: no fix.
Reverted the threshold change. Default120/128 leaves40us IRQ headroom at2M, but
that source concern is not established as this loss mechanism.

USB-only WROVER echo, bypassing Pico/UART2:8/8 exact240B batches. This supports
that the USB hop can carry these bursts; it does not certify every transmit shape.
A forwarding diagnostic with UART0/UART2 error callbacks still corrupted frames,
but reported zero break/software-buffer-full/FIFO-overflow/frame/parity errors.
Do not claim the loss is proven hardware FIFO overflow or blame a specific chip.

Normal bridge restored after diagnostics; candidate Pico remains unarmed on Mac.
No phone gestures, collection, WDA/service changes, training or purchases occurred.
Recommendation: instrument byte counts/stream checksums at each boundary and
compare Pico-queued/UART-written → ESP-UART2-read → ESP-UART0-written. That
separates software truncation from wire/receive loss before another execution run.
Keep phone/Model2 integration held; more timing/geometry tuning cannot fix CRC loss.

Reservation clock reported270.7min at release across the interactive continuation;
each I/O probe was bounded to≤5s. This was not continuous gameplay/collection.

Update: [PICO-BOUNDARY-COUNTS-20261105](PICO-BOUNDARY-COUNTS-20261105.md)
clears Pico→ESP and localizes loss after ESP TX readback in the USB host path.
