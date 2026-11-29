// Candidate classic ESP32 WROVER/WROOM bridge; flashed, but receipt loss blocks use.
// API reference: Arduino-ESP323.3.8; slow-host diagnostic built on3.3.12.
// No Wi-Fi/BLE or stream logging.
// Conditional wiring after exact board/pin inspection:
// ESP32 GPIO25 TX -> Pico GP1 RX (physical pin2)
// ESP32 GPIO26 RX <- Pico GP0 TX (physical pin1)
// ESP32 GND       -- Pico GND (physical pin3); NO power-rail wire.
// Both UARTs use3.3V logic,default2,000,000baud8N1. A disarmed slow-host
// diagnostic may override PICO_BRIDGE_HOST_BAUD without changing Pico baud.
// This does not make full-rate uncompressed execution receipts fit115200.
// The board USB connector reaches
// UART0 through its external USB-UART bridge; it is NOT native ESP32 USB.
// A CH340/other bridge and its Mac driver must be tested at2M: build success
// does not prove baud accuracy, sustained throughput or lossless delivery.
// ROM/bootloader UART0 output can precede setup(); host must resync/handshake.
// Host DTR/RTS reset behavior also depends on the exact board and USB bridge.
#include <Arduino.h>

#if !defined(ARDUINO_ARCH_ESP32) || !defined(CONFIG_IDF_TARGET_ESP32) || !CONFIG_IDF_TARGET_ESP32
#error "pico_uart_bridge supports classic ESP32 WROVER/WROOM only (not S2/S3/C3/C6/etc)"
#endif
#if defined(ARDUINO_USB_CDC_ON_BOOT) && ARDUINO_USB_CDC_ON_BOOT
#error "Use classic UART0 through the board USB-UART bridge, not native USB CDC"
#endif
#if defined(CORE_DEBUG_LEVEL) && CORE_DEBUG_LEVEL != 0
#error "Select Core Debug Level: None; debug logging would corrupt the protocol stream"
#endif

// Compile-out observers for bounded diagnostics; production has no callbacks.
#ifndef PICO_BRIDGE_AFTER_READ
#define PICO_BRIDGE_AFTER_READ(port, bytes, size) ((void)0)
#endif
#ifndef PICO_BRIDGE_AFTER_WRITE
#define PICO_BRIDGE_AFTER_WRITE(port, bytes, size) ((void)0)
#endif

namespace {
#ifndef PICO_BRIDGE_HOST_BAUD
#define PICO_BRIDGE_HOST_BAUD 2000000
#endif
static_assert(PICO_BRIDGE_HOST_BAUD == 115200 || PICO_BRIDGE_HOST_BAUD == 2000000,
              "Only qualified diagnostic host baud profiles are supported");
constexpr unsigned long kHostBaud = PICO_BRIDGE_HOST_BAUD, kPicoBaud = 2000000;
constexpr int8_t kPicoRx = 26, kPicoTx = 25;
constexpr size_t kRxBufferBytes = 4096;
constexpr size_t kChunkBytes = 64;
constexpr unsigned kChunksPerDirection = 4;
bool bridgeReady = false;
struct Pending {
  uint8_t bytes[kChunkBytes]{};
  size_t size = 0, offset = 0;
};
Pending hostToPico, picoToHost;

void forward(HardwareSerial& input, HardwareSerial& output, Pending& pending) {
  // <=256 bytes read AND <=256 bytes queued per direction/call. The sole
  // foreground writer checks current FIFO space before each write. No wait
  // for characters, buffer room, complete lines, USB enumeration or TX drain.
  for (unsigned chunk = 0; chunk < kChunksPerDirection; ++chunk) {
    const int room = output.availableForWrite();
    if (room <= 0) return;
    if (pending.offset == pending.size) {
      pending.offset = pending.size = 0;
      const int available = input.available();
      if (available <= 0) return;
      size_t count = static_cast<size_t>(available);
      if (count > kChunkBytes) count = kChunkBytes;
      if (count > static_cast<size_t>(room)) count = static_cast<size_t>(room);
      // HardwareSerial::read(buffer,n) uses uartReadBytes(...,timeout=0).
      pending.size = input.read(pending.bytes, count);
      PICO_BRIDGE_AFTER_READ(input, pending.bytes, pending.size);
      if (!pending.size) return;
    }
    size_t count = pending.size - pending.offset;
    if (count > static_cast<size_t>(room)) count = static_cast<size_t>(room);
    const size_t written = output.write(pending.bytes + pending.offset, count);
    if (written > count) { bridgeReady = false; return; }
    PICO_BRIDGE_AFTER_WRITE(output, pending.bytes + pending.offset, written);
    pending.offset += written;
    if (!written) return;
  }
}
} // namespace

void setup() {
  // Set buffer sizes BEFORE begin(). TX0 is deliberate: in3.3.8 a full TX
  // ring makes availableForWrite() fall back to hardware FIFO space while
  // uart_write_bytes() would still wait on the ring. With no TX ring and one
  // writer, checked FIFO-sized writes avoid waiting for serialization space.
  // Driver mutexes/RTOS scheduling remain; this is not a hard realtime bound.
  Serial0.setDebugOutput(false);
  Serial2.setDebugOutput(false);
  if (Serial0.setRxBufferSize(kRxBufferBytes) != kRxBufferBytes ||
      Serial2.setRxBufferSize(kRxBufferBytes) != kRxBufferBytes ||
      Serial0.setTxBufferSize(0) != 0 || Serial2.setTxBufferSize(0) != 0) return;
  Serial0.begin(kHostBaud, SERIAL_8N1);
  Serial2.begin(kPicoBaud, SERIAL_8N1, kPicoRx, kPicoTx);
  bridgeReady = static_cast<bool>(Serial0) && static_cast<bool>(Serial2);
  //4096 requested RX bytes nominally budget20.48ms at200KB/s or51.2ms
  // at80KB/s receipts; usable driver capacity/service gaps require measurement.
  // These finite buffers cannot absorb an indefinitely stalled USB host. A
  // driver overrun may drop bytes: Pico CRC/sequence/lease rules remain vital.
}

void loop() {
  if (!bridgeReady) return;
  forward(Serial0, Serial2, hostToPico);
  forward(Serial2, Serial0, picoToHost);
}
