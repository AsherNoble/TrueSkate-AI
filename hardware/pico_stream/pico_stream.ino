// Experimental XR2 live executor. Build only until separately approved bench.
// Arduino-Pico4.4.4 + AdafruitTinyUSB; UART0 GP0 TX / GP1 RX,3.3V logic.
// This sketch never resets the game, starts collection or rearms because USB
// recovers. Normal profile never writes CDC. Runtime owns the wire gates.
#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include <hardware/uart.h>
#include <hardware/irq.h>
#include <pico/time.h>
#include <pico/rand.h>
#include "runtime.h"
#include "usb_backend.h"

// Mac-only diagnostic: commands still arrive on UART, receipts bypass the
// CH340 via native CDC. Never use this profile with Pico USB on the phone.
// Normal/phone profile remains UART in both directions.
#ifndef PICO_STREAM_CDC_TELEMETRY
#define PICO_STREAM_CDC_TELEMETRY 0
#endif
static_assert(PICO_STREAM_CDC_TELEMETRY==0 || PICO_STREAM_CDC_TELEMETRY==1,
              "invalid diagnostic telemetry profile");
#ifndef PICO_STREAM_ADMISSION_BENCH
#define PICO_STREAM_ADMISSION_BENCH 0
#endif
static_assert(PICO_STREAM_ADMISSION_BENCH==0 ||
              (PICO_STREAM_ADMISSION_BENCH==1 && PICO_STREAM_CDC_TELEMETRY==1),
              "admission CPU probe is Mac-only diagnostic");
#if PICO_STREAM_ADMISSION_BENCH
#include "bench_admission.h"
#endif
#if PICO_STREAM_CDC_TELEMETRY
#include "bench_timing.h"
#include <hardware/watchdog.h>
#include <hardware/structs/watchdog.h>
#endif

namespace {
#ifndef PICO_STREAM_UART_BAUD
#define PICO_STREAM_UART_BAUD 2000000
#endif
static_assert(PICO_STREAM_UART_BAUD == 1000000 || PICO_STREAM_UART_BAUD == 2000000,
              "full receipts require a qualified high-rate link");
constexpr unsigned kUartBaud=PICO_STREAM_UART_BAUD;
constexpr std::size_t kRxBudget=32,kTxBudget=32;
// Explore-only work allowance: measured atomic feed peaks~600us including IRQs.
// Stop starting RX work750us before an action. This is NOT a lateness cap or
// proven WCET; queued action times and500us fault gate remain unchanged.
constexpr std::uint64_t kRxWorkGuardUs=750;
bool usable_point(const pico_stream::Contact& c) {
  return !c.down || ((c.x>=1200 && c.y>=1200 && c.y<=9000) ||
                     (c.x<=1200 && c.y>=4650 && c.y<=9000));
}
bool xr_profile(const pico_stream::State& previous,const pico_stream::Action& action,void*) {
  // Mirrors data/usable_region.py RECTANGLE+LEFT_EDGE on XR414x896, including
  // exact missing-corner segment rejection. One control is reachable: a
  // stationary first-finger tap on the reset icon's centre (207/414, 62/896),
  // with nothing else down, so the host can reset between attempts.
  const auto& tap=action.contacts[0];
  if(tap.down && tap.x==5000 && tap.y==692)
    return !action.contacts[1].down && !action.contacts[2].down && !previous[1].down &&
           !previous[2].down && (!previous[0].down || (previous[0].x==5000 && previous[0].y==692));
  for(std::size_t i=0;i<2;++i) {
    const auto& a=previous[i];const auto& b=action.contacts[i];
    if(!usable_point(b)) return false;
    if(a.down && b.down && (a.x<1200)!=(b.x<1200)) {
      const auto& left=a.x<1200?a:b;const auto& right=a.x<1200?b:a;
      const std::int64_t width=std::int64_t(right.x)-left.x;
      const auto crossing_y=std::int64_t(left.y)*width+
          (std::int64_t(right.y)-left.y)*(1200-left.x);
      if(crossing_y<4650*width) return false;
    }
  }
  // round(SPIN_POINT*10000), control_hitboxes.xr-414x896-20260914-v1.
  const auto& spin=action.contacts[2];
  return !spin.down || (spin.x==916 && spin.y==4118);
}
pico_stream::Config executor_config() {
  pico_stream::Config config;
  config.lateness_us=500; // provisional edge cap, NOT measured outcome tolerance
  return config;
}
pico_stream::Executor executor(executor_config(),xr_profile);
pico_stream::UsbBackend backend(executor);
std::uint64_t boot_challenge=0;
bool startup_ok=false;
#if PICO_STREAM_CDC_TELEMETRY
pico_bench::Timing timing;
std::array<char,1024> timing_dump{};
std::size_t dump_size=0,dump_offset=0;
std::uint32_t cdc_write_some(const void* bytes,std::uint32_t size) {
  const auto irq=save_and_disable_interrupts();
  pico_bench::progress(pico_bench::Progress::CdcWrite);
  const auto count=tud_cdc_write(bytes,size);
  restore_interrupts(irq);
  pico_bench::progress(pico_bench::Progress::CdcWriteDone);return count;
}
void cdc_flush_once() {
  const auto irq=save_and_disable_interrupts();
  pico_bench::progress(pico_bench::Progress::CdcFlush);
  (void)tud_cdc_write_flush();
  restore_interrupts(irq);
  pico_bench::progress(pico_bench::Progress::CdcFlushDone);
}
int cdc_read_one() {
  const auto irq=save_and_disable_interrupts();
  const auto value=tud_cdc_read_char();
  restore_interrupts(irq);return value;
}
#endif
bool receive_window(std::uint64_t now) {
  const auto due=executor.next_action_us();
  return !executor.armed() || !due || (now<due && due-now>kRxWorkGuardUs);
}
bool uart_overflowed() {
  // Core4.4.4 overflow() holds _fifoMutex outside _pumpFIFO's IRQ guard.
  // UART IRQ try-lock returns with a still-pending level interrupt if this
  // core holds it, starving the foreground owner. Match _pumpFIFO exclusion.
  const bool enabled=irq_is_enabled(UART0_IRQ);
  irq_set_enabled(UART0_IRQ,false);
  const bool overflow=Serial1.overflow();
  irq_set_enabled(UART0_IRQ,enabled);
  return overflow;
}
pico_stream::Runtime& runtime() {
  static pico_stream::Runtime value(executor,boot_challenge);
  return value;
}
} // namespace

extern "C" void tud_hid_report_complete_cb(std::uint8_t instance,
    const std::uint8_t* report,std::uint16_t length) {
  backend.report_complete(instance,report,length,time_us_64());
}
extern "C" void tud_hid_report_failed_cb(std::uint8_t instance,hid_report_type_t type,
    const std::uint8_t* report,std::uint16_t length) {
  backend.report_failed(instance,type,report,length,time_us_64());
}

void setup() {
#if PICO_STREAM_CDC_TELEMETRY
  // watchdog_enable overwrites scratch[4]; capture provenance BEFORE it.
  timing.boot_reset={watchdog_hw->reason,watchdog_hw->scratch[4],
                     watchdog_enable_caused_reboot()?1u:0u,watchdog_hw->scratch[2]};
  pico_bench::progress(pico_bench::Progress::Setup);
#endif
  // SDK hardware entropy-backed PRNG, called only at boot. Arduino4.4.4 pins
  // pico-sdk95ea6acad... and links pico_rand. No constant fallback challenge.
  boot_challenge=get_rand_64();
  if(!boot_challenge) return; // improbable failure stays inert until reboot
  if(!Serial1.setTX(0) || !Serial1.setRX(1) || !Serial1.setFIFOSize(256)) return;
  Serial1.begin(kUartBaud);
  startup_ok=backend.begin(time_us_64());
  if(startup_ok) (void)runtime();
#if PICO_STREAM_CDC_TELEMETRY
  // Mac-only diagnostic recovery: a wedged loop/USB IRQ reboots into a fresh
  // unarmed challenge. This does not relax deadlines or make a test pass.
  if(startup_ok) watchdog_enable(1000,true);
#endif
}

void loop() {
  if(!startup_ok) return;
#if PICO_STREAM_CDC_TELEMETRY
  pico_bench::progress(pico_bench::Progress::Loop);
  watchdog_update();
#endif
  auto& link=runtime();
#if PICO_STREAM_CDC_TELEMETRY
  const auto loop_started=time_us_64();timing.begin(loop_started);
  auto service_started=time_us_64();
#endif
  pico_bench::progress(pico_bench::Progress::Service);
  link.service(time_us_64(),backend);
  pico_bench::progress(pico_bench::Progress::ServiceDone);
#if PICO_STREAM_CDC_TELEMETRY
  timing.sample(pico_bench::Stage::Service,service_started,time_us_64());
#endif
  pico_bench::progress(pico_bench::Progress::Overflow);
  if(uart_overflowed()) link.ingress_fault(time_us_64());
  pico_bench::progress(pico_bench::Progress::OverflowDone);
  for(std::size_t i=0;i<kRxBudget;++i) {
    // Leave bytes in the256B IRQ-fed RX ring while executor service has priority.
    // One credited189B command + reserved20B CANCEL fits without dropping bytes.
    if(!receive_window(time_us_64())) break;
    pico_bench::progress(pico_bench::Progress::Available);
    const auto available=Serial1.available();
    pico_bench::progress(pico_bench::Progress::AvailableDone);
    if(available<=0) break;
    pico_bench::progress(pico_bench::Progress::Read);
    const auto byte=Serial1.read();
    pico_bench::progress(pico_bench::Progress::ReadDone);
    if(byte<0) break;
#if PICO_STREAM_CDC_TELEMETRY
    const auto feed_started=time_us_64();
#endif
    pico_bench::progress(pico_bench::Progress::Feed);
    link.feed(static_cast<std::uint8_t>(byte),time_us_64());
    pico_bench::progress(pico_bench::Progress::FeedDone);
#if PICO_STREAM_CDC_TELEMETRY
    timing.sample(pico_bench::Stage::Feed,feed_started,time_us_64());
#endif
  }
#if PICO_STREAM_CDC_TELEMETRY
  service_started=time_us_64();
#endif
  pico_bench::progress(pico_bench::Progress::Service);
  link.service(time_us_64(),backend);
  pico_bench::progress(pico_bench::Progress::ServiceDone);
#if PICO_STREAM_CDC_TELEMETRY
  timing.sample(pico_bench::Stage::Service,service_started,time_us_64());
#endif
  // SerialUART::write(buffer,len) blocks byte-by-byte in core4.4.4. Even its
  // availableForWrite is only0/1. This sketch is the SOLE UART0 TX producer:
  // check hardware space then store one byte directly, never wait or flush.
#if PICO_STREAM_CDC_TELEMETRY
  if(tud_cdc_connected() && link.tx_size()) {
    auto count=link.tx_size();
    if(count>kTxBudget) count=kTxBudget;
    const auto room=tud_cdc_write_available();
    if(count>room) count=room;
    if(count) {
      // Same32B work budget, one FIFO/mutex operation rather than32. The
      // native CDC API accepts a bounded prefix; retain every short-write tail.
      const auto written=cdc_write_some(link.tx_data(),count);
      if(written<=count) link.tx_progress(written,time_us_64());
      else link.ingress_fault(time_us_64());
    }
  }
#else
  for(std::size_t i=0;i<kTxBudget && link.tx_size();++i) {
    if(!uart_is_writable(uart0)) break;
    uart_get_hw(uart0)->dr=*link.tx_data();
    link.tx_progress(1,time_us_64());
  }
#endif
#if PICO_STREAM_CDC_TELEMETRY
  // Low-level TinyUSB flush submits an available bulk endpoint once and
  // returns; unlike Serial.write's full-FIFO loop, it never waits for a host.
  const auto flush_started=time_us_64();
  if(tud_cdc_connected()) cdc_flush_once();
  timing.sample(pico_bench::Stage::Flush,flush_started,time_us_64());
  timing.finish(loop_started,time_us_64(),executor.armed(),executor.fault());
  // This CDC input is diagnostic-only, never a source of motion or ARM. A
  // checked ASCII snapshot can be requested after neutral cancellation/fault.
  if(!executor.armed() && !executor.in_flight() && !executor.release_pending() &&
     backend.neutral_confirmed() && !link.tx_size()) {
    if(dump_offset==dump_size && tud_cdc_available()) {
      const auto request=cdc_read_one();
      if(request=='?') {
        dump_size=timing.format(timing_dump.data(),timing_dump.size());dump_offset=0;
        dump_size+=timing.format(timing_dump.data()+dump_size,timing_dump.size()-dump_size,true);
        dump_size+=timing.format(timing_dump.data()+dump_size,timing_dump.size()-dump_size,false,true);
        dump_size+=pico_bench::packet_timing.format(timing_dump.data()+dump_size,timing_dump.size()-dump_size);
      }
#if PICO_STREAM_ADMISSION_BENCH
      else if(request=='!') {
        // Global executor remains DISARMED. Isolated backend cannot send reports.
        dump_size=pico_bench::admission_cost(executor_config(),xr_profile,
                                          timing_dump.data(),timing_dump.size());dump_offset=0;
      }
#endif
    }
    if(tud_cdc_connected() && dump_offset<dump_size) {
      auto count=dump_size-dump_offset;
      if(count>kTxBudget) count=kTxBudget;
      const auto room=tud_cdc_write_available();if(count>room) count=room;
      if(count) {
        const auto written=cdc_write_some(timing_dump.data()+dump_offset,count);
        if(written<=count) dump_offset+=written;
      }
    }
    if(tud_cdc_connected()) cdc_flush_once();
  }
#endif
}
