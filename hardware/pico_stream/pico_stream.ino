// Experimental XR2 live executor. Build only until separately approved bench.
// Arduino-Pico4.4.4 + AdafruitTinyUSB; UART0 GP0 TX / GP1 RX,3.3V logic.
// This sketch never resets the game, starts collection or rearms because USB
// recovers. Normal profile never writes CDC. Runtime owns the wire gates.
#include <Arduino.h>
#include <Adafruit_TinyUSB.h>
#include <hardware/uart.h>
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
#if PICO_STREAM_CDC_TELEMETRY
#include "bench_timing.h"
#include <hardware/watchdog.h>
#endif

namespace {
constexpr unsigned kUartBaud=2000000; // full500Hz receipts do not fit115200
constexpr std::size_t kRxBudget=32,kTxBudget=32;
bool usable_point(const pico_stream::Contact& c) {
  return !c.down || ((c.x>=1200 && c.y>=1200 && c.y<=9000) ||
                     (c.x<=1200 && c.y>=4650 && c.y<=9000));
}
bool xr_profile(const pico_stream::State& previous,const pico_stream::Action& action,void*) {
  // Mirrors data/usable_region.py RECTANGLE+LEFT_EDGE on XR414x896, including
  // exact missing-corner segment rejection. No reset/control utility bypass.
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
std::array<char,512> timing_dump{};
std::size_t dump_size=0,dump_offset=0;
#endif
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
  watchdog_update();
#endif
  auto& link=runtime();
#if PICO_STREAM_CDC_TELEMETRY
  const auto loop_started=time_us_64();timing.begin(loop_started);
  auto service_started=time_us_64();
#endif
  link.service(time_us_64(),backend);
#if PICO_STREAM_CDC_TELEMETRY
  timing.sample(pico_bench::Stage::Service,service_started,time_us_64());
#endif
  if(Serial1.overflow()) link.ingress_fault(time_us_64());
  for(std::size_t i=0;i<kRxBudget && Serial1.available()>0;++i) {
    const auto byte=Serial1.read();
    if(byte<0) break;
#if PICO_STREAM_CDC_TELEMETRY
    const auto feed_started=time_us_64();
#endif
    link.feed(static_cast<std::uint8_t>(byte),time_us_64());
#if PICO_STREAM_CDC_TELEMETRY
    timing.sample(pico_bench::Stage::Feed,feed_started,time_us_64());
#endif
  }
#if PICO_STREAM_CDC_TELEMETRY
  service_started=time_us_64();
#endif
  link.service(time_us_64(),backend);
#if PICO_STREAM_CDC_TELEMETRY
  timing.sample(pico_bench::Stage::Service,service_started,time_us_64());
#endif
  // SerialUART::write(buffer,len) blocks byte-by-byte in core4.4.4. Even its
  // availableForWrite is only0/1. This sketch is the SOLE UART0 TX producer:
  // check hardware space then store one byte directly, never wait or flush.
  for(std::size_t i=0;i<kTxBudget && link.tx_size();++i) {
#if PICO_STREAM_CDC_TELEMETRY
    if(!tud_cdc_connected() || !tud_cdc_write_available()) break;
    const std::uint8_t byte=*link.tx_data();
    if(tud_cdc_write(&byte,1)!=1) break;
#else
    if(!uart_is_writable(uart0)) break;
    uart_get_hw(uart0)->dr=*link.tx_data();
#endif
    link.tx_progress(1,time_us_64());
  }
#if PICO_STREAM_CDC_TELEMETRY
  // Low-level TinyUSB flush submits an available bulk endpoint once and
  // returns; unlike Serial.write's full-FIFO loop, it never waits for a host.
  const auto flush_started=time_us_64();
  if(tud_cdc_connected()) (void)tud_cdc_write_flush();
  timing.sample(pico_bench::Stage::Flush,flush_started,time_us_64());
  timing.finish(loop_started,time_us_64(),executor.armed(),executor.fault());
  // This CDC input is diagnostic-only, never a source of motion or ARM. A
  // checked ASCII snapshot can be requested after neutral cancellation/fault.
  if(!executor.armed() && !executor.in_flight() && !executor.release_pending() &&
     backend.neutral_confirmed() && !link.tx_size()) {
    if(dump_offset==dump_size && tud_cdc_available() && tud_cdc_read_char()=='?') {
      dump_size=timing.format(timing_dump.data(),timing_dump.size());dump_offset=0;
      dump_size+=timing.format(timing_dump.data()+dump_size,timing_dump.size()-dump_size,true);
    }
    for(std::size_t i=0;i<kTxBudget && dump_offset<dump_size;++i) {
      if(!tud_cdc_connected() || !tud_cdc_write_available()) break;
      if(tud_cdc_write(timing_dump.data()+dump_offset,1)!=1) break;
      ++dump_offset;
    }
    if(tud_cdc_connected()) (void)tud_cdc_write_flush();
  }
#endif
}
