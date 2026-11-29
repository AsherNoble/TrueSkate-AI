// Optional camera-visible reference for successful USB completion only.
// No serial output or allocation in callbacks. SRAM log is read over SWD AFTER play.
#pragma once
#ifndef PICO_STREAM_OPTICAL_MARKER
#define PICO_STREAM_OPTICAL_MARKER 0
#endif
static_assert(PICO_STREAM_OPTICAL_MARKER==0 || PICO_STREAM_OPTICAL_MARKER==1,
              "invalid optical diagnostic profile");
#if PICO_STREAM_OPTICAL_MARKER
#include <hardware/gpio.h>
#include <pico/time.h>
namespace pico_optical {
constexpr unsigned kPin=25, kCapacity=128;
struct Edge {
  std::uint64_t callback_us, before_us, after_us;
  std::uint32_t token, level;
  std::uint16_t x, y;
  std::uint32_t down;
};
struct Log {
  std::uint32_t magic=0x4f505431,version=1,count=0,overflow=0;
  Edge edges[kCapacity]{};
};
static_assert(sizeof(Edge)==40 && sizeof(Log)==5136,"optical SRAM layout");
} // namespace pico_optical
extern "C" { inline volatile pico_optical::Log pico_optical_log{}; }
namespace pico_optical {
inline bool level=false;
inline void begin() {
  // GP25 is the direct onboard LED of the non-wireless Pico/Pico 2 only.
  gpio_init(kPin);gpio_put(kPin,false);gpio_set_dir(kPin,GPIO_OUT);level=false;
}
inline void complete(std::uint32_t token,const pico_stream::Report& report,std::uint64_t now) {
  const bool down=(report[0]&1)!=0;
  const std::uint16_t x=report[2]|(std::uint16_t(report[3])<<8);
  const std::uint16_t y=report[4]|(std::uint16_t(report[5])<<8);
  // Stationary centre touches mark onset/lift; left/right passes mark x=0.5.
  // Repeated identical reports do not flicker at500Hz or alias the240Hz camera.
  const bool next=down && x>=5000;
  if(next==level) return;
  const auto before=time_us_64();gpio_put(kPin,next);const auto after=time_us_64();
  level=next;
  const auto n=pico_optical_log.count;
  if(n>=kCapacity) {pico_optical_log.overflow=1;return;}
  auto& edge=pico_optical_log.edges[n];
  edge.callback_us=now;edge.before_us=before;edge.after_us=after;
  edge.token=token;edge.level=next;edge.x=x;edge.y=y;edge.down=down;
  pico_optical_log.count=n+1;
}
} // namespace pico_optical
#else
namespace pico_optical {
inline void begin() {}
inline void complete(std::uint32_t,const pico_stream::Report&,std::uint64_t) {}
} // namespace pico_optical
#endif
