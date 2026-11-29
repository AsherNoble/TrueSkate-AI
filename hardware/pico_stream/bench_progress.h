// Mac-only retained progress, no motion authority or per-stage logging.
#pragma once
#include <cstdint>
#if defined(PICO_STREAM_CDC_TELEMETRY) && PICO_STREAM_CDC_TELEMETRY
#include <hardware/structs/watchdog.h>
#endif
namespace pico_bench {
enum class Progress : std::uint32_t {
  Setup=1,Loop,Service,ServiceDone,Overflow,OverflowDone,Available,
  AvailableDone,Read,ReadDone,Feed,FeedDone,CdcWrite,CdcWriteDone,
  CdcFlush,CdcFlushDone,HidSend,HidSendDone,Idle
};
inline void progress(Progress stage) {
#if defined(PICO_STREAM_CDC_TELEMETRY) && PICO_STREAM_CDC_TELEMETRY
  // SDK watchdog/ROM use4..7; BOOTSEL uses0..1. Installed linked libraries
  // have no watchdog scratch2 use. Snapshot BEFORE writing on the next boot.
  watchdog_hw->scratch[2]=0x54530000u|static_cast<std::uint32_t>(stage);
#else
  (void)stage;
#endif
}
} // namespace pico_bench
