#pragma once
#include <cstdint>
#include <hardware/structs/watchdog.h>
namespace fake_watchdog {
inline std::uint32_t timeout_ms=0;
inline bool pause_on_debug=false;
inline unsigned updates=0;
}
inline bool watchdog_enable_caused_reboot() {
  return watchdog_hw->reason && watchdog_hw->scratch[4]==0x6ab73121u;
}
inline void watchdog_enable(std::uint32_t milliseconds,bool pause_on_debug) {
  watchdog_hw->scratch[4]=0x6ab73121u;
  fake_watchdog::timeout_ms=milliseconds;fake_watchdog::pause_on_debug=pause_on_debug;
}
inline void watchdog_update() {++fake_watchdog::updates;}
