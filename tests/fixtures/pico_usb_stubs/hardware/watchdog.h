#pragma once
#include <cstdint>
namespace fake_watchdog {
inline std::uint32_t timeout_ms=0;
inline bool pause_on_debug=false;
inline unsigned updates=0;
}
inline void watchdog_enable(std::uint32_t milliseconds,bool pause_on_debug) {
  fake_watchdog::timeout_ms=milliseconds;fake_watchdog::pause_on_debug=pause_on_debug;
}
inline void watchdog_update() {++fake_watchdog::updates;}
