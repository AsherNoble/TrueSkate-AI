#pragma once
#include <cstdint>
struct fake_watchdog_hw {std::uint32_t reason=0,scratch[8]{};};
inline fake_watchdog_hw fake_watchdog_registers;
inline auto* watchdog_hw=&fake_watchdog_registers;
