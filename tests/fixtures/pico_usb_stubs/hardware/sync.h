#pragma once
#include <cstdint>
#include <deque>
namespace fake_irq {
inline bool enabled=true;
inline std::deque<void(*)()> pending;
inline void inject(void(*callback)()) {if(enabled) callback();else pending.push_back(callback);}
}
inline std::uint32_t save_and_disable_interrupts() {
  const auto previous=fake_irq::enabled;fake_irq::enabled=false;return previous?1:0;
}
inline void restore_interrupts(std::uint32_t previous) {
  fake_irq::enabled=previous!=0;
  while(fake_irq::enabled && !fake_irq::pending.empty()) {
    auto callback=fake_irq::pending.front();fake_irq::pending.pop_front();callback();
  }
}
