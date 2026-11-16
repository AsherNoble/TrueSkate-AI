#pragma once
#include <cstdint>
#include <vector>
constexpr bool GPIO_OUT=true;
namespace fake_gpio { inline unsigned pin=999; inline bool output=false; inline std::vector<bool> writes; }
inline void gpio_init(unsigned pin) {fake_gpio::pin=pin;}
inline void gpio_put(unsigned pin,bool value) {assert(pin==25);fake_gpio::writes.push_back(value);}
inline void gpio_set_dir(unsigned pin,bool out) {assert(pin==25);fake_gpio::output=out;}
