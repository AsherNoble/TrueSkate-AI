#pragma once
#include <cstdint>
// Deterministic HOST fixture only, never used by the physical SDK build.
inline std::uint64_t get_rand_64() {return 0x5a123456789abcdeull;}
