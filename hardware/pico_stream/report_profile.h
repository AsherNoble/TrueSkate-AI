#pragma once
#include <cstdint>

// Distinct physical execution profiles. The default 2 ms protocol is unchanged.
// A 5 ms image cannot admit the legacy or 2 ms timed motion wire versions.
#ifndef PICO_STREAM_REPORT_STEP_US
#define PICO_STREAM_REPORT_STEP_US 2000
#endif
namespace pico_stream {
constexpr std::uint64_t kStepUs = PICO_STREAM_REPORT_STEP_US;
static_assert(kStepUs == 2000 || kStepUs == 5000, "unsupported physical report grid");
constexpr std::uint8_t kTimedWireVersion = kStepUs == 5000 ? 3 : 2;
}
