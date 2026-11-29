// Render a bounded, prequeued window of the authored polyline on the board clock.
#pragma once
#include "executor.h"
#include "protocol.h"

namespace pico_stream {
constexpr std::size_t kMaxWindowSlots = 50; // six rational 60 Hz ticks span exactly 100 ms

template <class Clock> uint64_t timed_service_clock(uint64_t due, Clock clock) {
    auto now = clock();
    if (due > now && due - now <= 32) {
        for (unsigned i=0; i<2048 && now<due; ++i) now=clock();
    }
    return now;
}

inline int32_t floor_slot(int32_t us) {
    const int32_t period = int32_t(kStepUs);
    return us / period - (us % period < 0);
}
inline int32_t first_pin(const TimedSegment& s) {
    return floor_slot(s.t0_us + ((s.flags & 4) ? int32_t(kStepUs/2) : 0));
}
inline int32_t final_pin(const TimedSegment& s) {
    return (s.flags & 8) ? floor_slot(s.t1_us + int32_t(kStepUs/2)) - 1 : floor_slot(s.t1_us);
}

inline uint16_t timed_coordinate(uint16_t start, uint16_t end, uint32_t elapsed, uint32_t duration) {
    if (start == end) return start;
    const uint64_t distance = uint32_t(start < end ? end-start : start-end);
    const uint64_t product = distance * elapsed;
    // Most source segments fit in 32 bits. Use one divide per axis, with exact
    // ties to even on the absolute coordinate, including descending motion.
    const uint32_t quotient = product <= UINT32_MAX ? uint32_t(product) / duration :
                              uint32_t(product / duration);
    const auto remainder = uint32_t(product - uint64_t(quotient) * duration);
    const int direction = start < end ? 1 : -1;
    int point = int(start) + direction * int(quotient);
    if (remainder > duration - remainder || (remainder == duration - remainder && (point & 1)))
        point += direction;
    return uint16_t(point);
}

inline bool joins(const TimedSegment& a, const TimedSegment& b) {
    return !(a.flags & 8) && !(b.flags & 4) && a.t1_us == b.t0_us &&
           a.x1 == b.x0 && a.y1 == b.y0;
}

inline Contact timed_position(const TimedSegment& s, int32_t slot, int32_t lo, int32_t hi) {
    if (slot == lo) return {true,s.x0,s.y0};
    if (slot == hi) return {true,s.x1,s.y1};
    const auto elapsed = uint32_t(int64_t(slot) * int32_t(kStepUs) + int32_t(kStepUs/2) - s.t0_us);
    const auto duration = uint32_t(int64_t(s.t1_us) - s.t0_us);
    return {true,timed_coordinate(s.x0,s.x1,elapsed,duration),
                 timed_coordinate(s.y0,s.y1,elapsed,duration)};
}

inline bool render_window(const Command& c, uint64_t begin, uint64_t end,
                          std::array<Action,kMaxWindowSlots>& actions, std::size_t& count,
                          State* predecessor = nullptr) {
    if (c.kind != Type::TimedReplace || begin % kStepUs || end % kStepUs || end <= begin ||
        end - begin > kStepUs * actions.size()) return false;
    const auto slots = int32_t((end - begin) / kStepUs);
    if (predecessor) *predecessor = {};
    for (int32_t i=0; i<slots; ++i) {
        auto& a = actions[i];
        a = {};
        a.timestamp_us = begin + uint64_t(i) * kStepUs;
        a.timed = true;
    }
    // Segments for each finger appear in source order. At a window boundary a
    // bracketing segment retains its original times; clipping would change slope.
    std::array<const TimedSegment*,kContacts> previous{};
    for (std::size_t i=0; i<c.count; ++i) {
        const auto& s = c.segments[i];
        const std::size_t f = s.flags & 3;
        if (f >= kContacts || s.t0_us >= s.t1_us) return false;
        const int32_t lo = first_pin(s), hi = final_pin(s);
        if (hi < lo || hi < 0 || lo >= slots) return false;
        // Two different vertices need two different down reports.
        if (lo == hi && ((s.flags & 12) != 12 || s.x0 != s.x1 || s.y0 != s.y1)) return false;
        const auto* prev = previous[f];
        if (prev) {
            if (!joins(*prev,s) && (!(prev->flags & 8) || !(s.flags & 4) ||
                                    lo <= final_pin(*prev) + 1)) return false;
        } else if (!(s.flags & 4) && lo >= 0) return false;
        previous[f] = &s;
        const auto until = hi < slots ? hi : slots - 1;
        if (predecessor && lo <= -1) (*predecessor)[f] = timed_position(s,-1,lo,hi);
        for (int32_t slot = lo > 0 ? lo : 0; slot <= until; ++slot) {
            auto& a = actions[slot];
            a.contacts[f] = timed_position(s,slot,lo,hi);
            if (slot == lo && (s.flags & 4)) a.begin_mask |= uint8_t(1u << f);
        }
    }
    for (const auto* p : previous)
        if (p && !(p->flags & 8) && final_pin(*p) < slots) return false;
    // Repeated identical slots already use the executor's bounded local hold.
    // Keep first/last slots so the full window stays covered, even while neutral.
    count = 0;
    for (int32_t i=0; i<slots; ++i) {
        const auto& a = actions[i];
        bool changed = i==0 || i==slots-1 || a.begin_mask;
        for (std::size_t f=0; !changed && f<kContacts; ++f) {
            const auto& prior=actions[count-1].contacts[f];
            const auto& now=a.contacts[f];
            changed=prior.down!=now.down || prior.x!=now.x || prior.y!=now.y;
        }
        if (changed) {
            if (count != std::size_t(i)) actions[count] = a;
            ++count;
        }
    }
    return true;
}
} // namespace pico_stream
