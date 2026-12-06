#pragma once
// Motion wire v1 and timed segment replacement v2. No live execution authority.
// REPLACE189 + reserved CANCEL20 =209 wire bytes <256 usable RX bytes.
// ACK/STATUS38; RESERVE28. Revision admission belongs to the executor.
#include "report_profile.h"
#include <array>
#include <cstddef>
#include <cstdint>

namespace pico_stream {
constexpr uint8_t kVersion = 1;
constexpr size_t kMaxKnots = 12, kMaxRaw = 187, kMaxEncoded = 188, kMaxWire = 189;
constexpr uint8_t kTimedVersion = kTimedWireVersion, kMaxTimedSegments = 9, kMaxTimedTicks = 6;
enum class Type : uint8_t { Replace = 1, Cancel = 2, Ack = 3, Status = 4, Reserve = 5, TimedReplace = 6 };
struct TimedSegment {
    uint8_t flags = 0;  // finger in bits 0..1, first segment bit 2, last bit 3
    int32_t t0_us = 0, t1_us = 0;  // relative to the window's first board slot
    uint16_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};
constexpr int32_t kMaxVertexOffsetUs = 1800000000;
static_assert(28 + 17 * kMaxTimedSegments + 4 <= kMaxRaw);
struct Knot { uint8_t mask = 0; std::array<uint16_t, 6> coords{}; };
// Value objects: callbacks receive const references; retain a copy across feed calls.
struct Command {
    Type kind = Type::Cancel;
    uint64_t session = 0;
    uint32_t seq = 0, source_us = 0, start_tick = 0;
    uint8_t count = 0;
    std::array<Knot, kMaxKnots> knots{};
    uint8_t span_ticks = 0;
    std::array<TimedSegment,kMaxTimedSegments> segments{};
    uint32_t device_us = 0, committed_until = 0, stored_until = 0;
    uint8_t credit = 0, flags = 0;
    uint32_t expected_revision = 0, queue_revision = 0, frozen_tick = 0;
};
enum class Error { None, Oversize, Cobs, Length, Crc, Version, Type, Session, Fields };
enum class ResultKind { None, Command, Fault };
struct ReceiveResult {
    ResultKind kind = ResultKind::None;
    Error error = Error::None;
    Command command{};
};
namespace crc_detail {
constexpr std::array<uint32_t,256> make_table() {
    std::array<uint32_t,256> table{};
    for (size_t i=0;i<table.size();++i) {
        uint32_t value=uint32_t(i);
        for (unsigned bit=0;bit<8;++bit)
            value=(value>>1)^((value&1)?0x82f63b78u:0u);
        table[i]=value;
    }
    return table;
}
inline constexpr auto table=make_table(); //1KB flash, no runtime initialization
} // namespace crc_detail
inline uint32_t crc32c(const uint8_t* data, size_t size) {
    uint32_t crc = 0xffffffffu;
    // Same reflected Castagnoli polynomial/init/final XOR and wire bytes.
    // Keep every integrity check without eight branch steps per input byte.
    for (size_t i=0;i<size;++i)
        crc=(crc>>8)^crc_detail::table[(crc^data[i])&0xff];
    return crc ^ 0xffffffffu;
}
inline uint64_t readLE(const uint8_t* p, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
inline void writeLE(uint8_t* p, uint64_t value, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = uint8_t(value >> (8 * i));
}
inline Error validate(const Command& c) {
    if (!c.session) return Error::Session;
    if (c.credit > 1 || (c.flags & ~uint8_t(15))) return Error::Fields;
    if (c.kind != Type::Replace && c.kind != Type::TimedReplace && c.kind != Type::Reserve && c.expected_revision) return Error::Fields;
    if (c.kind != Type::Reserve && c.frozen_tick) return Error::Fields;
    if (c.kind != Type::Ack && c.kind != Type::Status && c.queue_revision) return Error::Fields;
    if (c.kind != Type::TimedReplace && c.span_ticks) return Error::Fields;
    if (c.kind == Type::TimedReplace) {
        if (!c.span_ticks || c.span_ticks > kMaxTimedTicks || c.count > kMaxTimedSegments ||
            c.device_us || c.committed_until || c.stored_until || c.credit || c.flags) return Error::Fields;
        for (size_t i = 0; i < c.count; ++i) {
            const auto& s = c.segments[i];
            if ((s.flags & ~15u) || (s.flags & 3u) == 3 || s.t0_us >= s.t1_us ||
                s.t0_us < -kMaxVertexOffsetUs || s.t1_us > kMaxVertexOffsetUs ||
                s.x0 > 10000 || s.y0 > 10000 || s.x1 > 10000 || s.y1 > 10000) return Error::Fields;
        }
    } else if (c.kind == Type::Replace) {
        // A coarse opt-in image must never reinterpret unversioned legacy
        // motion at a different cadence.
        if constexpr (kStepUs != 2000) return Error::Version;
        if (!c.count || c.count > kMaxKnots || c.device_us || c.committed_until || c.stored_until || c.credit || c.flags) return Error::Fields;
        for (size_t i = 0; i < c.count; ++i) {
            if (c.knots[i].mask & ~uint8_t(7)) return Error::Fields;
            for (auto value : c.knots[i].coords) if (value > 10000) return Error::Fields;
        }
    } else {
        if (c.count || c.source_us || c.start_tick) return Error::Fields;
        if (c.kind == Type::Cancel || c.kind == Type::Reserve) {
            if (c.device_us || c.committed_until || c.stored_until || c.credit || c.flags) return Error::Fields;
        } else if (c.kind != Type::Ack && c.kind != Type::Status) return Error::Type;
    }
    return Error::None;
}
// Returns zero on invalid command or insufficient output space. Includes delimiter.
inline size_t encode(const Command& c, uint8_t* output, size_t capacity) {
    if (validate(c) != Error::None) return 0;
    std::array<uint8_t, kMaxRaw> raw{};
    raw[0] = c.kind == Type::TimedReplace ? kTimedVersion : kVersion; raw[1] = uint8_t(c.kind);
    writeLE(raw.data() + 2, c.session, 8); writeLE(raw.data() + 10, c.seq, 4);
    size_t size = 14;
    if (c.kind == Type::Replace || c.kind == Type::TimedReplace) {
        writeLE(raw.data() + size, c.source_us, 4); size += 4;
        writeLE(raw.data() + size, c.start_tick, 4); size += 4;
        writeLE(raw.data() + size, c.expected_revision, 4); size += 4;
        if (c.kind == Type::TimedReplace) raw[size++] = c.span_ticks;
        raw[size++] = c.count;
        for (size_t i = 0; i < c.count; ++i) {
            if (c.kind == Type::TimedReplace) {
                const auto& s = c.segments[i];
                raw[size++] = s.flags;
                writeLE(raw.data()+size, uint32_t(s.t0_us), 4); size += 4;
                writeLE(raw.data()+size, uint32_t(s.t1_us), 4); size += 4;
                for (auto v : {s.x0, s.y0, s.x1, s.y1}) { writeLE(raw.data()+size,v,2); size += 2; }
                continue;
            }
            raw[size++] = c.knots[i].mask;
            for (auto coordinate : c.knots[i].coords) { writeLE(raw.data() + size, coordinate, 2); size += 2; }
        }
    } else if (c.kind == Type::Reserve) {
        writeLE(raw.data() + size, c.frozen_tick, 4); size += 4;
        writeLE(raw.data() + size, c.expected_revision, 4); size += 4;
    } else if (c.kind == Type::Ack || c.kind == Type::Status) {
        writeLE(raw.data() + size, c.device_us, 4); size += 4;
        writeLE(raw.data() + size, c.committed_until, 4); size += 4;
        writeLE(raw.data() + size, c.stored_until, 4); size += 4;
        writeLE(raw.data() + size, c.queue_revision, 4); size += 4;
        raw[size++] = c.credit; raw[size++] = c.flags;
    }
    writeLE(raw.data() + size, crc32c(raw.data(), size), 4); size += 4;
    // All v1 packets are <254 bytes: exactly one COBS code byte plus delimiter.
    if (capacity < size + 2) return 0;
    size_t cursor = 1, codeAt = 0;
    uint8_t code = 1;
    for (size_t i = 0; i < size; ++i) {
        if (raw[i] == 0) { output[codeAt] = code; codeAt = cursor++; code = 1; }
        else { output[cursor++] = raw[i]; ++code; }
    }
    output[codeAt] = code; output[cursor++] = 0;
    return cursor;
}
inline Error decode(const uint8_t* encoded, size_t size, Command& result) {
    if (!size || size > kMaxEncoded) return Error::Length;
    std::array<uint8_t, kMaxRaw> raw{};
    size_t pos = 0, used = 0;
    while (pos < size) {
        const uint8_t code = encoded[pos++];
        if (!code || size_t(code - 1) > size - pos) return Error::Cobs;
        for (unsigned j = 1; j < code; ++j) {
            if (!encoded[pos]) return Error::Cobs;
            if (used == kMaxRaw) return Error::Length;
            raw[used++] = encoded[pos++];
        }
        if (code != 255 && pos < size) {
            if (used == kMaxRaw) return Error::Length;
            raw[used++] = 0;
        }
    }
    if (used < 18) return Error::Length;
    if (crc32c(raw.data(), used - 4) != readLE(raw.data() + used - 4, 4)) return Error::Crc;
    if (raw[0] != (raw[1] == uint8_t(Type::TimedReplace) ? kTimedVersion : kVersion)) return Error::Version;
    Command c{};
    c.kind = Type(raw[1]); c.session = readLE(raw.data() + 2, 8); c.seq = uint32_t(readLE(raw.data() + 10, 4));
    if (c.kind == Type::TimedReplace) {
        if (used < 32) return Error::Length;
        c.source_us = uint32_t(readLE(raw.data()+14,4));
        c.start_tick = uint32_t(readLE(raw.data()+18,4));
        c.expected_revision = uint32_t(readLE(raw.data()+22,4));
        c.span_ticks = raw[26]; c.count = raw[27];
        if (c.count > kMaxTimedSegments || used != 32 + 17 * size_t(c.count)) return Error::Length;
        size_t at = 28;
        auto read_i32 = [](const uint8_t* p) {
            const auto v = readLE(p,4);
            return int32_t(v < (uint64_t(1)<<31) ? int64_t(v) : int64_t(v)-(int64_t(1)<<32));
        };
        for (size_t i=0; i<c.count; ++i) {
            auto& s=c.segments[i]; s.flags=raw[at++];
            s.t0_us=read_i32(raw.data()+at); at+=4; s.t1_us=read_i32(raw.data()+at); at+=4;
            s.x0=uint16_t(readLE(raw.data()+at,2)); at+=2; s.y0=uint16_t(readLE(raw.data()+at,2)); at+=2;
            s.x1=uint16_t(readLE(raw.data()+at,2)); at+=2; s.y1=uint16_t(readLE(raw.data()+at,2)); at+=2;
        }
    } else if (c.kind == Type::Replace) {
        if (used < 31) return Error::Length;
        c.source_us = uint32_t(readLE(raw.data() + 14, 4)); c.start_tick = uint32_t(readLE(raw.data() + 18, 4)); c.expected_revision = uint32_t(readLE(raw.data() + 22, 4)); c.count = raw[26];
        if (!c.count || c.count > kMaxKnots || used != 31 + 13 * size_t(c.count)) return Error::Length;
        size_t at = 27;
        for (size_t i = 0; i < c.count; ++i) {
            c.knots[i].mask = raw[at++];
            for (auto& coordinate : c.knots[i].coords) { coordinate = uint16_t(readLE(raw.data() + at, 2)); at += 2; }
        }
    } else if (c.kind == Type::Cancel) {
        if (used != 18) return Error::Length;
    } else if (c.kind == Type::Reserve) {
        if (used != 26) return Error::Length;
        c.frozen_tick = uint32_t(readLE(raw.data() + 14, 4)); c.expected_revision = uint32_t(readLE(raw.data() + 18, 4));
    } else if (c.kind == Type::Ack || c.kind == Type::Status) {
        if (used != 36) return Error::Length;
        c.device_us = uint32_t(readLE(raw.data() + 14, 4)); c.committed_until = uint32_t(readLE(raw.data() + 18, 4)); c.stored_until = uint32_t(readLE(raw.data() + 22, 4)); c.queue_revision = uint32_t(readLE(raw.data() + 26, 4)); c.credit = raw[30]; c.flags = raw[31];
    } else return Error::Type;
    const Error error = validate(c);
    if (error == Error::None) result = c; // Never publish partially decoded state.
    return error;
}
class Receiver {
    std::array<uint8_t, kMaxEncoded> encoded_{};
    size_t size_ = 0;
    bool overflow_ = false;
public:
    ReceiveResult feed(uint8_t byte) {
        ReceiveResult result{};
        if (byte) {
            if (size_ == kMaxEncoded) overflow_ = true;
            else if (!overflow_) encoded_[size_++] = byte;
            return result;
        }
        if (overflow_) result.error = Error::Oversize;
        else if (size_) result.error = decode(encoded_.data(), size_, result.command);
        else return result; // Empty delimiters are synchronization padding.
        result.kind = result.error == Error::None ? ResultKind::Command : ResultKind::Fault;
        size_ = 0; overflow_ = false;
        return result;
    }
    template<class Callback>
    size_t feed(const uint8_t* data, size_t size, size_t budget, Callback callback) {
        const size_t consumed = size < budget ? size : budget;
        for (size_t i = 0; i < consumed; ++i) {
            const ReceiveResult result = feed(data[i]);
            if (result.kind != ResultKind::None) callback(result);
        }
        return consumed;
    }
};
} // namespace pico_stream
