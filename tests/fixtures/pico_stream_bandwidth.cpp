// Actual Runtime/codecs, immediate USB completions at 2ms report cadence,
// and independently paced 8N1 UARTs.
// This measures queue/protocol arithmetic, not physical ISR/USB/driver timing.
#include "hardware/pico_stream/runtime.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace pico_stream;
static bool allow(const State&, const Action&, void*) { return true; }
struct Backend {
  Executor& executor;
  std::uint64_t now = 0, reports = 0;
  bool ready() const { return true; }
  bool neutral_confirmed() const { return true; }
  void poll_link(std::uint64_t) {}
  SubmitResult request_neutral(std::uint64_t) { return SubmitResult::Busy; }
  SubmitResult try_submit(std::uint32_t token, const Report&) {
    ++reports;
    executor.complete(token, true, now);
    return SubmitResult::Accepted;
  }
};

static void setup_feed(Runtime& runtime, const pico_link::Message& message) {
  std::array<std::uint8_t, pico_link::kMaxWire> bytes{};
  const auto count = pico_link::encode(message, bytes.data(), bytes.size());
  if (!count) throw std::runtime_error("setup encode");
  for (std::size_t i = 0; i < count; ++i) runtime.feed(bytes[i], 0);
}

struct Summary {
  std::uint64_t baud = 0, first_fault_us = 0, max_pending_progress_gap_us = 0;
  std::uint64_t fault_progress_gap_us = 0, fed_commands = 0;
  std::uint64_t reports = 0, tx_bytes = 0, steady_bytes = 0;
  std::uint64_t event_count = 0, event_sequence_gaps = 0, decode_errors = 0;
  std::uint64_t ack_count = 0, rejected_count = 0, commands = 0;
  std::uint64_t last_event_seq = 0, disarmed_events = 0, uncertain_events = 0;
  unsigned fault = 0;
  std::array<std::uint64_t, 12> steady_events{};
  std::array<std::uint64_t, 12> all_events{};
  bool drained = false, one_credit = true;
};

static Summary run(unsigned baud, bool stall) {
  constexpr std::uint64_t dt = 10, service_period = 100;
  constexpr std::uint64_t steady_start = 200000, steady_end = 1200000;
  constexpr std::uint64_t active_end = 1250000, end = 3000000;
  constexpr std::uint64_t byte_units = 10000000; // microseconds * baud /10
  Config config;
  config.lateness_us = 500;
  Executor executor(config, allow);
  Runtime runtime(executor, 1);
  Backend backend{executor};
  runtime.service(0, backend);
  // Handshake is a separate prestep; measured traffic below uses real wire pacing.
  pico_link::Message handshake{};
  handshake.kind = pico_link::Type::Hello; handshake.host_nonce = 1;
  setup_feed(runtime, handshake);
  handshake.kind = pico_link::Type::Ping; handshake.boot_challenge = 1;
  setup_feed(runtime, handshake);
  handshake.kind = pico_link::Type::Arm; handshake.session = 1;
  setup_feed(runtime, handshake);
  while (runtime.tx_size()) runtime.tx_progress(runtime.tx_size(), 0);
  if (!executor.armed()) throw std::runtime_error("setup failed");

  Summary summary; summary.baud = baud;
  enum class Host { Ready, AwaitReserve, NeedReplace, AwaitReplace, Stopped };
  Host host = Host::Ready;
  std::uint64_t next_decision = 0, decision_source = 0;
  std::uint32_t next_seq = 1, pending_seq = 0, revision = 1, boundary = 0;
  std::vector<std::uint8_t> outgoing, incoming;
  std::size_t offset = 0;
  std::uint64_t rx_credit = 0, tx_credit = 0, last_progress = 0;
  auto queue = [&](Command command) {
    if (offset != outgoing.size() || pending_seq) summary.one_credit = false;
    std::array<std::uint8_t, kMaxWire> bytes{};
    auto n = encode(command, bytes.data(), bytes.size());
    if (!n) throw std::runtime_error("command encode");
    outgoing.assign(bytes.begin(), bytes.begin() + n); offset = 0;
    pending_seq = command.seq; ++summary.commands;
  };
  auto received_frame = [&](std::uint64_t now) {
    pico_link::Message message{};
    if (pico_link::decode(incoming.data(), incoming.size(), message) == pico_link::Error::None) {
      if (message.kind != pico_link::Type::Event) { ++summary.decode_errors; return; }
      ++summary.event_count;
      if (summary.last_event_seq && message.event_seq != summary.last_event_seq + 1)
        ++summary.event_sequence_gaps;
      summary.last_event_seq = message.event_seq;
      const auto kind = unsigned(message.event.kind);
      ++summary.all_events[kind];
      if (kind == unsigned(EventKind::Disarmed)) ++summary.disarmed_events;
      if (kind == unsigned(EventKind::UncertainFailure)) ++summary.uncertain_events;
      if (message.event.timestamp_us >= steady_start && message.event.timestamp_us < steady_end) {
        ++summary.steady_events[kind]; summary.steady_bytes += incoming.size() + 1;
      }
      if (kind == unsigned(EventKind::Disarmed) || kind == unsigned(EventKind::UncertainFailure))
        host = Host::Stopped;
      return;
    }
    Command reply{};
    if (decode(incoming.data(), incoming.size(), reply) != Error::None ||
        !pending_seq || reply.seq != pending_seq) { ++summary.decode_errors; return; }
    pending_seq = 0; revision = reply.queue_revision;
    if (reply.kind == Type::Ack) ++summary.ack_count;
    else ++summary.rejected_count;
    if (reply.device_us >= steady_start && reply.device_us < steady_end)
      summary.steady_bytes += incoming.size() + 1;
    if (reply.kind != Type::Ack || reply.flags & 2 || !reply.credit || host == Host::Stopped)
      host = Host::Stopped;
    else if (host == Host::AwaitReserve) host = Host::NeedReplace;
    else if (host == Host::AwaitReplace) host = Host::Ready;
    else { ++summary.decode_errors; host = Host::Stopped; }
    (void)now;
  };

  for (std::uint64_t now = 0; now <= end; now += dt) {
    // Host stops generating on a fault receipt; it never bypasses credit/lease.
    if (now < active_end && host == Host::Ready && now >= next_decision && !pending_seq) {
      decision_source = now;
      boundary = std::uint32_t((now + 100000) * 60 / 1000000);
      Command reserve{}; reserve.kind = Type::Reserve; reserve.session = 1;
      reserve.seq = next_seq++; reserve.expected_revision = revision; reserve.frozen_tick = boundary;
      queue(reserve); host = Host::AwaitReserve; next_decision = now + 50000;
    } else if (now < active_end && host == Host::NeedReplace && !pending_seq) {
      Command plan{}; plan.kind = Type::Replace; plan.session = 1;
      plan.seq = next_seq++; plan.expected_revision = revision;
      plan.source_us = std::uint32_t(decision_source); plan.start_tick = boundary; plan.count = 12;
      // Neutral 60Hz knots retain the same queue/USB/event load as held states.
      queue(plan); host = Host::AwaitReplace;
    }
    // Byte clocks carry no unlimited idle credit. No simulated hardware FIFO.
    rx_credit = std::min(rx_credit + dt * baud, byte_units * 32);
    while (offset < outgoing.size() && rx_credit >= byte_units) {
      const auto byte = outgoing[offset++];
      runtime.feed(byte, now); rx_credit -= byte_units;
      if (!byte) ++summary.fed_commands;
    }
    if (offset == outgoing.size()) rx_credit = std::min(rx_credit, byte_units);
    backend.now = now;
    if (now % service_period == 0) runtime.service(now, backend);
    if (!executor.armed() && !summary.first_fault_us) {
      summary.first_fault_us = now; summary.fault = unsigned(executor.fault());
      summary.fault_progress_gap_us = now - last_progress;
    }
    const bool withheld = stall && now >= 225000 && now < 250000;
    tx_credit = std::min(tx_credit + dt * baud, byte_units * 32);
    if (!runtime.tx_size()) last_progress = now;
    else summary.max_pending_progress_gap_us = std::max(summary.max_pending_progress_gap_us, now - last_progress);
    while (!withheld && runtime.tx_size() && tx_credit >= byte_units) {
      const auto byte = *runtime.tx_data(); runtime.tx_progress(1, now);
      last_progress = now; tx_credit -= byte_units; ++summary.tx_bytes;
      if (byte) incoming.push_back(byte);
      else { received_frame(now); incoming.clear(); }
    }
    if (!runtime.tx_size()) tx_credit = std::min(tx_credit, byte_units);
  }
  summary.reports = backend.reports;
  summary.drained = !runtime.tx_size() && incoming.empty() && !executor.in_flight();
  return summary;
}

int main() {
  for (const auto& profile : {std::string("fast"), std::string("slow"), std::string("stalled")}) {
    auto s = run(profile == "slow" ? 115200 : 2000000, profile == "stalled");
    std::cout << "{\"profile\":\"" << profile << "\",\"baud\":" << s.baud
      << ",\"first_fault_us\":" << s.first_fault_us << ",\"fault\":" << s.fault
      << ",\"max_pending_progress_gap_us\":" << s.max_pending_progress_gap_us
      << ",\"fault_progress_gap_us\":" << s.fault_progress_gap_us
      << ",\"steady_bytes\":" << s.steady_bytes << ",\"reports\":" << s.reports
      << ",\"tx_bytes\":" << s.tx_bytes << ",\"events\":" << s.event_count
      << ",\"event_sequence_gaps\":" << s.event_sequence_gaps
      << ",\"decode_errors\":" << s.decode_errors << ",\"acks\":" << s.ack_count
      << ",\"rejections\":" << s.rejected_count << ",\"commands\":" << s.commands
      << ",\"fed_commands\":" << s.fed_commands
      << ",\"disarmed_events\":" << s.disarmed_events << ",\"uncertain_events\":" << s.uncertain_events
      << ",\"drained\":" << (s.drained ? "true" : "false")
      << ",\"one_credit\":" << (s.one_credit ? "true" : "false") << ",\"steady_events\":[";
    for (std::size_t i = 0; i < s.steady_events.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << s.steady_events[i];
    }
    std::cout << "],\"all_events\":[";
    for (std::size_t i = 0; i < s.all_events.size(); ++i) {
      if (i) std::cout << ',';
      std::cout << s.all_events[i];
    }
    std::cout << "]}\n";
  }
}
