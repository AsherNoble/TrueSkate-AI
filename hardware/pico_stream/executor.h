// Portable offline prototype. No Arduino/USB/wire transport or live safety wrapper.
// Caller extends the board clock to monotonic uint64 microseconds, quantizes ALL
// actions to the 2ms board grid (ceiling, recorded by host), drains receipts, and
// supplies protected-control validation. States use zero-order hold, not curves.
#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace pico_stream {
constexpr std::size_t kContacts = 3, kQueueCapacity = 32, kEventCapacity = 128;
constexpr std::size_t kTimedQueueCapacity = 128; // at most 256 ms at full density
constexpr std::uint64_t kStepUs = 2000;
constexpr std::uint8_t kReportId = 1;
struct Contact { bool down = false; std::uint16_t x = 0, y = 0; };
using State = std::array<Contact, kContacts>;
using Report = std::array<std::uint8_t, 19>;
struct Action {
  std::uint64_t timestamp_us = 0;
  State contacts{};
  bool timed = false;
  std::uint8_t begin_mask = 0;
};
enum class SubmitResult { Busy, Rejected, Accepted };
enum class Fault {
  None, Cancelled, Watchdog, Underrun, Late, Rejected, TransferFailed,
  CompletionProtocol, TelemetryOverflow, ClockReversed, Disconnected
};
enum class EventKind {
  Armed, Reserved, Admitted, RejectedPlan, SubmitStarted, Busy, SubmissionRejected, Submitted,
  Complete, RepeatOmitted, UncertainFailure, Disarmed
};
struct Event {
  EventKind kind{};
  Fault fault = Fault::None;
  std::uint64_t timestamp_us = 0, action_us = 0, session = 0, revision = 0;
  std::uint32_t token = 0;
  bool release = false, repeat = false;
  std::uint64_t omitted = 0;
  State contacts{};
  bool completion_timestamp_known = false;
};
struct Config {
  std::uint64_t report_period_us = kStepUs; // local repeated ZOH reports
  std::uint64_t lateness_us = 0; // strict: NEVER silently execute a stale edge
  std::uint64_t admission_guard_us = 4000;
  std::uint64_t watchdog_us = 100000;
  std::uint64_t source_age_us = 75000;
  std::uint64_t completion_timeout_us = 20000;
  bool omit_neutral_repeats = false; // opt-in for timed plans only
};
// Pure, bounded callback; nullptr deliberately rejects every DOWN plan.
using Validator = bool (*)(const State& retained_predecessor, const Action&, void*);
struct Reservation {
  std::uint64_t revision = 0, freeze_before_us = 0;
  State predicted{}, submitted{}, completed{};
  std::array<Action, kTimedQueueCapacity> prefix{};
  std::size_t prefix_count = 0;
};

class Executor {
 public:
  explicit Executor(Config config = {}, Validator validator = nullptr, void* ctx = nullptr)
      : config_(config), validator_(validator), validator_ctx_(ctx) {}
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  bool armed() const { return armed_; }
  bool in_flight() const { return outstanding_; }
  bool release_pending() const { return release_pending_; }
  Fault fault() const { return fault_; }
  std::uint64_t session() const { return session_; }
  std::uint64_t revision() const { return revision_; }
  std::uint64_t freeze_before_us() const { return frozen_; }
  std::size_t queued() const { return count_; }
  std::uint64_t next_action_us() const { return count_ ? queued_action(0).timestamp_us : 0; }
  // Keep the minimum gap from the preceding real submit even when its slot was late.
  std::uint64_t next_timed_attempt_us() const {
    if (!armed_ || !count_ || !queued_action(0).timed || outstanding_) return 0;
    const auto due = queued_action(0).timestamp_us;
    return due < next_try_us_ ? next_try_us_ : due;
  }
  const State& predicted() const { return predicted_; }
  const State& submitted() const { return submitted_; }
  const State& completed() const { return completed_; }
  std::uint64_t telemetry_overflows() const { return overflow_count_; }
  std::uint64_t omitted_repeats() const { return omitted_repeats_; }
  std::uint64_t fresh_source_us() const { return fresh_us_; }
  // Foreground clock/mailbox/watchdog service without attempting USB output.
  bool poll(std::uint64_t now) { return check_time(now); }

  // Fresh monotonically increasing session, only after release completed. Events
  // must be drained first; do not erase a previous session's execution receipts.
  bool arm(std::uint64_t session, std::uint64_t now) {
    reconcile(now);
    if (!session || session <= session_ || armed_ || outstanding_ || release_pending_ ||
        any_down(submitted_) || event_count_ || now < last_now_ ||
        !config_.watchdog_us || !config_.completion_timeout_us || !config_.report_period_us) return false;
    session_ = session; revision_ = 1; frozen_ = now;
    fault_ = Fault::None; armed_ = true; count_ = 0; started_ = false;
    predicted_ = submitted_ = completed_ = State{};
    completed_pure_neutral_ = false;
    callback_error_.store(false, std::memory_order_release);
    last_now_ = now; fresh_us_ = now; next_try_us_ = now;
    emit(EventKind::Armed, now);
    return true;
  }

  // F is EXCLUSIVE: t<F is immutable, t==F remains replaceable. Reserve before
  // inference. It returns a copy, never a pointer into mutable admitted storage.
  bool freeze_before(std::uint64_t session, std::uint64_t expected_revision,
                     std::uint64_t F, std::uint64_t now, Reservation& out) {
    return freeze_before(session,expected_revision,F,now,&out);
  }
  bool freeze_before(std::uint64_t session, std::uint64_t expected_revision,
                     std::uint64_t F, std::uint64_t now, Reservation* out = nullptr) {
    check_time(now);
    if (!valid_session(session) || expected_revision != revision_ || F < frozen_ ||
        !guarded(F, now) || now < last_now_) return false;
    if (!space(1)) { disarm(Fault::TelemetryOverflow, now); return false; }
    frozen_ = F; ++revision_;
    if (out) {
      out->revision = revision_; out->freeze_before_us = frozen_;
      out->predicted = predicted_; out->submitted = submitted_; out->completed = completed_;
      out->prefix_count = 0;
      for (std::size_t i = 0; i < count_ && queued_action(i).timestamp_us < F; ++i)
        out->prefix[out->prefix_count++] = queued_action(i);
    }
    return emit(EventKind::Reserved, now);
  }

  // Atomic replacement of [B,infinity). No prefix trimming or partial admission.
  // Every action must be future guarded, on the board grid, ordered, bounded,
  // and approved by external protected-control validation. New suffix may be
  // empty to truncate; it does NOT cancel the frozen prefix or a pending lift.
  bool replace_suffix(std::uint64_t session, std::uint64_t expected_revision,
                      std::uint64_t B, const Action* actions, std::size_t n,
                      std::uint64_t now,
                      std::uint64_t source_us = std::numeric_limits<std::uint64_t>::max(),
                      const State* timed_predecessor = nullptr) {
    // Omitted source is an offline-test convenience ONLY. A live binder MUST
    // pass decision-source time, never renew a stale plan by receive time.
    if (source_us == std::numeric_limits<std::uint64_t>::max()) source_us = now;
    check_time(now);
    const auto capacity = n && actions && actions[0].timed ? kTimedQueueCapacity : kQueueCapacity;
    if (!valid_session(session) || !valid_source(source_us, now) ||
        expected_revision != revision_ || B < frozen_ ||
        !guarded(B, now) || now < last_now_ || n > capacity || (n && !actions))
      return reject_plan(now);
    std::size_t keep = 0;
    while (keep < count_ && queued_action(keep).timestamp_us < B) ++keep;
    if (keep + n > capacity) return reject_plan(now);
    State predecessor = keep ? queued_action(keep-1).contacts : submitted_;
    // A timed source segment crossing B already specifies its position at
    // B-2ms. The immutable prefix must place each continuing finger there.
    if (timed_predecessor) {
      for (std::size_t f=0; f<kContacts; ++f) {
        const auto& requested = (*timed_predecessor)[f];
        const auto& actual = predecessor[f];
        if (requested.down && (!actual.down || requested.x!=actual.x || requested.y!=actual.y))
          return reject_plan(now);
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      const Action& a = actions[i];
      if (a.timestamp_us < B || !guarded(a.timestamp_us, now) ||
          a.timestamp_us % kStepUs || (i && actions[i-1].timestamp_us >= a.timestamp_us) ||
          !valid_state(a.contacts) ||
          (validator_ ? !validator_(predecessor, a, validator_ctx_) : any_down(a.contacts)))
        return reject_plan(now);
      if (a.timed) {
        for (std::size_t f=0; f<kContacts; ++f) {
          const bool begins = a.begin_mask & (1u << f);
          if (a.contacts[f].down && begins == predecessor[f].down) return reject_plan(now);
        }
      }
      predecessor = a.contacts;
    }
    if (!space(1)) { disarm(Fault::TelemetryOverflow, now); return false; }
    for (std::size_t i = 0; i < n; ++i) queued_action(keep+i) = actions[i];
    count_ = keep+n; ++revision_; fresh_us_ = source_us;
    predicted_ = count_ ? queued_action(count_-1).contacts : submitted_;
    emit(EventKind::Admitted, now);
    return true;
  }

  bool refresh_from_source(std::uint64_t session, std::uint64_t source_us, std::uint64_t now) {
    check_time(now);
    if (!valid_session(session) || !valid_source(source_us, now)) return false;
    fresh_us_ = source_us; return true;
  }
  // Offline convenience; transport must use refresh_from_source after validating
  // a source decision/lease. Noise, ACK, RESERVE and packet arrival do not renew.
  bool renew(std::uint64_t session, std::uint64_t now) {
    return refresh_from_source(session, now, now);
  }
  void cancel(std::uint64_t session, std::uint64_t now) {
    check_time(now);
    if (session == session_) disarm(Fault::Cancelled, now);
  }
  void disconnected(std::uint64_t now) {
    // USB adapter must report disconnect. An armed transfer cannot be declared
    // completed; keep release obligation. Adapter must later resolve transfer
    // failure via complete(token,false), then neutralize on a usable endpoint.
    check_time(now); disarm(Fault::Disconnected, now);
  }

  // IRQ/soft-IRQ safe mailbox ONLY. One callback producer on the SAME core, no
  // reentrant TinyUSB calls, no allocation/ledger/queue mutation. No atomic RMW
  // operations (RP2040 has no hardware CAS). Adapter filters HID interface/ID and
  // expected20-byte transfer before calling; this API matches token + success.
  void complete(std::uint32_t token, bool success,
                std::uint64_t completed_at_us = std::numeric_limits<std::uint64_t>::max()) {
    const auto expected = expected_token_.load(std::memory_order_acquire);
    if (!token || token != expected || mailbox_.load(std::memory_order_acquire)) {
      callback_error_.store(true, std::memory_order_release); return;
    }
    // Plain64-bit sidecar is published by the32-bit release store. The sole
    // same-core producer cannot modify it until foreground consumes this mail.
    mailbox_completed_at_us_ = completed_at_us;
    mailbox_.store(token | (success ? 0u : 0x80000000u), std::memory_order_release);
  }

  // Backend contract: ready() and try_submit(token,Report) are bounded and never
  // wait for USB host. try_submit returns Accepted, Busy, or Rejected; it MAY call
  // complete synchronously before returning. Backend cannot reenter service().
  // At most one report attempt per service; no stale next+=step catch-up loop.
  template <class Backend> void service(std::uint64_t now, Backend& backend) {
    if (!check_time(now)) return;
    if (armed_ && count_ && now > queued_action(0).timestamp_us &&
        now - queued_action(0).timestamp_us > config_.lateness_us) disarm(Fault::Late, now);
    if (armed_ && !count_ && started_ && now >= next_try_us_) disarm(Fault::Underrun, now);
    if (outstanding_ || now < next_try_us_) return;
    if (!armed_) {
      if (release_pending_ && backend.ready()) attempt(now, State{}, true, 0, backend);
      return;
    }
    if (!count_ || (!started_ && now < queued_action(0).timestamp_us)) return;
    if (now < queued_action(0).timestamp_us) {
      if (now < next_repeat_us_) return;
      // A completed lift report still carries contact records (tip up, in
      // range). Preserve its first following genuinely empty HID report.
      // Only duplicate all-up timed HOLDs may then be omitted; never consume
      // an admitted action or manufacture a USB token/completion. Leave the
      // repeat deadline anchored so the due-action branch reports the actual
      // elapsed omitted slots, even if the queued suffix is replaced.
      if (config_.omit_neutral_repeats && queued_action(0).timed &&
          completed_pure_neutral_ && !release_pending_ && !any_down(submitted_) &&
          !any_down(completed_) && !any_down(last_maybe_down_)) return;
      // Reserve spacing for the next admitted obligation. A late repeated HOLD
      // must never occupy the endpoint opportunity needed by its LIFT.
      if (queued_action(0).timestamp_us-now < config_.report_period_us) {
        if (!space(1)) { disarm(Fault::TelemetryOverflow, now); return; }
        const auto missed = (now-next_repeat_us_)/config_.report_period_us + 1;
        omitted_repeats_ += missed;
        emit(EventKind::RepeatOmitted, now, Fault::None, 0, false, last_action_us_, submitted_, true, missed);
        next_repeat_us_ = queued_action(0).timestamp_us;
        return;
      }
      if (!backend.ready()) return;
      if (now-next_repeat_us_ >= config_.report_period_us) {
        if (!space(7)) { disarm(Fault::TelemetryOverflow, now); return; }
        const auto missed = (now-next_repeat_us_)/config_.report_period_us;
        omitted_repeats_ += missed;
        emit(EventKind::RepeatOmitted, now, Fault::None, 0, false, last_action_us_, submitted_, true, missed);
      }
      attempt(now, submitted_, false, last_action_us_, backend, true);
      return;
    }
    if (!backend.ready()) return;
    // Even with a nonzero motion tolerance, NEVER coalesce past a press/lift.
    // With discrete ZOH actions every accepted snapshot is one obligation. If
    // more than one action is already due, fault rather than compress the plan.
    if (count_ > 1 && queued_action(1).timestamp_us <= now) { disarm(Fault::Late, now); return; }
    if (started_ && next_repeat_us_ < queued_action(0).timestamp_us) {
      if (!space(7)) { disarm(Fault::TelemetryOverflow, now); return; }
      const auto missed = 1+(queued_action(0).timestamp_us-1-next_repeat_us_)/config_.report_period_us;
      omitted_repeats_ += missed;
      emit(EventKind::RepeatOmitted, now, Fault::None, 0, false, last_action_us_, submitted_, true, missed);
      next_repeat_us_ = queued_action(0).timestamp_us;
    }
    attempt(now, queued_action(0).contacts, false, queued_action(0).timestamp_us, backend);
  }

  bool drain_event(Event& out) {
    if (!event_count_) return false;
    out = events_[event_head_]; event_head_ = (event_head_+1)%kEventCapacity; --event_count_;
    return true;
  }

 private:
  Action& queued_action(std::size_t index) {
    return queue_[(queue_head_ + index) % queue_.size()];
  }
  const Action& queued_action(std::size_t index) const {
    return queue_[(queue_head_ + index) % queue_.size()];
  }
  static bool any_down(const State& state) {
    for (const auto& c : state) if (c.down) return true;
    return false;
  }
  static bool valid_state(const State& state) {
    for (const auto& c : state) if (c.x > 10000 || c.y > 10000) return false;
    return true;
  }
  bool valid_session(std::uint64_t session) const { return armed_ && session == session_; }
  bool valid_source(std::uint64_t source, std::uint64_t now) const {
    return source <= now && source >= fresh_us_ && now-source <= config_.source_age_us &&
           now-source < config_.watchdog_us;
  }
  bool guarded(std::uint64_t timestamp, std::uint64_t now) const {
    return timestamp >= now && timestamp-now >= config_.admission_guard_us;
  }
  bool space(std::size_t n) const {
    // Keep room for outstanding completion/uncertainty plus a terminal fault.
    return event_count_+n <= kEventCapacity-1-(outstanding_ ? 2 : 0);
  }
  bool emit(EventKind kind, std::uint64_t now, Fault why = Fault::None,
            std::uint32_t token = 0, bool release = false, std::uint64_t action = 0,
            const State& state = State{}, bool repeat = false, std::uint64_t omitted = 0,
            bool completion_timestamp_known = false) {
    if (event_count_ >= kEventCapacity) {
      ++overflow_count_; armed_ = false; fault_ = Fault::TelemetryOverflow;
      count_ = 0; predicted_ = State{};
      release_pending_ = any_down(last_maybe_down_) || outstanding_;
      return false;
    }
    events_[(event_head_+event_count_)%kEventCapacity] =
        Event{kind,why,now,action,session_,revision_,token,release,repeat,omitted,state,completion_timestamp_known};
    ++event_count_; return true;
  }
  bool reject_plan(std::uint64_t now) {
    if (!space(1)) disarm(Fault::TelemetryOverflow, now);
    else emit(EventKind::RejectedPlan, now);
    return false;
  }
  void disarm(Fault why, std::uint64_t now) {
    if (why == Fault::TelemetryOverflow) ++overflow_count_;
    if (!armed_ && fault_ != Fault::None) return;
    armed_ = false; fault_ = why; count_ = 0; ++revision_;
    // Outstanding down may still arrive. A submitted lift may still fail: use
    // last_maybe_down_ until explicit lift transfer COMPLETE, not merely queued.
    release_pending_ = any_down(last_maybe_down_) || outstanding_;
    predicted_ = State{};
    emit(EventKind::Disarmed, now, why);
  }
  bool check_time(std::uint64_t now) {
    reconcile(now);
    if (now < last_now_) { disarm(Fault::ClockReversed, last_now_); return false; }
    last_now_ = now;
    if (armed_ && now - fresh_us_ >= config_.watchdog_us) disarm(Fault::Watchdog, now);
    if (outstanding_ && !timeout_reported_ && now >= pending_started_us_ &&
        now - pending_started_us_ >= config_.completion_timeout_us) {
      timeout_reported_ = true;
      emit(EventKind::UncertainFailure, now, Fault::TransferFailed, pending_token_,
           pending_release_, pending_action_us_, pending_state_, pending_repeat_);
      disarm(Fault::TransferFailed, now); // unresolved transfer remains outstanding
    }
    return true;
  }
  void reconcile(std::uint64_t now) {
    if (callback_error_.load(std::memory_order_acquire)) disarm(Fault::CompletionProtocol, now);
    const auto mail = mailbox_.load(std::memory_order_acquire);
    if (!mail || submitting_) return;
    const std::uint32_t token = mail & 0x7fffffffu;
    const auto completed_at = mailbox_completed_at_us_;
    const bool time_known = completed_at != std::numeric_limits<std::uint64_t>::max();
    // A callback may preempt try_submit after the caller sampled service time.
    // Keep the mailbox until a fresh foreground clock reaches it. Timeout still
    // bounds an inconsistent future clock; never manufacture a receipt time.
    if (time_known && completed_at > now) return;
    expected_token_.store(0, std::memory_order_release);
    mailbox_.store(0, std::memory_order_release);
    if (!outstanding_ || token != pending_token_) { disarm(Fault::CompletionProtocol, now); return; }
    outstanding_ = false;
    if (time_known && completed_at < pending_started_us_) {
      emit(EventKind::UncertainFailure, now, Fault::CompletionProtocol, token,
           pending_release_, pending_action_us_, pending_state_, pending_repeat_);
      disarm(Fault::CompletionProtocol, now);
      release_pending_ = any_down(last_maybe_down_);
      return;
    }
    const auto receipt_time = time_known ? completed_at : now;
    const bool success = (mail & 0x80000000u) == 0;
    // Foreground may have stalled past the deadline before seeing the mailbox.
    // An on-time timestamped callback survives a late drain; a late transfer (or
    // unknown callback time first observed late) must still invalidate context.
    if (!timeout_reported_ && receipt_time - pending_started_us_ >= config_.completion_timeout_us) {
      timeout_reported_ = true;
      emit(EventKind::UncertainFailure, receipt_time, Fault::TransferFailed, token,
           pending_release_, pending_action_us_, pending_state_, pending_repeat_);
      disarm(Fault::TransferFailed, now);
    }
    if (success) {
      completed_ = pending_state_;
      completed_pure_neutral_ = pending_pure_neutral_;
      last_maybe_down_ = completed_;
      emit(EventKind::Complete, receipt_time, Fault::None, token, pending_release_, pending_action_us_, completed_, pending_repeat_, 0, time_known);
      if (!any_down(completed_)) release_pending_ = false;
    } else {
      emit(EventKind::UncertainFailure, receipt_time, Fault::TransferFailed, token, pending_release_, pending_action_us_, pending_state_, pending_repeat_, 0, time_known);
      disarm(Fault::TransferFailed, now);
      release_pending_ = any_down(last_maybe_down_);
    }
  }
  Report make_report(const State& state) const {
    Report result{};
    for (std::size_t i = 0; i < kContacts; ++i) {
      const auto& c = state[i];
      if (!c.down && !last_maybe_down_[i].down) {
#if defined(PICO_STREAM_DISTINCT_INACTIVE_IDS) && PICO_STREAM_DISTINCT_INACTIVE_IDS
        // Receiver A/B: keep an inactive slot from sharing ID 0 with the index.
        result[i*6+1] = static_cast<std::uint8_t>(i);
#endif
        continue;
      }
      const auto& position = c.down ? c : last_maybe_down_[i];
      const auto p = i*6;
      result[p] = c.down ? 0x03 : 0x02;
      result[p+1] = static_cast<std::uint8_t>(i);
      result[p+2] = position.x & 255; result[p+3] = position.x >> 8;
      result[p+4] = position.y & 255; result[p+5] = position.y >> 8;
      ++result[18];
    }
    return result;
  }
  template <class Backend> void attempt(std::uint64_t now, State state,
                                      bool release, std::uint64_t action, Backend& backend, bool repeat = false) {
    // Reserve receipt capacity BEFORE submission. If consumer stalls, fault and
    // keep release pending; retry only after drain makes receipt storage usable.
    if (!space(6)) { disarm(Fault::TelemetryOverflow, now); return; }
    if (next_token_ == 0x7fffffffu) { disarm(Fault::CompletionProtocol, now); return; }
    const auto token = ++next_token_;
    for (std::size_t i=0; i<kContacts; ++i) if (!state[i].down && last_maybe_down_[i].down) {
      state[i].x = last_maybe_down_[i].x; state[i].y = last_maybe_down_[i].y;
    }
    pending_token_ = token; pending_state_ = state; pending_release_ = release; pending_repeat_ = repeat;
    pending_action_us_ = action; pending_started_us_ = now; submitting_ = true; timeout_reported_ = false;
    const Report report = make_report(state);
    pending_pure_neutral_ = report[18] == 0;
    expected_token_.store(token, std::memory_order_release);
    emit(EventKind::SubmitStarted, now, Fault::None, token, release, action, state, repeat);
    const SubmitResult result = backend.try_submit(token, report);
    submitting_ = false;
    next_try_us_ = now > std::numeric_limits<std::uint64_t>::max()-config_.report_period_us
                       ? std::numeric_limits<std::uint64_t>::max() : now+config_.report_period_us;
    if (result == SubmitResult::Accepted) {
      outstanding_ = true; submitted_ = state;
      for (std::size_t i=0; i<kContacts; ++i) if (state[i].down) last_maybe_down_[i] = state[i];
      next_repeat_us_ = next_try_us_;
      if (!release && !repeat) {
        // Submission commits exactly this admitted action, even if callback is
        // already waiting. Previous frozen prefix remains valid for inference.
        if (action >= frozen_) { frozen_ = action+1; ++revision_; }
        queue_head_ = (queue_head_ + 1) % queue_.size();
        --count_; started_ = true; last_action_us_ = action;
      }
      emit(EventKind::Submitted, now, Fault::None, token, release, action, state, repeat);
      reconcile(now);
    } else {
      expected_token_.store(0, std::memory_order_release);
      if (mailbox_.load(std::memory_order_acquire)) {
        mailbox_.store(0, std::memory_order_release);
        // Contradictory return/callback means this candidate could have arrived.
        for (std::size_t i=0; i<kContacts; ++i) if (state[i].down) last_maybe_down_[i] = state[i];
        disarm(Fault::CompletionProtocol, now);
      } else if (result == SubmitResult::Rejected) {
        emit(EventKind::SubmissionRejected, now, Fault::Rejected, token, release, action, state, repeat);
        disarm(Fault::Rejected, now);
      } else emit(EventKind::Busy, now, Fault::None, token, release, action, state, repeat);
    }
  }

  Config config_;
  Validator validator_;
  void* validator_ctx_;
  std::array<Action,kTimedQueueCapacity> queue_{};
  std::size_t queue_head_ = 0, count_ = 0;
  std::array<Event,kEventCapacity> events_{};
  std::size_t event_head_ = 0, event_count_ = 0;
  State predicted_{}, submitted_{}, completed_{}, last_maybe_down_{}, pending_state_{};
  std::uint64_t session_=0, revision_=0, frozen_=0, fresh_us_=0, last_now_=0;
  std::uint64_t next_try_us_=0, pending_started_us_=0, pending_action_us_=0, overflow_count_=0;
  std::uint64_t next_repeat_us_=0, last_action_us_=0, omitted_repeats_=0;
  std::uint32_t next_token_=0, pending_token_=0;
  bool armed_=false, outstanding_=false, submitting_=false, release_pending_=false;
  bool pending_release_=false, pending_repeat_=false, started_=false, timeout_reported_=false;
  bool pending_pure_neutral_=false, completed_pure_neutral_=false;
  Fault fault_=Fault::None;
  std::uint64_t mailbox_completed_at_us_ = std::numeric_limits<std::uint64_t>::max();
  std::atomic<std::uint32_t> expected_token_{0}, mailbox_{0};
  std::atomic<bool> callback_error_{false};
};
} // namespace pico_stream
