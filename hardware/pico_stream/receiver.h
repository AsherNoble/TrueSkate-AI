// Offline integration of bounded framing with the portable executor. No serial,
// Arduino, USB, physical ARM handshake, clock synchronization or live authority.
#pragma once
#include "executor.h"
#include "protocol.h"

namespace pico_stream {
struct ReceiverConfig {
  std::uint64_t max_horizon_us = 1000000;
  std::uint64_t max_session_us = 1800000000; // <2^31us: unambiguous source32 wrap
};

class StreamReceiver {
 public:
  explicit StreamReceiver(Executor& executor, ReceiverConfig config = {})
      : executor_(executor), config_(config) {}

  // Test-only explicit session initialization. A real adapter MUST establish a
  // fresh boot/session challenge and confirmed neutral before calling this.
  bool begin(std::uint64_t session, std::uint64_t timeline_origin_us, std::uint64_t now) {
    if (!config_.max_session_us || config_.max_session_us >= (std::uint64_t(1)<<31) ||
        !config_.max_horizon_us || config_.max_horizon_us >= (std::uint64_t(1)<<31) ||
        !executor_.arm(session,now)) return false;
    parser_ = Receiver{}; origin_ = timeline_origin_us; began_ = now;
    have_last_ = false; replies_ = {}; reply_head_=reply_count_=0;
    stored_tick_ = frozen_tick_ = 0;
    return true;
  }

  // Consumes at most byte_budget and at most ONE complete packet/fault; caller
  // retains the unconsumed tail. The executor must be serviced independently
  // even if no delimiter ever arrives. No loop waits for a packet or USB.
  std::size_t feed(const std::uint8_t* bytes, std::size_t length,
                   std::size_t byte_budget, std::uint64_t now) {
    if (!bytes && length) { executor_.cancel(executor_.session(),now); return 0; }
    if (now < began_ || now-began_ > config_.max_session_us) {
      executor_.cancel(executor_.session(),now); return 0;
    }
    std::size_t used=0;
    while (used<length && used<byte_budget) {
      auto result=parser_.feed(bytes[used++]);
      if (result.kind==ResultKind::Fault) {
        executor_.cancel(executor_.session(),now);
        status(0,now,false);
        break;
      }
      if (result.kind==ResultKind::Command) { accept(result.command,now); break; }
    }
    return used;
  }

  bool take_reply(Command& out) {
    if (!reply_count_) return false;
    out=replies_[reply_head_]; reply_head_=(reply_head_+1)%replies_.size(); --reply_count_;
    return true;
  }

  // Map the immutable session's rational60Hz knots onto the absolute2ms grid.
  // Ceiling is explicit; repeated states are produced locally by Executor.
  bool slot_us(std::uint64_t tick, std::uint64_t& out) const {
    constexpr auto max=std::numeric_limits<std::uint64_t>::max();
    if (tick>max/1000000) return false;
    const auto delta=tick*1000000/60;
    if (origin_>max-delta || origin_+delta>max-(kStepUs-1)) return false;
    out=((origin_+delta+kStepUs-1)/kStepUs)*kStepUs;
    return true;
  }

 private:
  bool push(const Command& reply, std::uint64_t now) {
    if (reply_count_==replies_.size()) {
      // No unbounded telemetry backlog or unacknowledged continued movement.
      executor_.cancel(executor_.session(),now); return false;
    }
    replies_[(reply_head_+reply_count_)%replies_.size()]=reply; ++reply_count_;
    return true;
  }
  Command status(std::uint32_t seq,std::uint64_t now,bool accepted) {
    Command reply{}; reply.kind=accepted?Type::Ack:Type::Status;
    reply.session=executor_.session(); reply.seq=seq; reply.device_us=std::uint32_t(now);
    reply.queue_revision=std::uint32_t(executor_.revision());
    reply.committed_until=frozen_tick_; reply.stored_until=stored_tick_;
    reply.credit=executor_.armed()?1:0;
    reply.flags=(!accepted?1:0) | (!executor_.armed()?2:0) |
                (executor_.in_flight()?4:0) | (executor_.release_pending()?8:0);
    if (reply.session) push(reply,now);
    return reply;
  }
  static bool same_command(const Command& a,const Command& b) {
    std::array<std::uint8_t,kMaxWire> x{},y{};
    const auto nx=encode(a,x.data(),x.size()),ny=encode(b,y.data(),y.size());
    if (!nx || nx!=ny) return false;
    for (std::size_t i=0;i<nx;++i) if (x[i]!=y[i]) return false;
    return true;
  }
  void accept(const Command& c,std::uint64_t now) {
    if (c.session!=executor_.session()) return; // old session cannot cancel/rearm
    if (c.kind==Type::Cancel) { executor_.cancel(c.session,now); status(c.seq,now,true); return; }
    if (c.kind!=Type::Replace && c.kind!=Type::Reserve) {
      executor_.cancel(c.session,now); status(c.seq,now,false); return;
    }
    if (have_last_ && c.seq==last_.seq) {
      if (same_command(c,last_)) push(last_reply_,now); // no mutation/lease renewal
      else { executor_.cancel(c.session,now); status(c.seq,now,false); }
      return;
    }
    if (!executor_.armed() || (have_last_ && c.seq<last_.seq)) {
      status(c.seq,now,false); return;
    }
    // Reserve reply capacity before any admitted mutation. One host credit is
    // still required; finite storage alone is not permission to pipeline plans.
    if (reply_count_==replies_.size()) { executor_.cancel(c.session,now); return; }
    bool ok=false;
    if (c.kind==Type::Reserve) {
      std::uint64_t F=0;
      Reservation reservation;
      if (slot_us(c.frozen_tick,F) && F>=now && F-now<=config_.max_horizon_us)
        ok=executor_.freeze_before(c.session,c.expected_revision,F,now,reservation);
      if (ok) frozen_tick_=c.frozen_tick;
    } else {
      // Session age restriction makes source32 unambiguous across one wrap.
      const auto age=std::uint32_t(std::uint32_t(now)-c.source_us);
      if (std::uint64_t(age)>now) { status(c.seq,now,false); return; }
      const auto source=now-age;
      std::array<Action,kMaxKnots> actions{};
      bool valid=true;
      for (std::size_t i=0;i<c.count;++i) {
        auto& a=actions[i];
        if (!slot_us(std::uint64_t(c.start_tick)+i,a.timestamp_us) ||
            a.timestamp_us<now || a.timestamp_us-now>config_.max_horizon_us) { valid=false; break; }
        for (std::size_t finger=0;finger<kContacts;++finger)
          a.contacts[finger]=Contact{bool(c.knots[i].mask&(1<<finger)),
                                     c.knots[i].coords[2*finger],c.knots[i].coords[2*finger+1]};
      }
      if (valid && c.count) {
        ok=executor_.replace_suffix(c.session,c.expected_revision,actions[0].timestamp_us,
                                    actions.data(),c.count,now,source);
        if (ok) stored_tick_=c.start_tick+c.count; // exclusive, no wrap inside session
      }
    }
    last_=c; have_last_=true; last_reply_=status(c.seq,now,ok);
  }

  Executor& executor_;
  ReceiverConfig config_;
  Receiver parser_{};
  std::uint64_t origin_=0,began_=0;
  Command last_{},last_reply_{};
  bool have_last_=false;
  std::uint32_t stored_tick_=0,frozen_tick_=0;
  std::array<Command,4> replies_{};
  std::size_t reply_head_=0,reply_count_=0;
};
} // namespace pico_stream
