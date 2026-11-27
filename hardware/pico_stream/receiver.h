// Offline integration of bounded framing with the portable executor. No serial,
// Arduino, USB, physical ARM handshake, clock synchronization or live authority.
#pragma once
#include "executor.h"
#include "protocol.h"
#include "timed_path.h"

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
    stored_tick_ = 0; have_motion_ = false;
    return true;
  }

  // Consumes at most byte_budget and at most ONE complete packet/fault; caller
  // retains the unconsumed tail. The executor must be serviced independently
  // even if no delimiter ever arrives. No loop waits for a packet or USB.
  std::size_t feed(const std::uint8_t* bytes, std::size_t length,
                   std::size_t byte_budget, std::uint64_t now) {
    if (!executor_.poll(now)) return 0;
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
  friend class Runtime;
  // Runtime has already framed, CRC-checked and decoded this immutable command.
  // Preserve field/session/time/admission checks without feeding all bytes into
  // a second parser and constructing a full Command result for every byte.
  void accept_decoded(const Command& command,std::uint64_t now) {
    if(!executor_.poll(now)) return;
    if(now<began_ || now-began_>config_.max_session_us) {
      executor_.cancel(executor_.session(),now);return;
    }
    if(validate(command)!=Error::None) {
      executor_.cancel(executor_.session(),now);status(0,now,false);return;
    }
    accept(command,now);
  }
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
    reply.committed_until=first_tick_at_or_after(executor_.freeze_before_us());
    reply.stored_until=executor_.armed()?stored_tick_:reply.committed_until;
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
  std::uint32_t first_tick_at_or_after(std::uint64_t boundary) const {
    constexpr auto max32=std::numeric_limits<std::uint32_t>::max();
    if (boundary<=origin_) return 0;
    const auto delta=boundary-origin_;
    if (delta>std::numeric_limits<std::uint64_t>::max()/60) return max32;
    auto tick=delta*60/1000000;
    if (tick>=max32) return max32;
    //2ms ceil quantization can move this rational60Hz estimate by at most1.
    for (unsigned i=0;i<3;++i) {
      std::uint64_t current=0,previous=0;
      if (!slot_us(tick,current)) return max32;
      if (tick && slot_us(tick-1,previous) && previous>=boundary) --tick;
      else if (current<boundary) ++tick;
      else return std::uint32_t(tick);
    }
    return max32; // conservative saturation; never advertise an earlier frontier
  }
  void accept(const Command& c,std::uint64_t now) {
    if (c.session!=executor_.session()) return; // old session cannot cancel/rearm
    if (c.kind==Type::Cancel) { executor_.cancel(c.session,now); status(c.seq,now,true); return; }
    if (c.kind!=Type::Replace && c.kind!=Type::TimedReplace && c.kind!=Type::Reserve) {
      executor_.cancel(c.session,now); status(c.seq,now,false); return;
    }
    if (!executor_.armed()) { status(c.seq,now,false); return; }
    if (have_last_ && c.seq==last_.seq) {
      if (same_command(c,last_)) push(last_reply_,now); // no mutation/lease renewal
      else { executor_.cancel(c.session,now); status(c.seq,now,false); }
      return;
    }
    if (have_last_ && c.seq<last_.seq) {
      status(c.seq,now,false); return;
    }
    // Reserve reply capacity before any admitted mutation. One host credit is
    // still required; finite storage alone is not permission to pipeline plans.
    if (reply_count_) { executor_.cancel(c.session,now); status(c.seq,now,false); return; }
    bool ok=false;
    if (c.kind==Type::Reserve) {
      std::uint64_t F=0;
      if (slot_us(c.frozen_tick,F) && F>=now && F-now<=config_.max_horizon_us)
        ok=executor_.freeze_before(c.session,c.expected_revision,F,now);
    } else {
      // Session age restriction makes source32 unambiguous across one wrap.
      const auto age=std::uint32_t(std::uint32_t(now)-c.source_us);
      if (std::uint64_t(age)>now) { status(c.seq,now,false); return; }
      const auto source=now-age;
      if (have_motion_ && c.kind!=motion_kind_) {
        // Each session has one interpretation of stored coverage and continuity.
        last_=c; have_last_=true; last_reply_=status(c.seq,now,false); return;
      }
      if (c.kind == Type::TimedReplace) {
        const uint64_t final_tick = uint64_t(c.start_tick) + c.span_ticks;
        uint64_t begin=0, end=0;
        std::size_t count=0;
        State predecessor{};
        if ((!have_motion_ || c.start_tick<=stored_tick_) && final_tick <= UINT32_MAX && slot_us(c.start_tick,begin) && slot_us(final_tick,end) &&
            begin >= now && end-now <= config_.max_horizon_us &&
            render_window(c,begin,end,timed_actions_,count,&predecessor)) {
          ok = executor_.replace_suffix(c.session,c.expected_revision,begin,timed_actions_.data(),count,now,source,&predecessor);
          if (ok) stored_tick_=uint32_t(final_tick);
        }
      } else {
        std::array<Action,kMaxKnots> actions{};
        bool valid=std::uint64_t(c.start_tick)+c.count<=std::numeric_limits<std::uint32_t>::max();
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
      if (ok) { have_motion_=true; motion_kind_=c.kind; }
    }
    last_=c; have_last_=true; last_reply_=status(c.seq,now,ok);
  }

  Executor& executor_;
  ReceiverConfig config_;
  Receiver parser_{};
  std::array<Action,kMaxWindowSlots> timed_actions_{}; // keep the bound off the board stack
  std::uint64_t origin_=0,began_=0;
  Command last_{},last_reply_{};
  bool have_last_=false;
  std::uint32_t stored_tick_=0;
  bool have_motion_=false;
  Type motion_kind_=Type::Replace;
  std::array<Command,4> replies_{};
  std::size_t reply_head_=0,reply_count_=0;
};
} // namespace pico_stream
