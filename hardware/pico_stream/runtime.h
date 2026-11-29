// Physical-link session gate and bounded RX/TX multiplexer. No device I/O here.
#pragma once
#include "receiver.h"
#include "link_protocol.h"
#if defined(PICO_STREAM_CDC_TELEMETRY) && PICO_STREAM_CDC_TELEMETRY
#include <pico/time.h>
#include "bench_packet.h"
#define PICO_PACKET_OBSERVE(code) do {code;} while(false)
#else
#define PICO_PACKET_OBSERVE(code) do {} while(false)
#endif

namespace pico_stream {
class Runtime {
 public:
  Runtime(Executor& executor,std::uint64_t boot_challenge)
      : executor_(executor),receiver_(executor),boot_(boot_challenge),next_session_(boot_challenge) {}
  const std::uint8_t* tx_data() const { return tx_[head_].data()+offset_; }
  std::size_t tx_size() const { return count_ ? sizes_[head_]-offset_ : 0; }
  void tx_consume(std::size_t n) {
    if (!count_ || n>tx_size()) return;
    offset_+=n;
    if(offset_==sizes_[head_]) {head_=(head_+1)%kFrames;--count_;offset_=0;}
  }
  void ingress_fault(std::uint64_t now) {
    executor_.cancel(executor_.session(),now); have_clock_=false;
    rx_size_=0; discard_=true;
  }
  // One byte per call; sketch enforces a finite byte budget between USB services.
  void feed(std::uint8_t byte,std::uint64_t now) {
    executor_.poll(now);
    if(byte) {
      if(rx_size_==rx_.size()) discard_=true;
      else if(!discard_) rx_[rx_size_++]=byte;
      return;
    }
    if(discard_) { discard_=false;rx_size_=0;ingress_fault(now);discard_=false;return; }
    if(!rx_size_) return;
    PICO_PACKET_OBSERVE(pico_bench::packet_timing.begin(rx_size_,time_us_64()));
    pico_link::Message message;
    const auto link_error=pico_link::decode(rx_.data(),rx_size_,message);
    PICO_PACKET_OBSERVE(pico_bench::packet_timing.mark(0,time_us_64()));
    if(link_error==pico_link::Error::None) {
      PICO_PACKET_OBSERVE(pico_bench::packet_timing.kind(unsigned(message.kind)));
      on_link(message,now);
    } else {
      Command command;
      const auto command_error=decode(rx_.data(),rx_size_,command);
      PICO_PACKET_OBSERVE(pico_bench::packet_timing.mark(1,time_us_64()));
      PICO_PACKET_OBSERVE(pico_bench::packet_timing.kind(unsigned(command.kind)));
      if(command_error!=Error::None || !active_nonce_ ||
         command.session!=executor_.session()) {
        // Stale well-formed sessions are ignored; corruption cannot authorize motion.
        if(command_error!=Error::None) ingress_fault(now);
      } else {
        receiver_.accept_decoded(command,now);
        PICO_PACKET_OBSERVE(pico_bench::packet_timing.mark(2,time_us_64()));
        Command reply;
        while(receiver_.take_reply(reply)) queue_command(reply,now); // <=1 per packet
        PICO_PACKET_OBSERVE(pico_bench::packet_timing.mark(3,time_us_64()));
      }
    }
    PICO_PACKET_OBSERVE(pico_bench::packet_timing.end(time_us_64()));
    rx_size_=0;discard_=false;
  }
  template<class Backend> void service(std::uint64_t now,Backend& backend) {
    backend.poll_link(now);
#if defined(PICO_STREAM_CDC_TELEMETRY) && PICO_STREAM_CDC_TELEMETRY
    const auto due=executor_.next_action_us();
#endif
    executor_.service(now,backend);
    PICO_PACKET_OBSERVE(pico_bench::packet_timing.service(now,executor_.fault()==Fault::Late?due:0,executor_.fault()==Fault::Late));
    neutral_=backend.neutral_confirmed();
    if(!executor_.armed() && !executor_.in_flight() && !executor_.release_pending() &&
       !neutral_ && backend.ready()) backend.request_neutral(now);
    if(count_ && now>=last_progress_ && now-last_progress_>=20000) {
      executor_.cancel(executor_.session(),now);have_clock_=false;
    }
    // Do not pop evidence unless a complete encoded frame can be retained.
    for(unsigned i=0;i<4 && count_<kFrames;++i) {
      Event event;
      if(!executor_.drain_event(event)) break;
      if(!event.session || event.kind==EventKind::SubmitStarted) continue; // Submitted/Rejected states exact outcome
      pico_link::Message message{}; message.kind=pico_link::Type::Event;
      message.session=event.session;message.event=event;message.event_seq=++event_seq_;
      queue_link(message,now);
    }
  }
  // Caller reports actual UART bytes accepted, not availability probes.
  void tx_progress(std::size_t n,std::uint64_t now) { if(n) {tx_consume(n);last_progress_=now;} }
 private:
  static constexpr std::size_t kFrames=16;
  bool neutral_state() const {
    for(const auto& c:executor_.submitted()) if(c.down) return false;
    for(const auto& c:executor_.completed()) if(c.down) return false;
    return neutral_ && !executor_.in_flight() && !executor_.release_pending();
  }
  std::uint8_t flags() const {
    bool submitted=true,completed=true;
    for(const auto&c:executor_.submitted()) submitted &= !c.down;
    for(const auto&c:executor_.completed()) completed &= !c.down;
    return (submitted?1:0)|(completed&&neutral_?2:0)|
           (executor_.release_pending()?4:0)|(executor_.in_flight()?8:0);
  }
  void on_link(const pico_link::Message& m,std::uint64_t now) {
    using pico_link::Type;
    if(m.kind==Type::Hello) {
      if(executor_.armed() || !boot_ || !next_session_ || !m.host_nonce) return;
      active_nonce_=m.host_nonce;have_clock_=false;
      pico_link::Message response{};response.kind=Type::Challenge;
      response.session=next_session_;response.seq=m.seq;
      response.host_nonce=active_nonce_;response.boot_challenge=boot_;
      queue_link(response,now);return;
    }
    if(!active_nonce_ || m.host_nonce!=active_nonce_ || m.boot_challenge!=boot_) return;
    if(m.kind==Type::Ping) {
      if(m.session!=0 || executor_.armed()) return; // clock profile immutable while armed
      pico_link::Message response{};response.kind=Type::Pong;response.seq=m.seq;
      response.host_nonce=active_nonce_;response.boot_challenge=boot_;
      response.host_tx_us=m.host_tx_us;response.device_rx_us=now;response.device_tx_us=now;
      have_clock_=queue_link(response,now);clock_at_=now;return;
    }
    if(m.kind==Type::Arm) {
      if(!have_clock_ || now<clock_at_ || now-clock_at_>2000000 ||
         m.session!=next_session_ || !neutral_state() || executor_.armed() ||
         m.origin_us>now || now-m.origin_us>1000000) return;
      // Pending old evidence must drain before executor.arm can succeed.
      if(!receiver_.begin(m.session,m.origin_us,now)) return;
      PICO_PACKET_OBSERVE(pico_bench::packet_timing.reset());
      have_clock_=false;
      if(next_session_==std::numeric_limits<std::uint64_t>::max()) next_session_=0;
      else ++next_session_;
      pico_link::Message response{};response.kind=Type::Armed;response.session=m.session;
      response.seq=m.seq;response.host_nonce=active_nonce_;response.boot_challenge=boot_;
      response.origin_us=m.origin_us;response.device_us=now;response.neutral_flags=flags();queue_link(response,now);return;
    }
    // Host-sent telemetry/acks are a direction error, never motion authority.
    ingress_fault(now);
  }
  bool queue_link(const pico_link::Message& m,std::uint64_t now) {
    if(count_==kFrames) {executor_.cancel(executor_.session(),now);have_clock_=false;return false;}
    const auto tail=(head_+count_)%kFrames;
    const auto size=pico_link::encode(m,tx_[tail].data(),tx_[tail].size());
    if(!size) {executor_.cancel(executor_.session(),now);return false;}
    if(!count_) last_progress_=now;
    sizes_[tail]=size;++count_;return true;
  }
  void queue_command(const Command& c,std::uint64_t now) {
    if(count_==kFrames) {executor_.cancel(executor_.session(),now);return;}
    const auto tail=(head_+count_)%kFrames;
    const auto size=encode(c,tx_[tail].data(),tx_[tail].size());
    if(!size) {executor_.cancel(executor_.session(),now);return;}
    if(!count_) last_progress_=now;
    sizes_[tail]=size;++count_;
  }
  Executor& executor_;StreamReceiver receiver_;
  std::uint64_t boot_,next_session_,active_nonce_=0,clock_at_=0,event_seq_=0,last_progress_=0;
  bool have_clock_=false,neutral_=false,discard_=false;
  // Fixed common ingress storage; each codec still enforces its own length cap.
  std::array<std::uint8_t,pico_link::kMaxWire> rx_{};std::size_t rx_size_=0;
  std::array<std::array<std::uint8_t,pico_link::kMaxWire>,kFrames> tx_{};
  std::array<std::size_t,kFrames> sizes_{};std::size_t head_=0,count_=0,offset_=0;
};
} // namespace pico_stream

#undef PICO_PACKET_OBSERVE
