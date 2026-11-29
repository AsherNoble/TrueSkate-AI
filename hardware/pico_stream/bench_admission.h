// Mac-only CPU probe. Isolated executor/backend: NO USB or UART report output.
#pragma once
#include <new>
#include <pico/time.h>
#include <hardware/watchdog.h>
#include "runtime.h"
#include "bench_timing.h"
namespace pico_bench {
struct AdmissionScenario {
  pico_stream::Executor core;
  pico_stream::Runtime link;
  struct NoReportBackend {
    unsigned attempts=0;
    bool ready() const {return true;}
    bool neutral_confirmed() const {return true;} // isolated benchmark initial state only
    void poll_link(std::uint64_t) {}
    pico_stream::SubmitResult request_neutral(std::uint64_t) {return pico_stream::SubmitResult::Busy;}
    pico_stream::SubmitResult try_submit(std::uint32_t,const pico_stream::Report&) {
      ++attempts;return pico_stream::SubmitResult::Rejected;
    }
  } backend;
  static constexpr std::uint64_t now=1000000,boot=12345;
  AdmissionScenario(pico_stream::Config config,pico_stream::Validator validator)
      :core(config,validator),link(core,boot) {}
  void discard() {while(link.tx_size())link.tx_progress(link.tx_size(),now);}
  bool feed_link(const pico_link::Message& message) {
    std::array<std::uint8_t,pico_link::kMaxWire> bytes{};
    const auto size=pico_link::encode(message,bytes.data(),bytes.size());
    for(std::size_t i=0;i<size;++i)link.feed(bytes[i],now);
    const bool reply=link.tx_size()!=0;discard();return size && reply;
  }
  bool initialize() {
    link.service(now,backend);
    pico_link::Message hello{};hello.kind=pico_link::Type::Hello;hello.host_nonce=99;hello.seq=1;
    if(!feed_link(hello))return false;
    pico_link::Message ping{};ping.kind=pico_link::Type::Ping;ping.host_nonce=99;
    ping.boot_challenge=boot;ping.seq=2;ping.host_tx_us=now;
    if(!feed_link(ping))return false;
    pico_link::Message arm{};arm.kind=pico_link::Type::Arm;arm.host_nonce=99;
    arm.boot_challenge=boot;arm.session=boot;arm.seq=3;arm.origin_us=now-50000;
    return feed_link(arm) && core.armed();
  }
  bool command(const pico_stream::Command& command,pico_stream::Command& reply,
               std::uint64_t& delimiter_us,std::uint64_t& whole_us) {
    std::array<std::uint8_t,pico_stream::kMaxWire> bytes{};
    const auto size=pico_stream::encode(command,bytes.data(),bytes.size());
    if(!size)return false;
    const auto began=time_us_64();
    for(std::size_t i=0;i+1<size;++i)link.feed(bytes[i],now);
    const auto delimiter_at=time_us_64();link.feed(bytes[size-1],now);
    const auto ended=time_us_64();delimiter_us=ended-delimiter_at;whole_us=ended-began;
    const auto available=link.tx_size();
    const bool decoded=available && pico_stream::decode(link.tx_data(),available-1,reply)==pico_stream::Error::None;
    discard();return decoded;
  }
};
inline std::size_t admission_cost(pico_stream::Config config,pico_stream::Validator validator,
                                 char* out,std::size_t capacity) {
  // Static arena avoids putting a second executor/event ring on the8KB stack.
  alignas(AdmissionScenario) static unsigned char arena[sizeof(AdmissionScenario)];
  std::array<std::uint64_t,12> words{};words[0]=1;words[1]=16;
  for(unsigned profile=0;profile<5;++profile)for(unsigned rep=0;rep<16;++rep) {
    watchdog_update();
    auto* probe=new(arena) AdmissionScenario(config,validator);
    bool ok=probe->initialize();
    pico_stream::Command reserve{};reserve.kind=pico_stream::Type::Reserve;
    reserve.session=AdmissionScenario::boot;reserve.seq=1;reserve.expected_revision=1;reserve.frozen_tick=12;
    pico_stream::Command reply{};std::uint64_t delimiter=0,whole=0;
    ok=probe->command(reserve,reply,delimiter,whole) && ok;
    ok=ok && reply.kind==pico_stream::Type::Ack && reply.queue_revision==2;
    pico_stream::Command plan{};plan.kind=pico_stream::Type::Replace;
    plan.session=AdmissionScenario::boot;plan.seq=2;plan.expected_revision=2;
    plan.source_us=AdmissionScenario::now;plan.start_tick=12;plan.count=12;
    for(unsigned i=0;i<12;++i) {
      auto& knot=plan.knots[i];knot.mask=profile==0?0:profile==1?1:7;
      if(profile==1)knot.coords={std::uint16_t(2000+100*i),std::uint16_t(5000+10*i),0,0,0,0};
      else if(profile==2)knot.coords={std::uint16_t(2000+100*i),std::uint16_t(5000+10*i),
                                    std::uint16_t(6000+50*i),6000,916,4118};
      else if(profile==3)knot.coords={std::uint16_t(i%2?2000:500),std::uint16_t(i%2?7000:6000),
                                    std::uint16_t(i%2?2500:600),std::uint16_t(i%2?7500:6500),916,4118};
      else if(profile==4)knot.coords={500,6000,600,7000,916,4118};
    }
    if(profile==4) {plan.knots[11].coords[0]=2000;plan.knots[11].coords[1]=2000;}
    ok=probe->command(plan,reply,delimiter,whole) && ok;
    const bool accepted=reply.kind==pico_stream::Type::Ack && !(reply.flags&1);
    ok=ok && accepted==(profile!=4) && probe->core.armed() && !probe->backend.attempts;
    if(!ok)words[0]=0;
    if(delimiter>words[2+profile*2])words[2+profile*2]=delimiter;
    if(whole>words[3+profile*2])words[3+profile*2]=whole;
    probe->~AdmissionScenario();
  }
  return format_words("\nPICO-RXCOST,",words,out,capacity);
}
} // namespace pico_bench
