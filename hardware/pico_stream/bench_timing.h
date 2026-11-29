// Mac-only foreground timing observer. No I/O, allocation or motion authority.
#pragma once
#include "protocol.h"
#include "executor.h"
namespace pico_bench {
enum class Stage { Gap, Feed, Service, Flush, Loop };
struct Span {std::uint64_t maximum=0,at=0;};
// Fixed-size ASCII export, used only after disarm. All frames have12LEu64.
inline std::size_t format_words(const char* prefix,const std::array<std::uint64_t,12>& words,
                              char* out,std::size_t capacity) {
  constexpr std::size_t prefix_size=13,bytes=96,required=215;
  constexpr char hex[]="0123456789abcdef";
  if(capacity<required) return 0;
  std::array<std::uint8_t,bytes> raw{};
  for(unsigned i=0;i<words.size();++i) pico_stream::writeLE(raw.data()+8*i,words[i],8);
  std::size_t at=0;
  for(std::size_t i=0;i<prefix_size;++i) out[at++]=prefix[i];
  for(auto b:raw) {out[at++]=hex[b>>4];out[at++]=hex[b&15];}
  out[at++]=',';
  const auto crc=pico_stream::crc32c(raw.data(),raw.size());
  for(int shift=28;shift>=0;shift-=4) out[at++]=hex[(crc>>shift)&15];
  out[at++]='\n';return at;
}
struct Timing {
  // Captured before enabling this boot watchdog; never reset on ARM.
  std::array<std::uint64_t,4> boot_reset{}; // reason,scratch4,enable-caused,scratch2
  std::array<Span,5> spans{};
  std::array<Span,5> current{},fault_cycle{};
  std::uint64_t last_loop=0,fault_at=0;
  pico_stream::Fault fault=pico_stream::Fault::None;
  bool started=false,was_armed=false,latched=false;
  void sample(Stage stage,std::uint64_t start,std::uint64_t end) {
    if(latched || end<start) return;
    auto& span=spans[unsigned(stage)];
    if(end-start>span.maximum) {span.maximum=end-start;span.at=end;}
    auto& cycle=current[unsigned(stage)];
    if(end-start>cycle.maximum) {cycle.maximum=end-start;cycle.at=end;}
  }
  void begin(std::uint64_t now) {
    current={};
    if(started) sample(Stage::Gap,last_loop,now);
    last_loop=now;started=true;
  }
  void finish(std::uint64_t began,std::uint64_t now,bool armed,pico_stream::Fault why) {
    if(armed && !was_armed) {
      // Drop startup/unarmed noise and start afresh for EACH armed session.
      spans={};current={};fault_cycle={};last_loop=now;started=true;latched=false;
      fault=pico_stream::Fault::None;fault_at=0;
    } else sample(Stage::Loop,began,now);
    if(was_armed && !armed) {fault=why;fault_at=now;fault_cycle=current;latched=true;}
    was_armed=armed;
  }
  // TwelveLEu64 fields: fault, latch time, then max/time for each Stage.
  // ASCII export is requested only AFTER execution stops; CRC protects export.
  std::size_t format(char* out,std::size_t capacity,bool cycle=false,bool reset=false) const {
    const char* prefix=reset?"\nPICO-REBOOT,":cycle?"\nPICO-CYCLES,":"\nPICO-TIMING,";
    std::array<std::uint64_t,12> words{};
    words[0]=unsigned(fault);words[1]=fault_at;
    for(unsigned i=0;i<5;++i) {
      const auto& span=cycle?fault_cycle[i]:spans[i];
      words[2+2*i]=span.maximum;words[3+2*i]=span.at;
    }
    if(reset) {words={};for(unsigned i=0;i<boot_reset.size();++i) words[i]=boot_reset[i];}
    return format_words(prefix,words,out,capacity);
  }
};
} // namespace pico_bench
