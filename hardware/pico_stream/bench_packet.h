// Mac-only last-packet timing and pre-fault queued deadline. No live I/O.
#pragma once
#include "bench_timing.h"
namespace pico_bench {
struct PacketTiming {
  std::array<std::uint64_t,12> words{};
  std::uint64_t previous_service=0,stage_at=0;
  bool latched=false;
  void reset() {words={};previous_service=stage_at=0;latched=false;}
  void begin(std::size_t size,std::uint64_t now) {
    if(latched)return;
    words[3]=words[4]=0;words[5]=size;
    for(unsigned i=6;i<10;++i)words[i]=0;
    words[10]=now;stage_at=now;
  }
  void mark(unsigned stage,std::uint64_t now) {
    if(latched)return;
    words[6+stage]=now-stage_at;stage_at=now;
  }
  void kind(unsigned value) {if(!latched) words[4]=value;}
  void end(std::uint64_t now) {if(!latched)words[3]=now;}
  void service(std::uint64_t now,std::uint64_t due,bool late) {
    if(latched)return;
    if(late) {words[0]=now;words[1]=due;words[2]=previous_service;latched=true;}
    previous_service=now;
  }
  std::size_t format(char* out,std::size_t capacity) const {
    return format_words("\nPICO-PACKET,",words,out,capacity);
  }
};
inline PacketTiming packet_timing;
} // namespace pico_bench
