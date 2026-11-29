// Fixed capture only; checksum/export happen after disarmed traffic stops.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace pico_audit {
template<std::size_t Capacity=4096> struct Capture {
  std::array<std::uint8_t,Capacity> bytes{};
  std::uint64_t count=0;
  std::size_t used=0;
  void append(const std::uint8_t* data,std::size_t size) {
    count+=size;
    const auto room=Capacity-used;
    const auto take=size<room?size:room;
    if(take) std::memcpy(bytes.data()+used,data,take);
    used+=take;
  }
  bool complete()const{return count==used;}
  std::uint32_t crc32c()const {
    std::uint32_t crc=0xffffffffu;
    for(std::size_t i=0;i<used;++i){
      crc^=bytes[i];
      for(unsigned b=0;b<8;++b)crc=(crc>>1)^((crc&1)?0x82f63b78u:0u);
    }
    return crc^0xffffffffu;
  }
};
}
