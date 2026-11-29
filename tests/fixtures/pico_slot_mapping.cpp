// Exact receiver mapping, independent of Python rounding implementation.
#include "hardware/pico_stream/receiver.h"
#include <cassert>
#include <iostream>
int main() {
  std::uint64_t origin,tick;
  while(std::cin>>origin>>tick) {
    pico_stream::Executor executor({});
    pico_stream::StreamReceiver receiver(executor);
    assert(receiver.begin(1,origin,origin));
    for(unsigned i=0;i<12;++i) {
      std::uint64_t slot=0;
      assert(receiver.slot_us(tick+i,slot));
      std::cout<<(i?" ":"")<<slot;
    }
    std::cout<<'\n';
  }
}
