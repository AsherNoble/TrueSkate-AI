#pragma once
#include <cassert>
#include <cstdint>
#include <deque>
#include <hardware/irq.h>
namespace fake_uart {
inline unsigned baud=0,tx_pin=999,rx_pin=999,capacity=0;
inline bool overflow=false,inject_overflow_irq=false;
inline unsigned overflow_would_starve=0;
inline std::deque<std::uint8_t> rx;
inline std::size_t reads=0;
inline void (*on_read)(std::uint8_t)=nullptr;
}
struct FakeSerial {
  bool setTX(unsigned pin) {fake_uart::tx_pin=pin;return true;}
  bool setRX(unsigned pin) {fake_uart::rx_pin=pin;return true;}
  bool setFIFOSize(unsigned n) {fake_uart::capacity=n;return true;}
  void begin(unsigned baud) {fake_uart::baud=baud;}
  bool overflow() {
    // Model IRQ arrival while foreground holds the installed core FIFO mutex.
    if(fake_uart::inject_overflow_irq && fake_uart_irq::enabled) ++fake_uart::overflow_would_starve;
    bool result=fake_uart::overflow;fake_uart::overflow=false;return result;
  }
  int available() {return int(fake_uart::rx.size());}
  int read() {if(fake_uart::rx.empty()) return -1;auto b=fake_uart::rx.front();fake_uart::rx.pop_front();++fake_uart::reads;if(fake_uart::on_read)fake_uart::on_read(b);return b;}
  void write(std::uint8_t) {assert(false && "blocking UART write is forbidden");}
  void flush() {assert(false && "blocking UART flush is forbidden");}
};
inline FakeSerial Serial1;
