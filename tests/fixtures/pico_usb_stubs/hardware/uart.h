#pragma once
#include <vector>
#include <cstdint>
#include <cassert>
namespace fake_uart {
inline std::size_t tx_space=1024;
inline std::vector<std::uint8_t> tx;
struct Register {
  void operator=(std::uint32_t value) {assert(tx_space);--tx_space;tx.push_back(std::uint8_t(value));}
};
struct Hardware {Register dr;};
inline Hardware hardware;
}
struct uart_inst_t {};
inline uart_inst_t uart0_instance;
inline uart_inst_t* uart0=&uart0_instance;
inline bool uart_is_writable(uart_inst_t*) {return fake_uart::tx_space>0;}
inline fake_uart::Hardware* uart_get_hw(uart_inst_t*) {return &fake_uart::hardware;}
