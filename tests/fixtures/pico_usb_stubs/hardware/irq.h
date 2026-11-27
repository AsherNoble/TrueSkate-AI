#pragma once
#include <cassert>
inline constexpr unsigned UART0_IRQ=20;
namespace fake_uart_irq {inline bool enabled=true;}
inline bool irq_is_enabled(unsigned irq) {assert(irq==UART0_IRQ);return fake_uart_irq::enabled;}
inline void irq_set_enabled(unsigned irq,bool enabled) {assert(irq==UART0_IRQ);fake_uart_irq::enabled=enabled;}
