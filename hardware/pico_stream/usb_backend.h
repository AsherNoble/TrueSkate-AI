// Single-core Arduino-Pico/TinyUSB binding. Expected deployment pin: core4.4.4,
// Adafruit_TinyUSB_Arduino c92b7fde169fceb6b375f6f95a69412caf2d1f0f.
// No USB-task pumping, waits, logging, CDC writes, endpoint aborts or reentrant
// submission. Backend calls still inherit SDK mutex/IRQ timing; no hardware WCET.
#pragma once
#include <Adafruit_TinyUSB.h>
#include <hardware/sync.h>
#include "executor.h"
#include "bench_progress.h"
#include "optical_marker.h"

namespace pico_stream {
class UsbBackend {
 public:
  explicit UsbBackend(Executor& executor):executor_(executor) {}

  bool begin(std::uint64_t now) {
    if (began_) return true;
    pico_optical::begin();
    std::size_t offset=0;
    for(auto b:kHeader) descriptor_[offset++]=b;
    for(std::size_t i=0;i<kContacts;++i) for(auto b:kContact) descriptor_[offset++]=b;
    for(auto b:kTail) descriptor_[offset++]=b;
    // Keep successful replay's product identity, report descriptor and1ms poll.
    // VID/PID, manufacturer and serial remain the Arduino board defaults.
    TinyUSBDevice.setProductDescriptor("TrueSkate Pico Kick Replay");
    hid_.setPollInterval(1);
    hid_.setReportDescriptor(descriptor_.data(),descriptor_.size());
    hid_.setReportCallback(get_report,set_report);
    const auto instance=Adafruit_USBD_HID::getInstanceCount();
    if(!hid_.begin() || Adafruit_USBD_HID::getInstanceCount()!=instance+1) return false;
    instance_=instance;began_=true;
    // Original replay conditionally detached/delayed10ms/attached in setup.
    // Preserve the re-enumeration opportunity without a blocking delay.
    if(TinyUSBDevice.mounted()) {
      TinyUSBDevice.detach();reattach_=true;reattach_at_us_=now+10000;
    }
    was_usable_=usable();
    return true;
  }
  bool ready() {
    return began_ && !reattach_ && active_.load(std::memory_order_acquire)==kIdle &&
           usable() && hid_.ready();
  }
  bool neutral_confirmed() const {
    return began_ && !reattach_ && usable() && neutral_.load(std::memory_order_acquire);
  }
  bool bootstrap_pending() const { return active_.load(std::memory_order_acquire)==kBootstrap; }
  std::uint8_t instance() const { return instance_; }

  SubmitResult try_submit(std::uint32_t token,const Report& report) {
    if(!token) return SubmitResult::Rejected; // token0 exclusively belongs to bootstrap
    if(!ready()) return SubmitResult::Busy;
    neutral_.store(false,std::memory_order_release);
    expected_=report;token_=token;
    active_.store(kCore,std::memory_order_release); // BEFORE sendReport: callback may preempt
    if(send_report(report)) return SubmitResult::Accepted;
    active_.store(kIdle,std::memory_order_release);
    return SubmitResult::Rejected; // core handles contradictory callback-before-false
  }
  SubmitResult request_neutral(std::uint64_t /*now*/) {
    // This is a transport-neutral bootstrap proof only, never phone/game effect.
    // Known possibly-held contacts must first use core's last-coordinate lifts.
    if(executor_.armed() || executor_.in_flight() || executor_.release_pending())
      return SubmitResult::Rejected;
    if(!ready()) return SubmitResult::Busy;
    expected_={};token_=0;
    neutral_.store(false,std::memory_order_release);
    active_.store(kBootstrap,std::memory_order_release);
    if(send_report(expected_)) return SubmitResult::Accepted;
    active_.store(kIdle,std::memory_order_release);
    neutral_.store(false,std::memory_order_release);
    callback_fault_.store(true,std::memory_order_release);
    return SubmitResult::Rejected;
  }

  // Foreground only. Disconnect/suspend invalidates neutral proof and disarms.
  // TinyUSB can abandon a transfer on bus reset without a HID failed callback;
  // retire its mapping as UNCERTAIN failure, never successful completion.
  void poll_link(std::uint64_t now) {
    if(reattach_ && now>=reattach_at_us_) {
      reattach_=false;TinyUSBDevice.attach();
    }
    if(callback_fault_.load(std::memory_order_acquire)) {
      callback_fault_.store(false,std::memory_order_release);
      neutral_.store(false,std::memory_order_release);
      executor_.disconnected(now);
    }
    const bool current=usable() && !reattach_;
    const auto active=active_.load(std::memory_order_acquire);
    if(!current && (was_usable_ || executor_.armed() || active!=kIdle)) {
      neutral_.store(false,std::memory_order_release);
      // Disarm BEFORE resolving failed transport, so no newly-admitted downs.
      executor_.disconnected(now);
      // A queued completion may preempt disconnected()/reconciliation. Claim
      // the STILL-pending mapping in a tiny same-core critical section, so a
      // callback already consumed there cannot receive a second failed receipt.
      const auto irq=save_and_disable_interrupts();
      const auto pending=active_.load(std::memory_order_acquire);
      const auto token=pending==kCore ? token_ : 0;
      active_.store(kIdle,std::memory_order_release);
      restore_interrupts(irq);
      if(token) executor_.complete(token,false,now);
    }
    if(!current) neutral_.store(false,std::memory_order_release);
    was_usable_=current;
  }

  // Called only from same-core TinyUSB task/softIRQ. The hardware callback must
  // pass time_us_64(). Other HID instances and non-input failures are unrelated.
  // Our malformed/short/mismatching INPUT is uncertainty, never completion.
  void report_complete(std::uint8_t instance,const std::uint8_t* report,
                       std::uint16_t length,std::uint64_t now) {
    if(instance!=instance_) return;
    finish(report,length,true,now);
  }
  void report_failed(std::uint8_t instance,hid_report_type_t type,
                     const std::uint8_t* report,std::uint16_t length,std::uint64_t now) {
    if(instance!=instance_ || type!=HID_REPORT_TYPE_INPUT) return;
    finish(report,length,false,now);
  }

 private:
  bool send_report(const Report& report) {
    // Arduino-Pico runs tud_task in a same-core softIRQ. Its CDC completion
    // can claim the SAME device mutex used by foreground HID submission.
    // Do not let that IRQ preempt this bounded20B copy/endpoint submission
    // while a non-IRQ-safe TinyUSB mutex is held. No host wait/task pumping.
    pico_bench::progress(pico_bench::Progress::HidSend);
    const auto irq=save_and_disable_interrupts();
    const bool accepted=hid_.sendReport(kReportId,report.data(),report.size());
    restore_interrupts(irq);
    pico_bench::progress(pico_bench::Progress::HidSendDone);
    return accepted;
  }
  static constexpr std::uint32_t kIdle=0,kCore=1,kBootstrap=2;
  static bool usable() { return TinyUSBDevice.mounted() && !tud_suspended(); }
  static std::uint16_t get_report(std::uint8_t id,hid_report_type_t type,
                                 std::uint8_t* buffer,std::uint16_t length) {
    if(id==2 && type==HID_REPORT_TYPE_FEATURE && buffer && length) {
      buffer[0]=kContacts;return 1;
    }
    return 0;
  }
  static void set_report(std::uint8_t,hid_report_type_t,const std::uint8_t*,std::uint16_t) {}
  bool matches(const std::uint8_t* report,std::uint16_t length) const {
    if(!report || length!=expected_.size()+1 || report[0]!=kReportId) return false;
    for(std::size_t i=0;i<expected_.size();++i) if(report[i+1]!=expected_[i]) return false;
    return true;
  }
  void finish(const std::uint8_t* report,std::uint16_t length,bool success,std::uint64_t now) {
    const auto active=active_.load(std::memory_order_acquire);
    if(active==kIdle) {
      neutral_.store(false,std::memory_order_release);
      callback_fault_.store(true,std::memory_order_release);
      return;
    }
    const bool valid=matches(report,length);
    active_.store(kIdle,std::memory_order_release);
    if(active==kBootstrap) {
      neutral_.store(success && valid,std::memory_order_release);
      if(!success || !valid) callback_fault_.store(true,std::memory_order_release);
    } else {
      if(success && valid) pico_optical::complete(token_,expected_,now);
      executor_.complete(token_,success && valid,now);
    }
  }

  // Byte-for-byte descriptor parts from successful unshifted replay48f2a9bf.
  inline static constexpr std::uint8_t kHeader[]={
    0x05,0x0D,0x09,0x04,0xA1,0x01,0x85,0x01,
    0x15,0x00,0x25,0x01,0x35,0x00,0x45,0x00,0x55,0x00,0x65,0x00,
    0x75,0x01,0x95,0x02,
  };
  inline static constexpr std::uint8_t kContact[]={
    0xA4,0x09,0x22,0xA1,0x02,0x09,0x42,0x09,0x47,0x81,0x02,
    0x95,0x06,0x81,0x03,0x09,0x51,0x25,0x7F,0x75,0x08,0x95,0x01,0x81,0x02,
    0x05,0x01,0x09,0x01,0xA1,0x00,0x09,0x30,0x09,0x31,
    0x26,0x10,0x27,0x75,0x10,0x95,0x02,0x81,0x02,0xC0,0xB4,0xC0,
  };
  inline static constexpr std::uint8_t kTail[]={
    0x09,0x54,0x25,3,0x75,0x08,0x95,0x01,0x81,0x02,
    0x85,0x02,0x09,0x55,0xB1,0x02,0xC0,
  };
  Executor& executor_;
  Adafruit_USBD_HID hid_;
  std::array<std::uint8_t,sizeof(kHeader)+kContacts*sizeof(kContact)+sizeof(kTail)> descriptor_{};
  Report expected_{};
  std::uint32_t token_=0; // published with expected_ by active_ release; same core only
  std::uint8_t instance_=0xff;
  std::atomic<std::uint32_t> active_{kIdle};
  std::atomic<bool> neutral_{false},callback_fault_{false};
  bool began_=false,was_usable_=false,reattach_=false;
  std::uint64_t reattach_at_us_=0;
};
} // namespace pico_stream
