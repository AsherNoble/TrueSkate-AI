#pragma once
#include <vector>
#include <cstdint>
#include <deque>
namespace fake_cdc {
inline bool connected=false;
inline std::size_t room=0,flushes=0;
inline std::vector<std::uint8_t> tx;
inline std::deque<std::uint8_t> rx;
}
inline std::uint32_t tud_cdc_available() {return fake_cdc::rx.size();}
inline int tud_cdc_read_char() {auto b=fake_cdc::rx.front();fake_cdc::rx.pop_front();return b;}
inline bool tud_cdc_connected() {return fake_cdc::connected;}
inline std::uint32_t tud_cdc_write_available() {return fake_cdc::room;}
inline std::uint32_t tud_cdc_write(const void* bytes,std::uint32_t size) {
  assert(size==1 && fake_cdc::room);
  --fake_cdc::room;
  fake_cdc::tx.push_back(*static_cast<const std::uint8_t*>(bytes));
  return size;
}
inline std::uint32_t tud_cdc_write_flush() {++fake_cdc::flushes;return 0;}
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
enum hid_report_type_t { HID_REPORT_TYPE_INPUT=1,HID_REPORT_TYPE_OUTPUT=2,HID_REPORT_TYPE_FEATURE=3 };
namespace fake_usb {
inline bool mounted=false,suspended=false,ready=true,accept=true,immediate=false,fail=false;
inline std::uint64_t now=0;
inline std::string product;
inline std::vector<std::uint8_t> descriptor;
inline unsigned interval=0,detach_count=0,attach_count=0;
inline std::uint8_t instances=0,last_instance=0,last_id=0;
inline std::array<std::uint8_t,20> last_report{};
inline std::size_t submits=0;
inline void (*completed)(std::uint8_t,const std::uint8_t*,std::uint16_t)=nullptr;
inline void (*failed)(std::uint8_t,hid_report_type_t,const std::uint8_t*,std::uint16_t)=nullptr;
}
inline bool tud_suspended() { return fake_usb::suspended; }
struct FakeDevice {
  bool mounted() const { return fake_usb::mounted; }
  void setProductDescriptor(const char* value) { fake_usb::product=value; }
  void detach() { ++fake_usb::detach_count;fake_usb::mounted=false; }
  void attach() { ++fake_usb::attach_count; }
};
inline FakeDevice TinyUSBDevice;
class Adafruit_USBD_HID {
 public:
  static std::uint8_t getInstanceCount() { return fake_usb::instances; }
  void setPollInterval(std::uint8_t value) { fake_usb::interval=value; }
  void setReportDescriptor(const std::uint8_t* p,std::uint16_t n) {
    fake_usb::descriptor.assign(p,p+n);
  }
  using Get=std::uint16_t(*)(std::uint8_t,hid_report_type_t,std::uint8_t*,std::uint16_t);
  using Set=void(*)(std::uint8_t,hid_report_type_t,const std::uint8_t*,std::uint16_t);
  inline static Get get=nullptr;
  inline static Set set=nullptr;
  void setReportCallback(Get a,Set b) { get=a;set=b; }
  bool begin() { instance_=fake_usb::instances++;return true; }
  bool ready() { return fake_usb::ready; }
  bool sendReport(std::uint8_t id,const void* bytes,std::uint8_t size) {
    assert(size==19);++fake_usb::submits;fake_usb::last_id=id;
    fake_usb::last_instance=instance_;
    fake_usb::last_report[0]=id;std::memcpy(fake_usb::last_report.data()+1,bytes,size);
    if(fake_usb::immediate) {
      if(fake_usb::fail) fake_usb::failed(instance_,HID_REPORT_TYPE_INPUT,fake_usb::last_report.data(),20);
      else fake_usb::completed(instance_,fake_usb::last_report.data(),20);
    }
    return fake_usb::accept;
  }
 private:
  std::uint8_t instance_=0xff;
};
