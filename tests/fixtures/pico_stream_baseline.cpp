// Reference is byte-for-byte hardware/pico_kick_replay/pico_kick_replay.ino from
// 48f2a9bfea1dff7d8b2716a8e937a6a094525bb8 (successful unshifted replay), also
// retained as tmp/investigate-pico-send/sketch_baseline.ino. Do not edit its
// send(), at(), routine, descriptor, coordinate arithmetic or lift semantics.
// Fake Arduino/USB boundaries below are host-only; no timing/hardware claim.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include "hardware/pico_stream/executor.h"

using std::max;
using hid_report_type_t = int;
constexpr int HID_REPORT_TYPE_FEATURE=3, LED_BUILTIN=25, HIGH=1, LOW=0, OUTPUT=1;
static std::uint64_t fake_us=0;
struct Captured {
  std::uint64_t timestamp_us;
  std::uint8_t report_id;
  std::array<std::uint8_t,19> payload;
};
static std::vector<Captured> original_reports;
static std::uint32_t millis() { return static_cast<std::uint32_t>(fake_us/1000); }
static void delay(unsigned ms) { fake_us+=std::uint64_t(ms)*1000; }
static void pinMode(int,int) {}
static void digitalWrite(int,int) {}
template<class T> static T constrain(T value,T low,T high) {
  return std::max(low,std::min(value,high));
}
class Adafruit_USBD_HID {
 public:
  bool ready() const { return true; }
  bool sendReport(std::uint8_t id,const void* data,std::uint16_t length) {
    assert(length==19);
    Captured value{fake_us,id,{}};
    std::memcpy(value.payload.data(),data,length);
    original_reports.push_back(value);
    return true;
  }
  void setPollInterval(int) {}
  void setReportDescriptor(const std::uint8_t*,std::size_t) {}
  template<class A,class B> void setReportCallback(A,B) {}
  void begin() {}
};
struct Device {
  bool mounted() const { return true; }
  void setProductDescriptor(const char*) {}
  void detach() {}
  void attach() {}
};
static Device TinyUSBDevice;
// Pytest supplies an EMPTY Adafruit_TinyUSB.h in its temporary compiler include
// path. All boundary definitions are above; the retained sketch stays unchanged.
#include "pico_replay_reference.ino"

static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,
              "reference requires IEEE754 float32, without host FMA contraction");
static bool reviewed_routine(const pico_stream::State&,const pico_stream::Action&,void*) {
  // Explicit OFFLINE fixture authority for this retained source. No reset helper
  // or setup()/loop()/hold() is executed. This is NOT a live rig admission guard.
  return true;
}
struct NewBackend {
  pico_stream::Executor& executor;
  std::vector<Captured> reports;
  explicit NewBackend(pico_stream::Executor& value):executor(value) {}
  bool ready() const { return true; }
  pico_stream::SubmitResult try_submit(std::uint32_t token,const pico_stream::Report& payload) {
    reports.push_back({fake_us,pico_stream::kReportId,payload});
    executor.complete(token,true,fake_us); // intentional callback-before-return
    return pico_stream::SubmitResult::Accepted;
  }
};
static void drain(pico_stream::Executor& executor,std::size_t& submitted,std::size_t& completed) {
  pico_stream::Event event;
  while(executor.drain_event(event)) {
    assert(event.kind!=pico_stream::EventKind::Disarmed);
    assert(event.kind!=pico_stream::EventKind::UncertainFailure);
    if(event.kind==pico_stream::EventKind::Submitted) {
      assert(!event.repeat);++submitted;
    }
    if(event.kind==pico_stream::EventKind::Complete) {
      assert(event.completion_timestamp_known);++completed;
    }
  }
}
int main() {
  std::uint32_t end=0;
  for(const Gesture& g:kRoutine) end=max(end,std::uint32_t(g.onset+g.t[g.n-1]));
  assert(end==2668 && kStepMs==2);
  // Original at()/send() calculate every healthy-path reference byte. The fake
  // clock is set externally at exact2ms opportunities, not advanced by millis().
  // Thus equality proves payload/healthy logical scheduling, not real-loop WCET.
  const Contact up={false,0,0};
  const std::uint32_t terminal_ms=end+14; // 5 idle samples after final explicit lift
  std::vector<pico_stream::Action> actions;
  for(std::uint32_t ms=0;ms<=terminal_ms;ms+=kStepMs) {
    fake_us=std::uint64_t(ms)*1000;
    const Contact contact=ms<=end+kStepMs ? at(ms):up;
    assert(send(contact));
    pico_stream::State state{};
    if(contact.down) {
      // Transport boundary only: the ORIGINAL send() independently constructs
      // expected HID bytes. Preserve its float32 multiply, truncation and clamp.
      state[0]={true,
        static_cast<std::uint16_t>(constrain(int(contact.x*10000),0,10000)),
        static_cast<std::uint16_t>(constrain(int(contact.y*10000),0,10000))};
    }
    actions.push_back({fake_us,state});
  }
  assert(!failed && original_reports.size()==1342 && actions.size()==1342);

  pico_stream::Config config;
  config.admission_guard_us=0; // reference starts at t=0; not a live sender default
  pico_stream::Executor executor(config,reviewed_routine);
  NewBackend backend(executor);
  assert(executor.arm(1,0));
  std::size_t admitted=0,submitted=0,completed=0,max_queued=0;
  drain(executor,submitted,completed);
  for(std::size_t i=0;i<actions.size();++i) {
    fake_us=actions[i].timestamp_us;
    // Refill without exceeding32 snapshots; all not-yet-submitted samples are
    // retained. Never trim an edge, concatenate an expired prefix, or batch-send.
    if(executor.queued()<=16 && admitted<actions.size()) {
      const auto count=std::min(pico_stream::kQueueCapacity-executor.queued(),actions.size()-admitted);
      assert(executor.replace_suffix(1,executor.revision(),actions[admitted].timestamp_us,
                                     actions.data()+admitted,count,fake_us,fake_us));
      admitted+=count;max_queued=std::max(max_queued,executor.queued());
    }
    executor.service(fake_us,backend);
    assert(executor.armed() && !executor.in_flight());
    assert(backend.reports.size()==i+1); // exactly one actual submission per opportunity
    drain(executor,submitted,completed);
  }
  assert(admitted==actions.size() && max_queued==32 && executor.queued()==0);
  assert(executor.telemetry_overflows()==0 && executor.omitted_repeats()==0);
  assert(submitted==actions.size() && completed==actions.size());
  assert(!executor.completed()[0].down && !executor.release_pending());

  std::size_t presses=0,lifts=0,empty=0;bool down=false;
  for(std::size_t i=0;i<original_reports.size();++i) {
    const auto& reference=original_reports[i];const auto& actual=backend.reports[i];
    assert(reference.report_id==1 && reference.report_id==actual.report_id);
    assert(reference.timestamp_us==actual.timestamp_us);
    assert(reference.payload==actual.payload); // EVERY byte, including unused slots
    if(reference.payload[0]==3 && !down) { ++presses;down=true; }
    if(reference.payload[0]==2) {
      assert(down && i);
      // Explicit lift retains the immediately preceding down report's position.
      for(std::size_t byte=2;byte<6;++byte)
        assert(reference.payload[byte]==original_reports[i-1].payload[byte]);
      assert(reference.payload[18]==1);++lifts;down=false;
    }
    if(!reference.payload[18]) ++empty;
  }
  assert(presses==6 && lifts==6 && empty>0);
  assert(backend.reports.back().payload==pico_stream::Report{});
  std::cout<<"{\"reports\":"<<actions.size()<<",\"presses\":"<<presses
           <<",\"lifts\":"<<lifts<<",\"empty_reports\":"<<empty
           <<",\"max_queued\":"<<max_queued
           <<",\"start_us\":0,\"terminal_us\":"<<fake_us
           <<",\"payload_mismatches\":0,\"time_mismatches\":0}"<<'\n';
}
