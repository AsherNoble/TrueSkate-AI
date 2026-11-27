// Offline line-command harness linking real protocol/receiver/executor headers.
#include "hardware/pico_stream/receiver.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace pico_stream;

static bool point(const Contact& c) {
  return !c.down || ((c.x>=1200 && c.y>=1200 && c.y<=9000) ||
                     (c.x<=1200 && c.y>=4650 && c.y<=9000));
}
static bool usable(const State& before,const Action& action,void*) {
  for (std::size_t i=0;i<2;++i) {
    const auto& a=before[i]; const auto& b=action.contacts[i];
    if (!point(b)) return false;
    if (a.down && b.down && (a.x<1200)!=(b.x<1200)) {
      const auto y=double(a.y)+(double(b.y)-a.y)*(1200.-a.x)/(double(b.x)-a.x);
      if (y<4650.) return false; // exact missing L-corner crossing
    }
  }
  // Harness intentionally has no general spin authorization. Host adapter tests
  // validate labelled spin; a physical wrapper must import the current profile.
  return !action.contacts[2].down;
}
template<class Bytes> static std::string hex(const Bytes& bytes) {
  std::ostringstream out;
  for (auto b:bytes) out<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
  return out.str();
}
static std::vector<std::uint8_t> unhex(const std::string& text) {
  if (text.size()%2) throw std::runtime_error("odd hex");
  std::vector<std::uint8_t> out;
  for(std::size_t i=0;i<text.size();i+=2) out.push_back(std::uint8_t(std::stoul(text.substr(i,2),nullptr,16)));
  return out;
}
struct Backend {
  Executor& executor;
  bool available=true,immediate=true;
  std::uint64_t now=0;
  bool ready() const { return available; }
  SubmitResult try_submit(std::uint32_t token,const Report& report) {
    std::cout<<"{\"type\":\"report\",\"token\":"<<token<<",\"board_us\":"<<now
             <<",\"report_id\":1,\"hex\":\""<<hex(report)<<"\"}\n";
    if (immediate) executor.complete(token,true,now);
    return SubmitResult::Accepted;
  }
};
static const char* kind(EventKind k) {
  switch(k) {
    case EventKind::Submitted:return "submitted";
    case EventKind::Complete:return "completed";
    case EventKind::Busy:return "busy";
    case EventKind::SubmissionRejected:return "not_submitted";
    case EventKind::Disarmed:return "fault";
    case EventKind::UncertainFailure:return "uncertain";
    default:return "other";
  }
}
static void dump(Executor& e,StreamReceiver& r,std::uint64_t observed_at) {
  Event v;
  while(e.drain_event(v)) {
    std::cout<<"{\"type\":\"event\",\"kind\":\""<<kind(v.kind)<<"\",\"session\":"<<v.session
             <<",\"token\":"<<v.token<<",\"board_us\":"<<v.timestamp_us
             <<",\"observed_at_board_us\":"<<observed_at
             <<",\"callback_time_known\":"<<(v.completion_timestamp_known?"true":"false")
             <<",\"fault\":"<<int(v.fault)<<",\"contacts\":[";
    for(std::size_t i=0;i<kContacts;++i) {
      if(i) std::cout<<',';
      std::cout<<'['<<int(v.contacts[i].down)<<','<<v.contacts[i].x<<','<<v.contacts[i].y<<']';
    }
    std::cout<<"]}\n";
  }
  Command reply;
  while(r.take_reply(reply)) {
    std::array<std::uint8_t,kMaxWire> bytes{};
    auto n=encode(reply,bytes.data(),bytes.size());
    std::vector<std::uint8_t> wire(bytes.begin(),bytes.begin()+n);
    std::cout<<"{\"type\":\"reply\",\"hex\":\""<<hex(wire)<<"\"}\n";
  }
  std::cout<<"{\"type\":\"state\",\"armed\":"<<(e.armed()?"true":"false")
           <<",\"queued\":"<<e.queued()<<",\"revision\":"<<e.revision()
           <<",\"fault\":"<<int(e.fault())<<",\"source_us\":"<<e.fresh_source_us()<<"}\n";
}
int main() {
  Config cfg; cfg.watchdog_us=150000;
  Executor e(cfg,usable); StreamReceiver r(e); Backend backend{e};
  std::uint64_t observed_at=0;
  std::string line;
  while(std::getline(std::cin,line)) {
    std::istringstream input(line); std::string operation; input>>operation;
    if(operation=="begin") {
      std::uint64_t session,origin,now; input>>session>>origin>>now; observed_at=now;
      std::cout<<"{\"type\":\"begin\",\"ok\":"<<(r.begin(session,origin,now)?"true":"false")<<"}\n";
    } else if(operation=="feed" || operation=="feed_no_drain") {
      std::uint64_t now; std::size_t budget; std::string encoded; input>>now>>budget>>encoded; observed_at=now;
      auto bytes=unhex(encoded);
      std::cout<<"{\"type\":\"feed\",\"used\":"<<r.feed(bytes.data(),bytes.size(),budget,now)<<"}\n";
      if(operation=="feed_no_drain") continue;
    } else if(operation=="service") {
      input>>backend.now; observed_at=backend.now; e.service(backend.now,backend);
    } else if(operation=="busy") {
      int value; input>>value; backend.available=!value;
    } else if(operation=="delayed") {
      int value; input>>value; backend.immediate=!value;
    } else if(operation=="complete") {
      std::uint32_t token; std::uint64_t now; int success; input>>token>>now>>success;
      e.complete(token,success!=0,now);
    } else if(operation!="drain") return 2;
    dump(e,r,observed_at);
  }
}
