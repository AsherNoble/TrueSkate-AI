// Compile the REAL experimental sketch and backend with host hardware boundaries.
#include "hardware/pico_stream/pico_stream.ino"
#include "hardware/pico_stream/bench_timing.h"
#include "hardware/pico_stream/bench_packet.h"
#include <hardware/watchdog.h>
#include <cassert>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void init() {
  fake_usb::completed=tud_hid_report_complete_cb;
  fake_usb::failed=tud_hid_report_failed_cb;
  setup();assert(startup_ok);
  assert(fake_uart::baud==2000000 && fake_uart::capacity==256);
  assert(fake_uart::tx_pin==0 && fake_uart::rx_pin==1);
  assert(executor_config().lateness_us==500);
#if PICO_STREAM_CDC_TELEMETRY
  assert(fake_watchdog::timeout_ms==1000 && fake_watchdog::pause_on_debug);
#else
  assert(fake_watchdog::timeout_ms==0 && fake_watchdog::updates==0);
#endif
}
static void connected() {fake_usb::mounted=true;backend.poll_link(fake_usb::now);}
static void drain_core() {pico_stream::Event e;while(executor.drain_event(e)) {}}
static void arm_plan() {
  assert(executor.arm(1,0));
  pico_stream::State down{};down[0]={true,5000,6000};
  const pico_stream::Action plan[]={{4000,down},{10000,{}}};
  assert(executor.replace_suffix(1,executor.revision(),4000,plan,2,0,0));
}
static void service(std::uint64_t now) {
  fake_usb::now=now;backend.poll_link(now);executor.service(now,backend);
}
static void finish(std::uint64_t now) {
  fake_usb::now=now;
  tud_hid_report_complete_cb(fake_usb::last_instance,fake_usb::last_report.data(),20);
}
static void feature_and_descriptor() {
  init();assert(fake_usb::product=="TrueSkate Pico Kick Replay" && fake_usb::interval==1);
  std::uint8_t count=0;
  assert(Adafruit_USBD_HID::get(2,HID_REPORT_TYPE_FEATURE,&count,1)==1 && count==3);
  assert(Adafruit_USBD_HID::get(2,HID_REPORT_TYPE_INPUT,&count,1)==0);
  assert(Adafruit_USBD_HID::get(1,HID_REPORT_TYPE_FEATURE,&count,1)==0);
  assert(Adafruit_USBD_HID::get(2,HID_REPORT_TYPE_FEATURE,nullptr,1)==0);
  for(auto b:fake_usb::descriptor) std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
  std::cout<<'\n';
}
static void immediate() {
  init();connected();arm_plan();fake_usb::immediate=true;service(4000);
  assert(!executor.in_flight() && executor.completed()[0].down);
  assert(fake_usb::last_id==1 && fake_usb::last_report[0]==1 && fake_usb::last_report[1]==3);
  assert(fake_usb::last_report[3]==0x88 && fake_usb::last_report[4]==0x13);
  service(10000);assert(executor.fault()==pico_stream::Fault::None);
  assert(fake_usb::last_report[1]==2 && fake_usb::last_report[3]==0x88 && fake_usb::last_report[4]==0x13);
  assert(!executor.completed()[0].down);
}
static void callback_filters() {
  init();connected();arm_plan();service(4000);assert(executor.in_flight());
  tud_hid_report_complete_cb(std::uint8_t(backend.instance()+1),fake_usb::last_report.data(),20);
  tud_hid_report_failed_cb(backend.instance(),HID_REPORT_TYPE_OUTPUT,fake_usb::last_report.data(),20);
  executor.poll(4100);assert(executor.in_flight() && executor.armed());
  finish(4200);executor.poll(4300);
  assert(!executor.in_flight() && executor.completed()[0].down);
  bool actual=false;pico_stream::Event event;
  while(executor.drain_event(event)) if(event.kind==pico_stream::EventKind::Complete) {
    assert(event.timestamp_us==4200 && event.completion_timestamp_known);actual=true;
  }
  assert(actual);
}
static void malformed(const std::string& which) {
  init();connected();arm_plan();service(4000);
  auto report=fake_usb::last_report;fake_usb::now=4100;
  if(which=="short") tud_hid_report_complete_cb(backend.instance(),report.data(),19);
  else if(which=="wrong_id") {report[0]=2;tud_hid_report_complete_cb(backend.instance(),report.data(),20);}
  else if(which=="wrong_payload") {report[3]^=1;tud_hid_report_complete_cb(backend.instance(),report.data(),20);}
  else if(which=="failed") tud_hid_report_failed_cb(backend.instance(),HID_REPORT_TYPE_INPUT,report.data(),0);
  else assert(false);
  executor.poll(4200);assert(!executor.armed() && executor.release_pending());
  assert(!executor.completed()[0].down);
  fake_usb::immediate=true;service(6000);
  assert(fake_usb::last_report[1]==2 && !executor.release_pending());
}
static void neutral() {
  init();connected();
  assert(!backend.neutral_confirmed());
  assert(backend.request_neutral(0)==pico_stream::SubmitResult::Accepted);
  assert(backend.bootstrap_pending() && !backend.neutral_confirmed());
  for(std::size_t i=1;i<20;++i) assert(fake_usb::last_report[i]==0);
  finish(100);assert(backend.neutral_confirmed() && !backend.bootstrap_pending());
  assert(!executor.in_flight() && executor.fault()==pico_stream::Fault::None);
  // No bootstrap token0 enters core receipts or could masquerade as a motion.
  pico_stream::Event event;assert(!executor.drain_event(event));
  fake_usb::suspended=true;backend.poll_link(200);
  assert(!backend.neutral_confirmed() && !backend.ready());
  fake_usb::suspended=false;backend.poll_link(300);
  assert(!backend.neutral_confirmed());
}
static void bootstrap_failure() {
  init();connected();assert(backend.request_neutral(0)==pico_stream::SubmitResult::Accepted);
  auto report=fake_usb::last_report;report[0]=2;fake_usb::now=100;
  tud_hid_report_complete_cb(backend.instance(),report.data(),20);
  backend.poll_link(200);assert(!backend.neutral_confirmed());
  assert(executor.fault()==pico_stream::Fault::Disconnected);
  drain_core();fake_usb::immediate=true;
  assert(backend.request_neutral(300)==pico_stream::SubmitResult::Accepted);
  assert(backend.neutral_confirmed());
}
static void disconnect_pending() {
  init();connected();arm_plan();service(4000);assert(executor.in_flight());
  fake_usb::mounted=false;backend.poll_link(4500);executor.poll(4500);
  assert(executor.fault()==pico_stream::Fault::Disconnected && !executor.in_flight());
  assert(executor.release_pending() && !executor.completed()[0].down);
  assert(!backend.neutral_confirmed() && !backend.ready());
  fake_usb::mounted=true;fake_usb::immediate=true;service(6000);
  assert(fake_usb::submits==2 && fake_usb::last_report[1]==2 && !executor.release_pending());
  assert(!executor.armed()); // reconnect never resumes queued DOWN
}
static void rejects() {
  init();connected();arm_plan();fake_usb::accept=false;service(4000);
  assert(executor.fault()==pico_stream::Fault::Rejected && !executor.in_flight());
  assert(!executor.submitted()[0].down && !executor.release_pending());
}
static void reenumeration() {
  fake_usb::mounted=true;init();assert(fake_usb::detach_count==1 && fake_usb::attach_count==0);
  backend.poll_link(9999);assert(fake_usb::attach_count==0);
  backend.poll_link(10000);assert(fake_usb::attach_count==1);
  assert(!backend.ready());connected();assert(backend.ready());
}
static void deadline_rx() {
  init();connected();arm_plan();fake_usb::immediate=true;
  assert(executor.next_action_us()==4000);
  assert(receive_window(3249) && !receive_window(3250) && !receive_window(4001));
  // Entire credited command plus reserved cancellation fits while RX is deferred.
  for(unsigned i=0;i<209;++i)fake_uart::rx.push_back(0x55);
  fake_usb::now=3250;loop();
  assert(fake_uart::reads==0 && fake_uart::rx.size()==209 && fake_usb::submits==0);
  fake_usb::now=3999;loop();assert(fake_uart::reads==0);
  fake_usb::now=4000;loop();
  assert(executor.armed() && executor.completed()[0].down && fake_usb::submits==1);
  assert(executor.next_action_us()==10000 && fake_uart::reads==32 && fake_uart::rx.size()==177);
  // Service still faults at unchanged cap if endpoint cannot take a due action.
  fake_usb::ready=false;fake_usb::now=10501;loop();
  assert(executor.fault()==pico_stream::Fault::Late && !executor.armed());
}
// Test-only synthetic time: cost is injected during the RX slice, not measured
// CPU time. Compare the real sketch to the earlier byte-only call pattern.
static unsigned phase_packet_cost=0;
static void phase_read(std::uint8_t byte) {
  fake_usb::now+=10+(byte==0?phase_packet_cost:0);
}
static void byte_only_driver() {
  auto& link=runtime();link.service(time_us_64(),backend);
  for(unsigned i=0;i<32 && Serial1.available();++i) {
    const auto byte=Serial1.read();
    link.feed(static_cast<std::uint8_t>(byte),time_us_64());
  }
  link.service(time_us_64(),backend);
}
static void deadline_phase(unsigned phase,unsigned packet_cost,bool guarded) {
  assert(phase<2000 && packet_cost<=2000);
  init();connected();arm_plan();fake_usb::immediate=true;
  pico_stream::Command command{};command.kind=pico_stream::Type::Replace;
  command.session=1;command.seq=1;command.count=12;command.expected_revision=1;
  std::array<std::uint8_t,pico_stream::kMaxWire> bytes{};
  const auto size=pico_stream::encode(command,bytes.data(),bytes.size());assert(size==189);
  phase_packet_cost=packet_cost;fake_uart::on_read=phase_read;
  const auto arrival=2000+phase;fake_usb::now=2000;bool injected=false;
  while(fake_usb::now<6000 && executor.armed()) {
    if(!injected && fake_usb::now>=arrival) {
      for (unsigned i = 0; i < size; ++i) {
        fake_uart::rx.push_back(bytes[i]);
      }
      injected = true;
    }
    if(guarded)loop();else byte_only_driver();
    fake_usb::now+=10;
  }
  if(executor.armed()) {
    assert(executor.completed()[0].down && fake_uart::reads==189 && fake_uart::rx.empty());
  } else assert(executor.fault()==pico_stream::Fault::Late);
  std::cout<<(executor.armed()?"on_time":"late")<<'\n';
}
static void sketch_budgets() {
  init();connected();fake_usb::immediate=true;
  pico_link::Message hello{};hello.kind=pico_link::Type::Hello;hello.host_nonce=123;hello.seq=1;
  std::array<std::uint8_t,pico_link::kMaxWire> bytes{};
  const auto length=pico_link::encode(hello,bytes.data(),bytes.size());assert(length);
  // Provide one complete HELLO followed by noise; repeated loops remain bounded.
  for(std::size_t i=0;i<length;++i) fake_uart::rx.push_back(bytes[i]);
  for(unsigned i=0;i<100;++i) fake_uart::rx.push_back(0x55);
  const auto before=fake_uart::reads;loop();
  assert(fake_uart::reads-before<=32 && fake_uart::tx.size()<=32);
  auto reads=fake_uart::reads,tx=fake_uart::tx.size();
  fake_usb::now=1000;loop();assert(fake_uart::reads-reads<=32 && fake_uart::tx.size()-tx<=32);
  // Hardware full means zero writes and no wait; consumer retains whole tail.
  fake_uart::tx_space=0;reads=fake_uart::reads;tx=fake_uart::tx.size();
  fake_usb::now=2000;loop();assert(fake_uart::reads-reads<=32 && fake_uart::tx.size()==tx);
  assert(!executor.armed());
}
static void physical_profile() {
  init();pico_stream::State prev{};pico_stream::Action next{};
  prev[0]={true,1000,4650};next.contacts[0]={true,5000,1000};
  assert(!xr_profile(prev,next,nullptr)); // protected top endpoint
  next.contacts[0]={true,5000,1500};assert(!xr_profile(prev,next,nullptr)); // missing corner
  next.contacts[0]={true,5000,7000};assert(xr_profile(prev,next,nullptr));
  next.contacts[2]={true,916,4118};assert(xr_profile(prev,next,nullptr));
  next.contacts[2]={true,387,3764};assert(xr_profile(prev,next,nullptr)); // inset corner
  next.contacts[2]={true,1445,4471};assert(xr_profile(prev,next,nullptr)); // opposite corner
  next.contacts[2]={true,386,4118};assert(!xr_profile(prev,next,nullptr)); // outside inset
  next.contacts[2]={true,916,4472};assert(!xr_profile(prev,next,nullptr));
  next.contacts[2]={true,1446,4118};assert(!xr_profile(prev,next,nullptr));
  prev[2]={true,916,4118};next.contacts[2]={true,917,4118};
  assert(!xr_profile(prev,next,nullptr)); // spin never moves while held
  next.contacts[2]={true,916,4118};assert(xr_profile(prev,next,nullptr));
  prev[2]={};
  prev={};next={};next.contacts[0]={true,5000,700};assert(!xr_profile(prev,next,nullptr)); // near reset: forbidden
  prev={};next={};next.contacts[0]={true,5000,692};assert(xr_profile(prev,next,nullptr)); // exact reset tap
  prev[0]={true,5000,692};assert(xr_profile(prev,next,nullptr)); // held in place
  prev[0]={true,5000,2000};assert(!xr_profile(prev,next,nullptr)); // no sliding onto reset
  prev={};next.contacts[1]={true,5000,5000};assert(!xr_profile(prev,next,nullptr)); // nothing else down
  prev={};next={};next.contacts[1]={true,5000,692};assert(!xr_profile(prev,next,nullptr)); // first finger only
}
static void edge_limit(bool at_limit) {
  init();connected();arm_plan();fake_usb::immediate=true;service(at_limit?4500:4501);
  if(at_limit) assert(executor.armed() && executor.completed()[0].down && fake_usb::submits==1);
  else assert(!executor.armed() && executor.fault()==pico_stream::Fault::Late && fake_usb::submits==0);
}
static void uart_overflow() {
  fake_uart::inject_overflow_irq=true;
  (void)Serial1.overflow();assert(fake_uart::overflow_would_starve==1);
  fake_uart::overflow_would_starve=0;
  (void)uart_overflowed();assert(fake_uart_irq::enabled);
  fake_uart_irq::enabled=false;(void)uart_overflowed();
  assert(!fake_uart_irq::enabled);fake_uart_irq::enabled=true;
  init();connected();arm_plan();fake_uart::overflow=true;
  fake_usb::now=1000;loop();
  assert(!executor.armed() && executor.fault()==pico_stream::Fault::Cancelled);
  assert(!fake_uart::overflow && fake_usb::submits<=1);
  assert(!fake_uart::overflow_would_starve && fake_uart_irq::enabled);
}
static void cdc_telemetry() {
  // Forced reset differs from an enable-caused watchdog timeout. Capture
  // before enabling this boot watchdog overwrites its distinguishing marker.
  watchdog_hw->reason=1;watchdog_hw->scratch[4]=0;watchdog_hw->scratch[2]=0x5453000du;
  fake_endpoint::inject=true;
  init();connected();fake_usb::immediate=true;
  pico_link::Message hello{};hello.kind=pico_link::Type::Hello;
  hello.host_nonce=123;hello.seq=1;
  std::array<std::uint8_t,pico_link::kMaxWire> bytes{};
  const auto length=pico_link::encode(hello,bytes.data(),bytes.size());
  for(std::size_t i=0;i<length;++i) fake_uart::rx.push_back(bytes[i]);
  fake_cdc::room=128;loop();
  assert(runtime().tx_size()==53 && fake_cdc::tx.empty());
  fake_cdc::connected=true;fake_cdc::room=0;loop();
  assert(runtime().tx_size()==53 && fake_cdc::tx.empty());
  // Advertised space can exceed the prefix actually accepted by the API.
  fake_cdc::room=128;fake_cdc::write_limit=8;loop();
  assert(runtime().tx_size()==45 && fake_cdc::tx.size()==8);
  fake_cdc::room=128;fake_cdc::write_limit=32;loop();
  assert(runtime().tx_size()==13 && fake_cdc::tx.size()==40);
  loop();assert(!runtime().tx_size() && fake_cdc::tx.size()==53);
  assert(fake_uart::tx.empty() && !executor.armed());
  pico_link::Message response;
  assert(pico_link::decode(fake_cdc::tx.data(),52,response)==pico_link::Error::None);
  assert(response.kind==pico_link::Type::Challenge && response.host_nonce==123);
  assert(fake_watchdog::updates>=5);
  fake_cdc::rx.push_back('?');
  for(unsigned i=0;i<32;++i) {fake_cdc::room=32;loop();}
  const std::string exported(fake_cdc::tx.begin()+53,fake_cdc::tx.end());
  assert(exported.rfind("\nPICO-TIMING,",0)==0 && exported.back()=='\n');
  assert(exported.size()==860 && fake_cdc::rx.empty() && !executor.armed());
  assert(exported.find("\nPICO-CYCLES,")==215);
  assert(exported.find("\nPICO-REBOOT,")==430);
  assert(exported.find("\nPICO-PACKET,")==645);
  assert(watchdog_enable_caused_reboot()); // current marker was overwritten
  const auto reset_hex=exported.substr(443,192);
  std::array<std::uint8_t,96> reset_bytes{};
  for(unsigned i=0;i<96;++i) reset_bytes[i]=std::stoul(reset_hex.substr(2*i,2),nullptr,16);
  assert(pico_stream::readLE(reset_bytes.data(),8)==1 &&
         pico_stream::readLE(reset_bytes.data()+8,8)==0 &&
         pico_stream::readLE(reset_bytes.data()+16,8)==0 &&
         pico_stream::readLE(reset_bytes.data()+24,8)==0x5453000du);
  assert(pico_stream::crc32c(reset_bytes.data(),96)==std::stoul(exported.substr(636,8),nullptr,16));
  assert(fake_endpoint::would_block==0 && fake_endpoint::irq_progress>0 && fake_irq::enabled);
}
#if PICO_STREAM_ADMISSION_BENCH
static void admission_cpu() {
  init();connected();fake_usb::immediate=true;
  fake_cdc::connected=true;fake_cdc::room=32;loop();
  const auto submitted=fake_usb::submits;
  fake_cdc::rx.push_back('!');
  for(unsigned i=0;i<12;++i) {fake_cdc::room=32;loop();}
  const std::string frame(fake_cdc::tx.begin(),fake_cdc::tx.end());
  assert(frame.size()==215 && frame.rfind("\nPICO-RXCOST,",0)==0);
  std::array<std::uint8_t,96> raw{};
  for(unsigned i=0;i<96;++i)raw[i]=std::stoul(frame.substr(13+2*i,2),nullptr,16);
  assert(pico_stream::readLE(raw.data(),8)==1 && pico_stream::readLE(raw.data()+8,8)==16);
  assert(pico_stream::crc32c(raw.data(),96)==std::stoul(frame.substr(206,8),nullptr,16));
  assert(fake_usb::submits==submitted && !executor.armed() && fake_cdc::rx.empty());
  // Requests cannot execute while the global motion executor is armed.
  arm_plan();fake_cdc::rx.push_back('!');fake_cdc::room=32;loop();
  assert(fake_cdc::rx.size()==1 && fake_usb::submits==submitted);
}
#endif
static void usb_preemption() {
  // Negative control: IRQ sees the endpoint mutex held by interrupted code.
  fake_endpoint::inject=true;fake_endpoint::probe();
  assert(fake_endpoint::would_block==1);
  fake_endpoint::would_block=0;
  init();connected();arm_plan();fake_usb::immediate=true;service(4000);
  assert(fake_endpoint::would_block==0 && fake_endpoint::irq_progress>0);
  assert(fake_irq::enabled && fake_irq::pending.empty());
  // Nested protection must restore the incoming interrupt state, not enable it.
  const auto previous=save_and_disable_interrupts();
  fake_usb::now=10000;service(10000);assert(!fake_irq::enabled);
  restore_interrupts(previous);assert(fake_irq::enabled);
}
static void timing_logic() {
  pico_bench::PacketTiming packet;
  packet.begin(189,100);packet.mark(0,110);packet.mark(1,140);
  packet.kind(1);packet.mark(2,190);packet.mark(3,200);packet.end(201);
  packet.service(210,0,false);packet.service(751,250,true);
  assert(packet.latched && packet.words[0]==751 && packet.words[1]==250 && packet.words[2]==210);
  assert(packet.words[3]==201 && packet.words[5]==189 && packet.words[6]==10 && packet.words[8]==50);
  packet.begin(20,800);packet.mark(0,900);packet.service(999,500,true);
  assert(packet.words[0]==751 && packet.words[3]==201);
  packet.reset();assert(!packet.latched && packet.previous_service==0);
  pico_bench::Timing t;
  t.begin(100);t.sample(pico_bench::Stage::Feed,110,140);
  t.finish(100,150,true,pico_stream::Fault::None);
  t.begin(300);t.sample(pico_bench::Stage::Feed,310,410);
  t.finish(300,420,true,pico_stream::Fault::None);
  t.begin(900);t.finish(900,1200,false,pico_stream::Fault::Late);
  assert(t.latched && t.fault_at==1200 && t.fault==pico_stream::Fault::Late);
  assert(t.spans[0].maximum==600 && t.spans[1].maximum==100);
  assert(t.spans[4].maximum==300);
  assert(t.fault_cycle[0].maximum==600 && t.fault_cycle[4].maximum==300);
  assert(t.fault_cycle[1].maximum==0);
  t.begin(999999);t.sample(pico_bench::Stage::Feed,0,999999);
  assert(t.spans[0].maximum==600 && t.spans[1].maximum==100);
  std::array<char,256> out{};assert(!t.format(out.data(),214));
  const auto n=t.format(out.data(),out.size());assert(n==215);
  std::array<std::uint8_t,96> raw{};
  for(unsigned i=0;i<96;++i) raw[i]=std::stoul(std::string(out.data()+13+2*i,2),nullptr,16);
  assert(pico_stream::readLE(raw.data(),8)==4 && pico_stream::readLE(raw.data()+8,8)==1200);
  assert(pico_stream::crc32c(raw.data(),raw.size())==std::stoul(std::string(out.data()+206,8),nullptr,16));
  t.finish(1000000,1000100,true,pico_stream::Fault::None);
  assert(!t.latched && t.fault_at==0 && t.spans[0].maximum==0);
}
#if PICO_STREAM_OPTICAL_MARKER
static void optical_marker() {
  init();connected();assert(fake_gpio::pin==25 && fake_gpio::output);
  assert(pico_optical_log.count==0 && fake_gpio::writes.size()==1 && !fake_gpio::writes[0]);
  arm_plan();service(4000);assert(pico_optical_log.count==0); // no submission flash
  finish(4200);executor.poll(4200);
  assert(pico_optical_log.count==1 && pico_optical_log.edges[0].level==1);
  assert(pico_optical_log.edges[0].callback_us==4200 && pico_optical_log.edges[0].before_us==4200);
  assert(pico_optical_log.edges[0].after_us==4200 && pico_optical_log.edges[0].x==5000);
  service(6200);finish(6300);executor.poll(6300);assert(pico_optical_log.count==1); // repeat
  service(10000);finish(10100);executor.poll(10100);
  assert(pico_optical_log.count==2 && pico_optical_log.edges[1].level==0);
  auto report=pico_stream::Report{};report[0]=3;report[2]=0x10;report[3]=0x27;
  for(unsigned i=0;i<130;++i) {
    report[0]=(i%2)?2:3;pico_optical::complete(100+i,report,11000+i);
  }
  assert(pico_optical_log.count==128 && pico_optical_log.overflow==1);
}
static void optical_bad_completion() {
  init();connected();arm_plan();service(4000);
  auto report=fake_usb::last_report;report[3]^=1;fake_usb::now=4200;
  tud_hid_report_complete_cb(backend.instance(),report.data(),20);
  executor.poll(4200);assert(pico_optical_log.count==0);
}
#endif
int main(int argc,char** argv) {
  assert(argc>=2);const std::string test=argv[1];
  if(test=="deadline_phase") {
    assert(argc==5);deadline_phase(std::stoul(argv[2]),std::stoul(argv[3]),std::stoul(argv[4])!=0);return 0;
  }
  assert(argc==2);
  if(test=="descriptor") {feature_and_descriptor();return 0;}
  if(test=="immediate") immediate();else if(test=="callback_filters") callback_filters();
  else if(test=="short" || test=="wrong_id" || test=="wrong_payload" || test=="failed") malformed(test);
  else if(test=="neutral") neutral();else if(test=="bootstrap_failure") bootstrap_failure();
  else if(test=="disconnect_pending") disconnect_pending();else if(test=="rejects") rejects();
  else if(test=="reenumeration") reenumeration();else if(test=="sketch_budgets") sketch_budgets();
  else if(test=="physical_profile") physical_profile();
  else if(test=="edge_at_limit") edge_limit(true);else if(test=="edge_past_limit") edge_limit(false);
  else if(test=="uart_overflow") uart_overflow();
  else if(test=="deadline_rx") deadline_rx();
  else if(test=="cdc_telemetry") cdc_telemetry();
  else if(test=="timing_logic") timing_logic();
  else if(test=="usb_preemption") usb_preemption();
#if PICO_STREAM_ADMISSION_BENCH
  else if(test=="admission_cpu") admission_cpu();
#endif
#if PICO_STREAM_OPTICAL_MARKER
  else if(test=="optical_marker") optical_marker();
  else if(test=="optical_bad_completion") optical_bad_completion();
#endif
  else return 2;
  std::cout<<test<<" passed\n";
}
