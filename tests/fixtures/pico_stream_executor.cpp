#include "hardware/pico_stream/executor.h"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>
#include <type_traits>
using namespace pico_stream;

static bool allow(const State&, const Action&, void*) { return true; } // fixture, NOT a live guard
static bool floor_only(const State&, const Action& a, void*) {
  for (const auto& c:a.contacts) if (c.down && c.y<2000) return false;
  return true;
}
static State touch(std::uint16_t x=1234, std::uint16_t y=5678) {
  State s{};s[0]={true,x,y};return s;
}
static std::vector<Event> drain(Executor& e) {
  std::vector<Event> v; Event ev;
  while(e.drain_event(ev)) v.push_back(ev);
  return v;
}
struct Backend {
  Executor& executor;
  explicit Backend(Executor& e):executor(e) {}
  bool available=true, immediate=true, success=true, contradict=false;
  SubmitResult result=SubmitResult::Accepted;
  std::uint64_t callback_time=std::numeric_limits<std::uint64_t>::max();
  std::vector<Report> reports;
  std::vector<std::uint32_t> tokens;
  bool ready() const { return available; }
  SubmitResult try_submit(std::uint32_t token,const Report& report) {
    tokens.push_back(token); reports.push_back(report);
    if(immediate && (result==SubmitResult::Accepted || contradict)) executor.complete(token,success,callback_time);
    return result;
  }
};
static void plan(Executor& e,std::initializer_list<Action> actions) {
  assert(e.replace_suffix(e.session(),e.revision(),4000,actions.begin(),actions.size(),0));
}
static void start(Executor& e) { assert(e.arm(1,0)); }

static void inactive_id_after_peer_lift() {
  for (std::size_t peer : {1u, 2u}) {
    Executor e({},allow); Backend b{e}; start(e);
    State both=touch(); both[peer]={true,6600,6800};
    plan(e,{{4000,touch()},{6000,both},{8000,touch()},{14000,{}}});
    for (unsigned at=4000;at<=14000;at+=2000) e.service(at,b);
    assert(b.reports.size()==6);
    for (std::size_t i=0;i<b.reports.size();++i) {
      const auto& report=b.reports[i];
      Report want{};
      want[0]=i<5?3:2; want[2]=0xd2; want[3]=4; want[4]=0x2e; want[5]=0x16;
#if defined(PICO_STREAM_DISTINCT_INACTIVE_IDS) && PICO_STREAM_DISTINCT_INACTIVE_IDS
      want[7]=1; want[13]=2;
#endif
      if (i==1 || i==2) {
        const auto p=peer*6;
        want[p]=i==1?3:2; want[p+1]=static_cast<std::uint8_t>(peer);
        want[p+2]=0xc8; want[p+3]=0x19; want[p+4]=0x90; want[p+5]=0x1a;
      }
      want[18]=(i==1 || i==2)?2:1;
      assert(report==want);
    }
  }
}

static void golden() {
  Executor e({},allow);Backend b{e}; start(e);
  State all=touch();all[1]={true,0,10000};all[2]={true,10000,0};
  plan(e,{{4000,all},{6000,touch(4321,8765)},{8000,{}}});
  e.service(4000,b);
  const Report want={3,0,0xd2,4,0x2e,0x16,3,1,0,0,0x10,0x27,3,2,0x10,0x27,0,0,3};
  assert(b.reports[0]==want);assert(!e.in_flight());assert(e.completed()[2].down);
  e.service(5000,b);assert(b.reports.size()==1); // ZOH, no interpolation
  e.service(6000,b);
  const Report mixed={3,0,0xe1,0x10,0x3d,0x22,2,1,0,0,0x10,0x27,2,2,0x10,0x27,0,0,3};
  assert(b.reports[1]==mixed);
  e.service(8000,b);
  const Report lift={2,0,0xe1,0x10,0x3d,0x22,0,0,0,0,0,0,0,0,0,0,0,0,1};
  assert(b.reports[2]==lift);assert(!e.completed()[0].down);
  auto events=drain(e);
  std::vector<EventKind> receipts;
  for(auto&v:events) if(v.token) receipts.push_back(v.kind);
  assert(receipts.size()==9);
  for(std::size_t i=0;i<9;i+=3) {
    assert(receipts[i]==EventKind::SubmitStarted);
    assert(receipts[i+1]==EventKind::Submitted);
    assert(receipts[i+2]==EventKind::Complete);
  }
  assert(kReportId==1);
}
static void busy_late() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{6000,{}}});
  b.available=false;e.service(4000,b);assert(e.armed());assert(b.reports.empty());
  e.service(6000,b);assert(!e.armed());assert(e.fault()==Fault::Late);
  b.available=true;e.service(8000,b);assert(b.reports.empty()); // never resurrect stale press
}
static void busy_recovery() {
  Config c;c.lateness_us=1000;
  Executor e(c,allow);Backend b{e};start(e);plan(e,{{4000,touch()},{8000,{}}});
  b.available=false;e.service(4000,b);b.available=true;e.service(4500,b);
  assert(b.reports.size()==1);assert(e.armed());assert(e.submitted()[0].down);
  e.service(6500,b);assert(b.reports.size()==1);
  e.service(8000,b);assert(b.reports.size()==2);assert(!e.completed()[0].down);
  Executor missed(c,allow);Backend bm{missed};start(missed);plan(missed,{{4000,touch()},{6000,{}}});
  bm.available=false;missed.service(4000,bm);bm.available=true;missed.service(6000,bm);
  assert(!missed.armed());assert(bm.reports.empty());
}
static void rejection() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()}});
  b.result=SubmitResult::Rejected;e.service(4000,b);
  assert(e.fault()==Fault::Rejected);assert(!e.submitted()[0].down);assert(!e.release_pending());
  Executor x({},allow);Backend bx{x};start(x);plan(x,{{4000,touch()},{8000,{}}});
  bx.result=SubmitResult::Busy;x.service(4000,bx);
  assert(x.armed() && x.queued()==2 && !x.submitted()[0].down);
  x.service(6000,bx);assert(x.fault()==Fault::Late);assert(bx.reports.size()==1);
}
static void cancel_down() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch(9000,8000)},{8000,touch(7000,6000)}});
  b.immediate=false;e.service(4000,b);const auto token=b.tokens.back();
  e.cancel(1,4001);assert(!e.armed() && e.release_pending());
  e.service(5000,b);assert(b.reports.size()==1); // cannot retract in-flight DOWN
  e.complete(token,true);b.immediate=true;b.available=false;e.service(6000,b);
  assert(e.release_pending());assert(b.reports.size()==1);
  b.available=true;e.service(8000,b);assert(b.reports.size()==2);
  assert(b.reports.back()[0]==2 && b.reports.back()[2]==0x28 && b.reports.back()[3]==0x23);
  assert(b.reports.back()[4]==0x40 && b.reports.back()[5]==0x1f);
  assert(!e.release_pending());e.service(10000,b);assert(b.reports.size()==2);
}
static void cancel_lift() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{6000,{}}});
  e.service(4000,b);b.immediate=false;e.service(6000,b);
  const auto lift_token=b.tokens.back();e.cancel(1,6001);
  assert(e.release_pending());e.complete(lift_token,true);b.immediate=true;e.service(8000,b);
  assert(!e.release_pending());assert(b.reports.size()==2); // completed lift is enough
}
static void failed_lift_retry() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{6000,{}}});
  e.service(4000,b);b.success=false;e.service(6000,b);
  assert(!e.armed() && e.release_pending());assert(!e.submitted()[0].down);
  b.success=true;e.service(8000,b);
  assert(b.reports.size()==3);assert(b.reports[1]==b.reports[2]);
  assert(b.reports.back()[0]==2 && b.reports.back()[18]==1);
  assert(!e.release_pending());
}
static void wrong_callback() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{8000,touch(5000,5000)}});
  b.immediate=false;e.service(4000,b);const auto token=b.tokens.back();
  e.complete(token+99,true);e.service(5000,b);
  assert(e.fault()==Fault::CompletionProtocol && e.in_flight() && e.release_pending());
  e.complete(token,true);b.immediate=true;e.service(6000,b);
  assert(b.reports.size()==2 && b.reports.back()[0]==2);
  assert(!e.release_pending());
}
static void contradictory() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()}});
  b.contradict=true;b.result=SubmitResult::Rejected;e.service(4000,b);
  assert(e.fault()==Fault::CompletionProtocol && e.release_pending());
  b.contradict=false;b.result=SubmitResult::Accepted;e.service(6000,b);
  assert(b.reports.size()==2 && b.reports.back()[0]==2 && !e.release_pending());
}
static void reservation() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{6000,touch(3000,4000)},{8000,{}}});
  Reservation r;assert(e.freeze_before(1,e.revision(),6000,0,r));
  assert(r.prefix_count==1 && r.prefix[0].timestamp_us==4000);
  Action replacement[]={{6000,{}},{8000,touch(7000,7000)}};
  assert(e.replace_suffix(1,r.revision,6000,replacement,2,0)); // F IS replaceable
  assert(!e.replace_suffix(1,r.revision,6000,replacement,2,0)); // old reservation
  Reservation fresh;assert(e.freeze_before(1,e.revision(),6000,0,fresh));
  assert(!e.replace_suffix(1,fresh.revision,4000,replacement,2,0)); // immutable prefix
  e.service(4000,b);assert(b.reports[0][0]==3);
  e.service(6000,b);assert(b.reports[1][0]==2);
  e.service(8000,b);assert(b.reports[2][0]==3 && b.reports[2][2]==0x58);
}
static void admission() {
  Executor e({},allow);start(e);
  Action ok[]={{4000,touch(0,0)},{6000,{}}};
  assert(e.replace_suffix(1,e.revision(),4000,ok,2,0));
  const auto revision=e.revision();
  Action bad[]={{8000,touch(10001,0)}};
  assert(!e.replace_suffix(1,revision,4000,bad,1,0));assert(e.queued()==2 && e.revision()==revision);
  Action unordered[]={{8000,touch()},{6000,{}}};
  assert(!e.replace_suffix(1,revision,4000,unordered,2,0));assert(e.queued()==2);
  Action fractional[]={{16667,touch()}}; // host must ceil quantize and report error
  assert(!e.replace_suffix(1,revision,4000,fractional,1,0));
  assert(!e.replace_suffix(1,revision,4000,ok,2,1)); // whole late/guard violation
  Executor guarded({},floor_only);start(guarded);
  assert(!guarded.replace_suffix(1,guarded.revision(),4000,ok,2,0));
  Executor no_live_guard;start(no_live_guard);
  assert(!no_live_guard.replace_suffix(1,no_live_guard.revision(),4000,ok,2,0));
  Action too_many[33]{};
  assert(!e.replace_suffix(1,revision,4000,too_many,33,0));
  // Coordinates are integers: no NaN/Inf can be represented at this boundary.
  static_assert(std::is_integral<decltype(Contact::x)>::value,"integer coordinate contract");
}
static void session_and_watchdog() {
  Config c;c.watchdog_us=10000;
  Executor e(c,allow);Backend b{e};start(e);plan(e,{{4000,touch()},{12000,{}}});
  e.service(4000,b);assert(!e.renew(1,10000));assert(e.fault()==Fault::Watchdog);
  e.service(10000,b);assert(!e.release_pending());drain(e);
  assert(!e.arm(1,12000));assert(e.arm(2,12000));
  Action old[]={{18000,touch()}};
  assert(!e.replace_suffix(1,e.revision(),18000,old,1,12000));
  assert(e.armed() && e.session()==2 && e.queued()==0);
}
static void pending_timeout() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{10000,{}}});
  b.immediate=false;e.service(4000,b);auto token=b.tokens.back();
  e.service(24000,b);assert(!e.armed() && e.in_flight() && e.release_pending());
  e.complete(token,true);b.immediate=true;e.service(26000,b);
  assert(b.reports.size()==2 && b.reports.back()[0]==2 && !e.release_pending());
}
static void ledger() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()}});e.service(4000,b);
  // Fill ledger without clock advancement. Reservation updates cannot erase it.
  for(int i=0;i<150 && e.armed();++i) {
    Reservation r;e.freeze_before(1,e.revision(),10000,4000,r);
  }
  assert(e.fault()==Fault::TelemetryOverflow && e.release_pending());
  e.service(6000,b);assert(b.reports.size()==1); // no unrecorded submission
  auto receipts=drain(e);assert(receipts.size()<=kEventCapacity);
  bool saw_fault=false;for(auto&v:receipts) saw_fault|=v.fault==Fault::TelemetryOverflow;
  assert(saw_fault);e.service(8000,b);assert(b.reports.size()==2 && !e.release_pending());
}
static void underrun() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()}});
  e.service(4000,b);e.service(6000,b);
  assert(e.fault()==Fault::Underrun && !e.armed());
  assert(b.reports.size()==2 && b.reports.back()[0]==2);
}
static void clock_and_disconnect() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{10000,{}}});
  e.service(4000,b);e.service(3999,b);assert(e.fault()==Fault::ClockReversed);
  e.service(6000,b);assert(!e.release_pending());
  Executor x({},allow);Backend bx{x};start(x);plan(x,{{4000,touch()},{10000,{}}});
  bx.immediate=false;x.service(4000,bx);auto token=bx.tokens.back();
  x.disconnected(5000);assert(x.fault()==Fault::Disconnected && x.in_flight());
  x.complete(token,false);bx.immediate=true;x.service(6000,bx);
  assert(bx.reports.size()==2 && bx.reports.back()[0]==2);
}
static void replacement_during_frozen_execution() {
  Executor e({},allow);Backend b{e};start(e);
  plan(e,{{4000,touch()},{6000,touch(2000,3000)},{10000,{}}});
  Reservation r;assert(e.freeze_before(1,e.revision(),8000,0,r));
  e.service(4000,b);assert(e.revision()==r.revision);
  // Inference can finish while immutable prefix executes; no spurious stale rev.
  Action suffix[]={{8000,{}},{10000,touch(5000,5000)},{12000,{}}};
  assert(e.replace_suffix(1,r.revision,8000,suffix,3,4000));
  e.service(6000,b);assert(b.reports.back()[0]==3);
  e.service(8000,b);assert(b.reports.back()[0]==2);
  e.service(10000,b);assert(b.reports.back()[0]==3);
  e.service(12000,b);assert(b.reports.back()[0]==2);
}
static void release_busy_and_failure() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{10000,{}}});
  e.service(4000,b);e.cancel(1,4001);
  b.result=SubmitResult::Busy;e.service(6000,b);
  assert(e.release_pending() && !e.in_flight());
  b.result=SubmitResult::Rejected;e.service(8000,b);assert(e.release_pending());
  b.result=SubmitResult::Accepted;b.success=false;e.service(10000,b);
  assert(e.release_pending());
  b.success=true;e.service(12000,b);assert(!e.release_pending());
  for(std::size_t i=1;i<b.reports.size();++i) {
    assert(b.reports[i]==b.reports[1]);assert(b.reports[i][0]==2);
  }
}
static void capacity_and_quantization() {
  Executor e({},allow);Backend b{e};start(e);
  Action actions[32]{};
  for(std::size_t i=0;i<32;++i) actions[i]={4000+i*2000,touch(static_cast<std::uint16_t>(i),0)};
  actions[31].contacts={};
  assert(e.replace_suffix(1,e.revision(),4000,actions,32,0));
  for(std::size_t i=0;i<32;++i) e.service(actions[i].timestamp_us,b);
  assert(b.reports.size()==32 && !e.completed()[0].down);
  Executor rational({},allow);Backend br{rational};start(rational);
  const std::uint64_t raw60Hz[]={16667,33334,50000};
  Action quantized[3]{};
  for(std::size_t i=0;i<3;++i) {
    auto rounded=((raw60Hz[i]+1999)/2000)*2000;
    assert(rounded>=raw60Hz[i] && rounded-raw60Hz[i]<2000);
    quantized[i]={rounded,i==2?State{}:touch()};
  }
  assert(rational.replace_suffix(1,rational.revision(),4000,quantized,3,0));
  for(const auto&a:quantized) rational.service(a.timestamp_us,br);
  assert(br.reports.size()==3 && !rational.completed()[0].down);
}
static void local_repeat_cadence() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch(1111,2222)},{12000,{}}});
  for(std::uint64_t now=4000;now<=12000;now+=2000) e.service(now,b);
  assert(b.reports.size()==5);
  for(std::size_t i=1;i<4;++i) assert(b.reports[i]==b.reports[0]);
  assert(b.reports[4][0]==2 && b.reports[4][2]==(1111&255));
  auto events=drain(e);unsigned repeats=0;
  for(const auto&v:events) if(v.kind==EventKind::Submitted && v.repeat) ++repeats;
  assert(repeats==3 && e.omitted_repeats()==0);
  e.service(14000,b);assert(b.reports.size()==5 && !e.armed());
}
static void omit_only_confirmed_neutral_repeats() {
  Config c; c.omit_neutral_repeats=true;
  Executor e(c,allow); Backend b{e}; start(e);
  State all=touch(); all[1]={true,6000,6500}; all[2]={true,900,4100};
  State moved=all; moved[0].x=3000;
  plan(e,{{4000,{},true,0},{20000,{},true,0},{22000,all,true,7},
          {28000,moved,true,0},{30000,{},true,0},{40000,{},true,0}});
  for(unsigned at=4000;at<=40000;at+=2000) e.service(at,b);
  assert(e.armed() && !e.in_flight() && !e.release_pending());
  const std::array<std::uint64_t,9> times{4000,20000,22000,24000,26000,28000,30000,32000,40000};
  assert(b.reports.size()==times.size());
  assert(b.reports[0][18]==0 && b.reports[1][18]==0);
  assert(b.reports[2][18]==3 && b.reports[2]==b.reports[3] && b.reports[2]==b.reports[4]);
  assert(b.reports[5][18]==3 && b.reports[5][2]==(3000&255));
  assert(b.reports[6][18]==3 && b.reports[6][0]==2 && b.reports[6][6]==2 && b.reports[6][12]==2);
  // Exactly one clean all-up report follows the actual all-finger lift.
  assert(b.reports[7][18]==0 && b.reports[8]==b.reports[7]);
  auto events=drain(e);std::size_t submitted=0,completed=0;
  std::uint64_t omitted=0;
  for(const auto& v:events) {
    if(v.kind==EventKind::Submitted) {
      assert(v.timestamp_us==times[submitted] && v.token==submitted+1);
      ++submitted;
    }
    if(v.kind==EventKind::Complete) { assert(v.token==completed+1); ++completed; }
    if(v.kind==EventKind::RepeatOmitted) { assert(v.repeat && v.token==0); omitted+=v.omitted; }
  }
  assert(submitted==times.size() && completed==times.size());
  assert(omitted==10 && e.omitted_repeats()==10);
  e.service(42000,b); assert(e.fault()==Fault::Underrun);

  // Default behavior and legacy actions are unmodified.
  for(bool opt_in : {false,true}) {
    Config old; old.omit_neutral_repeats=opt_in;
    Executor unchanged(old,allow);Backend ub{unchanged};start(unchanged);
    plan(unchanged,{{4000,{},!opt_in,0},{12000,{},!opt_in,0}});
    for(unsigned at=4000;at<=12000;at+=2000) unchanged.service(at,ub);
    assert(ub.reports.size()==5 && unchanged.omitted_repeats()==0);
  }
}

static void omission_prevents_idle_usb_transfer_blocking_press() {
  for(bool opt_in : {false,true}) {
    Config c;c.omit_neutral_repeats=opt_in;c.lateness_us=500;
    Executor e(c,allow);Backend b{e};start(e);
    plan(e,{{4000,{},true,0},{8000,touch(),true,1},{10000,{},true,0},
            {16000,{},true,0}});
    e.service(4000,b);
    b.immediate=false;  // inject a stall only if a redundant idle report is submitted
    e.service(6000,b);
    b.immediate=true;e.service(8000,b);
    if(!opt_in) {
      assert(b.reports.size()==2 && e.in_flight());
      e.service(8600,b);assert(e.fault()==Fault::Late);
      e.complete(b.tokens.back(),true);e.service(10000,b);
      assert(b.reports.size()==2);  // no stale press after failure
    } else {
      assert(b.reports.size()==2 && b.reports.back()[0]==3 && e.armed());
      e.service(10000,b);assert(b.reports.back()[0]==2);
      e.service(12000,b);assert(b.reports.back()[18]==0);
      e.service(14000,b);assert(b.reports.size()==4);
      e.service(16000,b);assert(b.reports.size()==5 && e.armed());
    }
  }
}

static void omission_preserves_watchdog_and_real_cancel() {
  Config c;c.omit_neutral_repeats=true;c.watchdog_us=10000;
  Executor neutral(c,allow);Backend bn{neutral};start(neutral);
  plan(neutral,{{4000,{},true,0},{20000,{},true,0}});
  neutral.service(4000,bn);neutral.service(6000,bn);neutral.service(8000,bn);
  neutral.service(10000,bn);
  assert(neutral.fault()==Fault::Watchdog && !neutral.release_pending());
  assert(bn.reports.size()==1);

  Executor active(c,allow);Backend ba{active};start(active);
  plan(active,{{4000,{},true,0},{8000,touch(),true,1},{12000,{},true,0}});
  active.service(4000,ba);active.service(6000,ba);
  ba.immediate=false;active.service(8000,ba);
  auto pending=ba.tokens.back();
  active.cancel(1,8001);assert(active.release_pending() && active.in_flight());
  active.service(9000,ba);assert(ba.reports.size()==2);
  active.complete(pending,true);ba.immediate=true;
  active.service(10000,ba);
  assert(ba.reports.size()==3 && ba.reports.back()[0]==2 && !active.release_pending());

  // An accepted neutral report is not enough: its completion may still fail.
  Executor uncertain(c,allow);Backend bu{uncertain};start(uncertain);
  plan(uncertain,{{4000,{},true,0},{12000,{},true,0}});
  bu.immediate=false;uncertain.service(4000,bu);
  uncertain.service(6000,bu);assert(uncertain.in_flight() && bu.reports.size()==1);
  uncertain.complete(bu.tokens.back(),false);uncertain.service(8000,bu);
  assert(uncertain.fault()==Fault::TransferFailed && !uncertain.armed());
}

static void repeat_busy_recovery() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{16000,{}}});
  e.service(4000,b);b.available=false;
  e.service(6000,b);e.service(8000,b);e.service(10000,b);
  b.available=true;e.service(12000,b);
  assert(b.reports.size()==2 && b.reports[1]==b.reports[0]);
  assert(e.omitted_repeats()==3); // 6/8/10ms omitted; current12ms only once
  e.service(12000,b);assert(b.reports.size()==2); // no catch-up
  e.service(14000,b);e.service(16000,b);assert(b.reports.size()==4 && b.reports.back()[0]==2);
  Executor lift({},allow);Backend bl{lift};start(lift);plan(lift,{{4000,touch()},{10000,{}}});
  lift.service(4000,bl);bl.available=false;lift.service(6000,bl);lift.service(8000,bl);
  bl.available=true;lift.service(10000,bl);assert(bl.reports.size()==2 && bl.reports.back()[0]==2);
  assert(lift.omitted_repeats()==2); // due lift wins, not held motion recovery
}
static void source_lease() {
  Config c;c.watchdog_us=20000;c.source_age_us=15000;
  Executor e(c,allow);Backend b{e};start(e);
  Action a[]={{10000,touch()},{30000,{}}};
  assert(e.replace_suffix(1,e.revision(),10000,a,2,5000,1000));
  assert(e.fresh_source_us()==1000); // receive5ms did not renew to5ms
  assert(!e.refresh_from_source(1,999,6000));
  assert(!e.refresh_from_source(1,7000,6000));
  assert(e.refresh_from_source(1,2000,6000));
  e.service(10000,b);e.service(22000,b);assert(e.fault()==Fault::Watchdog);
  Executor stale(c,allow);start(stale);
  Action future[]={{30000,touch()}};
  assert(!stale.replace_suffix(1,stale.revision(),30000,future,1,18000,1000));
  assert(stale.queued()==0 && stale.fresh_source_us()==0);
}
static bool retained_path(const State& previous,const Action& next,void*) {
  // Fixture L-region path: both endpoints can be valid while diagonal crosses
  // its forbidden corner. Real receiver supplies its analytic rig policy.
  const auto&a=previous[0];const auto&b=next.contacts[0];
  if(!b.down) return true;
  if(b.x>=5000 && b.y<2000) return false;
  if(a.down) for(int i=0;i<=16;++i) {
    const int x=(int(a.x)*(16-i)+int(b.x)*i)/16;
    const int y=(int(a.y)*(16-i)+int(b.y)*i)/16;
    if(x>=5000 && y<2000) return false;
  }
  return true;
}
static void retained_predecessor_validation() {
  Executor e({},retained_path);Backend b{e};start(e);
  plan(e,{{4000,touch(1000,1000)},{6000,touch(1000,3000)},{8000,touch(8000,3000)},{10000,{}}});
  Reservation r;assert(e.freeze_before(1,e.revision(),6000,0,r));
  // Replacing from6ms must validate from retained4ms state, not superseded6ms
  // forecast. New endpoint is valid but segment from4ms crosses forbidden gap.
  Action bad[]={{6000,touch(8000,2100)},{10000,{}}};
  auto revision=e.revision();
  assert(!e.replace_suffix(1,revision,6000,bad,2,0));
  assert(e.queued()==4 && e.revision()==revision);
  Action good[]={{6000,touch(1000,3500)},{8000,touch(8000,3000)},{10000,{}}};
  assert(e.replace_suffix(1,revision,6000,good,3,0));
  e.service(4000,b);e.service(6000,b);
  assert(e.submitted()[0].x==1000 && e.submitted()[0].y==3500);
}
static void completion_clock() {
  Executor e({},allow);Backend b{e};start(e);plan(e,{{4000,touch()},{10000,{}}});
  b.immediate=false;e.service(4000,b);const auto token=b.tokens.back();
  e.complete(token,true,4500);e.service(5500,b);
  auto events=drain(e);bool found=false;
  for(const auto&v:events) if(v.kind==EventKind::Complete) {
    assert(v.timestamp_us==4500 && v.completion_timestamp_known);found=true;
  }
  assert(found && e.completed()[0].down);
  Executor immediate({},allow);Backend bi{immediate};start(immediate);plan(immediate,{{4000,touch()}});
  bi.callback_time=4000;immediate.service(4000,bi);
  assert(!immediate.in_flight() && immediate.completed()[0].down);
  for(const auto&v:drain(immediate)) if(v.kind==EventKind::Complete)
    assert(v.completion_timestamp_known && v.timestamp_us==4000);
  Executor preempted({},allow);Backend bp{preempted};start(preempted);
  plan(preempted,{{4000,touch()},{10000,{}}});
  bp.callback_time=4500;preempted.service(4000,bp);
  assert(preempted.in_flight() && preempted.armed());
  assert(preempted.poll(4500) && !preempted.in_flight() && preempted.completed()[0].down);
  Executor future({},allow);Backend bf{future};start(future);
  plan(future,{{4000,touch()},{10000,{}}});
  bf.callback_time=100000;future.service(4000,bf);future.poll(24000);
  assert(!future.armed() && future.fault()==Fault::TransferFailed && future.in_flight());
  Executor stalled({},allow);Backend bs{stalled};start(stalled);
  plan(stalled,{{4000,touch()},{100000,{}}});
  bs.immediate=false;stalled.service(4000,bs);stalled.complete(bs.tokens.back(),true,30000);
  stalled.poll(30000);
  assert(!stalled.armed() && stalled.fault()==Fault::TransferFailed);
  assert(stalled.completed()[0].down && stalled.release_pending());
  Executor late_drain({},allow);Backend bd{late_drain};start(late_drain);
  plan(late_drain,{{4000,touch()},{100000,{}}});
  bd.immediate=false;late_drain.service(4000,bd);late_drain.complete(bd.tokens.back(),true,4500);
  late_drain.poll(30000);
  assert(late_drain.armed() && late_drain.fault()==Fault::None && late_drain.completed()[0].down);
  Executor unknown({},allow);Backend bu{unknown};start(unknown);plan(unknown,{{4000,touch()}});
  bu.immediate=false;unknown.service(4000,bu);unknown.complete(bu.tokens.back(),true);
  unknown.service(5500,bu);
  for(const auto&v:drain(unknown)) if(v.kind==EventKind::Complete)
    assert(!v.completion_timestamp_known && v.timestamp_us==5500);
  for(std::uint64_t badtime:{3999u}) {
    Executor bad({},allow);Backend bb{bad};start(bad);plan(bad,{{4000,touch()},{10000,{}}});
    bb.immediate=false;bad.service(4000,bb);bad.complete(bb.tokens.back(),true,badtime);
    bad.service(5000,bb);
    assert(bad.fault()==Fault::CompletionProtocol && !bad.armed() && bad.release_pending());
    assert(!bad.completed()[0].down); // invalid receipt cannot become observed history
    bb.immediate=true;bad.service(6000,bb);
    assert(bb.reports.size()==2 && bb.reports.back()[0]==2 && !bad.release_pending());
  }
}
int main(int argc,char**argv) {
  assert(argc==2);const std::string name=argv[1];
  if(name=="golden") golden();else if(name=="busy_late") busy_late();
  else if(name=="busy_recovery") busy_recovery();else if(name=="rejection") rejection();
  else if(name=="cancel_down") cancel_down();else if(name=="cancel_lift") cancel_lift();
  else if(name=="failed_lift_retry") failed_lift_retry();else if(name=="wrong_callback") wrong_callback();
  else if(name=="contradictory") contradictory();else if(name=="reservation") reservation();
  else if(name=="admission") admission();else if(name=="session_and_watchdog") session_and_watchdog();
  else if(name=="pending_timeout") pending_timeout();else if(name=="ledger") ledger();
  else if(name=="underrun") underrun();else if(name=="clock_and_disconnect") clock_and_disconnect();
  else if(name=="replacement_during_frozen_execution") replacement_during_frozen_execution();
  else if(name=="release_busy_and_failure") release_busy_and_failure();
  else if(name=="capacity_and_quantization") capacity_and_quantization();
  else if(name=="local_repeat_cadence") local_repeat_cadence();
  else if(name=="repeat_busy_recovery") repeat_busy_recovery();
  else if(name=="omit_only_confirmed_neutral_repeats") omit_only_confirmed_neutral_repeats();
  else if(name=="omission_prevents_idle_usb_transfer_blocking_press") omission_prevents_idle_usb_transfer_blocking_press();
  else if(name=="omission_preserves_watchdog_and_real_cancel") omission_preserves_watchdog_and_real_cancel();
  else if(name=="source_lease") source_lease();
  else if(name=="retained_predecessor_validation") retained_predecessor_validation();
  else if(name=="completion_clock") completion_clock();
  else if(name=="inactive_id_after_peer_lift") inactive_id_after_peer_lift();
  else return 2;
  std::cout<<name<<" passed\n";
}
