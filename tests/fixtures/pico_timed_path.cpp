// Actual packet decoder, bounded receiver, executor and deployed XR profile.
#include "hardware/pico_stream/receiver.h"
#include "hardware/pico_stream/xr_profile.h"
#include <cassert>
#include <vector>
using namespace pico_stream;

namespace {
Command window(uint32_t seq, uint32_t rev, uint32_t tick, uint32_t source) {
    Command c{};
    c.kind=Type::TimedReplace; c.session=1; c.seq=seq; c.start_tick=tick;
    c.expected_revision=rev; c.source_us=source; c.span_ticks=6;
    return c;
}
Command issue(StreamReceiver& rx, const Command& c, uint64_t now) {
    std::array<uint8_t,kMaxWire> wire{};
    const auto n=encode(c,wire.data(),wire.size());
    assert(n && rx.feed(wire.data(),n,n,now)==n);
    Command reply{};
    assert(rx.take_reply(reply));
    return reply;
}
void drain(Executor& executor) {
    Event e;
    while(executor.drain_event(e)) {}
}
struct Backend {
    Executor& executor;
    uint64_t now=0;
    std::vector<uint64_t> times{};
    std::vector<Report> reports{};
    bool ready() const { return true; }
    SubmitResult try_submit(uint32_t token,const Report& report) {
        assert(times.empty() || now-times.back()>=kStepUs);
        times.push_back(now); reports.push_back(report);
        executor.complete(token,true,now);
        return SubmitResult::Accepted;
    }
};
void shape_and_wire() {
    auto c=window(1,1,0,0);
    c.count=3;
    c.segments[0]={4, 999, 10100, 2000,5000,3000,6000};
    c.segments[1]={8,10100,17101,3000,6000,2000,7000};
    c.segments[2]={13,0,1999,3000,5000,3000,5000}; // separate one-slot stationary tap
    std::array<uint8_t,kMaxWire> wire{};
    const auto n=encode(c,wire.data(),wire.size());
    assert(n == 34u + 17u * c.count);
    Command copy;
    assert(decode(wire.data(),n-1,copy)==Error::None && copy.span_ticks==6 && copy.count==3);
    std::array<Action,kMaxWindowSlots> actions{};
    size_t count=0;
    assert(render_window(copy,4000,24000,actions,count));
    assert(count==10 && actions[0].contacts[0].x==2000 && actions[0].contacts[1].down);
    assert(!actions[1].contacts[1].down && actions[5].contacts[0].x==3000);
    assert(actions[8].contacts[0].x==2000 && !actions[9].contacts[0].down);
    assert(timed_coordinate(11,10,1,2)==10 && timed_coordinate(10,11,1,2)==10);
    assert(timed_coordinate(13,10,1,2)==12 && timed_coordinate(10,13,1,2)==12);
    assert(timed_coordinate(10000,0,1800000000u,3600000000u)==5000);
    c.segments[1].x0=3001; assert(!render_window(c,4000,24000,actions,count));
    c.segments[1].x0=3000; c.segments[2].x1=3001;
    assert(!render_window(c,4000,24000,actions,count)); // unrepresentable moving one-slot tap
    c.count=2;
    c.segments[0]={12,0,6000,3000,5000,3000,5000};
    c.segments[1]={12,6000,10000,3000,5000,3000,5000};
    assert(!render_window(c,4000,24000,actions,count)); // two contacts need an up slot
}
void protected_window() {
    Executor e({},xr_profile); StreamReceiver rx(e);
    assert(rx.begin(1,0,0));
    auto c=window(1,1,1,0);
    c.count=1;
    c.segments[0]={12,0,78000,300,4750,2000,1800}; // crosses top-left exclusion
    assert(issue(rx,c,0).kind==Type::Status && e.queued()==0 && e.revision()==1);
    c.seq++; c.segments[0]={14,0,78000,916,4118,920,4118}; // moving spin
    assert(issue(rx,c,0).kind==Type::Status && e.queued()==0);
    c.seq++; c.segments[0]={12,0,78000,5000,692,5500,2000}; // reset cannot be dragged
    assert(issue(rx,c,0).kind==Type::Status && e.queued()==0);
    c.seq++; c.segments[0]={12,0,4000,5000,692,5500,2000}; // no intermediate report to catch it
    assert(issue(rx,c,0).kind==Type::Status && e.queued()==0);
    c.seq++; c.segments[0]={12,-6000,78000,3500,4000,7000,8000}; // no down in retained prefix
    assert(issue(rx,c,0).kind==Type::Status && e.queued()==0);
    c.seq++; c.segments[0]={12,0,78000,3500,4000,7000,8000};
    c.count=2; c.segments[1]={14,15000,66000,916,4118,916,4118};
    const auto accepted=issue(rx,c,0);
    assert(accepted.kind==Type::Ack && e.queued()>=39);
    assert(issue(rx,c,0).queue_revision==accepted.queue_revision);
    const auto rev=e.revision();
    Command freeze{}; freeze.kind=Type::Reserve;freeze.session=1;freeze.seq=c.seq+1;
    freeze.expected_revision=rev;freeze.frozen_tick=4;
    assert(issue(rx,freeze,1).kind==Type::Ack);
    auto invalid=window(freeze.seq+1,e.revision(),3,2);
    assert(issue(rx,invalid,2).kind==Type::Status && e.revision()==rev+1);
    Backend backend{e};
    backend.now=18000; e.service(backend.now,backend);
    assert(backend.reports.size()==1 && backend.reports[0][0]==3);
    Command stop{};stop.kind=Type::Cancel;stop.session=1;stop.seq=invalid.seq+1;
    assert(issue(rx,stop,19000).kind==Type::Ack && !e.armed());
    backend.now=20000; e.service(backend.now,backend);
    assert(backend.reports.size()==2 && backend.reports[1][0]==2);
    // Lift retains the exact prior XY, and an old packet cannot rearm.
    for (int i=2;i<=5;++i) assert(backend.reports[0][i]==backend.reports[1][i]);
    assert(issue(rx,c,20000).kind==Type::Status);
}
void replacement_continuity() {
    Executor e({},xr_profile); StreamReceiver rx(e);
    assert(rx.begin(1,0,0));
    auto original=window(1,1,3,0);  // [50,150) ms, source duration 200 ms
    original.count=1;
    original.segments[0]={12,0,200000,3000,4000,7000,8000};
    assert(issue(rx,original,0).kind==Type::Ack);
    auto gap=window(2,e.revision(),10,0);
    assert(issue(rx,gap,0).kind==Type::Status && e.revision()==2);
    auto suffix=window(3,e.revision(),6,0);
    suffix.count=1;
    suffix.segments[0]={12,-50000,150000,5000,4000,7000,8000};
    assert(issue(rx,suffix,0).kind==Type::Status && e.revision()==2);
    suffix.seq++; suffix.segments[0].x0=3000;
    assert(issue(rx,suffix,0).kind==Type::Ack && e.revision()==3);
    Command v1{}; v1.kind=Type::Replace; v1.session=1; v1.seq=5; v1.start_tick=7;
    v1.count=1; v1.expected_revision=e.revision();
    assert(issue(rx,v1,0).kind==Type::Status && e.revision()==3);
}
void jitter_and_lease(bool moving) {
    Config cfg; cfg.lateness_us=500;
    Executor e(cfg,xr_profile); StreamReceiver rx(e); Backend backend{e};
    assert(rx.begin(1,0,0));
    uint32_t seq=0;
    uint64_t now=0;
    constexpr uint64_t onset=100000, duration=6000000;
    for (uint32_t tick=6; tick<375; tick+=3) {
        uint64_t begin=0; assert(rx.slot_us(tick,begin));
        auto c=window(++seq,e.revision(),tick,uint32_t(now));
        c.count=1; c.segments[0]={12,int32_t(int64_t(onset)-int64_t(begin)),
            int32_t(int64_t(onset+duration)-int64_t(begin)),2000,5000,
            uint16_t(moving?9000:2000),5000};
        // Do not send an unrelated segment in neutral windows.
        if (begin>=onset+duration) c.count=0;
        assert(issue(rx,c,now).kind==Type::Ack);
        while (now<begin-50000) {
            // IRQ-driven timer may advance one microsecond between clock reads.
            backend.now=timed_service_clock(e.next_timed_attempt_us(),[&]{return ++now;});
            e.service(backend.now,backend); drain(e);
            now+=6+(now%7);
        }
    }
    assert(e.armed() && backend.reports.size()>2900);
    // An unusable endpoint or starved loop faults the deadline without replaying missed slots.
    // The last refresh source can approach its watchdog age during the idle tail.
    assert(e.refresh_from_source(1,now,now));
    now=e.next_action_us()+501;
    backend.now=now; e.service(now,backend);
    assert(!e.armed() && e.fault()==Fault::Late);
}
}
int main() {
    shape_and_wire(); protected_window(); replacement_continuity(); jitter_and_lease(true); jitter_and_lease(false);
}
