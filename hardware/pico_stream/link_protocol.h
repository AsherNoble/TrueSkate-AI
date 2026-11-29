#pragma once
// Experimental codec only: no live session authority, clock estimate or RNG.
// Reuses motion protocol v1 header/CRC, with distinct link types16+.
// Submitted+Complete at500Hz:1000*80B=80KB/s,40% of2Mbaud8N1.
// Other event kinds/control responses add traffic; caller budgets/filtering apply.
#include "protocol.h"
#include "executor.h"

namespace pico_link {
// The telemetry schema pins enum numbers independently of executor refactors.
static_assert(unsigned(pico_stream::EventKind::Armed)==0 &&
              unsigned(pico_stream::EventKind::Reserved)==1 &&
              unsigned(pico_stream::EventKind::Admitted)==2 &&
              unsigned(pico_stream::EventKind::RejectedPlan)==3 &&
              unsigned(pico_stream::EventKind::SubmitStarted)==4 &&
              unsigned(pico_stream::EventKind::Busy)==5 &&
              unsigned(pico_stream::EventKind::SubmissionRejected)==6 &&
              unsigned(pico_stream::EventKind::Submitted)==7 &&
              unsigned(pico_stream::EventKind::Complete)==8 &&
              unsigned(pico_stream::EventKind::RepeatOmitted)==9 &&
              unsigned(pico_stream::EventKind::UncertainFailure)==10 &&
              unsigned(pico_stream::EventKind::Disarmed)==11, "update link event schema explicitly");
static_assert(unsigned(pico_stream::Fault::None)==0 &&
              unsigned(pico_stream::Fault::Cancelled)==1 &&
              unsigned(pico_stream::Fault::Watchdog)==2 &&
              unsigned(pico_stream::Fault::Underrun)==3 &&
              unsigned(pico_stream::Fault::Late)==4 &&
              unsigned(pico_stream::Fault::Rejected)==5 &&
              unsigned(pico_stream::Fault::TransferFailed)==6 &&
              unsigned(pico_stream::Fault::CompletionProtocol)==7 &&
              unsigned(pico_stream::Fault::TelemetryOverflow)==8 &&
              unsigned(pico_stream::Fault::ClockReversed)==9 &&
              unsigned(pico_stream::Fault::Disconnected)==10, "update link fault schema explicitly");
constexpr uint8_t kVersion = pico_stream::kVersion;
constexpr size_t kMaxRaw = 254, kMaxEncoded = 255, kMaxWire = 256, kEventWire = 80;
constexpr uint8_t kSubmittedNeutral=1, kCompletedNeutral=2, kReleasePending=4, kInFlight=8;
enum class Type : uint8_t { Hello=16, Challenge=17, Ping=18, Pong=19, Arm=20, Armed=21, Event=22, Neutral=23 };
struct Message {
    Type kind = Type::Hello;
    uint64_t session = 0;
    uint32_t seq = 0;
    uint64_t host_nonce=0, boot_challenge=0, host_tx_us=0, device_rx_us=0, device_tx_us=0;
    uint64_t origin_us=0, device_us=0;
    uint8_t neutral_flags=0;
    uint64_t event_seq=0;
    pico_stream::Event event{};
};
enum class Error { None, Oversize, Cobs, Length, Crc, Version, Type, Fields };
enum class ResultKind { None, Message, Fault };
struct ReceiveResult { ResultKind kind=ResultKind::None; Error error=Error::None; Message message{}; };
inline bool empty_event(const pico_stream::Event& e) {
    if (uint8_t(e.kind) || uint8_t(e.fault) || e.timestamp_us || e.action_us || e.session || e.revision || e.token || e.release || e.repeat || e.omitted || e.completion_timestamp_known) return false;
    for (const auto& c:e.contacts) if (c.down || c.x || c.y) return false;
    return true;
}
inline Error validate(const Message& m) {
    if (m.neutral_flags & ~uint8_t(15)) return Error::Fields;
    // Nine optional scalar fields, in Message declaration order after seq.
    const uint64_t fields[]={m.host_nonce,m.boot_challenge,m.host_tx_us,m.device_rx_us,m.device_tx_us,m.origin_us,m.device_us,m.neutral_flags,m.event_seq};
    unsigned allowed=0;
    switch(m.kind) {
    case Type::Hello: allowed=1u<<0; if(m.session) return Error::Fields; break;
    case Type::Challenge: allowed=(1u<<0)|(1u<<1)|(1u<<3)|(1u<<4)|(1u<<7); if(!m.session) return Error::Fields; break;
    case Type::Ping: allowed=(1u<<0)|(1u<<1)|(1u<<2); break;
    case Type::Pong: allowed=(1u<<0)|(1u<<1)|(1u<<2)|(1u<<3)|(1u<<4); break;
    case Type::Arm: allowed=(1u<<0)|(1u<<1)|(1u<<5); if(!m.session) return Error::Fields; break;
    case Type::Armed: allowed=(1u<<0)|(1u<<1)|(1u<<5)|(1u<<6)|(1u<<7); if(!m.session) return Error::Fields; break;
    case Type::Neutral: allowed=(1u<<0)|(1u<<1)|(1u<<6)|(1u<<7); if(!m.session) return Error::Fields; break;
    case Type::Event: allowed=1u<<8; break;
    default: return Error::Type;
    }
    for(size_t i=0;i<9;++i) if(!(allowed&(1u<<i)) && fields[i]) return Error::Fields;
    if((allowed&1) && !m.host_nonce) return Error::Fields;
    if((allowed&2) && !m.boot_challenge) return Error::Fields;
    if(m.kind==Type::Event) {
        const auto& e=m.event;
        if(!m.event_seq || e.session!=m.session || unsigned(e.kind)>unsigned(pico_stream::EventKind::Disarmed) || unsigned(e.fault)>unsigned(pico_stream::Fault::Disconnected)) return Error::Fields;
        for(const auto& c:e.contacts) if(c.x>10000 || c.y>10000) return Error::Fields;
    } else if(!empty_event(m.event)) return Error::Fields;
    return Error::None;
}
namespace detail {
struct Writer {
    std::array<uint8_t,kMaxRaw> raw{}; size_t size=0;
    void put(uint64_t value,size_t n) { pico_stream::writeLE(raw.data()+size,value,n); size+=n; }
};
struct Reader {
    const uint8_t* raw; size_t at=14;
    uint64_t get(size_t n) { auto value=pico_stream::readLE(raw+at,n); at+=n; return value; }
};
} // detail
// Returns full wire length including delimiter,0 on invalid input/short buffer.
inline size_t encode(const Message& m,uint8_t* output,size_t capacity) {
    if(validate(m)!=Error::None) return 0;
    detail::Writer w;
    w.put(kVersion,1); w.put(uint8_t(m.kind),1); w.put(m.session,8); w.put(m.seq,4);
    switch(m.kind) {
    case Type::Hello: w.put(m.host_nonce,8); break;
    case Type::Challenge: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.device_rx_us,8); w.put(m.device_tx_us,8); w.put(m.neutral_flags,1); break;
    case Type::Ping: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.host_tx_us,8); break;
    case Type::Pong: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.host_tx_us,8); w.put(m.device_rx_us,8); w.put(m.device_tx_us,8); break;
    case Type::Arm: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.origin_us,8); break;
    case Type::Armed: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.origin_us,8); w.put(m.device_us,8); w.put(m.neutral_flags,1); break;
    case Type::Neutral: w.put(m.boot_challenge,8); w.put(m.host_nonce,8); w.put(m.device_us,8); w.put(m.neutral_flags,1); break;
    case Type::Event: {
        const auto& e=m.event;
        w.put(m.event_seq,8); w.put(unsigned(e.kind),1); w.put(unsigned(e.fault),1);
        w.put(unsigned(e.release)|(unsigned(e.repeat)<<1)|(unsigned(e.completion_timestamp_known)<<2),1);
        w.put(e.timestamp_us,8); w.put(e.action_us,8); w.put(e.revision,8); w.put(e.token,4); w.put(e.omitted,8);
        uint8_t mask=0; for(size_t i=0;i<3;++i) if(e.contacts[i].down) mask|=1u<<i;
        w.put(mask,1); for(const auto& c:e.contacts) { w.put(c.x,2); w.put(c.y,2); }
        break;
    }
    }
    const uint32_t crc=pico_stream::crc32c(w.raw.data(),w.size); w.put(crc,4);
    // Preflight upper bound protects caller output even for254 nonzero bytes.
    if(capacity<w.size+w.size/254+2) return 0;
    size_t at=1,codeAt=0; uint8_t code=1;
    for(size_t i=0;i<w.size;++i) {
        if(!w.raw[i]) { output[codeAt]=code; codeAt=at++; code=1; }
        else { output[at++]=w.raw[i]; if(++code==255) { output[codeAt]=code; codeAt=at++; code=1; } }
    }
    output[codeAt]=code; output[at++]=0; return at;
}
inline size_t packet(const Message& m,uint8_t* output,size_t capacity) { return encode(m,output,capacity); }
// Encoded packet WITHOUT zero delimiter; output remains unchanged on failure.
inline Error decode(const uint8_t* encoded,size_t size,Message& result) {
    if(!size || size>kMaxEncoded) return Error::Length;
    std::array<uint8_t,kMaxRaw> raw{}; size_t pos=0,used=0;
    while(pos<size) {
        const uint8_t code=encoded[pos++];
        if(!code || size_t(code-1)>size-pos) return Error::Cobs;
        for(unsigned i=1;i<code;++i) {
            if(!encoded[pos]) return Error::Cobs;
            if(used==kMaxRaw) return Error::Length;
            raw[used++]=encoded[pos++];
        }
        if(code!=255 && pos<size) { if(used==kMaxRaw) return Error::Length; raw[used++]=0; }
    }
    if(used<18) return Error::Length;
    if(pico_stream::crc32c(raw.data(),used-4)!=pico_stream::readLE(raw.data()+used-4,4)) return Error::Crc;
    if(raw[0]!=kVersion) return Error::Version;
    Message m{}; m.kind=Type(raw[1]); m.session=pico_stream::readLE(raw.data()+2,8); m.seq=uint32_t(pico_stream::readLE(raw.data()+10,4));
    size_t expected=0;
    switch(m.kind) {
    case Type::Hello: expected=26; break;
    case Type::Challenge: case Type::Armed: expected=51; break;
    case Type::Ping: case Type::Arm: expected=42; break;
    case Type::Pong: expected=58; break;
    case Type::Neutral: expected=43; break;
    case Type::Event: expected=78; break;
    default:return Error::Type;
    }
    if(used!=expected) return Error::Length;
    detail::Reader r{raw.data()};
    if(m.kind==Type::Hello) m.host_nonce=r.get(8);
    else if(m.kind==Type::Event) {
        auto& e=m.event; m.event_seq=r.get(8); e.kind=pico_stream::EventKind(r.get(1)); e.fault=pico_stream::Fault(r.get(1));
        const auto flags=r.get(1); if(flags&~uint64_t(7)) return Error::Fields;
        e.release=flags&1; e.repeat=flags&2; e.completion_timestamp_known=flags&4;
        e.timestamp_us=r.get(8); e.action_us=r.get(8); e.revision=r.get(8); e.token=uint32_t(r.get(4)); e.omitted=r.get(8); e.session=m.session;
        const auto mask=r.get(1); if(mask&~uint64_t(7)) return Error::Fields;
        for(size_t i=0;i<3;++i) { auto& c=e.contacts[i]; c.down=mask&(1u<<i); c.x=uint16_t(r.get(2)); c.y=uint16_t(r.get(2)); }
    } else {
        m.boot_challenge=r.get(8); m.host_nonce=r.get(8);
        switch(m.kind) {
        case Type::Challenge: m.device_rx_us=r.get(8); m.device_tx_us=r.get(8); m.neutral_flags=uint8_t(r.get(1)); break;
        case Type::Ping: m.host_tx_us=r.get(8); break;
        case Type::Pong: m.host_tx_us=r.get(8); m.device_rx_us=r.get(8); m.device_tx_us=r.get(8); break;
        case Type::Arm: m.origin_us=r.get(8); break;
        case Type::Armed: m.origin_us=r.get(8); m.device_us=r.get(8); m.neutral_flags=uint8_t(r.get(1)); break;
        case Type::Neutral: m.device_us=r.get(8); m.neutral_flags=uint8_t(r.get(1)); break;
        default: return Error::Type;
        }
    }
    const auto error=validate(m); if(error==Error::None) result=m; return error;
}
class Receiver {
    std::array<uint8_t,kMaxEncoded> storage_{}; size_t size_=0; bool overflow_=false;
public:
    ReceiveResult feed(uint8_t byte) {
        ReceiveResult result{};
        if(byte) {
            if(size_==kMaxEncoded) overflow_=true;
            else if(!overflow_) storage_[size_++]=byte;
            return result;
        }
        if(overflow_) result.error=Error::Oversize;
        else if(size_) result.error=decode(storage_.data(),size_,result.message);
        else return result;
        result.kind=result.error==Error::None?ResultKind::Message:ResultKind::Fault;
        size_=0; overflow_=false; return result;
    }
    template<class Callback> size_t feed(const uint8_t* data,size_t size,size_t budget,Callback callback) {
        const size_t n=size<budget?size:budget;
        for(size_t i=0;i<n;++i) { const auto result=feed(data[i]); if(result.kind!=ResultKind::None) callback(result); }
        return n;
    }
};
} // pico_link
