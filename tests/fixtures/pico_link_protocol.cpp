#include "hardware/pico_stream/link_protocol.h"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
static void print(const pico_link::Message& m) {
    std::array<uint8_t,pico_link::kMaxWire> wire{};
    const auto size=pico_link::packet(m,wire.data(),wire.size());
    assert(size);
    std::cout<<"M ";
    for(size_t i=0;i<size;++i) std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(wire[i]);
    std::cout<<'\n';
}
int main(int argc,char**) {
    using namespace pico_link;
    Message m{}; m.host_nonce=2;
    std::array<uint8_t,kMaxWire> wire{};
    const size_t n=encode(m,wire.data(),wire.size()); assert(n==28);
    std::array<uint8_t,kMaxWire> guard{}; guard.fill(0xaa);
    assert(encode(m,guard.data(),n-1)==0);
    for(auto b:guard) assert(b==0xaa);
    Message untouched{}; untouched.seq=123;
    wire[n-2]^=1;
    assert(decode(wire.data(),n-1,untouched)!=Error::None && untouched.seq==123);
    if(argc>1) {
        m={}; m.kind=Type::Challenge; m.session=9; m.seq=7; m.host_nonce=2; m.boot_challenge=3; m.device_rx_us=0xfffffffffffffffeull; m.device_tx_us=0xffffffffffffffffull; m.neutral_flags=3; print(m);
        m={}; m.kind=Type::Event; m.session=9; m.seq=7; m.event_seq=0xfffffffffffffffeull;
        m.event.kind=pico_stream::EventKind::Complete; m.event.fault=pico_stream::Fault::TransferFailed;
        m.event.session=9; m.event.timestamp_us=0xffffffffffffffffull; m.event.action_us=0xfffffffffffffffeull; m.event.revision=0xfffffffffffffffdull; m.event.token=0xffffffffu;
        m.event.release=true; m.event.repeat=true; m.event.omitted=0xfffffffffffffffcull; m.event.completion_timestamp_known=true;
        m.event.contacts={pico_stream::Contact{true,0,10000},pico_stream::Contact{false,9999,1},pico_stream::Contact{true,5000,2500}}; print(m);
        return 0;
    }
    Receiver receiver;
    std::string line;
    while(std::getline(std::cin,line)) {
        std::vector<uint8_t> bytes;
        for(size_t i=0;i+1<line.size();i+=2) bytes.push_back(uint8_t(std::stoul(line.substr(i,2),nullptr,16)));
        size_t at=0;
        while(at<bytes.size()) {
            const size_t used=receiver.feed(bytes.data()+at,bytes.size()-at,7,[](const ReceiveResult& result) {
                if(result.kind==ResultKind::Fault) std::cout<<"F\n";
                else print(result.message);
            });
            assert(used && used<=7); at+=used;
        }
        std::cout<<".\n";
    }
}
