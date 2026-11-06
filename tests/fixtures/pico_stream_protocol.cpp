#include "hardware/pico_stream/protocol.h"
#include <iostream>
#include <cassert>
#include <iomanip>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    using namespace pico_stream;
    if (argc > 1) {
        if(std::string(argv[1])=="crc-prefixes") {
            std::array<uint8_t,4096> data{};
            for(size_t i=0;i<data.size();++i) data[i]=uint8_t(i*37+(i>>8)*17);
            for(size_t n=0;n<=256;++n) std::cout<<std::hex<<crc32c(data.data(),n)<<'\n';
            for(size_t n:{size_t(511),size_t(1024),size_t(4096)})
                std::cout<<std::hex<<crc32c(data.data(),n)<<'\n';
            return 0;
        }
        const uint8_t known[] = {'1','2','3','4','5','6','7','8','9'};
        std::cout << std::hex << crc32c(known, sizeof(known)) << '\n';
        return 0;
    }
    // Native API invariants: failed decode never changes the caller's command;
    // failed encode never writes into an undersized output buffer.
    Command valid{};
    valid.session = 1;
    std::array<uint8_t, kMaxWire> wire{};
    const size_t wireSize = encode(valid, wire.data(), wire.size());
    assert(wireSize == 20);
    std::array<uint8_t, kMaxWire> sentinel{};
    sentinel.fill(0xaa);
    assert(encode(valid, sentinel.data(), wireSize - 1) == 0);
    for (auto byte : sentinel) assert(byte == 0xaa);
    Command unchanged{};
    unchanged.session = 0xabcdef;
    wire[wireSize - 2] ^= 1;
    assert(decode(wire.data(), wireSize - 1, unchanged) != Error::None);
    assert(unchanged.session == 0xabcdef);
    valid.session = 0;
    assert(encode(valid, wire.data(), wire.size()) == 0);
    Receiver receiver;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::vector<uint8_t> bytes;
        for (size_t i = 0; i + 1 < line.size(); i += 2)
            bytes.push_back(uint8_t(std::stoul(line.substr(i, 2), nullptr, 16)));
        size_t offset = 0;
        while (offset < bytes.size()) {
            const auto consumed = receiver.feed(bytes.data() + offset, bytes.size() - offset, 7, [](const ReceiveResult& result) {
                if (result.kind == ResultKind::Fault) { std::cout << "F\n"; return; }
                std::array<uint8_t, kMaxWire> encoded{};
                const size_t n = encode(result.command, encoded.data(), encoded.size());
                if (!n) { std::cout << "ENCODE_ERROR\n"; return; }
                std::cout << "C ";
                for (size_t j = 0; j < n; ++j) std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(encoded[j]);
                std::cout << '\n';
            });
            if (consumed == 0 || consumed > 7) return 2;
            offset += consumed;
        }
        std::cout << ".\n";
    }
}
