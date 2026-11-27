// Render Python-produced window packets through the firmware decoder and sampler.
#include "hardware/pico_stream/timed_path.h"
#include <iostream>
#include <string>
#include <vector>

using namespace pico_stream;

int main() {
    uint64_t begin, end;
    std::string hex;
    while (std::cin >> begin >> end >> hex) {
        std::vector<uint8_t> bytes;
        for (std::size_t i = 0; i < hex.size(); i += 2)
            bytes.push_back(uint8_t(std::stoul(hex.substr(i, 2), nullptr, 16)));
        Command command{};
        std::array<Action, kMaxWindowSlots> actions{};
        std::size_t count = 0;
        if (bytes.empty() || bytes.back() != 0 ||
            decode(bytes.data(), bytes.size() - 1, command) != Error::None ||
            !render_window(command, begin, end, actions, count)) return 1;
        std::size_t index = 0;
        for (auto slot = begin; slot < end; slot += kStepUs) {
            if (index + 1 < count && actions[index+1].timestamp_us == slot) ++index;
            const auto& state = actions[index].contacts;
            for (const auto& finger : state)
                std::cout << int(finger.down) << ' ' << finger.x << ' ' << finger.y << ' ';
        }
        std::cout << '\n';
    }
}
