#pragma once

#include <cstdint>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/mavlink.hpp"

namespace xiaobots::powerray::testing {

/// Keeps everything that is sent to the rover, and can fail like a broken connection.
class FakeLink final : public RoverLink {
public:
    void Write(std::span<const std::uint8_t> bytes) override {
        if (broken) {
            throw std::system_error(std::make_error_code(std::errc::broken_pipe));
        }
        sent.emplace_back(bytes.begin(), bytes.end());
    }
    void Close() override { closed = true; }

    /// The frames since the last call.
    std::vector<Bytes> Take() { return std::exchange(sent, {}); }

    std::vector<Bytes> sent;
    bool broken = false;
    bool closed = false;
};

inline mavlink::Id IdOf(const Bytes& frame) { return static_cast<mavlink::Id>(frame.at(5)); }

inline Motion SticksIn(const Bytes& frame) { return mavlink::ReadSticks(mavlink::PayloadOf(frame)); }

}  // namespace xiaobots::powerray::testing
