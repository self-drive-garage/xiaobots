#pragma once

#include <cstdint>
#include <stop_token>
#include <string>
#include <thread>

#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {

/// Lets FFmpeg reach the camera through one chosen network adapter.
///
/// FFmpeg cannot be told which adapter to use, so it connects to a port on this computer
/// and the relay passes everything on. The camera sees the address of the chosen adapter,
/// so video that it sends by UDP goes straight to FFmpeg.
class Relay {
public:
    /// Throws std::system_error if no local port can be opened.
    Relay(system::Endpoint target, std::string interface);

    /// The port on 127.0.0.1 that leads to the target.
    std::uint16_t port() const { return listener_.port; }

private:
    class Bridge;
    void Run(const std::stop_token& stop);

    system::Endpoint target_;
    std::string interface_;
    system::Listener listener_;
    std::jthread thread_;
};

}  // namespace xiaobots::powerray
