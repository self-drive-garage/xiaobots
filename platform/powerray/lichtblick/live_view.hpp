#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "foxglove/websocket.hpp"
#include "platform/powerray/lichtblick/channels.hpp"
#include "platform/powerray/lichtblick/topics.hpp"

namespace xiaobots::powerray {

/// Sends everything to the viewers that are connected right now, such as Lichtblick. They must
/// run on this computer, and they can only watch. One that is too slow misses messages.
class LiveView {
public:
    /// Port 0 takes any free one. Throws std::runtime_error if the port is not free.
    explicit LiveView(std::uint16_t port);

    /// Everything that is new. Viewers show all of it at the time of the newest message, or at
    /// the time before, so call this as soon as something happens.
    void Send(std::span<const TopicMessage> messages);

    std::uint16_t port() const { return server_.port(); }
    std::size_t viewers() const { return server_.clientCount(); }

private:
    Channels channels_;
    foxglove::WebSocketServer server_;
    std::uint64_t newest_ns_ = 0;
};

}  // namespace xiaobots::powerray
