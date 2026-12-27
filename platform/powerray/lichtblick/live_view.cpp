#include "platform/powerray/lichtblick/live_view.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

#include "foxglove/error.hpp"

namespace xiaobots::powerray {
namespace {

foxglove::WebSocketServer StartServer(const foxglove::Context& context, std::uint16_t port) {
    foxglove::WebSocketServerOptions options;
    options.context = context;
    options.name = "PowerRay";
    options.port = port;
    options.capabilities = foxglove::WebSocketServerCapabilities::Time;
    auto server = foxglove::WebSocketServer::create(std::move(options));
    if (!server) {
        throw std::runtime_error(server.error() == foxglove::FoxgloveError::Bind
                                     ? std::format("Another program uses port {}", port)
                                     : foxglove::strerror(server.error()));
    }
    return *std::move(server);
}

}  // namespace

LiveView::LiveView(std::uint16_t port) : server_(StartServer(channels_.context(), port)) {}

void LiveView::Send(std::span<const TopicMessage> messages) {
    // Viewers place everything at the last time that they were told. That keeps a replay right
    // at any speed. The time must not go back: they would take that for a new start. Tell it only
    // once for all messages: the server throws a viewer out if too many times wait for it.
    std::uint64_t newest_ns = newest_ns_;
    for (const TopicMessage& message : messages) {
        newest_ns = std::max(newest_ns, message.utc_ns);
    }
    if (newest_ns > newest_ns_) {
        newest_ns_ = newest_ns;
        server_.broadcastTime(newest_ns_);
    }
    for (const TopicMessage& message : messages) {
        channels_.Send(message);
    }
}

}  // namespace xiaobots::powerray
