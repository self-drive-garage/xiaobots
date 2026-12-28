#include "platform/powerray/lichtblick/channels.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

#include "foxglove/error.hpp"

namespace xiaobots::powerray {

void Channels::Send(const TopicMessage& message) {
    auto found = channels_.find(message.topic);
    if (found == channels_.end()) {
        auto channel = foxglove::RawChannel::create(message.topic, "protobuf", *message.schema, context_);
        if (!channel) {
            throw std::runtime_error(message.topic + ": " + foxglove::strerror(channel.error()));
        }
        found = channels_.emplace(message.topic, *std::move(channel)).first;
    }
    const foxglove::FoxgloveError error =
        found->second.log(reinterpret_cast<const std::byte*>(message.data.data()), message.data.size(), message.utc_ns);
    if (error != foxglove::FoxgloveError::Ok) {
        throw std::runtime_error(message.topic + ": " + foxglove::strerror(error));
    }
}

}  // namespace xiaobots::powerray
