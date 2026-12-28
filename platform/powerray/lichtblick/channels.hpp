#pragma once

#include <map>
#include <string>

#include "foxglove/channel.hpp"
#include "foxglove/context.hpp"
#include "platform/powerray/lichtblick/topics.hpp"

namespace xiaobots::powerray {

/// Passes messages on to one receiver, a live view or a file. Every topic is announced to it
/// when it is used for the first time.
class Channels {
public:
    /// Connects the receiver, which has to be created with it.
    const foxglove::Context& context() const { return context_; }

    void Send(const TopicMessage& message);

private:
    foxglove::Context context_ = foxglove::Context::create();
    std::map<std::string, foxglove::RawChannel> channels_;  // by topic
};

}  // namespace xiaobots::powerray
