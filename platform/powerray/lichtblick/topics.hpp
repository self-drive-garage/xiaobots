#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "foxglove/schema.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/clock.hpp"

namespace xiaobots::powerray {

/// One message for viewers, encoded with Protobuf.
struct TopicMessage {
    std::string topic;
    std::uint64_t utc_ns = 0;
    const foxglove::Schema* schema = nullptr;  // describes `data`, and never goes away
    std::string data;
    bool key_picture = false;  // the video can be shown from here on
};

/// Turns the app's messages into messages that Lichtblick and other viewers understand. The
/// README lists the topics.
class Topics {
public:
    /// `start` is the calendar time at which the app's clock was at zero.
    explicit Topics(runtime::UtcTime start) : start_(start) {}

    void Add(const VideoStream& video);
    void Add(const TelemetryRecord& record);
    void Add(const Event& event);
    void Add(const HelmState& helm);
    void Add(const HeadingEstimate& estimate);
    void Add(const MotionProposal& proposal);

    /// Some pictures never got here. Each one only describes what changed since the one
    /// before, so the video goes on with the next key picture.
    void SkipToKeyPicture() { video_complete_ = false; }

    /// Everything since the last call.
    std::vector<TopicMessage> Take() { return std::exchange(messages_, {}); }

    std::uint64_t UtcNanoseconds(Time time) const;

private:
    void Publish(std::string topic, Time at, TopicMessage message);

    const runtime::UtcTime start_;
    std::vector<TopicMessage> messages_;
    bool video_complete_ = false;
    Time last_picture_{-1};
    std::optional<Time> last_sticks_;
    std::string last_helm_;
    Time next_helm_{};
};

}  // namespace xiaobots::powerray
