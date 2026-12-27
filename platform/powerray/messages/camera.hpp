#pragma once

#include <cstdint>
#include <string>
#include <variant>

#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// One compressed picture as a complete piece of an MPEG transport stream, exactly as it
/// goes into a recording. Playback can start at any unit with `key` set.
struct VideoUnit {
    bool key = false;
    Bytes bytes;
};
struct VideoInterrupted {
    std::string reason;
};

/// The compressed video, in order, including the moments it stopped.
struct VideoStream {
    Time at{};
    std::variant<VideoUnit, VideoInterrupted> what;
};

/// One decoded picture, for the window and for policies. `at` is when it was decoded, not
/// when the camera took it.
struct VideoFrame {
    Time at{};
    std::uint64_t id = 0;
    int width = 0;
    int height = 0;
    Bytes rgb;  // width * height * 3
};

struct CameraStatus {
    std::string text = "Connecting";
};

}  // namespace xiaobots::powerray
