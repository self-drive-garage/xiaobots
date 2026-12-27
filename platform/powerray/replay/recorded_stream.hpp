#pragma once

#include <fstream>
#include <map>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"

namespace xiaobots::powerray {

/// The compressed video of a recording, picture by picture, exactly as it came from the camera.
class RecordedStream {
public:
    explicit RecordedStream(const RecordedDive& dive);

    /// What comes next, or nullopt at the end.
    const std::optional<VideoStream>& next() const { return next_; }
    void Advance();

private:
    VideoStream ReadPicture(const nlohmann::json& row);

    RecordedDive dive_;
    RowReader rows_;
    std::optional<nlohmann::json> row_;                 // of the next picture
    std::map<std::string, VideoStream> interruptions_;  // by the name of the file that ended
    std::string file_;
    std::ifstream bytes_;
    std::optional<VideoStream> next_;
};

}  // namespace xiaobots::powerray
