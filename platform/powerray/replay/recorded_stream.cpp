#include "platform/powerray/replay/recorded_stream.hpp"

#include <cstddef>
#include <ios>
#include <utility>

namespace xiaobots::powerray {

using nlohmann::json;

RecordedStream::RecordedStream(const RecordedDive& dive)
    : dive_(dive), rows_(dive_.FileFor("video_clock")), row_(rows_.Next()) {
    for (const json& interruption : dive_.manifest().at("video_interruptions")) {
        interruptions_.emplace(interruption.at("after_file"),
                               VideoStream{.at = dive_.ReplayTime(interruption.at("detected_host_us")),
                                           .what = VideoInterrupted{interruption.at("reason")}});
    }
    Advance();
}

void RecordedStream::Advance() {
    if (!row_ || row_->at("file") != file_) {
        // The recorder starts a new file whenever the camera was gone.
        if (auto interruption = interruptions_.extract(file_)) {
            next_ = std::move(interruption.mapped());
            return;
        }
        if (!row_) {
            next_.reset();
            return;
        }
        file_ = row_->at("file");
        bytes_ = std::ifstream(dive_.folder() / file_, std::ios::binary);
    }
    next_ = ReadPicture(*row_);
    row_ = rows_.Next();
}

VideoStream RecordedStream::ReadPicture(const json& row) {
    VideoUnit unit{.key = row.value("keyframe", false), .bytes = Bytes(row.at("length").get<std::size_t>())};
    bytes_.seekg(row.at("offset").get<std::streamoff>());
    bytes_.read(reinterpret_cast<char*>(unit.bytes.data()), static_cast<std::streamsize>(unit.bytes.size()));
    // If the app died during the dive, the end of the video can be missing.
    unit.bytes.resize(static_cast<std::size_t>(bytes_.gcount()));
    return {.at = dive_.ReplayTime(row.at("host_us")), .what = std::move(unit)};
}

}  // namespace xiaobots::powerray
