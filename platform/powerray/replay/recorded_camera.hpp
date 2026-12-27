#pragma once

#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <variant>

#include "platform/powerray/camera/ffmpeg.hpp"
#include "platform/powerray/camera/picture_reader.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/replay/recorded_stream.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Takes the place of the camera in a replay: it shows the recorded pictures again, each at
/// the time at which it arrived during the dive.
///
/// Setting: "recording", the folder of one recording.
class RecordedCamera final : public runtime::Component {
public:
    explicit RecordedCamera(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override;

private:
    /// When a picture arrived, and what the camera's own clock said about it.
    struct Arrival {
        Time at{};
        std::optional<std::uint64_t> camera_time;
    };
    /// The recorder starts a new file whenever the camera was gone.
    struct File {
        std::string name;
        std::deque<Arrival> arrivals;
        std::optional<Arrival> last;
    };
    struct Moment {
        Time at{};
        std::variant<VideoFrame, CameraStatus> what;
    };

    std::optional<Moment> ReadNext();
    std::optional<VideoFrame> ReadPicture(File& file);
    void AddTimes(std::span<const std::uint8_t> text);
    void SetStatus(const CameraStatus& status);

    runtime::Output<VideoStream> stream_output_;
    runtime::Output<VideoFrame> frame_;
    runtime::Output<CameraStatus> status_;
    runtime::Output<SourceInfo> info_;

    const std::filesystem::path folder_;
    std::deque<File> files_;
    std::map<std::string, Moment> interruptions_;  // by the name of the file that ended
    std::optional<Moment> next_;
    std::optional<RecordedStream> stream_;  // if someone listens to it

    std::optional<Ffmpeg> ffmpeg_;
    PictureReader pictures_;
    std::deque<VideoFrame> waiting_frames_;
    std::string unfinished_line_;
    std::deque<std::uint64_t> waiting_times_;
    std::uint64_t frames_ = 0;
    std::string status_text_;
};

}  // namespace xiaobots::powerray
