#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <string>

#include "platform/powerray/camera/access_units.hpp"
#include "platform/powerray/camera/ffmpeg.hpp"
#include "platform/powerray/camera/picture_reader.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// A moving test picture, to try the app without a camera. It is compressed like the real
/// video, so everything that comes after it works the same way.
///
/// The pictures follow the app's clock, so a run on a virtual clock always sees the same
/// picture at the same time. A real simulator can take its place in the DAG: it only needs
/// the same outputs.
///
/// Setting: "size", such as "1280x720".
class TestPatternCamera final : public runtime::Component {
public:
    explicit TestPatternCamera(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override { return next_picture_; }

private:
    void WaitForPicture();

    runtime::Output<VideoStream> stream_;
    runtime::Output<VideoFrame> frame_;
    runtime::Output<CameraStatus> status_;
    runtime::Output<SourceInfo> info_;
    runtime::Output<Event> events_;  // never used, but the real camera has it

    const std::string size_;
    std::optional<Ffmpeg> ffmpeg_;
    AccessUnits units_;
    PictureReader pictures_;
    std::deque<VideoStream> waiting_units_;
    std::deque<VideoFrame> waiting_frames_;
    std::uint64_t frames_ = 0;
    Time next_picture_{};
};

}  // namespace xiaobots::powerray
