#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "platform/powerray/camera/access_units.hpp"
#include "platform/powerray/camera/ffmpeg.hpp"
#include "platform/powerray/camera/picture_reader.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/net/relay.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {

/// The PowerRay's own camera, over the rover's Wi-Fi. The video that it sends is passed on
/// unchanged for the recording, and also as decoded pictures. After every loss it connects
/// again.
///
/// Settings: "address", "path", "transport" ("udp" or "tcp") and "interface" (see
/// ResolveInterface).
class RtspCamera final : public runtime::Component {
public:
    explicit RtspCamera(runtime::Setup& setup);

    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override;
    bool NeedsRealTime() const override { return true; }

private:
    void Connect(Time now);
    void Read(Time now);
    void Lose(const std::string& reason);
    void SetStatus(const std::string& text);

    runtime::Output<VideoStream> stream_;
    runtime::Output<VideoFrame> frame_;
    runtime::Output<CameraStatus> status_;
    runtime::Output<SourceInfo> info_;
    runtime::Output<Event> events_;

    const runtime::Clock& clock_;
    const system::Endpoint endpoint_;
    const std::string path_;
    const std::string transport_;
    const std::string interface_;

    std::optional<Relay> relay_;
    std::optional<Ffmpeg> ffmpeg_;
    AccessUnits units_;
    PictureReader pictures_;
    std::uint64_t frames_ = 0;
    Time last_packet_{};
    Time next_attempt_{};
    std::string status_text_;
};

}  // namespace xiaobots::powerray
