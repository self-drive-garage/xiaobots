#include "platform/powerray/camera/rtsp_camera.hpp"

#include <chrono>
#include <format>
#include <stdexcept>
#include <utility>

#include "platform/powerray/net/wifi.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr const char* kCameraAddress = "192.168.1.100:554";
constexpr const char* kCameraPath = "/live";
constexpr Time kLongestStep = 100ms;
constexpr Time kSilence = 12s;
constexpr Time kRetryPause = 1500ms;

/// Starts quickly and never holds a picture back to wait for a late packet.
constexpr const char* kLowDelay =
    "-timeout 5000000 -probesize 65536 -analyzeduration 1 -fflags nobuffer -flags low_delay -threads 1";
constexpr const char* kUdpLowDelay = "-reorder_queue_size 0 -max_delay 0";

/// The camera's own video, with the decoder's settings repeated at every key picture, so
/// that a recording can start in the middle of a dive.
constexpr const char* kUnchanged = "-c:v copy -bsf:v h264_mp4toannexb,dump_extra=freq=keyframe";

std::string Transport(const runtime::Setup& setup) {
    const auto transport = setup.settings.Get<std::string>("transport", "udp");
    if (transport != "udp" && transport != "tcp") {
        throw std::invalid_argument("The camera's transport must be udp or tcp, not " + transport);
    }
    return transport;
}

}  // namespace

RtspCamera::RtspCamera(runtime::Setup& setup)
    : stream_(setup.ports, "stream"),
      frame_(setup.ports, "frame"),
      status_(setup.ports, "status"),
      info_(setup.ports, "info"),
      events_(setup.ports, "events"),
      clock_(setup.clock),
      endpoint_(system::Endpoint::Parse(setup.settings.Get<std::string>("address", kCameraAddress))),
      path_(setup.settings.Get<std::string>("path", kCameraPath)),
      transport_(Transport(setup)),
      interface_(setup.settings.Get<std::string>("interface", "auto")) {}

std::optional<Time> RtspCamera::NextWake() const { return ffmpeg_ ? Time{} : next_attempt_; }

void RtspCamera::Step(Time now) {
    if (now < NextWake()) {
        return;
    }
    try {
        if (ffmpeg_) {
            Read(now);
        } else {
            Connect(now);
        }
    } catch (const std::runtime_error& error) {
        Lose(error.what());
    }
}

void RtspCamera::Stop(Time) {
    ffmpeg_.reset();
    relay_.reset();
}

void RtspCamera::Connect(Time now) {
    SetStatus("Connecting");
    if (!relay_) {
        const std::string interface = ResolveInterface(interface_);
        relay_.emplace(endpoint_, interface);
        info_.Publish({.simulated = false,
                       .address = std::format("rtsp://{}{}", endpoint_.ToString(), path_),
                       .transport = transport_,
                       .interface = interface});
    }
    units_ = {};
    pictures_ = {};
    last_packet_ = now;
    const std::string input =
        std::format("-rtsp_transport {} {} {}-i rtsp://127.0.0.1:{}{}", transport_, kLowDelay,
                    transport_ == "udp" ? std::format("{} ", kUdpLowDelay) : "", relay_->port(), path_);
    ffmpeg_.emplace(CameraArguments(input, kUnchanged));
}

void RtspCamera::Read(Time now) {
    const Time end = now + kLongestStep;
    while (now < end) {
        const auto chunk = ffmpeg_->Read(std::chrono::ceil<std::chrono::milliseconds>(end - now));
        now = clock_.Now();
        for (std::string& warning : ffmpeg_->TakeWarnings()) {
            events_.Publish({now, VideoWarning{std::move(warning)}});
        }
        if (!chunk) {
            break;
        }
        if (chunk->output == Ffmpeg::kVideo) {
            last_packet_ = now;
            for (VideoStream& unit : units_.Add(chunk->bytes, now)) {
                stream_.Publish(std::move(unit));
            }
        } else {
            for (VideoFrame& frame : pictures_.Add(chunk->bytes, now)) {
                frame.id = ++frames_;
                frame_.Publish(std::move(frame));
                SetStatus("Live");
            }
        }
    }
    if (ffmpeg_->ended()) {
        throw std::runtime_error(ffmpeg_->Failure().value_or("Camera stream ended"));
    }
    if (now - last_packet_ > kSilence) {
        throw std::runtime_error("No video packets for 12 seconds");
    }
}

void RtspCamera::Lose(const std::string& reason) {
    ffmpeg_.reset();
    const Time now = clock_.Now();
    next_attempt_ = now + kRetryPause;
    SetStatus("Reconnecting · " + reason);
    stream_.Publish({now, VideoInterrupted{reason}});
}

void RtspCamera::SetStatus(const std::string& text) {
    if (status_text_ != text) {
        status_text_ = text;
        status_.Publish({text});
    }
}

}  // namespace xiaobots::powerray
