#include "platform/powerray/camera/test_pattern_camera.hpp"

#include <chrono>
#include <format>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr int kPicturesPerSecond = 25;
constexpr Time kPicturePeriod = Time(1s) / kPicturesPerSecond;
constexpr std::chrono::milliseconds kLongestWait = 10s;

/// FFmpeg's moving test picture in the colors of the sea, so that the window looks as it
/// does on a dive.
constexpr const char* kPicture =
    "-f lavfi -i testsrc2=size={}:rate={},format=gray,format=rgb24,lutrgb=r=4+val*0.1:g=45+val*0.22:b=85+val*0.3";

/// Like a camera: no delay, and one key picture per second.
constexpr const char* kCodec = "-c:v libx264 -preset ultrafast -tune zerolatency -g 25 -sc_threshold 0 -threads:v 1";

}  // namespace

TestPatternCamera::TestPatternCamera(runtime::Setup& setup)
    : stream_(setup.ports, "stream"),
      frame_(setup.ports, "frame"),
      status_(setup.ports, "status"),
      info_(setup.ports, "info"),
      events_(setup.ports, "events"),
      size_(setup.settings.Get<std::string>("size", "1280x720")) {}

void TestPatternCamera::Start(Time now) {
    info_.Publish({.simulated = true, .address = "test pattern", .transport = "generated", .interface = {}});
    status_.Publish({"Connecting"});
    ffmpeg_.emplace(CameraArguments(std::format(kPicture, size_, kPicturesPerSecond), kCodec));
    next_picture_ = now;
}

void TestPatternCamera::Step(Time now) {
    while (next_picture_ <= now) {
        WaitForPicture();
        VideoStream unit = std::move(waiting_units_.front());
        waiting_units_.pop_front();
        unit.at = next_picture_;
        stream_.Publish(std::move(unit));

        VideoFrame frame = std::move(waiting_frames_.front());
        waiting_frames_.pop_front();
        frame.at = next_picture_;
        frame.id = ++frames_;
        frame_.Publish(std::move(frame));
        if (frames_ == 1) {
            status_.Publish({"Live"});
        }
        next_picture_ += kPicturePeriod;
    }
}

void TestPatternCamera::Stop(Time) { ffmpeg_.reset(); }

void TestPatternCamera::WaitForPicture() {
    // FFmpeg is much faster than the clock, but it only works a few pictures ahead because
    // nobody takes the next ones yet.
    while (waiting_units_.empty() || waiting_frames_.empty()) {
        const auto chunk = ffmpeg_->Read(kLongestWait);
        if (!chunk) {
            throw std::runtime_error(ffmpeg_->Failure().value_or("FFmpeg sent no test picture"));
        }
        if (chunk->output == Ffmpeg::kVideo) {
            waiting_units_.append_range(units_.Add(chunk->bytes, {}) | std::views::as_rvalue);
        } else {
            waiting_frames_.append_range(pictures_.Add(chunk->bytes, {}) | std::views::as_rvalue);
        }
    }
}

}  // namespace xiaobots::powerray
