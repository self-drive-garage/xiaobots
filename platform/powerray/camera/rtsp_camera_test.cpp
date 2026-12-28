#include "platform/powerray/camera/rtsp_camera.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/recording/media_clock.hpp"
#include "platform/powerray/testing/ffmpeg_test.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/ports.hpp"
#include "robotics/runtime/settings.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/subprocess.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::testing::TakeAll;

/// Knows just enough of the RTSP protocol to be a camera for one viewer after the other. The
/// pictures come from FFmpeg, by UDP as from the real camera.
class PretendCamera {
public:
    std::uint16_t port() const { return listener_.port; }

    /// The camera loses power, so to speak: the connection and the video end.
    void Interrupt() { interrupted_ = true; }

private:
    static std::string Field(const std::string& text, const std::string& name, const std::string& end) {
        const std::size_t start = text.find(name);
        return start == std::string::npos
                   ? ""
                   : text.substr(start + name.size(), text.find(end, start) - start - name.size());
    }

    static std::vector<std::string> SendVideoTo(const std::string& port) {
        return Words("ffmpeg -nostdin -loglevel error -re -f lavfi -i testsrc2=size=64x48:rate=25 -c:v libx264 "
                     "-preset ultrafast -tune zerolatency -g 25 -bsf:v dump_extra=freq=keyframe -payload_type 96 "
                     "-f rtp rtp://127.0.0.1:" +
                     port);
    }

    void Serve(const std::stop_token& stop) {
        while (!stop.stop_requested()) {
            if (const system::FileDescriptor viewer = system::Accept(listener_.socket, 50ms)) {
                system::SetTimeout(viewer, 50ms);
                Answer(viewer, stop);
            }
        }
    }

    void Answer(const system::FileDescriptor& viewer, const std::stop_token& stop) {
        std::string received;
        std::string video_port;
        std::optional<system::Subprocess> video;
        interrupted_ = false;
        while (!stop.stop_requested() && !interrupted_) {
            std::array<std::uint8_t, 4096> buffer{};
            const auto count = system::Receive(viewer, buffer);
            if (count == 0) {
                return;
            }
            received.append(buffer.begin(), buffer.begin() + count.value_or(0));
            const std::size_t end = received.find("\r\n\r\n");
            if (end == std::string::npos) {
                continue;
            }
            const std::string request = received.substr(0, end + 2);
            received.erase(0, end + 4);

            std::string answer = std::format("RTSP/1.0 200 OK\r\nCSeq: {}\r\n", Field(request, "CSeq: ", "\r\n"));
            std::string body;
            if (request.starts_with("DESCRIBE")) {
                body = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=Test\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\n"
                       "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\n"
                       "a=control:track1\r\n";
                answer += std::format("Content-Type: application/sdp\r\nContent-Length: {}\r\n", body.size());
            } else if (request.starts_with("SETUP")) {
                video_port = Field(request, "client_port=", "-");
                answer += "Session: 1\r\nTransport: RTP/AVP/UDP;unicast;client_port=" +
                          Field(request, "client_port=", "\r\n") + "\r\n";
            } else if (request.starts_with("PLAY")) {
                video.emplace(SendVideoTo(video_port), std::vector<int>{});
            }
            answer += "\r\n" + body;
            system::SendAll(viewer, std::span(reinterpret_cast<const std::uint8_t*>(answer.data()), answer.size()));
        }
    }

    system::Listener listener_ = system::ListenOnLoopback();
    std::atomic<bool> interrupted_ = false;
    std::jthread thread_{[this](const std::stop_token& stop) { Serve(stop); }};
};

/// Runs the camera component on the real clock.
class RtspCameraTest : public testing::FfmpegTest {
protected:
    void Connect(std::uint16_t port) {
        settings_ = std::make_unique<runtime::Settings>(
            "camera", nlohmann::json{{"address", std::format("127.0.0.1:{}", port)}, {"interface", ""}});
        runtime::Setup setup{ports_, *settings_, clock_, {}, dag_};
        camera_ = std::make_unique<RtspCamera>(setup);
        for (auto [name, input] : std::initializer_list<std::pair<const char*, runtime::InputPort*>>{
                 {"stream", &stream_}, {"frame", &frame_}, {"status", &status_}, {"info", &info_}}) {
            ASSERT_TRUE(ports_.FindOutput(name)->Connect(*input));
        }
    }

    /// Runs until `done` or for 15 seconds.
    template <class Done>
    bool RunUntil(Done done) {
        const Time end = clock_.Now() + 15s;
        while (clock_.Now() < end) {
            camera_->Step(clock_.Now());
            units_.append_range(TakeAll(stream_));
            frames_.append_range(TakeAll(frame_));
            for (const CameraStatus& status : TakeAll(status_)) {
                texts_.push_back(status.text);
            }
            if (done()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        }
        return false;
    }

    runtime::SteadyClock clock_;
    runtime::PortTable ports_;
    runtime::PortTable own_ports_;
    const nlohmann::json dag_;
    runtime::Queue<VideoStream> stream_{own_ports_, "stream", 10'000};
    runtime::Queue<VideoFrame> frame_{own_ports_, "frame", 10'000};
    runtime::Queue<CameraStatus> status_{own_ports_, "status", 10'000};
    runtime::Queue<SourceInfo> info_{own_ports_, "info", 10'000};
    std::unique_ptr<runtime::Settings> settings_;
    std::unique_ptr<RtspCamera> camera_;

    std::vector<VideoStream> units_;
    std::vector<VideoFrame> frames_;
    std::vector<std::string> texts_;
};

TEST_F(RtspCameraTest, PassesTheVideoOnAndConnectsAgainAfterALoss) {
    PretendCamera server;
    Connect(server.port());
    ASSERT_TRUE(RunUntil([&] { return frames_.size() >= 30 && units_.size() >= 30; })) << texts_.back();
    EXPECT_EQ(texts_, (std::vector<std::string>{"Connecting", "Live"}));
    EXPECT_EQ(frames_[0].width, 64);
    EXPECT_EQ(frames_[0].height, 48);

    std::optional<std::uint64_t> last;
    bool key = false;
    for (const VideoStream& unit : units_) {
        const auto& video = std::get<VideoUnit>(unit.what);
        key |= video.key;
        const auto time = PresentationTime(video.bytes);
        ASSERT_TRUE(time.has_value());
        EXPECT_TRUE(!last || *time > *last);
        last = time;
    }
    EXPECT_TRUE(key);
    const auto info = info_.Pop();
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->address, std::format("rtsp://127.0.0.1:{}/live", server.port()));
    EXPECT_EQ(info->transport, "udp");
    EXPECT_FALSE(info->simulated);

    const std::size_t before = frames_.size();
    server.Interrupt();
    ASSERT_TRUE(RunUntil([&] { return frames_.size() >= before + 30 && texts_.size() >= 5; })) << texts_.back();
    ASSERT_EQ(texts_.size(), 5U);
    EXPECT_TRUE(texts_[2].starts_with("Reconnecting · ")) << texts_[2];
    EXPECT_EQ(texts_[3], "Connecting");
    EXPECT_EQ(texts_[4], "Live");
    EXPECT_EQ(std::ranges::count_if(
                  units_, [](const VideoStream& unit) { return std::holds_alternative<VideoInterrupted>(unit.what); }),
              1);
}

TEST_F(RtspCameraTest, KeepsTryingWhileThereIsNoCamera) {
    std::uint16_t unused = 0;
    {
        unused = system::ListenOnLoopback().port;
    }
    Connect(unused);
    ASSERT_TRUE(RunUntil([&] { return texts_.size() >= 4; }));
    EXPECT_EQ(texts_[0], "Connecting");
    EXPECT_TRUE(texts_[1].starts_with("Reconnecting · ")) << texts_[1];
    EXPECT_EQ(texts_[2], "Connecting");
    EXPECT_TRUE(frames_.empty());
}

}  // namespace
}  // namespace xiaobots::powerray
