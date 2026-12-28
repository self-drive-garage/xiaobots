#include "platform/powerray/camera/test_pattern_camera.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "platform/powerray/camera/access_units.hpp"
#include "platform/powerray/recording/media_clock.hpp"
#include "platform/powerray/testing/ffmpeg_test.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/output_file.hpp"
#include "robotics/system/subprocess.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::testing::Bench;
using runtime::testing::TakeAll;

using TestPatternCameraTest = testing::FfmpegTest;

TEST_F(TestPatternCameraTest, SendsEveryPictureAtItsTimeInBothForms) {
    Bench<TestPatternCamera> bench({{"size", "64x48"}});
    auto& stream = bench.Receiver<VideoStream>("stream");
    auto& frame = bench.Receiver<VideoFrame>("frame");
    auto& status = bench.Receiver<CameraStatus>("status");
    auto& info = bench.Receiver<SourceInfo>("info");
    bench.Start();
    bench.RunFor(2s);

    const std::vector<VideoStream> units = TakeAll(stream);
    const std::vector<VideoFrame> frames = TakeAll(frame);
    ASSERT_EQ(units.size(), 51U);
    ASSERT_EQ(frames.size(), 51U);
    for (std::size_t i = 0; i < units.size(); ++i) {
        const auto& unit = std::get<VideoUnit>(units[i].what);
        EXPECT_EQ(units[i].at, i * Time(40ms));
        EXPECT_EQ(unit.key, i % 25 == 0) << i;
        EXPECT_EQ(PresentationTime(unit.bytes), i * 3600) << i;
        EXPECT_EQ(frames[i].at, i * Time(40ms));
        EXPECT_EQ(frames[i].id, i + 1);
        EXPECT_EQ(frames[i].width, 64);
        EXPECT_EQ(frames[i].height, 48);
        EXPECT_EQ(frames[i].rgb.size(), 64U * 48U * 3U);
    }
    EXPECT_NE(frames[0].rgb, frames[50].rgb);

    const std::vector<CameraStatus> texts = TakeAll(status);
    ASSERT_EQ(texts.size(), 2U);
    EXPECT_EQ(texts[0].text, "Connecting");
    EXPECT_EQ(texts[1].text, "Live");
    const auto source = info.Pop();
    ASSERT_NE(source, nullptr);
    EXPECT_TRUE(source->simulated);
    bench.component().Stop(bench.clock().Now());
}

TEST_F(TestPatternCameraTest, ItsVideoWithoutThePacketsIsTheSameAsFfmpegTakesOutOfIt) {
    Bench<TestPatternCamera> bench({{"size", "64x48"}});
    auto& stream = bench.Receiver<VideoStream>("stream");
    bench.Start();
    bench.RunFor(2s);
    const std::filesystem::path folder = system::testing::NewFolder();
    system::OutputFile video(folder / "video.ts");
    std::string pictures;
    for (const VideoStream& unit : TakeAll(stream)) {
        const Bytes& bytes = std::get<VideoUnit>(unit.what).bytes;
        video.Write(bytes);
        pictures.append_range(H264Picture(bytes).value());
    }
    video.Flush();
    const system::ProgramResult result = system::RunProgram(
        {"ffmpeg", "-nostdin", "-i", folder / "video.ts", "-c", "copy", "-f", "h264", folder / "video.h264"});
    ASSERT_EQ(result.exit_code, 0) << result.errors;
    EXPECT_TRUE(system::testing::ReadFile(folder / "video.h264") == pictures);
}

TEST_F(TestPatternCameraTest, SaysWhatIsWrongWithTheSettings) {
    Bench<TestPatternCamera> bench({{"size", "large"}});
    bench.Start();
    try {
        bench.Step();
        FAIL() << "a size that is no size was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).size(), 0U);
        EXPECT_FALSE(std::string(error.what()).contains("no test picture")) << error.what();
    }
}

}  // namespace
}  // namespace xiaobots::powerray
