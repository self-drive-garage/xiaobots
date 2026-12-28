#include "platform/powerray/replay/recorded_camera.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/camera/test_pattern_camera.hpp"
#include "platform/powerray/recording/session.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"
#include "platform/powerray/testing/ffmpeg_test.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::testing::Bench;
using runtime::testing::TakeAll;

using RecordedCameraTest = testing::FfmpegTest;

int Difference(const VideoFrame& a, const VideoFrame& b) {
    return std::transform_reduce(a.rgb.begin(), a.rgb.end(), b.rgb.begin(), 0, std::plus(),
                                 [](int left, int right) { return std::abs(left - right); });
}

/// Pictures that arrived every 40 ms, with a pause of one second after the first 40.
struct Dive {
    std::filesystem::path folder;
    std::vector<VideoFrame> frames;
    std::vector<VideoStream> stream;
};

Dive RecordDive() {
    Bench<TestPatternCamera> camera({{"size", "64x48"}});
    auto& stream = camera.Receiver<VideoStream>("stream");
    auto& frame = camera.Receiver<VideoFrame>("frame");
    camera.Start();
    camera.RunFor(3s);

    Dive dive{.folder = {}, .frames = TakeAll(frame), .stream = {}};
    Session session(system::testing::NewFolder(), {.start = 0s});
    std::size_t number = 0;
    for (const VideoStream& unit : TakeAll(stream)) {
        if (number == 40) {
            session.InterruptVideo(unit.at, "out of reach");
            dive.stream.push_back({unit.at, VideoInterrupted{"out of reach"}});
        }
        const Time at = unit.at + (number < 40 ? 0s : 1s);
        session.AddVideo(at, std::get<VideoUnit>(unit.what));
        dive.frames.at(number).at = at;
        dive.stream.push_back({at, unit.what});
        ++number;
    }
    session.Finish(5s);
    // The second file starts with the first key picture after the pause, number 50.
    dive.frames.erase(dive.frames.begin() + 40, dive.frames.begin() + 50);
    dive.stream.erase(dive.stream.begin() + 41, dive.stream.begin() + 51);
    dive.folder = session.folder();
    return dive;
}

TEST_F(RecordedCameraTest, ShowsEveryPictureAtTheTimeItArrived) {
    const Dive dive = RecordDive();
    Bench<RecordedCamera> bench({{"recording", dive.folder.string()}});
    auto& output = bench.Receiver<VideoFrame>("frame");
    auto& status = bench.Receiver<CameraStatus>("status");
    bench.Start();
    bench.RunFor(10s);
    EXPECT_EQ(bench.component().NextWake(), std::nullopt);

    const std::vector<VideoFrame> frames = TakeAll(output);
    ASSERT_EQ(frames.size(), dive.frames.size());
    int to_itself = 0;
    int to_the_next = 0;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(frames[i].at, dive.frames[i].at) << i;
        EXPECT_EQ(frames[i].id, i + 1);
        ASSERT_EQ(frames[i].rgb.size(), dive.frames[i].rgb.size());
        to_itself += Difference(frames[i], dive.frames[i]);
        to_the_next += Difference(frames[i], dive.frames[std::min(i + 1, frames.size() - 1)]);
        // Never worse than the next one, which can be the same.
        EXPECT_LE(to_itself, to_the_next) << i;
    }
    // The recorded video is compressed, so the colors are not exactly the same. But each
    // picture must look more like itself than like the next one.
    EXPECT_LT(to_itself, to_the_next);
    std::vector<std::string> texts;
    for (const CameraStatus& text : TakeAll(status)) {
        texts.push_back(text.text);
    }
    EXPECT_EQ(texts, (std::vector<std::string>{"Connecting", "Live", "Reconnecting · out of reach", "Live"}));
}

TEST_F(RecordedCameraTest, RepeatsTheVideoExactlyAsItCame) {
    const Dive dive = RecordDive();
    Bench<RecordedCamera> bench({{"recording", dive.folder.string()}});
    auto& output = bench.Receiver<VideoStream>("stream");
    bench.Start();
    bench.RunFor(10s);
    const std::vector<VideoStream> stream = TakeAll(output);
    ASSERT_EQ(stream.size(), dive.stream.size());
    for (std::size_t i = 0; i < stream.size(); ++i) {
        EXPECT_EQ(stream[i].at, dive.stream[i].at) << i;
        if (const auto* interrupted = std::get_if<VideoInterrupted>(&dive.stream[i].what)) {
            EXPECT_EQ(std::get<VideoInterrupted>(stream[i].what).reason, interrupted->reason);
            continue;
        }
        const auto& unit = std::get<VideoUnit>(stream[i].what);
        EXPECT_EQ(unit.key, std::get<VideoUnit>(dive.stream[i].what).key) << i;
        EXPECT_EQ(unit.bytes, std::get<VideoUnit>(dive.stream[i].what).bytes) << i;
    }
}

TEST_F(RecordedCameraTest, KeepsTheTimesRightWhenPicturesAreMissing) {
    const Dive dive = RecordDive();
    // Damage the header of picture 7, so that it cannot be found any more.
    std::vector<nlohmann::json> rows;
    RowReader reader(dive.folder / "video-chunks.jsonl");
    while (const auto row = reader.Next()) {
        rows.push_back(*row);
    }
    std::fstream video(dive.folder / "forward.ts", std::ios::binary | std::ios::in | std::ios::out);
    video.seekp(rows.at(7).at("offset").get<std::streamoff>() + 376);
    video.write(std::string(188, 'x').data(), 188);
    video.close();

    Bench<RecordedCamera> bench({{"recording", dive.folder.string()}});
    auto& output = bench.Receiver<VideoFrame>("frame");
    bench.Start();
    bench.RunFor(10s);
    const std::vector<VideoFrame> frames = TakeAll(output);
    ASSERT_EQ(frames.size(), dive.frames.size() - 1);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        EXPECT_EQ(frames[i].at, dive.frames[i < 7 ? i : i + 1].at) << i;
    }
}

}  // namespace
}  // namespace xiaobots::powerray
