#include "platform/powerray/replay/recorded_rover.hpp"

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/recording/session.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::testing::Bench;
using runtime::testing::TakeAll;

TEST(RecordedRoverTest, SendsTheSameBytesAtTheSameTimes) {
    Session session(system::testing::NewFolder(), {.start = 5s});
    session.AddEvent({4s, TelemetryConnectionError{.connection = 0, .generation = 1, .error = "before the dive"}});
    session.AddTelemetry(5s + 10ms, 3, Bytes{1, 2, 3}, {});
    session.AddTelemetry(5s + 20ms, 3, Bytes{4}, {});
    session.AddEvent({5s + 30ms, TelemetryConnectionError{.connection = 3, .generation = 4, .error = "lost"}});
    session.AddTelemetry(5s + 90ms, 4, Bytes{5, 6}, {});
    session.Finish(6s);

    Bench<RecordedRover> bench({{"recording", session.folder().string()}});
    auto& output = bench.Receiver<RoverStream>("stream");
    auto& info = bench.Receiver<SourceInfo>("info");
    bench.Start();
    bench.RunFor(50ms);
    EXPECT_EQ(bench.component().NextWake(), 90ms);
    bench.RunFor(50ms);
    EXPECT_EQ(bench.component().NextWake(), std::nullopt);
    EXPECT_FALSE(info.Pop()->simulated);

    const std::vector<RoverStream> stream = TakeAll(output);
    ASSERT_EQ(stream.size(), 6U);
    EXPECT_EQ(stream[0].at, 10ms);
    EXPECT_EQ(std::get<RoverConnected>(stream[0].what).connection, 3U);
    EXPECT_EQ(stream[1].at, 10ms);
    EXPECT_EQ(std::get<RoverBytes>(stream[1].what).bytes, (Bytes{1, 2, 3}));
    EXPECT_EQ(stream[2].at, 20ms);
    EXPECT_EQ(std::get<RoverBytes>(stream[2].what).bytes, (Bytes{4}));
    EXPECT_EQ(stream[3].at, 30ms);
    EXPECT_EQ(std::get<RoverLost>(stream[3].what).reason, "lost");
    EXPECT_EQ(std::get<RoverConnected>(stream[4].what).connection, 4U);
    EXPECT_EQ(stream[5].at, 90ms);
    EXPECT_EQ(std::get<RoverBytes>(stream[5].what).bytes, (Bytes{5, 6}));
}

TEST(RecordedRoverTest, SaysWhenThereIsNothingToPlay) {
    Bench<RecordedRover> empty({{"recording", system::testing::NewFolder().string()}});
    EXPECT_THROW(empty.Start(), std::runtime_error);

    Session session(system::testing::NewFolder(), {});
    session.AddTelemetry(10ms, 1, Bytes{1, 2, 3}, {});
    session.Finish(20ms);
    std::filesystem::resize_file(session.folder() / "telemetry.bin", 2);
    Bench<RecordedRover> damaged({{"recording", session.folder().string()}});
    damaged.Start();
    EXPECT_THROW(damaged.RunFor(1s), std::runtime_error);
}

}  // namespace
}  // namespace xiaobots::powerray
