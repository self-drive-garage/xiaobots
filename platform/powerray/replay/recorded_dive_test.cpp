#include "platform/powerray/replay/recorded_dive.hpp"

#include <chrono>
#include <filesystem>

#include "gtest/gtest.h"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/recording/session.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

TEST(RecordedDiveTest, KnowsWhenTheDiveWas) {
    const runtime::UtcTime start_utc = std::chrono::sys_days(2026y / 12 / 6) + 15h + 1234us;
    Session session(system::testing::NewFolder(), {.start = 3s, .start_utc = start_utc});
    session.AddVideo(4s, VideoUnit{.key = true, .bytes = {1}});
    // It is still being recorded, or the app died here.
    const RecordedDive unfinished(session.folder());
    EXPECT_EQ(unfinished.start_utc(), start_utc);
    EXPECT_EQ(unfinished.end(), 1s);

    session.Finish(10s);
    EXPECT_EQ(RecordedDive(session.folder()).end(), 7s);
}

}  // namespace
}  // namespace xiaobots::powerray
