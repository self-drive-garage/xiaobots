#include "platform/powerray/recording/coverage.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using namespace std::chrono_literals;

/// All three streams at a steady ten messages per second.
class CoverageTest : public ::testing::Test {
protected:
    void AddVideo(Time at, bool new_file = false) {
        coverage.AddVideo(at, static_cast<std::uint64_t>(at.count() * 9 / 100), new_file);
    }
    void AddImu(Time at) { coverage.AddImu(at, 5, static_cast<std::uint64_t>(at.count()) + 100); }
    void AddSticks(Time at, const Motion& motion, std::uint64_t session = 1, bool enabled = true) {
        coverage.AddEvent({at, StickWritten{.generation = 3,
                                            .pilot_session = session,
                                            .motion_enabled = enabled,
                                            .wire_axes = {.x = motion.up, .y = motion.right, .z = motion.forward}}});
    }
    void AddAll(Time at, const Motion& motion = {}, std::uint64_t session = 1, bool enabled = true) {
        AddVideo(at);
        AddImu(at);
        AddSticks(at, motion, session, enabled);
    }

    Coverage coverage;
};

TEST_F(CoverageTest, AWindowHasTheCommandAtTheDecisionAndEveryChangeAfterIt) {
    coverage.AddSpeedGear(SpeedGear::kMedium);
    for (int i = 0; i <= 80; ++i) {
        const Motion motion = i <= 18   ? Motion{}
                              : i <= 29 ? Motion{.forward = 500}
                              : i <= 51 ? Motion{.forward = 250, .right = -250, .up = -250}
                              : i <= 79 ? Motion{}
                                        : Motion{.forward = 750, .right = 750};
        AddAll(i * 100ms, motion);
        if (i < 80) {
            ASSERT_EQ(coverage.NextWindow("forward.ts", false), std::nullopt) << i;
        }
    }
    const std::optional<json> window = coverage.NextWindow("forward.ts", false);
    ASSERT_TRUE(window);
    // The command at the very end belongs to the next window.
    EXPECT_EQ((*window)["future_changes_us"],
              json::parse("[[0, [500, 0, 0]], [1000000, [250, -250, -250]], [3200000, [0, 0, 0]]]"));
    EXPECT_EQ((*window)["start_host_us"], 0);
    EXPECT_EQ((*window)["decision_host_us"], 2'000'000);
    EXPECT_EQ((*window)["end_host_us"], 8'000'000);
    EXPECT_EQ((*window)["active"], true);
    EXPECT_EQ((*window)["speed_gear"], "medium");
    EXPECT_EQ(coverage.NextWindow("forward.ts", false), std::nullopt);

    const CoverageView view = coverage.View(8s);
    EXPECT_EQ(view.windows, 1u);
    EXPECT_EQ(view.active_windows, 1u);
    EXPECT_EQ(view.forward, 1100ms);
    EXPECT_EQ(view.left, 2200ms);
    EXPECT_EQ(view.right, 0s);
    EXPECT_EQ(view.continuous, 8s);
    EXPECT_EQ(view.waiting, "");
    EXPECT_EQ(view.alerts, 0u);
}

TEST_F(CoverageTest, AnyInterruptionStartsANewWindow) {
    for (const std::string interruption :
         {"nothing", "locked", "new session", "released", "paused", "another gear", "video warning", "imu clock",
          "missing picture time", "new file", "issue", "lost events"}) {
        coverage = {};
        coverage.AddSpeedGear(SpeedGear::kLow);
        for (int i = 0; i <= 81; ++i) {
            const Time at = i * 100ms;
            AddAll(at, {}, interruption == "new session" && i > 45 ? 2 : 1, !(interruption == "locked" && i == 45));
            if (i != 45) {
                continue;
            }
            if (interruption == "released") {
                coverage.AddEvent({at, PilotReleased{}});
            } else if (interruption == "paused") {
                coverage.AddEvent({at, PilotPaused{}});
            } else if (interruption == "another gear") {
                coverage.AddSpeedGear(SpeedGear::kHigh);
            } else if (interruption == "video warning") {
                coverage.AddEvent({at, VideoWarning{}});
            } else if (interruption == "imu clock") {
                coverage.AddImu(at, 5, 0);
            } else if (interruption == "missing picture time") {
                coverage.AddVideo(at, std::nullopt, false);
            } else if (interruption == "new file") {
                coverage.AddVideo(at, static_cast<std::uint64_t>(at.count() * 9 / 100 + 900), true);
            } else if (interruption == "issue") {
                coverage.AddEvent({at, CollectionMark{.kind = "issue"}});
            } else if (interruption == "lost events") {
                coverage.AddEvent({at, ControlLogOverflow{.dropped = 1}});
            }
        }
        EXPECT_EQ(coverage.NextWindow("forward.ts", false).has_value(), interruption == "nothing") << interruption;
    }
}

TEST_F(CoverageTest, OnlyCommandsThatWereSentWhileSteeringCount) {
    for (int i = 0; i <= 90; ++i) {
        AddAll(i * 100ms, {}, 1, /*enabled=*/false);
        coverage.AddEvent({i * 100ms, PilotInputChanged{.forward = 1}});
    }
    EXPECT_EQ(coverage.Summary()["motion_enabled_writes"], 0);
    EXPECT_EQ(coverage.NextWindow("forward.ts", false), std::nullopt);
    EXPECT_EQ(coverage.View(9s).waiting, "No training windows now: the laptop does not steer.");

    for (int i = 91; i <= 171; ++i) {
        AddAll(i * 100ms);
    }
    const std::optional<json> window = coverage.NextWindow("forward.ts", true);
    ASSERT_TRUE(window);
    EXPECT_EQ((*window)["active"], false);
    EXPECT_EQ((*window)["simulated"], true);
    EXPECT_EQ((*window)["start_host_us"], 9'100'000);
}

TEST_F(CoverageTest, OnlyAClearPushCountsAsForwardOrAsATurn) {
    auto drive = [this, at = Time::zero()](const Motion& motion) mutable {
        for (int i = 0; i < 10; ++i, at += 100ms) {
            AddAll(at, motion);
        }
    };
    // A controller's stick is hardly ever pushed exactly straight.
    drive({.forward = 700, .right = 40});
    drive({.forward = 700, .right = -400});
    drive({.forward = 300, .right = 200});
    drive({.forward = 50, .right = 500});
    drive({});
    const CoverageView view = coverage.View(5s);
    EXPECT_EQ(view.forward, 1s);
    EXPECT_EQ(view.left, 1s);
    EXPECT_EQ(view.right, 1s);
}

TEST_F(CoverageTest, TheCamerasClockMayStartAgainFromZero) {
    coverage.AddVideo(0ms, (std::uint64_t{1} << 33U) - 1800, true);
    coverage.AddVideo(40ms, 1800, false);
    EXPECT_EQ(coverage.View(40ms).alerts, 0u);
    coverage.AddVideo(80ms, 1800 + 9001, false);
    EXPECT_EQ(coverage.View(80ms).alerts, 1u);
}

}  // namespace
}  // namespace xiaobots::powerray
