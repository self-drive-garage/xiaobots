#include "platform/powerray/replay/recorded_helm.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <string_view>
#include <utility>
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

TEST(RecordedHelmTest, ReportsWhatTheOperatorAndTheHelmDid) {
    Session session(system::testing::NewFolder(), {.start = 100ms});
    session.AddEvent(
        {50ms, MotorStateChanged{.generation = 1, .state = "Unlocked", .detail = "Reported by the rover 0 s ago."}});
    session.AddEvent({200ms, PilotEnabled{.generation = 1, .strength_percent = 25}});
    session.AddEvent({200ms, PilotInputChanged{.generation = 1, .forward = 1, .right = 0, .up = -1}});
    session.AddEvent(
        {300ms, AssistSet{.generation = 1, .pilot_session = 1, .enabled = true, .heading_limit_percent = 50}});
    session.AddEvent({300ms, EngagementChanged{.engagement = 7, .limit_percent = 50}});
    session.AddEvent(
        {350ms, StickWritten{.motion_enabled = true, .wire_axes = {.x = -250, .y = 30, .z = 250, .r = 0}}});
    session.AddEvent({400ms, PilotReleased{.generation = 1}});
    session.AddEvent(
        {400ms,
         MotorStateChanged{.generation = 1, .state = "Unlock rejected", .detail = "Rover reported NOT ACTIVATED."}});
    session.Finish(1s);

    Bench<RecordedHelm> bench({{"recording", session.folder().string()}});
    auto& output = bench.Receiver<HelmState>("state");
    auto& events = bench.Receiver<Event>("events");
    const auto state_at = [&](Time time) {
        bench.RunFor(time - bench.clock().Now());
        runtime::MessagePtr<HelmState> last;
        while (auto next = output.Pop()) {
            last = std::move(next);
        }
        return *last;
    };
    bench.Start();

    const HelmState before = state_at(10ms);
    EXPECT_EQ(before.motors.label, "Unlocked");
    EXPECT_EQ(before.motors.note, "");
    EXPECT_FALSE(before.enabled);
    EXPECT_FALSE(before.can_move);

    const HelmState by_hand = state_at(150ms);
    EXPECT_TRUE(by_hand.enabled);
    EXPECT_EQ(by_hand.axes, (Axes{.forward = 1, .right = 0, .up = -1}));
    EXPECT_EQ(by_hand.engagement, 0U);

    const HelmState with_policy = state_at(260ms);
    EXPECT_TRUE(with_policy.assist_on);
    EXPECT_EQ(with_policy.engagement, 7U);
    EXPECT_EQ(with_policy.assist_limit_percent, 50);
    EXPECT_TRUE(with_policy.can_move);
    ASSERT_TRUE(with_policy.sent.has_value());
    EXPECT_EQ(with_policy.sent->at, 250ms);
    EXPECT_EQ(with_policy.sent->axes, (std::array<std::int16_t, 4>{-250, 30, 250, 0}));

    const HelmState released = state_at(320ms);
    EXPECT_FALSE(released.enabled);
    EXPECT_FALSE(released.assist_on);
    EXPECT_FALSE(released.can_move);
    EXPECT_EQ(released.motors.note, "Rover reported NOT ACTIVATED.");
    EXPECT_EQ(bench.component().NextWake(), std::nullopt);

    std::vector<std::pair<Time, std::string_view>> log;
    for (const Event& event : runtime::testing::TakeAll(events)) {
        log.emplace_back(event.at, Name(event));
    }
    EXPECT_EQ(log, (std::vector<std::pair<Time, std::string_view>>{{0ms, "motor_state"},
                                                                   {100ms, "pilot_enabled"},
                                                                   {100ms, "pilot_input"},
                                                                   {200ms, "heading_hold"},
                                                                   {200ms, "policy_engagement"},
                                                                   {250ms, "stick_written"},
                                                                   {300ms, "pilot_released"},
                                                                   {300ms, "motor_state"}}));
}

}  // namespace
}  // namespace xiaobots::powerray
