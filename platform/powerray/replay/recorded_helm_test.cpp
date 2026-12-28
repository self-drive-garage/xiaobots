#include "platform/powerray/replay/recorded_helm.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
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
    session.AddEvent({50ms, StickStrengthSet{.percent = 50}});
    session.AddEvent({200ms, PilotEnabled{.generation = 1, .strength_percent = 25}});
    session.AddEvent({200ms, SpeedGearWritten{.generation = 1, .gear = "high"}});
    session.AddEvent({200ms, PilotInputChanged{.generation = 1, .forward = 0.4, .right = 0, .up = -1}});
    session.AddEvent(
        {300ms, AssistSet{.generation = 1, .pilot_session = 1, .enabled = true, .heading_limit_percent = 50}});
    session.AddEvent({300ms, EngagementChanged{.engagement = 7, .limit_percent = 50}});
    session.AddEvent(
        {350ms, StickWritten{.motion_enabled = true, .wire_axes = {.x = -250, .y = 30, .z = 250, .r = 0}}});
    session.AddEvent({380ms, PilotPaused{.generation = 1, .reason = "another window is in front"}});
    session.AddEvent({400ms, PilotReleased{.generation = 1, .reason = "dive_ended"}});
    session.AddEvent({400ms, MotorRequested{.generation = 1, .locked = true}});
    session.AddEvent({400ms, MotorRequestFailed{.generation = 1, .locked = true, .reason = "no answer"}});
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
    EXPECT_EQ(before.strength_percent, 50);
    EXPECT_FALSE(before.steering);
    EXPECT_FALSE(before.can_move);

    const HelmState by_hand = state_at(150ms);
    EXPECT_TRUE(by_hand.steering);
    EXPECT_EQ(by_hand.strength_percent, 25);
    EXPECT_EQ(by_hand.gear.chosen, SpeedGear::kHigh);
    EXPECT_EQ(by_hand.axes, (Axes{.forward = 0.4, .right = 0, .up = -1}));
    EXPECT_EQ(by_hand.engagement, 0U);

    const HelmState with_policy = state_at(260ms);
    EXPECT_TRUE(with_policy.assist_on);
    EXPECT_EQ(with_policy.engagement, 7U);
    EXPECT_EQ(with_policy.assist_limit_percent, 50);
    EXPECT_TRUE(with_policy.can_move);
    ASSERT_TRUE(with_policy.sent.has_value());
    EXPECT_EQ(with_policy.sent->at, 250ms);
    EXPECT_EQ(with_policy.sent->motion, (Motion{.forward = 250, .right = 30, .up = -250}));

    const HelmState paused = state_at(290ms);
    EXPECT_TRUE(paused.steering);
    EXPECT_EQ(paused.paused, "another window is in front");
    EXPECT_FALSE(paused.can_move);

    const HelmState released = state_at(320ms);
    EXPECT_FALSE(released.steering);
    EXPECT_EQ(released.paused, "");
    EXPECT_FALSE(released.assist_on);
    EXPECT_EQ(released.motor_request, MotorRequest::kNone);
    EXPECT_EQ(released.problem, "no answer");
    EXPECT_EQ(bench.component().NextWake(), std::nullopt);

    std::vector<std::pair<Time, std::string_view>> log;
    for (const Event& event : runtime::testing::TakeAll(events)) {
        log.emplace_back(event.at, Name(event));
    }
    EXPECT_EQ(log, (std::vector<std::pair<Time, std::string_view>>{{0ms, "stick_strength"},
                                                                   {100ms, "pilot_enabled"},
                                                                   {100ms, "speed_gear_written"},
                                                                   {100ms, "pilot_input"},
                                                                   {200ms, "heading_hold"},
                                                                   {200ms, "policy_engagement"},
                                                                   {250ms, "stick_written"},
                                                                   {280ms, "pilot_paused"},
                                                                   {300ms, "pilot_released"},
                                                                   {300ms, "motor_requested"},
                                                                   {300ms, "motor_request_failed"}}));
}

TEST(RecordedHelmTest, ReadsADiveOfAnOlderApp) {
    const std::filesystem::path root = system::testing::NewFolder();
    Session session(root, {.start = 100ms});
    // It began to record after the pilot was enabled, and does not say what became of the unlock.
    session.AddEvent({150ms, MotorRequested{.generation = 1, .locked = false}});
    session.AddEvent({200ms, StickWritten{.wire_axes = {.x = 0, .y = 0, .z = 750, .r = 0}}});
    session.Finish(5s);
    std::ofstream(session.folder() / "control-events.jsonl", std::ios::app)
        << R"({"event": "motor_state", "host_us": 300000, "generation": 1, "state": "Locked", "detail": ""})"
           "\n"
        << R"({"event": "pilot_released", "host_us": 400000, "generation": 1})"
           "\n";

    Bench<RecordedHelm> bench({{"recording", session.folder().string()}});
    auto& output = bench.Receiver<HelmState>("state");
    bench.Start();
    bench.RunFor(250ms);
    const HelmState before = runtime::testing::TakeAll(output).back();
    EXPECT_TRUE(before.steering);
    EXPECT_EQ(before.motor_request, MotorRequest::kUnlock);
    bench.RunFor(100ms);
    EXPECT_FALSE(runtime::testing::TakeAll(output).back().steering);
    bench.RunFor(3s);
    EXPECT_EQ(runtime::testing::TakeAll(output).back().motor_request, MotorRequest::kNone);
}

}  // namespace
}  // namespace xiaobots::powerray
