#include "platform/powerray/control/heading.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numbers>
#include <optional>

#include "gtest/gtest.h"
#include "platform/powerray/control/heading_hold.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

float Radians(float degrees) { return degrees * std::numbers::pi_v<float> / 180.0F; }

/// How the rover lies, in degrees.
struct Pose {
    float roll = 0.0F;
    float pitch = 0.0F;
    float yaw = 0.0F;
    float yaw_rate = 0.0F;
};

AttitudeSample Sample(std::uint32_t source_ms, const Pose& pose, std::uint64_t generation = 1) {
    return {.at = std::chrono::milliseconds(source_ms),
            .generation = generation,
            .source_ms = source_ms,
            .attitude = {.roll_rad = Radians(pose.roll),
                         .pitch_rad = Radians(pose.pitch),
                         .yaw_rad = Radians(pose.yaw),
                         .yaw_rate_rad_s = Radians(pose.yaw_rate)}};
}

HeadingEstimate At(Time at, float yaw, float rate) {
    return {.at = at, .valid = true, .epoch = 1, .yaw_deg = yaw, .rate_deg_s = rate};
}

TEST(HeadingTrackerTest, UsesTheRoversOwnHeadingFromTheFirstReport) {
    HeadingTracker tracker;
    const HeadingEstimate heading = tracker.Observe(Sample(200, {.pitch = -30.0F, .yaw = 100.0F, .yaw_rate = -12.0F}));
    EXPECT_TRUE(heading.valid);
    EXPECT_EQ(heading.at, 200ms);
    EXPECT_NEAR(heading.yaw_deg, 100.0F, 0.001F);
    EXPECT_NEAR(heading.rate_deg_s, -12.0F, 0.001F);
}

TEST(HeadingTrackerTest, DoesNotUseTheHeadingOfARoverThatStandsOnItsNoseOrLiesOnItsSide) {
    HeadingTracker tracker;
    const std::uint64_t epoch = tracker.Observe(Sample(0, {})).epoch;
    for (const Pose& pose : {Pose{.pitch = -61.0F}, Pose{.pitch = 61.0F}, Pose{.roll = -46.0F}, Pose{.roll = 46.0F},
                             Pose{.roll = 180.0F}}) {
        EXPECT_FALSE(tracker.Observe(Sample(200, pose)).valid) << pose.roll << " " << pose.pitch;
    }
    const HeadingEstimate upright = tracker.Observe(Sample(400, {.roll = 44.0F, .pitch = 59.0F}));
    EXPECT_TRUE(upright.valid);
    EXPECT_EQ(upright.epoch, epoch) << "the rover still has the same zero";
}

TEST(HeadingTrackerTest, StartsANewEpochWhenTheRoverMayHaveANewZero) {
    HeadingTracker tracker;
    const std::uint64_t first = tracker.Observe(Sample(5000, {})).epoch;
    EXPECT_EQ(tracker.Observe(Sample(5200, {})).epoch, first);
    const std::uint64_t restarted = tracker.Observe(Sample(100, {})).epoch;
    EXPECT_NE(restarted, first);
    EXPECT_NE(tracker.Observe(Sample(300, {}, /*generation=*/2)).epoch, restarted);
}

TEST(HeadingHoldTest, TurnsBackWithinTheLimitInBothDirections) {
    for (const int limit : kAssistLimits) {
        for (const int sign : {-1, 1}) {
            const auto s = static_cast<float>(sign);
            HeadingHold hold;
            hold.Update(At(0ms, 0.0F, 0.0F), 0ms, limit);
            EXPECT_EQ(hold.turn(), 0);
            hold.Update(At(100ms, 1.0F * s, 20.0F * s), 100ms, limit);
            EXPECT_EQ(hold.turn(), -92 * sign);
            hold.Update(At(500ms, 29.6F * s, 99.0F * s), 500ms, limit);
            EXPECT_EQ(hold.turn(), -limit * 10 * sign);
            hold.Update(At(600ms, 30.0F * s, 99.0F * s), 600ms, limit);
            EXPECT_EQ(hold.turn(), 0);
            EXPECT_TRUE(hold.gave_up());
        }
    }
}

TEST(HeadingHoldTest, TakesTheShorterWayAroundPastSouth) {
    HeadingHold hold;
    hold.Update(At(0ms, 178.0F, 0.0F), 0ms, 50);
    hold.Update(At(200ms, -172.0F, 0.0F), 200ms, 50);
    EXPECT_NEAR(hold.error_deg().value(), 10.0F, 0.001F);
    EXPECT_EQ(hold.turn(), -120);
    EXPECT_FALSE(hold.gave_up());
}

TEST(HeadingHoldTest, TheSameReportMovesNothingTwice) {
    HeadingHold hold;
    const HeadingEstimate turning = At(0ms, 0.0F, 20.0F);
    hold.Update(turning, 0ms, 50);
    hold.Update(turning, 50ms, 50);
    EXPECT_EQ(hold.turn(), 0);
}

TEST(HeadingHoldTest, StaysQuietCloseToItsTarget) {
    HeadingHold hold;
    hold.Update(At(0ms, 0.0F, 0.0F), 0ms, 50);
    hold.Update(At(200ms, 1.9F, 2.9F), 200ms, 50);
    EXPECT_EQ(hold.turn(), 0);
    EXPECT_NEAR(hold.error_deg().value(), 1.9F, 0.001F);
}

TEST(HeadingHoldTest, GivesUpWhenPushingHardDoesNotHelp) {
    for (const int limit : {25, 50, 75}) {
        HeadingHold hold;
        for (int i = 0; i <= 31; ++i) {
            hold.Update(At(i * 100ms, i == 0 ? 0.0F : 20.0F, 0.0F), i * 100ms, limit);
            if (i > 0 && i < 31) {
                ASSERT_EQ(hold.turn(), -240);
            }
        }
        EXPECT_TRUE(hold.gave_up());
        EXPECT_EQ(hold.turn(), 0);
    }
    // Slow but steady progress is fine.
    HeadingHold hold;
    for (int i = 0; i <= 50; ++i) {
        const float yaw = i == 0 ? 0.0F : 24.0F - static_cast<float>(i) * 0.1F;
        hold.Update(At(i * 100ms, yaw, -1.0F), i * 100ms, 50);
    }
    EXPECT_FALSE(hold.gave_up());
    EXPECT_LT(hold.turn(), -150);
}

TEST(HeadingHoldTest, RemembersItsTargetWhenAReportComesLate) {
    HeadingHold hold;
    hold.Update(At(0ms, 40.0F, 0.0F), 0ms, 50);
    hold.Update(At(200ms, 50.0F, 0.0F), 200ms, 50);
    EXPECT_EQ(hold.turn(), -120);

    for (Time now = 700ms; now < 2600ms; now += 100ms) {
        hold.Update(std::nullopt, now, 50);
        ASSERT_EQ(hold.turn(), 0) << "it must not turn blindly";
        ASSERT_FALSE(hold.error_deg().has_value());
    }
    hold.Update(At(2600ms, 52.0F, 0.0F), 2600ms, 50);
    EXPECT_EQ(hold.turn(), -144) << "still back to 40 degrees";
}

TEST(HeadingHoldTest, TakesANewTargetAfterALongGapOrARestartOfTheRover) {
    HeadingHold hold;
    hold.Update(At(0ms, 40.0F, 0.0F), 0ms, 50);
    hold.Update(std::nullopt, 500ms, 50);
    hold.Update(std::nullopt, 2500ms, 50);
    hold.Update(At(2600ms, 60.0F, 0.0F), 2600ms, 50);
    EXPECT_EQ(hold.error_deg(), 0.0F);

    HeadingEstimate restarted = At(2800ms, 80.0F, 0.0F);
    restarted.epoch = 2;
    hold.Update(restarted, 2800ms, 50);
    EXPECT_EQ(hold.error_deg(), 0.0F);
    EXPECT_EQ(hold.turn(), 0);
}

TEST(HeadingHoldTest, HoldsAgainstASteadyPushInASimpleModel) {
    // Checks only the direction and the damping: a rover that reports five times a second,
    // reacts late and slowly, and is turned by a current at 3 degrees per second.
    HeadingHold hold;
    std::deque<float> delayed(6, 0.0F);
    float rate = 0.0F;
    float yaw = 0.0F;
    for (int i = 0; i < 600; ++i) {
        const Time now = i * 50ms;
        if (i % 4 == 0) {
            hold.Update(At(now, yaw, rate), now, 50);
        }
        delayed.push_back(hold.turn());
        rate += 0.19F * (3.0F + 0.065F * delayed.front() - rate);
        delayed.pop_front();
        yaw += 0.05F * rate;
        ASSERT_LT(std::abs(yaw), 7.0F);
    }
    EXPECT_FALSE(hold.gave_up());
    EXPECT_LT(std::abs(yaw), 5.0F);
}

}  // namespace
}  // namespace xiaobots::powerray
