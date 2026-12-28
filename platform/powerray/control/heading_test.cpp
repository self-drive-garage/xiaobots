#include "platform/powerray/control/heading.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <numbers>
#include <optional>

#include "gtest/gtest.h"
#include "platform/powerray/control/heading_hold.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Vector3 kLevel = {0.0F, 0.0F, -9.81F};
constexpr Vector3 kField = {0.27F, 0.0F, -0.45F};
constexpr std::uint16_t kAllFields = 0x1ff;

/// A gyro that always reports 2.15 degrees per second too much, like the real one.
Vector3 TurningRight(float degrees_per_second) {
    return {0.0F, 0.0F, (degrees_per_second + 2.15F) * std::numbers::pi_v<float> / 180.0F};
}

/// A tracker that gets a sample every 100 ms.
class Rig {
public:
    HeadingEstimate Turn(std::int64_t index, float degrees_per_second) {
        return Sample(index * 100ms, {.angular_velocity = TurningRight(degrees_per_second)});
    }
    struct Values {
        std::uint16_t fields = kAllFields;
        Vector3 acceleration = kLevel;
        Vector3 angular_velocity = TurningRight(0.0F);
        Vector3 magnetic_field = kField;
        std::optional<std::uint64_t> source_us;
    };
    HeadingEstimate Sample(Time at, const Values& values) {
        return tracker_.Observe({.at = at,
                                 .generation = 1,
                                 .source_us = values.source_us.value_or(static_cast<std::uint64_t>(at.count())),
                                 .fields_updated = values.fields,
                                 .acceleration = values.acceleration,
                                 .angular_velocity = values.angular_velocity,
                                 .magnetic_field = values.magnetic_field});
    }
    void Calibrate() {
        for (int i = 0; i < 23; ++i) {
            Turn(i, 0.0F);
        }
        ASSERT_TRUE(Turn(23, 0.0F).calibrated);
    }

private:
    HeadingTracker tracker_;
};

std::optional<HeadingEstimate> Usable(const HeadingEstimate& estimate) {
    return estimate.valid ? std::optional(estimate) : std::nullopt;
}

HeadingEstimate At(Time at, float yaw, float rate) {
    return {.at = at, .calibrated = true, .valid = true, .epoch = 1, .yaw_deg = yaw, .rate_deg_s = rate};
}

TEST(HeadingTrackerTest, DoesNotDriftFromTheGyroErrorAtRest) {
    Rig rig;
    rig.Calibrate();
    HeadingHold hold;
    for (int i = 24; i <= 624; ++i) {
        hold.Update(Usable(rig.Turn(i, 0.0F)), i * 100ms, 50);
        ASSERT_EQ(hold.turn(), 0);
    }
    EXPECT_LT(std::abs(hold.error_deg().value()), 0.01F);
}

TEST(HeadingTrackerTest, CannotCalibrateWhileItTurnsSteadily) {
    Rig rig;
    for (int i = 0; i < 40; ++i) {
        const Vector3 turning_field = {0.27F, 0.002F * static_cast<float>(i), -0.45F};
        const auto estimate =
            rig.Sample(i * 100ms, {.angular_velocity = TurningRight(1.0F), .magnetic_field = turning_field});
        ASSERT_FALSE(estimate.calibrated);
    }
}

TEST(HeadingTrackerTest, DropsTheHeadingWhenTheMeasurementIsNotReliable) {
    const Rig::Values bad_samples[] = {
        {.fields = 31},
        {.fields = 63, .angular_velocity = {std::nullopt, 0.0F, 0.0F}},
        {.fields = 63, .angular_velocity = {0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN()}},
        {.fields = 63, .acceleration = {0.0F, 8.0F, -5.0F}, .angular_velocity = TurningRight(10.0F)},
    };
    for (const Rig::Values& bad : bad_samples) {
        Rig rig;
        rig.Calibrate();
        std::uint64_t epoch = 0;
        for (int i = 24; i < 28; ++i) {
            epoch = rig.Turn(i, 0.0F).epoch;
        }
        EXPECT_FALSE(rig.Sample(2800ms, bad).valid);
        const HeadingEstimate next = rig.Turn(29, 0.0F);
        EXPECT_FALSE(next.valid);
        EXPECT_TRUE(next.calibrated);
        EXPECT_NE(next.epoch, epoch);
        rig.Turn(30, 0.0F);
        EXPECT_TRUE(rig.Turn(31, 0.0F).valid);
    }
}

TEST(HeadingTrackerTest, CalibratesAgainWhenTheRoverClockRestarts) {
    Rig rig;
    rig.Calibrate();
    EXPECT_FALSE(rig.Sample(3400ms, {.source_us = 100}).calibrated);
}

TEST(HeadingHoldTest, DampsFirstThenCorrectsWithinTheLimitInBothDirections) {
    for (const float sign : {-1.0F, 1.0F}) {
        Rig rig;
        rig.Calibrate();
        HeadingHold hold;
        const auto first = Usable(rig.Turn(24, 20.0F * sign));
        ASSERT_TRUE(first.has_value());
        hold.Update(first, 2400ms, 15);
        hold.Update(first, 2450ms, 15);  // The same measurement must not move anything.
        EXPECT_EQ(hold.turn(), 0);
        for (int i = 25; i < 31; ++i) {
            hold.Update(Usable(rig.Turn(i, 20.0F * sign)), i * 100ms, 15);
            EXPECT_LT(static_cast<float>(hold.turn()) * sign, 0.0F);
            EXPECT_LE(std::abs(hold.turn()), 150);
        }
        hold.Update(Usable(rig.Turn(31, 0.0F)), 3100ms, 15);
        EXPECT_EQ(hold.turn(), sign > 0 ? -150 : 150);
        for (int i = 32; i < 65; ++i) {
            hold.Update(Usable(rig.Turn(i, 0.0F)), i * 100ms, 15);
        }
        EXPECT_TRUE(hold.gave_up());
        EXPECT_EQ(hold.turn(), 0);
    }
}

TEST(HeadingHoldTest, LimitsOnlyLargeCorrections) {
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

TEST(HeadingHoldTest, DropsItsTargetWhenTheHeadingIsLost) {
    Rig rig;
    rig.Calibrate();
    HeadingHold hold;
    hold.Update(Usable(rig.Turn(24, 0.0F)), 2400ms, 50);
    hold.Update(Usable(rig.Turn(25, 20.0F)), 2500ms, 50);
    EXPECT_LT(hold.turn(), 0);
    hold.Update(std::nullopt, 2850ms, 50);
    EXPECT_EQ(hold.turn(), 0);
    EXPECT_FALSE(hold.error_deg().has_value());
    for (int i = 29; i < 32; ++i) {
        hold.Update(Usable(rig.Turn(i, 0.0F)), i * 100ms, 50);
    }
    EXPECT_EQ(hold.error_deg(), 0.0F);
}

TEST(HeadingHoldTest, HoldsAgainstASteadyPushInASimpleModel) {
    // Checks only the direction and the damping: a rover that reacts late and slowly, and
    // a current that turns it at 3 degrees per second.
    Rig rig;
    rig.Calibrate();
    HeadingHold hold;
    std::deque<float> delayed(3, 0.0F);
    float rate = 0.0F;
    float yaw = 0.0F;
    for (int i = 24; i < 324; ++i) {
        hold.Update(Usable(rig.Turn(i, rate)), i * 100ms, 50);
        delayed.push_back(hold.turn());
        rate += 0.35F * (3.0F + 0.065F * delayed.front() - rate);
        delayed.pop_front();
        yaw += 0.1F * rate;
        ASSERT_LT(std::abs(yaw), 7.0F);
    }
    EXPECT_FALSE(hold.gave_up());
    EXPECT_LT(std::abs(yaw), 5.0F);
}

}  // namespace
}  // namespace xiaobots::powerray
