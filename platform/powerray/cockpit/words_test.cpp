#include "platform/powerray/cockpit/words.hpp"

#include <chrono>
#include <optional>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

TEST(WordsTest, DescribesSticks) {
    EXPECT_EQ(Describe({}), "Centered");
    EXPECT_EQ(Describe({.forward = 250}), "Forward 25%");
    EXPECT_EQ(Describe({.forward = -500, .right = -123, .up = -1000}), "Back 50% + Left 12% + Dive 100%");
    EXPECT_EQ(Describe({.right = 2, .up = 746}), "Right 1% + Rise 75%") << "a little is more than nothing";
}

TEST(WordsTest, DescribesHowTheRoverLies) {
    EXPECT_EQ(DescribeRoll({}), "0°");
    EXPECT_EQ(DescribeRoll({.roll_rad = 0.2F}), "11° right");
    EXPECT_EQ(DescribeRoll({.roll_rad = -1.5F}), "86° left");
    EXPECT_EQ(DescribePitch({.pitch_rad = -0.5F}), "29° down");
    EXPECT_EQ(DescribePitch({.pitch_rad = 0.5F}), "29° up");
}

TEST(WordsTest, KnowsThePolicyOfThisApp) {
    EXPECT_EQ(DescribePolicy("heading_hold").name, "Hold heading");
    EXPECT_EQ(DescribePolicy("reef_follower").name, "reef_follower");
    EXPECT_NE(DescribePolicy("heading_hold").explanation, DescribePolicy("reef_follower").explanation);
}

TEST(WordsTest, ShowsTimes) {
    EXPECT_EQ(MinutesAndSeconds(0s), "00:00");
    EXPECT_EQ(MinutesAndSeconds(125s + 900ms), "02:05");
    EXPECT_DOUBLE_EQ(SecondsSince(1s, 1500ms), 0.5);
    EXPECT_DOUBLE_EQ(SecondsSince(2s, 1s), 0.0);
}

TEST(WordsTest, SaysHowMuchRoomIsLeft) {
    EXPECT_EQ(RoomFor(0), "about 0 minutes");
    EXPECT_EQ(RoomFor(1'000'000'000), "about 18 minutes");
    EXPECT_EQ(RoomFor(200'000'000'000), "about 61 hours");
    EXPECT_TRUE(LowSpace(2'000'000'000));
    EXPECT_FALSE(LowSpace(3'000'000'000));
}

TEST(WordsTest, OldReportsDoNotCount) {
    const std::optional<Report<int>> report = Report<int>{7, 1s};
    EXPECT_EQ(Current(report, 3900ms), 7);
    EXPECT_EQ(Current(report, 4s), std::nullopt);
    EXPECT_EQ(Current(std::optional<Report<int>>(), 1s), std::nullopt);
}

}  // namespace
}  // namespace xiaobots::powerray
