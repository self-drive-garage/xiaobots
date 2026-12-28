#include "platform/powerray/cockpit/words.hpp"

#include <chrono>
#include <optional>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

TEST(WordsTest, DescribesSticks) {
    EXPECT_EQ(Describe({}), "Neutral");
    EXPECT_EQ(Describe({.axes = {0, 0, 250, 0}}), "Forward 25%");
    EXPECT_EQ(Describe({.axes = {-1000, -125, -500, 0}}), "Reverse 50% + Turn left 12.5% + Dive 100%");
    EXPECT_EQ(Describe({.axes = {0, 0, 1200, 7}, .buttons = 3}), "z 1200 + r 7 + Buttons 0x3");
    EXPECT_EQ(DescribeMotion({.forward = 250, .right = 120}), "Forward 25% + Turn right 12%");
}

TEST(WordsTest, DescribesSticksInTheRoversAxes) {
    EXPECT_EQ(DescribeRaw({}), "Neutral");
    EXPECT_EQ(DescribeRaw({.axes = {1, -2, 250, 0}}), "x=1 y=-2 z=250 r=0");
    EXPECT_EQ(DescribeRaw({.buttons = 16}), "x=0 y=0 z=0 r=0 buttons=0x10");
}

TEST(WordsTest, ComparesOnlyRecentSticks) {
    const StickReport sent{.at = 1s, .axes = {0, 0, 250, 0}};
    const StickReport same{.at = 1200ms, .axes = {0, 0, 250, 0}};
    const StickReport other{.at = 1200ms};
    EXPECT_EQ(CompareSticks(sent, same, 1300ms), "Latest axes agree");
    EXPECT_EQ(CompareSticks(sent, other, 1300ms), "Latest axes differ");
    EXPECT_EQ(CompareSticks(sent, same, 1600ms), std::nullopt);
    EXPECT_EQ(CompareSticks(std::nullopt, same, 1300ms), std::nullopt);
}

TEST(WordsTest, ShowsTimes) {
    EXPECT_EQ(MinutesAndSeconds(0s), "00:00");
    EXPECT_EQ(MinutesAndSeconds(125s + 900ms), "02:05");
    EXPECT_DOUBLE_EQ(SecondsSince(1s, 1500ms), 0.5);
    EXPECT_DOUBLE_EQ(SecondsSince(2s, 1s), 0.0);
}

}  // namespace
}  // namespace xiaobots::powerray
