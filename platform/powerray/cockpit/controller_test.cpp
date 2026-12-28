#include "platform/powerray/cockpit/controller.hpp"

#include <optional>
#include <set>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/cockpit/window.hpp"

namespace xiaobots::powerray {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr bool kKey = true;  // The pilot holds a key too.

/// A controller whose sticks have been at their centers.
class ControllerTest : public ::testing::Test {
protected:
    const ControllerView& Push(Thumbstick left, Thumbstick right = {}, bool key = false) {
        controller.Update(Gamepad{.name = "Pad", .left = left, .right = right, .held = held}, key);
        return controller.view();
    }
    const ControllerView& LetGo(bool key = false) { return Push({}, {}, key); }
    const ControllerView& TakeAway(bool key = false) {
        controller.Update(std::nullopt, key);
        return controller.view();
    }

    Controller controller{Side::kLeft};
    std::set<PadButton> held;

    void SetUp() override { LetGo(); }
};

TEST(SideTest, HasTheNamesOfTheSetting) {
    EXPECT_EQ(SideFromName("left"), Side::kLeft);
    EXPECT_EQ(SideFromName("right"), Side::kRight);
    EXPECT_EQ(SideFromName("middle"), std::nullopt);
}

TEST_F(ControllerTest, OneStickDrivesTheOtherOneLiftsAndBothTurn) {
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}).axes, Axes{.forward = 1.0});
    EXPECT_EQ(Push({.x = 0.0, .y = -1.0}).axes, Axes{.forward = -1.0});
    EXPECT_EQ(Push({.x = -1.0, .y = 0.0}).axes, Axes{.right = -1.0});
    EXPECT_EQ(Push({}, {.x = 0.0, .y = 1.0}).axes, Axes{.up = 1.0});
    EXPECT_EQ(Push({}, {.x = 0.0, .y = -1.0}).axes, Axes{.up = -1.0});
    EXPECT_EQ(Push({}, {.x = 1.0, .y = 0.0}).axes, Axes{.right = 1.0});
    EXPECT_EQ(LetGo().axes, Axes{});
}

TEST_F(ControllerTest, TheSticksCanBeSwappedOnceTheyHaveBeenLetGo) {
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}).axes, Axes{.forward = 1.0});
    controller.Drive(Side::kRight);
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}).axes, Axes{}) << "the rover would suddenly rise";
    EXPECT_FALSE(controller.view().counts);
    LetGo();
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}, {.x = 0.0, .y = -1.0}).axes, (Axes{.forward = -1.0, .up = 1.0}));
    EXPECT_EQ(TakeAway().drives, Side::kRight) << "another controller gets the same";
}

TEST_F(ControllerTest, TheStickThatIsPushedFurtherTurns) {
    EXPECT_GT(Push({.x = 0.3, .y = 0.0}, {.x = -0.2, .y = 0.0}).axes.right, 0.0);
    EXPECT_LT(Push({.x = 0.3, .y = 0.0}, {.x = -0.4, .y = 0.0}).axes.right, 0.0);
}

TEST_F(ControllerTest, AStickMovesTheRoverMoreTheFurtherItIsPushed) {
    EXPECT_EQ(Push({.x = 0.14, .y = -0.14}).axes, Axes{}) << "a thumb that only rests on it";
    EXPECT_FALSE(controller.view().pushed);
    EXPECT_DOUBLE_EQ(Push({.x = 0.0, .y = 0.55}).axes.forward, 0.5);
    EXPECT_DOUBLE_EQ(Push({.x = 0.0, .y = -0.55}).axes.forward, -0.5);
    EXPECT_DOUBLE_EQ(Push({.x = 0.0, .y = 0.96}).axes.forward, 1.0) << "not every stick gets to its end";
    double before = 0.0;
    for (int percent = 15; percent <= 100; ++percent) {
        const double now = Push({.x = 0.0, .y = percent / 100.0}).axes.forward;
        EXPECT_GE(now, before);
        EXPECT_LE(now - before, 0.021) << "it must not jump at " << percent;
        before = now;
    }
}

TEST_F(ControllerTest, OneThatComesWithAPushedStickMovesNothingUntilItIsLetGo) {
    TakeAway();
    const ControllerView& view = Push({.x = 0.0, .y = 1.0});
    EXPECT_TRUE(view.connected);
    EXPECT_EQ(view.name, "Pad");
    EXPECT_TRUE(view.in_use);
    EXPECT_FALSE(view.counts);
    EXPECT_FALSE(view.pushed);
    EXPECT_EQ(view.axes, Axes{});
    EXPECT_EQ(view.left, (Thumbstick{.x = 0.0, .y = 1.0})) << "the window shows it all the same";
    LetGo();
    EXPECT_TRUE(view.counts);
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}).axes, Axes{.forward = 1.0});
}

TEST_F(ControllerTest, WhateverIsTouchedLastIsInUse) {
    EXPECT_TRUE(controller.view().in_use) << "whoever connects it wants to use it";
    EXPECT_FALSE(LetGo(kKey).in_use);
    EXPECT_FALSE(LetGo().in_use);
    held = {PadButton::kTriangle};
    EXPECT_TRUE(LetGo().in_use);
    held.clear();
    EXPECT_TRUE(LetGo().in_use);
    EXPECT_FALSE(LetGo(kKey).in_use);
    LetGo();
    EXPECT_FALSE(Push({.x = 0.1, .y = 0.0}).in_use) << "a thumb that only rests on it";
    EXPECT_TRUE(Push({.x = 0.0, .y = 0.5}).in_use);
    EXPECT_TRUE(LetGo().in_use);
}

TEST_F(ControllerTest, AButtonIsPressedOnce) {
    EXPECT_THAT(LetGo().pressed, IsEmpty());
    held = {PadButton::kL1};
    EXPECT_THAT(LetGo().pressed, ElementsAre(PadButton::kL1));
    EXPECT_THAT(LetGo().pressed, IsEmpty());
    held.insert(PadButton::kCross);
    EXPECT_THAT(LetGo().pressed, ElementsAre(PadButton::kCross));
    EXPECT_THAT(controller.view().held, ElementsAre(PadButton::kCross, PadButton::kL1));
    held = {PadButton::kCross};
    EXPECT_THAT(LetGo().pressed, IsEmpty());

    TakeAway();
    EXPECT_THAT(controller.view().held, IsEmpty());
    EXPECT_THAT(LetGo().pressed, IsEmpty()) << "it came with a button that something holds down";
    EXPECT_THAT(controller.view().held, ElementsAre(PadButton::kCross));
}

TEST_F(ControllerTest, AKeyTakesOverFromAControllerThatIsStuck) {
    held = {PadButton::kCircle};
    EXPECT_TRUE(Push({.x = 0.0, .y = 1.0}).pushed);
    for (const bool key : {true, false, true, false}) {
        const ControllerView& view = Push({.x = 0.0, .y = 1.0}, {}, key);
        EXPECT_FALSE(view.in_use);
        EXPECT_FALSE(view.pushed);
        EXPECT_EQ(view.axes, Axes{});
    }
    EXPECT_TRUE(LetGo(kKey).counts) << "nobody has to let go of sticks that rest";
    EXPECT_EQ(Push({.x = 0.0, .y = 1.0}).axes, Axes{.forward = 1.0});
}

TEST_F(ControllerTest, RemembersThatItWentAwayUntilItIsBackOrAKeyIsTouched) {
    Push({.x = 0.0, .y = 1.0});
    EXPECT_TRUE(TakeAway().lost);
    EXPECT_FALSE(controller.view().connected);
    EXPECT_FALSE(controller.view().in_use);
    EXPECT_EQ(controller.view().axes, Axes{});
    EXPECT_TRUE(TakeAway().lost);
    EXPECT_FALSE(LetGo().lost);
    EXPECT_TRUE(TakeAway().lost);
    EXPECT_FALSE(TakeAway(kKey).lost);
    EXPECT_FALSE(TakeAway().lost);

    LetGo();
    LetGo(kKey);
    EXPECT_FALSE(TakeAway().lost) << "the keys were in use";
}

}  // namespace
}  // namespace xiaobots::powerray
