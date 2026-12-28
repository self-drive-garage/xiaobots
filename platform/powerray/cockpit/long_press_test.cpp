#include "platform/powerray/cockpit/long_press.hpp"

#include <chrono>
#include <optional>
#include <set>

#include "gtest/gtest.h"
#include "platform/powerray/cockpit/controller.hpp"
#include "platform/powerray/cockpit/window.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

/// A thumb on one button of a controller, and a press that watches it, 40 times a second.
class LongPressTest : public ::testing::Test {
protected:
    /// What came of it during this time, at most one thing.
    Press Wait(Time duration, bool counts = true) {
        Press result = Press::kNone;
        for (const Time end = now_ + duration; now_ < end; now_ += 25ms) {
            controller_.Update(gamepad, /*key=*/false);
            const Press press = press_.Update(controller_.view(), PadButton::kCross, counts, now_);
            EXPECT_TRUE(press == Press::kNone || result == Press::kNone) << "it was reported twice";
            result = press == Press::kNone ? result : press;
        }
        return result;
    }
    Press Hold(Time duration) {
        gamepad->held = {PadButton::kCross};
        return Wait(duration);
    }
    Press LetGo() {
        gamepad->held.clear();
        return Wait(1s);
    }
    float progress() const { return press_.progress(); }

    std::optional<Gamepad> gamepad = Gamepad{};

    void SetUp() override { EXPECT_EQ(LetGo(), Press::kNone); }

private:
    Controller controller_{Side::kLeft};
    LongPress press_;
    Time now_ = 0ms;
};

TEST_F(LongPressTest, ShowsHowFarItIsAndIsReportedOnce) {
    EXPECT_EQ(progress(), 0.0F);
    EXPECT_EQ(Hold(525ms), Press::kNone);
    EXPECT_FLOAT_EQ(progress(), 0.5F);
    EXPECT_EQ(Hold(500ms), Press::kLong);
    EXPECT_EQ(progress(), 0.0F);
    EXPECT_EQ(Hold(5s), Press::kNone);
    EXPECT_EQ(LetGo(), Press::kNone);
    EXPECT_EQ(Hold(1025ms), Press::kLong) << "the next one counts again";
}

TEST_F(LongPressTest, IsShortOnlyWhenItIsLetGoSoon) {
    EXPECT_EQ(Hold(25ms), Press::kNone);
    EXPECT_EQ(LetGo(), Press::kShort);
    EXPECT_EQ(Hold(475ms), Press::kNone);
    EXPECT_EQ(LetGo(), Press::kShort);
    for (const Time broken_off : {500ms, 700ms, 1000ms}) {
        EXPECT_EQ(Hold(broken_off), Press::kNone);
        EXPECT_EQ(LetGo(), Press::kNone) << broken_off.count();
        EXPECT_EQ(progress(), 0.0F);
    }
}

TEST_F(LongPressTest, AllOfItHasToHappenWhileItCounts) {
    gamepad->held = {PadButton::kCross};
    EXPECT_EQ(Wait(100ms, /*counts=*/false), Press::kNone);
    EXPECT_EQ(Wait(3s), Press::kNone);
    EXPECT_EQ(LetGo(), Press::kNone);

    EXPECT_EQ(Hold(200ms), Press::kNone);
    EXPECT_EQ(Wait(100ms, /*counts=*/false), Press::kNone);
    EXPECT_EQ(progress(), 0.0F);
    EXPECT_EQ(LetGo(), Press::kNone);
}

TEST_F(LongPressTest, AControllerThatGoesAwayHasNotLetGo) {
    EXPECT_EQ(Hold(200ms), Press::kNone);
    gamepad.reset();
    EXPECT_EQ(Wait(1s), Press::kNone);
    EXPECT_EQ(progress(), 0.0F);
    gamepad = Gamepad{.name = "Another one", .left = {}, .right = {}, .held = {PadButton::kCross}};
    EXPECT_EQ(Wait(3s), Press::kNone) << "it was held already when it came";
    EXPECT_EQ(LetGo(), Press::kNone);
}

TEST_F(LongPressTest, OnlyItsOwnButtonMatters) {
    gamepad->held = {PadButton::kCircle};
    EXPECT_EQ(Wait(2s), Press::kNone);
    gamepad->held.insert(PadButton::kCross);
    EXPECT_EQ(Wait(500ms), Press::kNone);
    gamepad->held.erase(PadButton::kCircle);
    EXPECT_EQ(Wait(525ms), Press::kLong);
}

}  // namespace
}  // namespace xiaobots::powerray
