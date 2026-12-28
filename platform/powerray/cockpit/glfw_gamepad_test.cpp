#include "platform/powerray/cockpit/glfw_gamepad.hpp"

#include <algorithm>
#include <iterator>
#include <optional>
#include <set>
#include <utility>

#include "gtest/gtest.h"
#include "platform/powerray/cockpit/window.hpp"

#define GLFW_INCLUDE_NONE
#include "GLFW/glfw3.h"

namespace xiaobots::powerray {
namespace {

TEST(GlfwGamepadTest, UpIsPositive) {
    GLFWgamepadstate state{};
    state.axes[GLFW_GAMEPAD_AXIS_LEFT_X] = -0.25F;
    state.axes[GLFW_GAMEPAD_AXIS_LEFT_Y] = -1.0F;
    state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X] = 0.5F;
    state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y] = 0.75F;
    const std::optional<Gamepad> gamepad = FromGlfw("Pad", state);
    ASSERT_TRUE(gamepad);
    EXPECT_EQ(gamepad->name, "Pad");
    EXPECT_EQ(gamepad->left, (Thumbstick{.x = -0.25, .y = 1.0}));
    EXPECT_EQ(gamepad->right, (Thumbstick{.x = 0.5, .y = -0.75}));
    EXPECT_EQ(gamepad->held, std::set<PadButton>());
}

TEST(GlfwGamepadTest, KnowsTheButtonsOfADualShock) {
    for (const auto& [id, button] : {std::pair(GLFW_GAMEPAD_BUTTON_START, PadButton::kOptions),
                                     {GLFW_GAMEPAD_BUTTON_CROSS, PadButton::kCross},
                                     {GLFW_GAMEPAD_BUTTON_CIRCLE, PadButton::kCircle},
                                     {GLFW_GAMEPAD_BUTTON_SQUARE, PadButton::kSquare},
                                     {GLFW_GAMEPAD_BUTTON_TRIANGLE, PadButton::kTriangle},
                                     {GLFW_GAMEPAD_BUTTON_DPAD_UP, PadButton::kUp},
                                     {GLFW_GAMEPAD_BUTTON_DPAD_DOWN, PadButton::kDown},
                                     {GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, PadButton::kL1},
                                     {GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, PadButton::kR1}}) {
        GLFWgamepadstate state{};
        state.buttons[id] = GLFW_PRESS;
        const std::optional<Gamepad> gamepad = FromGlfw("Pad", state);
        ASSERT_TRUE(gamepad);
        EXPECT_EQ(gamepad->held, std::set{button}) << id;
    }
}

TEST(GlfwGamepadTest, ButtonsWithoutAMeaningAreLeftOut) {
    GLFWgamepadstate state{};
    for (const int id :
         {GLFW_GAMEPAD_BUTTON_BACK, GLFW_GAMEPAD_BUTTON_GUIDE, GLFW_GAMEPAD_BUTTON_LEFT_THUMB,
          GLFW_GAMEPAD_BUTTON_RIGHT_THUMB, GLFW_GAMEPAD_BUTTON_DPAD_LEFT, GLFW_GAMEPAD_BUTTON_DPAD_RIGHT}) {
        state.buttons[id] = GLFW_PRESS;
    }
    const std::optional<Gamepad> gamepad = FromGlfw("Pad", state);
    ASSERT_TRUE(gamepad);
    EXPECT_EQ(gamepad->held, std::set<PadButton>());
}

TEST(GlfwGamepadTest, AControllerThatIsGoneIsNotOneAtFullSpeed) {
    // What GLFW makes of it when macOS refuses to read a DualShock 4 that is going away.
    GLFWgamepadstate state{};
    std::ranges::fill(state.axes, -1.0F);
    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_UP] = GLFW_PRESS;
    EXPECT_EQ(FromGlfw("Pad", state), std::nullopt);

    state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_UP] = GLFW_RELEASE;
    EXPECT_NE(FromGlfw("Pad", state), std::nullopt) << "any other controller may get this far";
}

}  // namespace
}  // namespace xiaobots::powerray
