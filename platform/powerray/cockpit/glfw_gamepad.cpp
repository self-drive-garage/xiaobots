#include "platform/powerray/cockpit/glfw_gamepad.hpp"

#include <array>
#include <utility>

#define GLFW_INCLUDE_NONE
#include "GLFW/glfw3.h"

namespace xiaobots::powerray {
namespace {

constexpr std::array<std::pair<int, PadButton>, 9> kButtons = {{{GLFW_GAMEPAD_BUTTON_START, PadButton::kOptions},
                                                                {GLFW_GAMEPAD_BUTTON_CROSS, PadButton::kCross},
                                                                {GLFW_GAMEPAD_BUTTON_CIRCLE, PadButton::kCircle},
                                                                {GLFW_GAMEPAD_BUTTON_SQUARE, PadButton::kSquare},
                                                                {GLFW_GAMEPAD_BUTTON_TRIANGLE, PadButton::kTriangle},
                                                                {GLFW_GAMEPAD_BUTTON_DPAD_UP, PadButton::kUp},
                                                                {GLFW_GAMEPAD_BUTTON_DPAD_DOWN, PadButton::kDown},
                                                                {GLFW_GAMEPAD_BUTTON_LEFT_BUMPER, PadButton::kL1},
                                                                {GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER, PadButton::kR1}}};

/// GLFW asks macOS for one value after the other. When a controller goes away, macOS refuses
/// shortly before GLFW hears of it, and GLFW takes 0 instead. That looks like the upper direction
/// button, and like sticks in their upper left corners, where no thumb can push them.
bool WasRefused(const GLFWgamepadstate& state) {
    return state.buttons[GLFW_GAMEPAD_BUTTON_DPAD_UP] == GLFW_PRESS && state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X] <= -1.0F &&
           state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y] <= -1.0F;
}

}  // namespace

std::optional<Gamepad> FromGlfw(std::string name, const GLFWgamepadstate& state) {
    if (WasRefused(state)) {
        return std::nullopt;
    }
    const auto stick = [&state](int x, int y) {  // GLFW counts downwards.
        return Thumbstick{.x = state.axes[x], .y = -state.axes[y]};
    };
    Gamepad gamepad{.name = std::move(name),
                    .left = stick(GLFW_GAMEPAD_AXIS_LEFT_X, GLFW_GAMEPAD_AXIS_LEFT_Y),
                    .right = stick(GLFW_GAMEPAD_AXIS_RIGHT_X, GLFW_GAMEPAD_AXIS_RIGHT_Y),
                    .held = {}};
    for (const auto& [id, button] : kButtons) {
        if (state.buttons[id] == GLFW_PRESS) {
            gamepad.held.insert(button);
        }
    }
    return gamepad;
}

std::optional<Gamepad> GamepadReader::Read() {
    // The controller can go away between two calls. So the one that reads it comes last.
    const char* const name = glfwGetGamepadName(id_);
    GLFWgamepadstate state;
    if (name != nullptr && glfwGetGamepadState(id_, &state) == GLFW_TRUE) {
        return FromGlfw(name, state);
    }
    id_ = GLFW_JOYSTICK_1;
    while (id_ < GLFW_JOYSTICK_LAST && glfwJoystickIsGamepad(id_) == GLFW_FALSE) {
        ++id_;
    }
    return std::nullopt;
}

}  // namespace xiaobots::powerray
