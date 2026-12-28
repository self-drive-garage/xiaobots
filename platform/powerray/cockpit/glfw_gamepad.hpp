#pragma once

#include <optional>
#include <string>

#include "platform/powerray/cockpit/window.hpp"

struct GLFWgamepadstate;

namespace xiaobots::powerray {

/// What GLFW has read from a controller, or nothing if the controller was gone by then.
std::optional<Gamepad> FromGlfw(std::string name, const GLFWgamepadstate& state);

/// Reads a controller, the first that GLFW knows how to read. When that goes away, another one
/// may take its place.
class GamepadReader {
public:
    std::optional<Gamepad> Read();

private:
    int id_ = 0;
};

}  // namespace xiaobots::powerray
