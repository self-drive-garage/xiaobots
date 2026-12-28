#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include "imgui/imgui.h"
#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray {

/// Where a stick is: from -1 to 1, to the right and up.
struct Thumbstick {
    double x = 0.0;
    double y = 0.0;

    bool operator==(const Thumbstick&) const = default;
};

/// The buttons of a controller that the cockpit uses, by their names on a DualShock 4.
enum class PadButton : std::uint8_t { kOptions, kCross, kCircle, kSquare, kTriangle, kUp, kDown, kL1, kR1 };

/// A game controller, such as a DualShock 4.
struct Gamepad {
    std::string name;
    Thumbstick left;
    Thumbstick right;
    std::set<PadButton> held;
};

/// What the cockpit draws on. The real one is in desktop_window.hpp; tests use one without a
/// screen.
class Window {
public:
    struct Input {
        bool focused = true;           // the keyboard belongs to this window
        bool close_requested = false;  // the operator has just asked to close it
        std::optional<Gamepad> gamepad = {};
    };

    virtual ~Window() = default;

    /// Collects what the keyboard, the mouse and the controller did, and starts a new Dear ImGui
    /// frame.
    virtual Input BeginFrame(Time now) = 0;
    /// Shows everything that was drawn since BeginFrame.
    virtual void EndFrame() = 0;
    /// Makes a camera picture ready to be drawn. It takes the place of the one before.
    virtual ImTextureID Upload(const VideoFrame& picture) = 0;
};

using OpenWindow = std::function<std::unique_ptr<Window>(const std::string& title)>;

}  // namespace xiaobots::powerray
