#pragma once

#include <functional>
#include <memory>
#include <string>

#include "imgui/imgui.h"
#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray {

/// What the cockpit draws on. The real one is in desktop_window.hpp; tests use one without a
/// screen.
class Window {
public:
    struct Input {
        bool focused = true;           // the keyboard belongs to this window
        bool close_requested = false;  // the operator has just asked to close it
    };

    virtual ~Window() = default;

    /// Collects what the keyboard and the mouse did, and starts a new Dear ImGui frame.
    virtual Input BeginFrame(Time now) = 0;
    /// Shows everything that was drawn since BeginFrame.
    virtual void EndFrame() = 0;
    /// Makes a camera picture ready to be drawn. It takes the place of the one before.
    virtual ImTextureID Upload(const VideoFrame& picture) = 0;
};

using OpenWindow = std::function<std::unique_ptr<Window>(const std::string& title)>;

}  // namespace xiaobots::powerray
