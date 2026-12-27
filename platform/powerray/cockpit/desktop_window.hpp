#pragma once

#include <memory>
#include <string>

#include "platform/powerray/cockpit/window.hpp"

namespace xiaobots::powerray {

/// Opens a window on the screen. macOS allows that only on the program's first thread, which
/// is the lane "main". Throws std::runtime_error if there is no screen.
std::unique_ptr<Window> OpenDesktopWindow(const std::string& title);

}  // namespace xiaobots::powerray
