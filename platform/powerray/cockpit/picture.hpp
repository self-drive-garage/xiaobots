#pragma once

#include <vector>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// A part of the window.
struct Area {
    ImVec2 min;
    ImVec2 max;
};

/// Fills the current panel with the camera's picture, as large as possible. The depth and the
/// horizon are on its left, and the alerts at its top. Returns where more can be drawn over the
/// picture: all of it but a margin.
Area DrawPicture(const View& view, ImTextureID picture, const std::vector<Alert>& alerts);

}  // namespace xiaobots::powerray
