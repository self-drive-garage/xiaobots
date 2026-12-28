#pragma once

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The two sticks of the controller: where they are, and what each of them does.
void DrawSticks(const View& view, ImVec2 corner, ImVec2 size, bool usable);

}  // namespace xiaobots::powerray
