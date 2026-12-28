#pragma once

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The camera's newest picture, as large as possible, and whether it is still live.
void DrawCamera(const View& view, ImTextureID picture);

}  // namespace xiaobots::powerray
