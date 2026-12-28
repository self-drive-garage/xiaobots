#pragma once

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/view.hpp"

// What a pilot looks at while driving, next to the picture and on it. Each shows a dash
// when the rover does not report its value.

namespace xiaobots::powerray {

/// A strip of compass numbers that moves behind a fixed mark. With a policy that holds the
/// heading, a second mark shows where it wants to go.
void DrawHeading(const View& view, ImVec2 corner, ImVec2 size);

inline constexpr ImVec2 kDepthSize = {116.0F, 76.0F};
void DrawDepth(const View& view, ImVec2 corner);

/// The horizon as the rover sees it. It is parallel to the real one in the picture.
inline constexpr ImVec2 kTiltSize = {116.0F, 142.0F};
void DrawTilt(const View& view, ImVec2 corner);

}  // namespace xiaobots::powerray
