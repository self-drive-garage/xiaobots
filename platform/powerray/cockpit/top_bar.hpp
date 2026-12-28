#pragma once

#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// What the operator has chosen about the window itself.
struct Appearance {
    bool night = false;
    bool details = false;
};

/// The strip at the top: what the rover does, its heading, the recording and the battery.
inline constexpr float kTopBarHeight = 48.0F;
void DrawTopBar(const View& view, Outbox& out, Appearance& appearance);

}  // namespace xiaobots::powerray
