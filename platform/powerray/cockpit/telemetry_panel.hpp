#pragma once

#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// What the rover reports: sticks, motor speeds, attitude and the inertial sensors.
void DrawTelemetry(const View& view);

}  // namespace xiaobots::powerray
