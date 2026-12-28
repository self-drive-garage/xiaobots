#pragma once

#include "platform/powerray/cockpit/controls.hpp"
#include "platform/powerray/cockpit/dialogs.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The panel at the side for those who want to know more. Nothing in it is needed to drive.
inline constexpr float kDetailsWidth = 320.0F;
void DrawDetails(const View& view, Outbox& out, Dialogs& dialogs, Controls& controls);

}  // namespace xiaobots::powerray
