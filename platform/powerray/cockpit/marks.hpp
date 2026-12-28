#pragma once

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Bookmarks for the moments of a dive that matter later, each with a number key. They are
/// only on the screen while a dive is recorded.
class Marks {
public:
    /// Upwards from a place on the picture, at most `width` wide and on as few lines as
    /// possible. `usable` is false while a dialog is open.
    void Draw(const View& view, Outbox& out, ImVec2 bottom_left, float width, bool usable);

private:
    const char* last_ = nullptr;
    Time last_at_{};
};

}  // namespace xiaobots::powerray
