#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/dialogs.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The bar at the bottom: the keys that move the rover, how strongly they do it, the lights
/// and the policy, and one large button that starts and ends a dive.
///
/// In a replay it shows what was pressed during the dive.
class Controls {
public:
    static constexpr float kHeight = 112.0F;

    void Draw(const View& view, Outbox& out, Dialogs& dialogs);

    /// For a moment after somebody pressed a key that could not move the rover.
    bool pushed_in_vain(Time now) const;

private:
    /// Why the keys do not count at the moment, or empty. Shift does not matter.
    std::string WhyPaused(const View& view, const Dialogs& dialogs);
    void DrawKeys(const View& view, ImVec2 corner);
    void DrawStrength(const View& view, Outbox& out, ImVec2 corner, float width) const;
    void DrawSwitches(const View& view, Outbox& out, ImVec2 corner, float width) const;
    void DrawMainButton(const View& view, Outbox& out, Dialogs& dialogs, ImVec2 corner, ImVec2 size) const;
    void SendInput(const View& view, Outbox& out, const std::string& paused);

    std::optional<std::size_t> held_button_;  // the key on the screen that the mouse holds down
    bool mouse_steers_ = false;               // the mouse has not been let go since then
    bool stop_held_ = false;                  // the same for the key that stops
    std::optional<Time> away_at_;             // when another window was last in front
    std::optional<Time> pushed_at_;
};

}  // namespace xiaobots::powerray
