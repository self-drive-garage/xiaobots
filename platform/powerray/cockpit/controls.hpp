#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/controller.hpp"
#include "platform/powerray/cockpit/dialogs.hpp"
#include "platform/powerray/cockpit/long_press.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/view.hpp"
#include "platform/powerray/cockpit/window.hpp"

namespace xiaobots::powerray {

/// The bar at the bottom: what moves the rover, how strongly it does it, the lights and the
/// policy, and one large button that starts and ends a dive. It shows the keys, or the
/// controller if the pilot used that last.
///
/// In a replay it shows what was pressed during the dive.
class Controls {
public:
    static constexpr float kHeight = 112.0F;

    explicit Controls(Side drives) : controller_(drives) {}

    /// Call it for every frame before anything is drawn.
    const ControllerView& Read(const std::optional<Gamepad>& gamepad, Outbox& out, Time now);
    /// From now on this stick of the controller drives forward and back.
    void Drive(Side side) { controller_.Drive(side); }

    void Draw(const View& view, Outbox& out, Dialogs& dialogs);

    /// For a moment after somebody touched a control that could not move the rover.
    bool pushed_in_vain(Time now) const;

private:
    /// Why the controls do not count at the moment, or empty. Shift does not matter.
    std::string WhyPaused(const View& view, const Dialogs& dialogs);
    void DrawKeys(const View& view, ImVec2 corner);
    void DrawController(const View& view, ImVec2 corner);
    void DrawStrength(const View& view, Outbox& out, ImVec2 corner, float width) const;
    void DrawSwitches(const View& view, Outbox& out, ImVec2 corner, float width) const;
    void DrawMainButton(const View& view, Outbox& out, Dialogs& dialogs, ImVec2 corner, ImVec2 size);
    void SendInput(const View& view, Outbox& out, const std::string& paused);

    Controller controller_;
    bool key_took_over_ = false;  // in this frame, from the controller
    LongPress end_press_;
    LongPress take_over_press_;
    std::optional<std::size_t> held_button_;  // the key on the screen that the mouse holds down
    bool mouse_steers_ = false;               // the mouse has not been let go since then
    bool stop_held_ = false;                  // the same for the one that stops
    std::optional<Time> away_at_;             // when another window was last in front
    std::optional<Time> pushed_at_;
};

}  // namespace xiaobots::powerray
