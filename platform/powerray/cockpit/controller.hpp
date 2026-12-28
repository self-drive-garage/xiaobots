#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include "platform/powerray/cockpit/window.hpp"
#include "platform/powerray/messages/control.hpp"

namespace xiaobots::powerray {

enum class Side : std::uint8_t { kLeft, kRight };
std::optional<Side> SideFromName(std::string_view name);

/// What the window knows about the controller.
struct ControllerView {
    bool connected = false;
    std::string name;
    bool in_use = false;  // the pilot touched it last, and not the keys
    bool lost = false;    // it went away while it was in use, and no key has been touched since
    bool counts = false;  // both sticks have been at their centers since it came or a key took over
    bool pushed = false;  // a stick is away from its center, and counts

    // How far each stick is pushed, without the part of its travel that does nothing.
    Thumbstick left;
    Thumbstick right;
    Side drives = Side::kLeft;  // the stick for forward and back
    Axes axes;                  // what they ask for

    std::set<PadButton> held;
    std::set<PadButton> pressed;  // those that were not held in the frame before
};

/// Turns what a controller does into what the pilot wants.
///
/// One stick drives forward and back, the other one makes the rover rise and dive, and either of
/// them turns it. Close to its center a stick does nothing, because a thumb never rests exactly
/// there, and never pushes exactly straight.
///
/// Either the controller steers or the keys do, whichever was touched last. A key takes over even
/// from a stick that is pushed: a controller that loses its radio link leaves its sticks where
/// they were, until the computer notices. From then on, and also when a controller comes, the
/// sticks move nothing until both have been let go once.
class Controller {
public:
    explicit Controller(Side drives) { Drive(drives); }

    /// Call it for every frame, with the controller that is connected, if any. `key` is true
    /// while the pilot holds a key that moves the rover.
    void Update(const std::optional<Gamepad>& gamepad, bool key);
    /// From now on this stick drives forward and back, as soon as both have been let go.
    void Drive(Side side) {
        view_.drives = side;
        view_.counts = false;
    }

    const ControllerView& view() const { return view_; }

private:
    ControllerView view_;
};

}  // namespace xiaobots::powerray
