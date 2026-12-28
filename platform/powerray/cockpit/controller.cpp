#include "platform/powerray/cockpit/controller.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace xiaobots::powerray {
namespace {

// Parts of a stick's travel. At rest, a DualShock 4 was up to 0.02 away from its center.
constexpr double kDeadZone = 0.15;
constexpr double kAsGoodAsFull = 0.95;

/// How far a stick is pushed in one direction, in steps of a hundredth.
double Travel(double place) {
    const double travel = (std::abs(place) - kDeadZone) / (kAsGoodAsFull - kDeadZone);
    if (travel <= 0.0) {
        return 0.0;
    }
    return std::copysign(std::round(std::min(travel, 1.0) * 100.0) / 100.0, place);
}

Thumbstick Travel(const Thumbstick& stick) { return {.x = Travel(stick.x), .y = Travel(stick.y)}; }

Axes ToAxes(const Thumbstick& drive, const Thumbstick& lift) {
    return {.forward = drive.y, .right = std::abs(drive.x) >= std::abs(lift.x) ? drive.x : lift.x, .up = lift.y};
}

}  // namespace

std::optional<Side> SideFromName(std::string_view name) {
    return name == "left" ? std::optional(Side::kLeft) : name == "right" ? std::optional(Side::kRight) : std::nullopt;
}

void Controller::Update(const std::optional<Gamepad>& gamepad, bool key) {
    if (!gamepad) {
        view_ = {.lost = (view_.lost || view_.in_use) && !key, .drives = view_.drives};
        return;
    }
    if (!view_.connected) {
        // Whoever connects a controller wants to use it. But a button that is held already, for
        // example in a bag, has not been pressed.
        view_ = {
            .connected = true, .name = gamepad->name, .in_use = true, .drives = view_.drives, .held = gamepad->held};
    }
    view_.pressed.clear();
    std::ranges::set_difference(gamepad->held, view_.held, std::inserter(view_.pressed, view_.pressed.end()));
    view_.held = gamepad->held;
    view_.left = Travel(gamepad->left);
    view_.right = Travel(gamepad->right);
    const bool centered = view_.left == Thumbstick() && view_.right == Thumbstick();
    view_.counts = centered || (view_.counts && !key);
    view_.pushed = view_.counts && !centered;
    view_.in_use = !key && (view_.in_use || view_.pushed || !view_.pressed.empty());
    const bool left_drives = view_.drives == Side::kLeft;
    view_.axes = !view_.pushed ? Axes()
                 : left_drives ? ToAxes(view_.left, view_.right)
                               : ToAxes(view_.right, view_.left);
}

}  // namespace xiaobots::powerray
