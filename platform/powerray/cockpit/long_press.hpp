#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "platform/powerray/cockpit/controller.hpp"
#include "platform/powerray/cockpit/window.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// What became of a press on a button of the controller.
enum class Press : std::uint8_t { kNone, kShort, kLong };

/// Tells a short press from a long one. Only a long one switches the motors on or off, as on the
/// rover's own handset, so that a thumb that slips does neither.
class LongPress {
public:
    /// Call it for every frame. A long press is reported once, when the button has been held for
    /// a second, and a short one when it is let go. What lies between them is a long press that
    /// somebody broke off, and does nothing.
    ///
    /// All of the press has to happen while it counts: a button that was down before does nothing.
    Press Update(const ControllerView& controller, PadButton button, bool counts, Time now) {
        if (!counts || !controller.connected) {
            *this = {};
            return Press::kNone;
        }
        if (controller.pressed.contains(button)) {
            since_ = now;
        }
        if (!since_) {
            return Press::kNone;
        }
        const Time held_for = now - *since_;
        const bool held = controller.held.contains(button);
        if (held && held_for < kLong) {
            progress_ = static_cast<float>(held_for.count()) / static_cast<float>(kLong.count());
            return Press::kNone;
        }
        *this = {};
        return held ? Press::kLong : held_for < kShort ? Press::kShort : Press::kNone;
    }
    /// How much of a long press is over, from 0 to 1.
    float progress() const { return progress_; }

private:
    static constexpr Time kLong = std::chrono::seconds(1);
    static constexpr Time kShort = std::chrono::milliseconds(500);

    std::optional<Time> since_;
    float progress_ = 0.0F;
};

}  // namespace xiaobots::powerray
