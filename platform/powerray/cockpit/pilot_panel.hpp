#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Steering with the keyboard or the mouse, the lights, and switching the policy on.
///
/// It only tells the helm what is held right now, many times per second. When it stops, for
/// whatever reason, the helm centers the sticks.
class PilotPanel {
public:
    /// `editing` is true while the operator is typing somewhere else in the window, and
    /// `asking` while the question about the motors is open.
    void Draw(const View& view, Outbox& out, bool editing, bool asking);

private:
    static constexpr std::size_t kDirectionCount = 6;

    struct Moment;
    /// What the operator should do or know now.
    std::string Advice(const HelmState& helm, const Moment& moment) const;
    void DrawSwitches(const View& view, Outbox& out, const Moment& moment) const;
    void DrawDirections(const View& view, bool usable);
    void DrawLimits(const View& view, Outbox& out, const Moment& moment) const;

    /// Everything was let go since the controls became usable. Until then nothing that is held
    /// counts, so that a key pressed earlier cannot start a movement.
    bool centered_ = false;
    std::optional<std::size_t> held_button_;
    /// The mouse went down on a direction and is still down, even if it moved away since.
    bool mouse_steers_ = false;
};

}  // namespace xiaobots::powerray
