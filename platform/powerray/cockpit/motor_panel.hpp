#pragma once

#include <cstdint>
#include <optional>

#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Locking and unlocking the motors. Unlocking always asks first; locking never does.
class MotorPanel {
public:
    /// `editing` is true while the operator is typing somewhere else in the window.
    void Draw(const View& view, Outbox& out, bool editing);
    /// The question before the motors are unlocked, if it is open.
    void DrawQuestion(const View& view, Outbox& out);
    bool asking() const { return asked_generation_.has_value(); }

private:
    /// The rover's generation when the operator pressed "Unlock motors…". The question goes
    /// away when the rover does, so that nobody confirms something for another connection.
    std::optional<std::uint64_t> asked_generation_;
    bool just_asked_ = false;
};

}  // namespace xiaobots::powerray
