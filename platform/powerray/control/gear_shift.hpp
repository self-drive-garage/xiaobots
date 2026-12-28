#pragma once

#include <optional>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Puts the rover into the speed gear that the operator wants, and checks its reports to see
/// whether that worked. If the rover changes to another gear later, that is the handset's
/// doing, and nobody fights over it.
class GearShift {
public:
    explicit GearShift(SpeedGear chosen) { view_.chosen = chosen; }

    void Choose(SpeedGear gear) { view_.chosen = gear; }
    /// Sends the chosen gear at once, and again every second until the rover reports it.
    void Request();
    void Cancel();

    void Update(const RoverState& rover, Time now);
    /// The gear that has to be sent now, if any.
    std::optional<SpeedGear> TakeRequest(Time now);

    const GearView& view() const { return view_; }

private:
    GearView view_;
    int tries_ = 0;
    std::optional<Time> sent_;
};

}  // namespace xiaobots::powerray
