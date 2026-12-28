#include "platform/powerray/control/gear_shift.hpp"

#include <chrono>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kTryAgain = 1s;  // the rover reports its gear about three times a second
constexpr int kMostTries = 5;

}  // namespace

void GearShift::Request() {
    Cancel();
    view_.waiting = true;
}

void GearShift::Cancel() {
    view_.waiting = false;
    view_.ignored = false;
    tries_ = 0;
    sent_.reset();
}

void GearShift::Update(const RoverState& rover, Time now) {
    const std::optional<Report<SpeedGear>>& reported = rover.board.speed_gear;
    if (sent_ && reported && reported->at > *sent_ && reported->value == view_.chosen) {
        Cancel();
    } else if (view_.waiting && tries_ == kMostTries && now - *sent_ >= kTryAgain) {
        view_.waiting = false;
        view_.ignored = true;
    }
}

std::optional<SpeedGear> GearShift::TakeRequest(Time now) {
    if (!view_.waiting || tries_ == kMostTries || (sent_ && now - *sent_ < kTryAgain)) {
        return std::nullopt;
    }
    ++tries_;
    sent_ = now;
    return view_.chosen;
}

}  // namespace xiaobots::powerray
