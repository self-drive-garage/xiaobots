#include "platform/powerray/control/lights.hpp"

#include <chrono>
#include <format>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kFresh = 1s;  // the rover reports the brightness five times per second

}  // namespace

std::optional<bool> Lights::TakeRequest(const RoverState& rover, Time now) {
    const std::optional<Change> request = std::exchange(requested_, std::nullopt);
    const bool valid =
        request && request->generation == rover.generation && Online(rover, now) && now - request->at < kFresh;
    return valid ? std::optional(request->on) : std::nullopt;
}

LightView Lights::View(const RoverState& rover, Time now) const {
    if (!Online(rover, now)) {
        return {.on = false, .available = false, .status = "The rover is not connected"};
    }
    const auto current = [&](const std::optional<Change>& change) {
        return change && change->generation == rover.generation;
    };
    if (current(requested_) && now - requested_->at < kFresh) {
        return {.on = requested_->on, .available = true, .status = "The rover is being told"};
    }
    // The handset can change the lights too, so a newer report always wins.
    const auto& report = rover.board.light_percent;
    if (report && (!current(written_) || report->at > written_->at)) {
        const char* when = now - report->at < kFresh ? "The rover reports" : "The rover last reported";
        return {.on = report->value != 0, .available = true, .status = std::format("{} {}%", when, report->value)};
    }
    if (current(written_)) {
        return {.on = written_->on,
                .available = true,
                .status = now - written_->at < kFresh ? "The rover was told" : "The rover has not confirmed it"};
    }
    return {.on = false, .available = true, .status = "The rover has not reported them yet"};
}

}  // namespace xiaobots::powerray
