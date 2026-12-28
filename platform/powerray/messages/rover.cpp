#include "platform/powerray/messages/rover.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

// Some firmware sends a board heartbeat only about every five seconds.
constexpr Time kHeartbeatTimeout = 12s;
constexpr Time kTrafficTimeout = 3s;

}  // namespace

std::string_view Name(SpeedGear gear) {
    switch (gear) {
        case SpeedGear::kLow:
            return "low";
        case SpeedGear::kMedium:
            return "medium";
        case SpeedGear::kHigh:
            return "high";
    }
    std::unreachable();
}

std::optional<SpeedGear> SpeedGearFromName(std::string_view name) {
    const auto found = std::ranges::find(kSpeedGears, name, [](SpeedGear gear) { return Name(gear); });
    return found == kSpeedGears.end() ? std::nullopt : std::optional(*found);
}

bool Online(const RoverState& rover, Time now) {
    const std::optional<Time> heartbeat = rover.board.heartbeat;
    const std::optional<Time> traffic = rover.board.any_message.or_else([&] { return heartbeat; });
    return rover.connected && heartbeat && now - *heartbeat < kHeartbeatTimeout && now - *traffic < kTrafficTimeout;
}

}  // namespace xiaobots::powerray
