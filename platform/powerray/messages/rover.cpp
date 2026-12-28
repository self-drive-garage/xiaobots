#include "platform/powerray/messages/rover.hpp"

#include <chrono>
#include <cstddef>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

// Some firmware sends a board heartbeat only about every five seconds.
constexpr Time kHeartbeatTimeout = 12s;
constexpr Time kTrafficTimeout = 3s;

}  // namespace

StickReport StickReport::FromPayload(std::span<const std::uint8_t> payload, Time at) {
    StickReport report{.at = at};
    for (std::size_t axis = 0; axis < report.axes.size(); ++axis) {
        report.axes[axis] = ReadLittleEndian<std::int16_t>(payload, 2 * axis);
    }
    report.buttons = ReadLittleEndian<std::uint16_t>(payload, 8);
    return report;
}

bool Online(const RoverState& rover, Time now) {
    const std::optional<Time> heartbeat = rover.board.heartbeat;
    const std::optional<Time> traffic = rover.board.any_message.or_else([&] { return heartbeat; });
    return rover.connected && heartbeat && now - *heartbeat < kHeartbeatTimeout && now - *traffic < kTrafficTimeout;
}

}  // namespace xiaobots::powerray
