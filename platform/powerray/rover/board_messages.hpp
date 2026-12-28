#pragma once

#include <cstdint>
#include <string_view>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/mavlink.hpp"

// What the rover's board sends, with every value where the real one puts it: the opposite of
// TelemetryDecoder. The simulated rover and the tests need it.

namespace xiaobots::powerray::mavlink::board {

struct Message {
    Id id{};
    Bytes payload;
};

Message Heartbeat(SpeedGear gear);
/// Whether the motors are unlocked, and how bright the lights are.
Message Status(bool unlocked, std::uint8_t light_percent);
Message BatteryStatus(const Battery& battery);
/// `index` is the motor's place in BoardReports.
Message MotorStatus(std::uint8_t index, const MotorReadout& motor);
Message AttitudeReport(const Attitude& attitude, std::uint32_t source_ms);
Message DepthReport(float depth_m, bool feels_water);
Message PressureReport(float absolute_kpa, std::uint64_t source_us);
Message StickEcho(const Motion& motion);
/// Its generation does not count: only the connection has one.
Message Imu(const ImuSample& sample);
/// Severity 2 is critical, and 6 is for information.
Message Text(std::uint8_t severity, std::string_view text);

}  // namespace xiaobots::powerray::mavlink::board
