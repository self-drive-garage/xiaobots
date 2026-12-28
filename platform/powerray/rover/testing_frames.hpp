#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "platform/powerray/messages/little_endian.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/board_messages.hpp"
#include "platform/powerray/rover/mavlink.hpp"

// Rover messages for tests.

namespace xiaobots::powerray::testing {

/// Bytes copied from a real capture.
inline Bytes Hex(std::string_view text) {
    Bytes bytes;
    for (std::size_t i = 0; i + 1 < text.size(); i += 2) {
        bytes.push_back(static_cast<std::uint8_t>(std::stoi(std::string(text.substr(i, 2)), nullptr, 16)));
    }
    return bytes;
}

inline Bytes BoardFrame(mavlink::Id id, const Bytes& payload, mavlink::Sender sender = mavlink::kBoard,
                        std::uint8_t sequence = 0) {
    return mavlink::Encode({.sequence = sequence, .sender = sender, .id = id, .payload = payload});
}
inline Bytes BoardFrame(const mavlink::board::Message& message, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(message.id, message.payload, sender);
}

inline Bytes StatusText(std::string_view text, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::board::Text(2, text), sender);
}

inline Bytes Heartbeat(SpeedGear gear = SpeedGear::kLow, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::board::Heartbeat(gear), sender);
}

/// What the board repeats five times a second: whether its motors are unlocked, and the lights.
inline Bytes PvStatus(bool unlocked, std::uint8_t light_percent = 0, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::board::Status(unlocked, light_percent), sender);
}

inline Bytes DepthReport(float depth_m, bool feels_water = true, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::board::DepthReport(depth_m, feels_water), sender);
}

inline Bytes AttitudeReport(const Attitude& attitude, std::uint32_t source_ms = 0,
                            mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::board::AttitudeReport(attitude, source_ms), sender);
}

/// A stick message. The axes are x, y, z and r.
inline Bytes Sticks(std::array<std::int16_t, 4> axes, std::uint16_t buttons = 0, std::uint8_t target = 2,
                    mavlink::Sender sender = mavlink::kBoard) {
    Bytes payload;
    for (const std::int16_t axis : axes) {
        AppendLittleEndian(payload, axis);
    }
    AppendLittleEndian(payload, buttons);
    payload.push_back(target);
    return BoardFrame(mavlink::Id::ManualControl, payload, sender);
}

inline Bytes MotorCommand(std::uint16_t command, mavlink::Sender sender = mavlink::kBoard) {
    Bytes payload;
    AppendLittleEndian(payload, command);
    return BoardFrame(mavlink::Id::PvCommand, payload, sender);
}

/// A level, resting rover that turns with the given gyro reading.
inline Bytes Imu(std::uint64_t source_us, float yaw_rate_rad_s = 0.0F, std::uint16_t fields = 0x1ff) {
    return BoardFrame(mavlink::board::Imu({.source_us = source_us,
                                           .fields_updated = fields,
                                           .acceleration = {0.0F, 0.0F, -9.81F},
                                           .angular_velocity = {0.0F, 0.0F, yaw_rate_rad_s},
                                           .magnetic_field = {0.25F, 0.0F, -0.35F}}));
}

/// Changes one byte, so that the checksum no longer fits.
inline Bytes Damaged(Bytes frame, std::size_t index) {
    frame.at(index) ^= 1U;
    return frame;
}

}  // namespace xiaobots::powerray::testing
