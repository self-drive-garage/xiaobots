#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "platform/powerray/messages/little_endian.hpp"
#include "platform/powerray/messages/rover.hpp"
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

inline Bytes StatusText(std::string_view text, mavlink::Sender sender = mavlink::kBoard) {
    Bytes payload(51);
    payload[0] = 2;
    std::ranges::copy(text, payload.begin() + 1);
    return BoardFrame(mavlink::Id::StatusText, payload, sender);
}

inline Bytes Heartbeat(bool depth_hold = false, mavlink::Sender sender = mavlink::kBoard) {
    return BoardFrame(mavlink::Id::Heartbeat, {0, 0, 0, 0, 12, 3, static_cast<std::uint8_t>(depth_hold), 3, 3}, sender);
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
    Bytes payload;
    AppendLittleEndian(payload, source_us);
    for (const float value :
         {0.0F, 0.0F, -9.81F, 0.0F, 0.0F, yaw_rate_rad_s, 0.25F, 0.0F, -0.35F, 1000.0F, 0.0F, 0.0F, 24.0F}) {
        AppendLittleEndian(payload, value);
    }
    AppendLittleEndian(payload, fields);
    return BoardFrame(mavlink::Id::HighresImu, payload);
}

/// Changes one byte, so that the checksum no longer fits.
inline Bytes Damaged(Bytes frame, std::size_t index) {
    frame.at(index) ^= 1U;
    return frame;
}

}  // namespace xiaobots::powerray::testing
