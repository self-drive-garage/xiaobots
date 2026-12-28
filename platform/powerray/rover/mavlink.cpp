#include "platform/powerray/rover/mavlink.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray::mavlink {
namespace {

constexpr std::uint8_t kStart = 0xfe;
constexpr std::size_t kHeader = 6;
constexpr std::size_t kChecksum = 2;
constexpr std::uint8_t kRoverSystem = 2;

constexpr std::array kReceivedTypes = {
    MessageType{Id::Heartbeat, 9, 50, "HEARTBEAT"},
    MessageType{Id::SysStatus, 31, 124, "SYS_STATUS"},
    MessageType{Id::Attitude, 28, 39, "ATTITUDE"},
    MessageType{Id::LocalPositionNed, 28, 185, "LOCAL_POSITION_NED"},
    MessageType{Id::ManualControl, 11, 243, "MANUAL_CONTROL"},
    MessageType{Id::HighresImu, 62, 93, "HIGHRES_IMU"},
    MessageType{Id::Altitude, 32, 47, "ALTITUDE"},
    MessageType{Id::BatteryStatus, 36, 154, "BATTERY_STATUS"},
    MessageType{Id::PvStatus, 21, 70, "PV_STATUS"},
    MessageType{Id::EscInfo, 40, 154, "ESC_INFO"},
    MessageType{Id::PvCommand, 2, 133, "PV_COMMAND"},
    MessageType{Id::ExtendedSysState, 2, 130, "EXTENDED_SYS_STATE"},
    MessageType{Id::StatusText, 51, 83, "STATUSTEXT"},
};

// Only ever sent to the rover.
constexpr std::array kSentTypes = {
    MessageType{Id::SetMode, 6, 89, "SET_MODE"},
    MessageType{Id::PvLightControl, 4, 55, "PV_LIGHT_CONTROL"},
};

const MessageType* Find(std::span<const MessageType> types, Id id) {
    const auto found = std::ranges::find(types, id, &MessageType::id);
    return found == types.end() ? nullptr : &*found;
}

std::int16_t LimitToTravel(std::int16_t value) { return std::clamp<std::int16_t>(value, -1000, 1000); }

Bytes FromLaptop(std::uint8_t sequence, Id id, const Bytes& payload) {
    return Encode({.sequence = sequence, .sender = kLaptop, .id = id, .payload = payload});
}

}  // namespace

const MessageType* FindMessageType(std::uint8_t id) { return Find(kReceivedTypes, static_cast<Id>(id)); }

std::uint16_t Checksum(std::span<const std::uint8_t> bytes, std::uint8_t extra) {
    unsigned crc = 0xffff;
    const auto add = [&crc](unsigned byte) {
        unsigned value = (byte ^ crc) & 0xffU;
        value = (value ^ (value << 4U)) & 0xffU;
        crc = ((crc >> 8U) ^ (value << 8U) ^ (value << 3U) ^ (value >> 4U)) & 0xffffU;
    };
    for (const std::uint8_t byte : bytes) {
        add(byte);
    }
    add(extra);
    return static_cast<std::uint16_t>(crc);
}

Bytes Encode(const Frame& frame) {
    const MessageType* sent = Find(kSentTypes, frame.id);
    const MessageType* type = sent != nullptr ? sent : Find(kReceivedTypes, frame.id);
    if (type == nullptr || type->length != frame.payload.size()) {
        throw std::invalid_argument("unknown message type or wrong length");
    }
    Bytes bytes = {kStart,
                   type->length,
                   frame.sequence,
                   frame.sender.system,
                   frame.sender.component,
                   static_cast<std::uint8_t>(frame.id)};
    bytes.insert(bytes.end(), frame.payload.begin(), frame.payload.end());
    AppendLittleEndian(bytes, Checksum(std::span(bytes).subspan(1), type->checksum_extra));
    return bytes;
}

std::span<const std::uint8_t> PayloadOf(std::span<const std::uint8_t> frame) {
    return frame.subspan(kHeader, frame.size() - kHeader - kChecksum);
}

Bytes EncodeSticks(std::uint8_t sequence, const Motion& motion) {
    Bytes payload;
    // The rover rises on x, turns right on y and moves forward on z.
    AppendLittleEndian(payload, LimitToTravel(motion.up));
    AppendLittleEndian(payload, LimitToTravel(motion.right));
    AppendLittleEndian(payload, LimitToTravel(motion.forward));
    AppendLittleEndian<std::int16_t>(payload, 0);   // r is not used.
    AppendLittleEndian<std::uint16_t>(payload, 0);  // No buttons.
    payload.push_back(kRoverSystem);
    return FromLaptop(sequence, Id::ManualControl, payload);
}

Motion ReadSticks(std::span<const std::uint8_t> payload) {
    return {.forward = ReadLittleEndian<std::int16_t>(payload, 4),
            .right = ReadLittleEndian<std::int16_t>(payload, 2),
            .up = ReadLittleEndian<std::int16_t>(payload, 0)};
}

Motion ReadStickEcho(std::span<const std::uint8_t> payload) {
    // Forward is on x, up on z and right on r, as MAVLink describes this message.
    return {.forward = ReadLittleEndian<std::int16_t>(payload, 0),
            .right = ReadLittleEndian<std::int16_t>(payload, 6),
            .up = ReadLittleEndian<std::int16_t>(payload, 4)};
}

Bytes EncodeHeartbeat(std::uint8_t sequence) {
    // The same ground station heartbeat as the ROS 2 driver sends while piloting.
    return FromLaptop(sequence, Id::Heartbeat, {0, 0, 0, 0, 6, 0, 0x81, 0, 3});
}

Bytes EncodeMotorLock(std::uint8_t sequence, bool locked) {
    Bytes payload;
    AppendLittleEndian(payload, locked ? kLockCommand : kUnlockCommand);
    return FromLaptop(sequence, Id::PvCommand, payload);
}

Bytes EncodeSpeedGear(std::uint8_t sequence, SpeedGear gear) {
    constexpr std::uint8_t kKeepOtherModes = 0xff;
    Bytes payload;
    AppendLittleEndian(payload, static_cast<std::uint32_t>(gear));
    payload.push_back(kRoverSystem);
    payload.push_back(kKeepOtherModes);
    return FromLaptop(sequence, Id::SetMode, payload);
}

Bytes EncodeLight(std::uint8_t sequence, bool on) {
    Bytes payload;
    AppendLittleEndian<std::uint32_t>(payload, on ? 100 : 0);
    return FromLaptop(sequence, Id::PvLightControl, payload);
}

void Decoder::Push(std::span<const std::uint8_t> bytes, const Handler& handler) {
    buffer_.insert(buffer_.end(), bytes.begin(), bytes.end());
    std::size_t cursor = 0;
    while (true) {
        const auto start =
            std::ranges::find(buffer_.begin() + static_cast<std::ptrdiff_t>(cursor), buffer_.end(), kStart);
        cursor = static_cast<std::size_t>(start - buffer_.begin());
        const std::span<const std::uint8_t> rest = std::span(buffer_).subspan(cursor);
        if (rest.size() < kHeader) {
            break;
        }
        const std::size_t length = rest[1];
        const MessageType* type = FindMessageType(rest[5]);
        if (type != nullptr && type->length != length) {
            ++cursor;  // Not really the start of a frame.
            continue;
        }
        const std::size_t end = kHeader + length;
        if (rest.size() < end + kChecksum) {
            break;
        }
        if (type != nullptr) {
            const auto expected = ReadLittleEndian<std::uint16_t>(rest, end);
            if (Checksum(rest.subspan(1, end - 1), type->checksum_extra) != expected) {
                ++cursor;
                continue;
            }
            handler({.sequence = rest[2],
                     .sender = {rest[3], rest[4]},
                     .id = type->id,
                     .payload = rest.subspan(kHeader, length)});
        }
        cursor += end + kChecksum;
    }
    buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(cursor));
}

}  // namespace xiaobots::powerray::mavlink
