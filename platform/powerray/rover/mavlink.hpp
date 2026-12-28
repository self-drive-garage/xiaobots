#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

#include "platform/powerray/messages/rover.hpp"

// The PowerRay speaks MAVLink version 1, with some message types of its own. The known
// types and the meaning of the stick axes come from the community ROS 2 driver:
// https://github.com/nomumu/prw10_ros

namespace xiaobots::powerray::mavlink {

enum class Id : std::uint8_t {
    Heartbeat = 0,
    SysStatus = 1,
    SetMode = 11,
    Attitude = 30,
    LocalPositionNed = 32,
    ManualControl = 69,
    HighresImu = 105,
    Altitude = 141,
    BatteryStatus = 147,
    PvStatus = 150,
    EscInfo = 152,
    PvCommand = 160,
    PvLightControl = 170,
    ExtendedSysState = 245,
    StatusText = 253,
};

struct MessageType {
    Id id;
    std::uint8_t length;
    std::uint8_t checksum_extra;
    std::string_view name;
};

/// The types that are decoded from the rover. Null for every other type.
const MessageType* FindMessageType(std::uint8_t id);

struct Sender {
    std::uint8_t system = 0;
    std::uint8_t component = 0;

    bool operator==(const Sender&) const = default;
};
inline constexpr Sender kBoard{2, 1};
inline constexpr Sender kLaptop{255, 190};

struct Frame {
    std::uint8_t sequence = 0;
    Sender sender;
    Id id{};
    std::span<const std::uint8_t> payload;
};

std::uint16_t Checksum(std::span<const std::uint8_t> bytes, std::uint8_t extra);

/// A complete frame. Throws std::invalid_argument for an unknown type or a wrong length.
Bytes Encode(const Frame& frame);

/// The payload inside a frame that Encode made.
std::span<const std::uint8_t> PayloadOf(std::span<const std::uint8_t> frame);

// ---- What the laptop sends ----------------------------------------------------------------

/// Sticks. Values beyond full travel (1000) are limited to it.
Bytes EncodeSticks(std::uint8_t sequence, const Motion& motion);
/// The opposite of EncodeSticks, for the payload.
Motion ReadSticks(std::span<const std::uint8_t> payload);
/// Tells the rover that a ground station is there.
Bytes EncodeHeartbeat(std::uint8_t sequence);
Bytes EncodeMotorLock(std::uint8_t sequence, bool locked);
/// The gear alone. Depth hold stays as it is.
Bytes EncodeSpeedGear(std::uint8_t sequence, SpeedGear gear);
/// The front lights: fully on, or off.
Bytes EncodeLight(std::uint8_t sequence, bool on);

inline constexpr std::uint16_t kUnlockCommand = 0x71;
inline constexpr std::uint16_t kLockCommand = 0x72;

// ---- What the rover sends -------------------------------------------------------------------

/// The sticks as the board repeats them. It uses the axes in another order than the laptop.
Motion ReadStickEcho(std::span<const std::uint8_t> payload);

/// Finds frames in a stream of bytes, also when a frame is spread over several reads.
class Decoder {
public:
    using Handler = std::function<void(const Frame&)>;

    /// Calls `handler` for every frame of a known type with a correct checksum.
    void Push(std::span<const std::uint8_t> bytes, const Handler& handler);

    /// The start of a frame that is not complete yet.
    std::span<const std::uint8_t> unfinished() const { return buffer_; }

    void Reset() { buffer_.clear(); }

private:
    Bytes buffer_;
};

}  // namespace xiaobots::powerray::mavlink
