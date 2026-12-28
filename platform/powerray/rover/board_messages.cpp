#include "platform/powerray/rover/board_messages.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <type_traits>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray::mavlink::board {
namespace {

/// An empty message of the right length.
Message Blank(Id id) { return {.id = id, .payload = Bytes(FindMessageType(static_cast<std::uint8_t>(id))->length)}; }

template <class T>
void Put(Message& message, std::size_t offset, std::type_identity_t<T> value) {
    Bytes bytes;
    AppendLittleEndian<T>(bytes, value);
    std::ranges::copy(bytes, message.payload.begin() + static_cast<std::ptrdiff_t>(offset));
}

void PutFloats(Message& message, std::size_t offset, std::initializer_list<float> values) {
    for (const float value : values) {
        Put<float>(message, offset, value);
        offset += sizeof(value);
    }
}

}  // namespace

Message Heartbeat(SpeedGear gear) {
    return {.id = Id::Heartbeat, .payload = {static_cast<std::uint8_t>(gear), 0, 0, 0, 12, 3, 0, 3, 3}};
}

Message Status(bool unlocked, std::uint8_t light_percent) {
    Message message = Blank(Id::PvStatus);
    message.payload[14] = light_percent;
    message.payload[16] = unlocked ? 1 : 0;
    return message;
}

Message BatteryStatus(const Battery& battery) {
    Message message = Blank(Id::SysStatus);
    Put<std::uint16_t>(message, 14, static_cast<std::uint16_t>(std::lround(battery.volts.value_or(65.535) * 1000)));
    Put<std::int16_t>(message, 16, static_cast<std::int16_t>(std::lround(battery.amps.value_or(-0.01) * 100)));
    Put<std::int8_t>(message, 30, static_cast<std::int8_t>(battery.percent.value_or(-1)));
    return message;
}

Message MotorStatus(std::uint8_t index, const MotorReadout& motor) {
    Message message = Blank(Id::EscInfo);
    Put<float>(message, 8, motor.amps_candidate.value_or(0.0F));
    Put<std::uint16_t>(message, 32, motor.rpm);
    message.payload[38] = index;
    return message;
}

Message AttitudeReport(const Attitude& attitude, std::uint32_t source_ms) {
    Message message = Blank(Id::Attitude);
    Put<std::uint32_t>(message, 0, source_ms);
    PutFloats(message, 4, {attitude.roll_rad, attitude.pitch_rad, attitude.yaw_rad});
    Put<float>(message, 24, attitude.yaw_rate_rad_s);
    return message;
}

Message DepthReport(float depth_m, bool feels_water) {
    Message message = Blank(Id::LocalPositionNed);
    PutFloats(message, 20, {feels_water ? 1.0F : 0.0F, depth_m});
    return message;
}

Message PressureReport(float absolute_kpa, std::uint64_t source_us) {
    Message message = Blank(Id::Altitude);
    Put<std::uint64_t>(message, 0, source_us);
    Put<float>(message, 24, absolute_kpa);
    return message;
}

Message StickEcho(const Motion& motion) {
    Message message = Blank(Id::ManualControl);
    Put<std::int16_t>(message, 0, motion.forward);
    Put<std::int16_t>(message, 4, motion.up);
    Put<std::int16_t>(message, 6, motion.right);
    message.payload[10] = kBoard.system;
    return message;
}

Message Imu(const ImuSample& sample) {
    Message message = Blank(Id::HighresImu);
    Put<std::uint64_t>(message, 0, sample.source_us);
    std::size_t offset = 8;
    for (const Vector3& vector : {sample.acceleration, sample.angular_velocity, sample.magnetic_field}) {
        for (const auto& value : vector) {
            Put<float>(message, offset, value.value_or(std::nanf("")));
            offset += sizeof(float);
        }
    }
    Put<std::uint16_t>(message, 60, sample.fields_updated);
    return message;
}

Message Text(std::uint8_t severity, std::string_view text) {
    Message message = Blank(Id::StatusText);
    message.payload[0] = severity;
    std::ranges::copy(text.substr(0, message.payload.size() - 1), message.payload.begin() + 1);
    return message;
}

}  // namespace xiaobots::powerray::mavlink::board
