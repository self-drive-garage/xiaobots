#include "platform/powerray/lichtblick/topics.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string_view>
#include <variant>

#include "foxglove/error.hpp"
#include "foxglove/messages.hpp"
#include "google/protobuf/descriptor.pb.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/camera/access_units.hpp"
#include "platform/powerray/camera/picture_order.hpp"
#include "platform/powerray/lichtblick/dive.pb.h"
#include "platform/powerray/rover/mavlink.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using namespace std::chrono_literals;

/// Someone who starts to watch sees the state of the helm this soon.
constexpr Time kHelmPeriod = 1s;

constexpr float kUnknown = std::numeric_limits<float>::quiet_NaN();

// ---- Encoding ---------------------------------------------------------------------------

/// `message` is one from dive.proto.
template <class Message>
TopicMessage Encode(const Message& message) {
    static const std::string description = [] {
        google::protobuf::FileDescriptorSet files;
        Message::descriptor()->file()->CopyTo(files.add_file());
        return files.SerializeAsString();
    }();
    static const foxglove::Schema schema{.name = std::string(Message::descriptor()->full_name()),
                                         .encoding = "protobuf",
                                         .data = reinterpret_cast<const std::byte*>(description.data()),
                                         .data_len = description.size()};
    return {.schema = &schema, .data = message.SerializeAsString()};
}

/// `message` is one of Foxglove's own.
template <class Message>
TopicMessage EncodeFoxglove(Message message) {
    static const foxglove::Schema schema = Message::schema();
    // Without room for the message, it says how much it needs.
    std::uint8_t no_room = 0;
    std::size_t size = 0;
    message.encode(&no_room, 0, &size);
    TopicMessage encoded{.schema = &schema, .data = std::string(size, '\0')};
    const foxglove::FoxgloveError error =
        message.encode(reinterpret_cast<std::uint8_t*>(encoded.data.data()), size, &size);
    if (error != foxglove::FoxgloveError::Ok) {
        throw std::logic_error(schema.name + ": " + foxglove::strerror(error));
    }
    return encoded;
}

foxglove::messages::Timestamp Stamp(std::uint64_t utc_ns) {
    constexpr std::uint64_t kSecond = 1'000'000'000;
    return {.sec = static_cast<std::uint32_t>(utc_ns / kSecond), .nsec = static_cast<std::uint32_t>(utc_ns % kSecond)};
}

// ---- Numbers from the recording format ----------------------------------------------------

float Number(const json& value) { return value.is_number() ? value.get<float>() : kUnknown; }

float Degrees(const json& radians) { return Number(radians) * static_cast<float>(180.0 / std::numbers::pi); }

v1::Vector Vector(const json& values) {
    v1::Vector vector;
    vector.set_x(Number(values.at(0)));
    vector.set_y(Number(values.at(1)));
    vector.set_z(Number(values.at(2)));
    return vector;
}

/// The full travel of a stick is 1000.
v1::Sticks Sticks(int forward, int right, int up) {
    v1::Sticks sticks;
    sticks.set_forward_percent(forward / 10.0);
    sticks.set_right_percent(right / 10.0);
    sticks.set_up_percent(up / 10.0);
    return sticks;
}

// ---- Events ---------------------------------------------------------------------------------

using Level = foxglove::messages::Log::LogLevel;

Level LevelOf(const Event& event) {
    if (const auto* board = std::get_if<BoardStatus>(&event.what)) {
        // MAVLink counts from 0, an emergency, to 7, which only helps to find mistakes.
        return board->severity <= 3   ? Level::ERROR
               : board->severity == 4 ? Level::WARNING
               : board->severity <= 6 ? Level::INFO
                                      : Level::DEBUG;
    }
    const auto* stopped = std::get_if<RecordingStopped>(&event.what);
    if (IsOneOf<TelemetryConnectionError, ControlTransportError>(event) || (stopped != nullptr && stopped->error)) {
        return Level::ERROR;
    }
    if (IsOneOf<TelemetryStale, MotorRequestRejected, VideoWarning, ControlLogOverflow>(event)) {
        return Level::WARNING;
    }
    return Level::INFO;
}

/// What the event says, without the numbers that only tell connections apart.
std::string TextOf(const Event& event) {
    constexpr std::array<std::string_view, 6> kLeftOut = {"event",      "host_us",       "connection",
                                                          "generation", "pilot_session", "frame"};
    std::string text;
    const json row = ToJson(event);
    for (const auto& [name, value] : row.items()) {
        if (value.is_null() || std::ranges::contains(kLeftOut, name)) {
            continue;
        }
        text += text.empty() ? "" : ", ";
        text += name + ": " + (value.is_string() ? value.get<std::string>() : value.dump());
    }
    return text.empty() ? std::string(Name(event)) : text;
}

}  // namespace

std::uint64_t Topics::UtcNanoseconds(Time time) const {
    return static_cast<std::uint64_t>(std::chrono::nanoseconds((start_ + time).time_since_epoch()).count());
}

void Topics::Publish(std::string topic, Time at, TopicMessage message) {
    message.topic = std::move(topic);
    message.utc_ns = UtcNanoseconds(at);
    messages_.push_back(std::move(message));
}

void Topics::Add(const VideoStream& video) {
    const auto* unit = std::get_if<VideoUnit>(&video.what);
    const bool usable = unit != nullptr && (unit->key || video_complete_);
    std::optional<Bytes> picture = usable ? H264Picture(unit->bytes) : std::nullopt;
    video_complete_ = picture.has_value();
    if (!picture) {
        return;
    }
    if (unit->key) {
        StatePictureOrder(*picture);
    }
    // Pictures can arrive together. Lichtblick ignores one with the same time as the one before.
    last_picture_ = std::max(video.at, last_picture_ + 1us);
    const std::span<const std::byte> bytes = std::as_bytes(std::span(*picture));
    TopicMessage message =
        EncodeFoxglove(foxglove::messages::CompressedVideo{.timestamp = Stamp(UtcNanoseconds(last_picture_)),
                                                           .frame_id = "camera",
                                                           .data = {bytes.begin(), bytes.end()},
                                                           .format = "h264"});
    message.key_picture = unit->key;
    Publish("/camera", last_picture_, std::move(message));
}

void Topics::Add(const TelemetryRecord& record) {
    for (const TelemetrySample& sample : record.samples) {
        const json& row = sample.row;
        if (row.at("sysid") != mavlink::kBoard.system || row.at("compid") != mavlink::kBoard.component) {
            continue;
        }
        if (sample.type == "HIGHRES_IMU") {
            v1::Imu imu;
            imu.set_source_time_us(row.at("source_time_us"));
            *imu.mutable_acceleration_m_s2() = Vector(row.at("acceleration_m_s2"));
            *imu.mutable_angular_velocity_rad_s() = Vector(row.at("angular_velocity_rad_s"));
            *imu.mutable_magnetic_field_gauss() = Vector(row.at("magnetic_field_gauss"));
            imu.set_abs_pressure_hpa(Number(row.at("abs_pressure_hpa")));
            imu.set_temperature_c(Number(row.at("temperature_c")));
            Publish("/rover/imu", record.at, Encode(imu));
        } else if (sample.type == "ATTITUDE") {
            const json& angles = row.at("roll_pitch_yaw_rad");
            v1::Attitude attitude;
            attitude.set_roll_deg(Degrees(angles.at(0)));
            attitude.set_pitch_deg(Degrees(angles.at(1)));
            attitude.set_yaw_deg(Degrees(angles.at(2)));
            Publish("/rover/attitude", record.at, Encode(attitude));
        } else if (sample.type == "LOCAL_POSITION_NED") {
            v1::Position position;
            *position.mutable_ned_position_m() = Vector(row.at("ned_position_m"));
            *position.mutable_ned_velocity_m_s() = Vector(row.at("ned_velocity_m_s"));
            Publish("/rover/position", record.at, Encode(position));
        } else if (sample.type == "ALTITUDE") {
            v1::Pressure pressure;
            pressure.set_absolute_pressure_kpa_candidate(Number(row.at("absolute_pressure_kpa_candidate")));
            Publish("/rover/pressure", record.at, Encode(pressure));
        } else if (sample.type == "ESC_INFO" && row.contains("rpm_c")) {
            v1::Motor motor;
            motor.set_rpm(row.at("rpm_c"));
            Publish("/rover/motor_" + row.at("esc_index").dump(), record.at, Encode(motor));
        } else if (sample.type == "MANUAL_CONTROL" && row.at("board_echo") == true) {
            const json& axes = row.at("wire_axes");
            Publish("/sticks/echoed", record.at, Encode(Sticks(axes.at("z"), axes.at("y"), axes.at("x"))));
        }
    }
}

void Topics::Add(const Event& event) {
    // There are many written sticks, and "/sticks/sent" shows them better. The folder of a
    // recording means nothing to someone who only gets the file, and it has the user's name.
    if (IsOneOf<StickWritten, RecordingPath>(event)) {
        return;
    }
    Publish("/log", event.at,
            EncodeFoxglove(foxglove::messages::Log{.timestamp = Stamp(UtcNanoseconds(event.at)),
                                                   .level = LevelOf(event),
                                                   .message = TextOf(event),
                                                   .name = std::string(Name(event))}));
}

void Topics::Add(const HelmState& helm) {
    if (helm.sent && last_sticks_ != helm.sent->at) {
        last_sticks_ = helm.sent->at;
        const auto& axes = helm.sent->axes;
        Publish("/sticks/sent", helm.sent->at, Encode(Sticks(axes[2], axes[1], axes[0])));
    }
    v1::Helm state;
    state.set_motors(helm.motors.label);
    state.set_pilot_enabled(helm.enabled);
    state.set_policy_enabled(helm.assist_on);
    state.set_stick_strength_percent(helm.strength_percent);
    state.set_light_on(helm.light.on);
    TopicMessage message = Encode(state);
    if (message.data != last_helm_ || helm.at >= next_helm_) {
        last_helm_ = message.data;
        next_helm_ = helm.at + kHelmPeriod;
        Publish("/helm", helm.at, std::move(message));
    }
}

void Topics::Add(const HeadingEstimate& estimate) {
    v1::Heading heading;
    heading.set_yaw_deg(estimate.valid ? estimate.yaw_deg : kUnknown);
    heading.set_rate_deg_s(estimate.valid ? estimate.rate_deg_s : kUnknown);
    Publish("/heading", estimate.at, Encode(heading));
}

void Topics::Add(const MotionProposal& proposal) {
    v1::Policy policy;
    policy.set_name(proposal.source);
    policy.set_status(proposal.status);
    policy.set_ready(proposal.ready);
    policy.set_engaged(proposal.engagement != 0);
    *policy.mutable_sticks() = Sticks(proposal.motion.forward, proposal.motion.right, proposal.motion.up);
    policy.set_error_deg(proposal.error_deg.value_or(kUnknown));
    Publish("/policy", proposal.at, Encode(policy));
}

}  // namespace xiaobots::powerray
