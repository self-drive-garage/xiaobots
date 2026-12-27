#include "platform/powerray/rover/telemetry_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray {
namespace {

using mavlink::Id;
using nlohmann::json;
using Payload = std::span<const std::uint8_t>;

std::optional<float> Number(Payload payload, std::size_t offset) {
    const float value = ReadLittleEndian<float>(payload, offset);
    return std::isfinite(value) ? std::optional(value) : std::nullopt;
}

Vector3 Vector(Payload payload, std::size_t offset) {
    return {Number(payload, offset), Number(payload, offset + 4), Number(payload, offset + 8)};
}

bool Finite(const Vector3& vector) {
    return std::ranges::all_of(vector, [](const auto& value) { return value.has_value(); });
}

std::string_view Trim(std::string_view text) {
    constexpr std::string_view kSpace = " \t\r\n\v\f";
    const std::size_t first = text.find_first_not_of(kSpace);
    return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(kSpace) - first + 1);
}

/// The board sometimes adds a time, as in "MANUAL CONTROL LOST (at t=747184ms)". Only that
/// exact form is removed; any other text is a different message.
std::string_view WithoutTime(std::string_view text) {
    constexpr std::string_view kBefore = " (at t=";
    constexpr std::string_view kAfter = "ms)";
    const std::size_t start = text.find(kBefore);
    if (start == std::string_view::npos || !text.ends_with(kAfter)) {
        return text;
    }
    std::string_view digits = text.substr(start + kBefore.size());
    digits.remove_suffix(std::min(kAfter.size(), digits.size()));
    const bool number = !digits.empty() && std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; });
    return number ? text.substr(0, start) : text;
}

}  // namespace

void TelemetryDecoder::Connected(std::uint64_t connection, bool simulated) {
    const ImuReadout before = state_.imu;
    timing_ = {};
    ForgetUnfinished();
    state_.connected = true;
    state_.connection = connection;
    state_.status = simulated ? "Simulated" : "Connected";
    ++state_.generation;
    state_.last_byte.reset();
    state_.board = {};
    state_.imu = {.count = before.count, .source_gaps = before.source_gaps};
}

void TelemetryDecoder::Lost(const std::string& reason) {
    state_.connected = false;
    state_.board = {};
    state_.status = "Reconnecting · " + reason;
}

bool TelemetryDecoder::ExpireStale(Time now) {
    if (!state_.board.heartbeat || Online(state_, now)) {
        return false;
    }
    ForgetUnfinished();
    state_.board = {};
    ++state_.generation;
    return true;
}

TelemetryRecord TelemetryDecoder::Decode(std::span<const std::uint8_t> bytes, Time at) {
    TelemetryRecord record{.at = at,
                           .connection = state_.connection,
                           .generation = state_.generation,
                           .bytes = Bytes(bytes.begin(), bytes.end()),
                           .samples = {},
                           .unfinished = Unfinished()};
    state_.bytes += bytes.size();
    state_.last_byte = at;
    decoder_.Push(bytes, [&](const mavlink::Frame& frame) { Handle(frame, at, record); });

    const std::uint64_t pending_from = state_.bytes - decoder_.unfinished().size();
    std::erase_if(read_ends_, [&](const ReadEnd& read) { return read.offset <= pending_from; });
    if (!decoder_.unfinished().empty()) {
        read_ends_.push_back({state_.bytes, at});
    }
    return record;
}

std::vector<TelemetryRecord::Read> TelemetryDecoder::Unfinished() const {
    std::vector<TelemetryRecord::Read> reads;
    std::span<const std::uint8_t> rest = decoder_.unfinished();
    std::uint64_t offset = state_.bytes - rest.size();
    for (const ReadEnd& read : read_ends_) {
        const auto length = static_cast<std::size_t>(read.offset - offset);
        reads.push_back({read.at, Bytes(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(length))});
        rest = rest.subspan(length);
        offset = read.offset;
    }
    return reads;
}

void TelemetryDecoder::ForgetUnfinished() {
    decoder_.Reset();
    read_ends_.clear();
}

void TelemetryDecoder::MotorStop(Time at) {
    ++state_.stop_events;
    state_.board.motor_stop = at;
    state_.board.echo_centered_since.reset();
}

void TelemetryDecoder::Handle(const mavlink::Frame& frame, Time at, TelemetryRecord& record) {
    const Payload payload = frame.payload;
    const auto id = static_cast<std::uint8_t>(frame.id);
    const bool from_board = frame.sender == mavlink::kBoard;
    BoardReports& board = state_.board;
    ++state_.message_counts[id];
    if (from_board) {
        board.any_message = at;
    }

    const std::string type(mavlink::FindMessageType(id)->name);
    TelemetrySample sample{.type = type,
                           .row = {{"type", type},
                                   {"msg_id", id},
                                   {"sequence", frame.sequence},
                                   {"sysid", frame.sender.system},
                                   {"compid", frame.sender.component},
                                   {"connection", state_.connection},
                                   {"host_receive_us", at.count()}}};
    json& row = sample.row;
    switch (frame.id) {
        case Id::Heartbeat:
            if (from_board) {
                // The PowerRay uses the first bit of base_mode for depth hold.
                board.heartbeat = at;
                board.depth_hold = (payload[6] & 1U) != 0;
                row["depth_hold"] = *board.depth_hold;
            }
            break;
        case Id::ManualControl:
            HandleManualControl(frame, at, sample);
            break;
        case Id::PvStatus:
            if (from_board && payload[14] <= 100) {
                board.light_percent = {payload[14], at};
                row["light_percent"] = payload[14];
            }
            break;
        case Id::EscInfo:
            if (from_board && payload[38] < board.motor_rpm.size()) {
                const auto rpm = ReadLittleEndian<std::uint16_t>(payload, 32);
                board.motor_rpm[payload[38]] = {rpm, at};
                row["esc_index"] = payload[38];
                row["rpm_c"] = rpm;
            }
            break;
        case Id::PvCommand:
            HandleCommand(frame, at, sample);
            break;
        case Id::StatusText:
            HandleStatusText(frame, at, sample);
            break;
        case Id::HighresImu:
            HandleImu(frame, at, sample);
            break;
        case Id::Attitude: {
            const Vector3 angles = Vector(payload, 4);
            if (from_board) {
                board.roll_rad = angles[0].transform([&](float roll) { return Report<float>{roll, at}; });
            }
            row["source_boot_ms"] = ReadLittleEndian<std::uint32_t>(payload, 0);
            row["roll_pitch_yaw_rad"] = angles;
            row["body_rates_rad_s"] = Vector(payload, 16);
            break;
        }
        case Id::LocalPositionNed:
            row["source_boot_ms"] = ReadLittleEndian<std::uint32_t>(payload, 0);
            row["ned_position_m"] = Vector(payload, 4);
            row["ned_velocity_m_s"] = Vector(payload, 16);
            row["pose_reference"] = "unverified";
            break;
        case Id::Altitude:
            row["source_time_us"] = ReadLittleEndian<std::uint64_t>(payload, 0);
            row["absolute_pressure_kpa_candidate"] = Number(payload, 24);
            break;
        default:
            break;
    }
    record.samples.push_back(std::move(sample));
}

void TelemetryDecoder::HandleManualControl(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const StickReport sticks = StickReport::FromPayload(frame.payload, at);
    const std::uint8_t target = frame.payload[10];
    const bool from_board = frame.sender == mavlink::kBoard;
    const bool echo = from_board && target == mavlink::kBoard.system;
    sample.row["wire_axes"] = {
        {"x", sticks.axes[0]}, {"y", sticks.axes[1]}, {"z", sticks.axes[2]}, {"r", sticks.axes[3]}};
    sample.row["buttons"] = sticks.buttons;
    sample.row["target"] = target;
    sample.row["board_echo"] = echo;

    BoardReports& board = state_.board;
    if (echo) {
        const bool continuous = board.stick_echo && at - board.stick_echo->at <= kStickFresh;
        if (!sticks.centered()) {
            board.echo_centered_since.reset();
        } else if (!continuous || !board.echo_centered_since) {
            board.echo_centered_since = at;
        }
        if (sticks.directional()) {
            board.last_directional_echo = sticks;
        }
        board.stick_echo = sticks;
    } else if (from_board) {
        board.echo_centered_since.reset();
    }
}

void TelemetryDecoder::HandleCommand(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const auto command = ReadLittleEndian<std::uint16_t>(frame.payload, 0);
    const bool from_board = frame.sender == mavlink::kBoard;
    sample.row["command"] = command;
    sample.row["board_echo"] = from_board;
    if (!from_board) {
        return;
    }
    if (command == mavlink::kLockCommand) {
        MotorStop(at);
    }
    // The handset can ask for the opposite of what was last reported. That makes the old
    // report worthless, but it does not confirm the new state either.
    std::optional<Report<bool>>& locked = state_.board.locked;
    const bool contradicts = locked && ((command == mavlink::kUnlockCommand && locked->value) ||
                                        (command == mavlink::kLockCommand && !locked->value));
    if (contradicts) {
        locked.reset();
        sample.row["prior_lock_report_invalidated"] = true;
    }
}

void TelemetryDecoder::HandleStatusText(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const Payload payload = frame.payload;
    const auto end = std::ranges::find(payload.begin() + 1, payload.end(), 0);
    const std::string text(payload.begin() + 1, end);
    sample.row["severity"] = payload[0];
    sample.row["text"] = text;
    if (frame.sender != mavlink::kBoard) {
        return;
    }

    BoardReports& board = state_.board;
    const std::string_view event = WithoutTime(Trim(text));
    const auto is = [event](auto... names) { return ((event == names) || ...); };
    if (is("MANUAL CONTROL LOST", "OUT OF WATER", "NOT INTO WATER", "NOT ACTIVATED")) {
        MotorStop(at);
    }
    // Only these two texts say something about the motors. The board also reports regained
    // control and echoes sticks while they are locked.
    if (is("ARM BOOT", "MANUAL CONTROL LOST")) {
        const bool locked = is("MANUAL CONTROL LOST");
        board.locked = {locked, at};
        sample.motors_locked = locked;
        sample.row["thrusters_locked"] = locked;
    }
    if (is("OUT OF WATER", "NOT INTO WATER", "IN WATER", "INTO WATER")) {
        const bool wet = is("IN WATER", "INTO WATER");
        board.in_water = {wet, at};
        sample.row["in_water"] = wet;
    }
    if (is("NOT INTO WATER", "NOT ACTIVATED")) {
        board.rejection = {std::string(event), at};
        sample.row["rejection_reason"] = event;
    }
}

void TelemetryDecoder::HandleImu(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const Payload payload = frame.payload;
    constexpr unsigned kSixAxes = 0x3f;
    ImuReadout& imu = state_.imu;
    const auto source_us = ReadLittleEndian<std::uint64_t>(payload, 0);
    const auto fields = ReadLittleEndian<std::uint16_t>(payload, 60);
    ++imu.count;
    imu.at = at;
    imu.source_us = source_us;
    imu.acceleration = Vector(payload, 8);
    imu.angular_velocity = Vector(payload, 20);
    imu.magnetic_field = Vector(payload, 32);
    imu.fields_updated = fields;
    const bool fresh = (fields & kSixAxes) == kSixAxes && Finite(imu.acceleration) && Finite(imu.angular_velocity);
    timing_.Add(at, source_us, fresh, imu);

    if (frame.sender == mavlink::kBoard) {
        imu_.push_back({.at = at,
                        .generation = state_.generation,
                        .source_us = source_us,
                        .fields_updated = fields,
                        .acceleration = imu.acceleration,
                        .angular_velocity = imu.angular_velocity,
                        .magnetic_field = imu.magnetic_field});
        if (fresh) {
            sample.fresh_imu_us = source_us;
        }
    }
    json& row = sample.row;
    row["source_time_us"] = source_us;
    row["fields_updated"] = fields;
    row["six_axes_fresh_finite"] = fresh;
    row["acceleration_m_s2"] = imu.acceleration;
    row["angular_velocity_rad_s"] = imu.angular_velocity;
    row["magnetic_field_gauss"] = imu.magnetic_field;
    row["abs_pressure_hpa"] = Number(payload, 44);
    row["diff_pressure_hpa"] = Number(payload, 48);
    row["pressure_alt_m"] = Number(payload, 52);
    row["temperature_c"] = Number(payload, 56);
}

}  // namespace xiaobots::powerray
