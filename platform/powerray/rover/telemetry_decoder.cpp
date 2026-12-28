#include "platform/powerray/rover/telemetry_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

#include "platform/powerray/messages/little_endian.hpp"

namespace xiaobots::powerray {
namespace {

using mavlink::Id;
using nlohmann::json;
using Payload = std::span<const std::uint8_t>;

/// MAVLink's severity for a warning. Lower numbers are worse.
constexpr std::uint8_t kWarning = 4;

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

/// A text in a field of fixed length. The board writes ASCII. Any other byte becomes a question
/// mark, because neither JSON nor Lichtblick takes a text in an unknown encoding.
std::string ReadText(Payload field) {
    std::string text(field.begin(), std::ranges::find(field, 0));
    std::ranges::replace_if(text, [](char c) { return (static_cast<unsigned char>(c) & 0x80U) != 0; }, '?');
    return text;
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
    ForgetBoard();
    state_.connected = true;
    state_.connection = connection;
    state_.status = simulated ? "Simulated" : "Connected";
    ++state_.generation;
    state_.last_byte.reset();
    state_.imu = {.count = before.count, .source_gaps = before.source_gaps};
}

void TelemetryDecoder::Lost(const std::string& reason) {
    state_.connected = false;
    state_.status = "Reconnecting · " + reason;
    ForgetBoard();
}

bool TelemetryDecoder::ExpireStale(Time now) {
    if (!state_.board.heartbeat || Online(state_, now)) {
        return false;
    }
    ForgetUnfinished();
    ForgetBoard();
    ++state_.generation;
    return true;
}

void TelemetryDecoder::ForgetBoard() {
    state_.board = {};
    feels_water_.reset();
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

void TelemetryDecoder::Handle(const mavlink::Frame& frame, Time at, TelemetryRecord& record) {
    const auto id = static_cast<std::uint8_t>(frame.id);
    const bool from_board = frame.sender == mavlink::kBoard;
    ++state_.message_counts[id];
    if (from_board) {
        state_.board.any_message = at;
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
    switch (frame.id) {
        case Id::ManualControl:
            HandleManualControl(frame, at, sample);
            break;
        case Id::HighresImu:
            HandleImu(frame, at, sample);
            break;
        case Id::StatusText:
            HandleStatusText(frame, at, sample);
            break;
        case Id::PvCommand:
            sample.row["command"] = ReadLittleEndian<std::uint16_t>(frame.payload, 0);
            sample.row["board_echo"] = from_board;
            break;
        default:
            if (from_board) {
                HandleBoard(frame, at, sample);
            }
            break;
    }
    record.samples.push_back(std::move(sample));
}

void TelemetryDecoder::HandleBoard(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    switch (frame.id) {
        case Id::Heartbeat:
            HandleHeartbeat(frame, at, sample);
            break;
        case Id::PvStatus:
            HandlePvStatus(frame, at, sample);
            break;
        case Id::SysStatus:
            HandleBattery(frame, at, sample);
            break;
        case Id::EscInfo:
            HandleMotor(frame, at, sample);
            break;
        case Id::Attitude:
            HandleAttitude(frame, at, sample);
            break;
        case Id::LocalPositionNed:
            HandleDepth(frame, at, sample);
            break;
        case Id::Altitude:
            // At the surface it reads the weather's air pressure, and 10 kPa more per meter below.
            sample.row["source_time_us"] = ReadLittleEndian<std::uint64_t>(frame.payload, 0);
            sample.row["absolute_pressure_kpa"] = Number(frame.payload, 24);
            break;
        default:
            break;
    }
}

void TelemetryDecoder::HandleHeartbeat(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    // The PowerRay uses the first bit of base_mode for depth hold. custom_mode has the number
    // of the speed gear, as in the command that changes it.
    const auto gear = ReadLittleEndian<std::uint32_t>(frame.payload, 0);
    BoardReports& board = state_.board;
    board.heartbeat = at;
    board.depth_hold = (frame.payload[6] & 1U) != 0;
    sample.row["depth_hold"] = *board.depth_hold;
    sample.row["custom_mode"] = gear;
    board.speed_gear.reset();
    if (gear < kSpeedGears.size()) {
        board.speed_gear = {kSpeedGears[gear], at};
        sample.speed_gear = kSpeedGears[gear];
        sample.row["speed_gear"] = Name(kSpeedGears[gear]);
    }
}

void TelemetryDecoder::HandlePvStatus(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const std::uint8_t light = frame.payload[14];
    const std::uint8_t unlocked = frame.payload[16];
    BoardReports& board = state_.board;
    if (light <= 100) {
        board.light_percent = {light, at};
        sample.row["light_percent"] = light;
    }
    if (unlocked > 1) {
        return;
    }
    const bool was_unlocked = board.motors_unlocked && board.motors_unlocked->value;
    board.motors_unlocked = {unlocked == 1, at};
    sample.motors_unlocked = unlocked == 1;
    sample.row["motors_unlocked"] = unlocked == 1;
    if (unlocked == 1 && !was_unlocked) {
        // It refuses to unlock out of the water, so an older report of that is no longer true.
        board.refusal.reset();
        if (board.in_water && !board.in_water->value) {
            board.in_water.reset();
        }
    }
}

void TelemetryDecoder::HandleBattery(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const auto millivolts = ReadLittleEndian<std::uint16_t>(frame.payload, 14);
    const auto centiamperes = ReadLittleEndian<std::int16_t>(frame.payload, 16);
    const auto percent = static_cast<std::int8_t>(frame.payload[30]);
    // MAVLink marks what is not known with the highest voltage, and with -1 for the others.
    Battery battery;
    if (millivolts != std::numeric_limits<std::uint16_t>::max()) {
        battery.volts = millivolts / 1000.0;
    }
    if (centiamperes >= 0) {
        battery.amps = centiamperes / 100.0;
    }
    if (percent >= 0) {
        battery.percent = percent;
    }
    state_.board.battery = {battery, at};
    sample.row["battery_volts"] = battery.volts;
    sample.row["battery_amps"] = battery.amps;
    sample.row["battery_percent"] = battery.percent;
}

void TelemetryDecoder::HandleMotor(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const std::uint8_t index = frame.payload[38];
    if (index >= state_.board.motors.size()) {
        return;
    }
    const MotorReadout motor{.rpm = ReadLittleEndian<std::uint16_t>(frame.payload, 32),
                             .amps_candidate = Number(frame.payload, 8)};
    state_.board.motors[index] = {motor, at};
    sample.row["esc_index"] = index;
    sample.row["rpm_c"] = motor.rpm;
    sample.row["volts"] = Number(frame.payload, 0);
    sample.row["amps_candidate"] = motor.amps_candidate;
}

void TelemetryDecoder::HandleAttitude(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const auto source_ms = ReadLittleEndian<std::uint32_t>(frame.payload, 0);
    const Vector3 angles = Vector(frame.payload, 4);
    const Vector3 rates = Vector(frame.payload, 16);
    sample.row["source_boot_ms"] = source_ms;
    sample.row["roll_pitch_yaw_rad"] = angles;
    sample.row["body_rates_rad_s"] = rates;
    state_.board.attitude.reset();
    if (Finite(angles) && rates[2]) {
        const Attitude attitude{
            .roll_rad = *angles[0], .pitch_rad = *angles[1], .yaw_rad = *angles[2], .yaw_rate_rad_s = *rates[2]};
        state_.board.attitude = {attitude, at};
        attitude_.push_back({.at = at, .generation = state_.generation, .source_ms = source_ms, .attitude = attitude});
    }
}

void TelemetryDecoder::HandleDepth(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    // MAVLink has a position and a velocity in this message, but this board does not know
    // either. It sends the depth in place of the speed downwards, and whether it feels water
    // in place of the speed to the east. Dives to 2.5 m showed that, next to the pressure.
    const std::optional<float> depth = Number(frame.payload, 24);
    const std::optional<float> water = Number(frame.payload, 20);
    BoardReports& board = state_.board;
    sample.row["source_boot_ms"] = ReadLittleEndian<std::uint32_t>(frame.payload, 0);
    sample.row["depth_m"] = depth;
    sample.row["water_flag"] = water;
    if (depth) {
        board.depth_m = {*depth, at};
    }
    if (water) {
        // The flag can stay off for a minute after the rover went in. When it goes off again,
        // the rover really came out.
        const bool feels_water = *water > 0.5F;
        const std::optional<bool> before = std::exchange(feels_water_, feels_water);
        if (before != feels_water && (feels_water || before)) {
            board.in_water = {feels_water, at};
        }
    }
}

void TelemetryDecoder::HandleManualControl(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const std::uint8_t target = frame.payload[10];
    const bool echo = frame.sender == mavlink::kBoard && target == mavlink::kBoard.system;
    const auto axis = [&](std::size_t index) { return ReadLittleEndian<std::int16_t>(frame.payload, 2 * index); };
    sample.row["wire_axes"] = {{"x", axis(0)}, {"y", axis(1)}, {"z", axis(2)}, {"r", axis(3)}};
    sample.row["buttons"] = ReadLittleEndian<std::uint16_t>(frame.payload, 8);
    sample.row["target"] = target;
    sample.row["board_echo"] = echo;
    if (echo) {
        const Motion motion = mavlink::ReadStickEcho(frame.payload);
        state_.board.stick_echo = {.at = at, .motion = motion};
        sample.row["motion"] = {{"forward", motion.forward}, {"right", motion.right}, {"up", motion.up}};
    }
}

void TelemetryDecoder::HandleStatusText(const mavlink::Frame& frame, Time at, TelemetrySample& sample) {
    const Payload payload = frame.payload;
    const std::uint8_t severity = payload[0];
    const std::string text = ReadText(payload.subspan(1));
    sample.row["severity"] = severity;
    sample.row["text"] = text;
    if (frame.sender != mavlink::kBoard) {
        return;
    }

    BoardReports& board = state_.board;
    const std::string_view event = WithoutTime(Trim(text));
    const auto is = [event](auto... names) { return ((event == names) || ...); };
    if (severity <= kWarning) {
        board.warning = {std::string(event), at};
    }
    if (is("MANUAL CONTROL LOST")) {
        board.sticks_lost = {true, at};
    } else if (event.starts_with("MANUAL CONTROL REGAINED")) {
        board.sticks_lost = {false, at};
    }
    if (is("OUT OF WATER", "NOT INTO WATER", "IN WATER", "INTO WATER")) {
        const bool wet = is("IN WATER", "INTO WATER");
        board.in_water = {wet, at};
        sample.row["in_water"] = wet;
    }
    if (is("NOT INTO WATER", "NOT ACTIVATED")) {
        board.refusal = {std::string(event), at};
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
