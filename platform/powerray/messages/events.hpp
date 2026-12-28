#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/rover.hpp"

// Everything worth writing down about steering and connections. The recorder saves these
// in control-events.jsonl; the names and fields are part of the recording format.

namespace xiaobots::powerray {

/// Reads one field of a recorded event. One that is missing or null keeps its default.
template <class Field>
void ReadField(const nlohmann::json& row, const char* name, Field& field) {
    if (const auto found = row.find(name); found != row.end() && !found->is_null()) {
        found->get_to(field);
    }
}
template <class Field>
void ReadField(const nlohmann::json& row, const char* name, std::optional<Field>& field) {
    if (const auto found = row.find(name); found != row.end() && !found->is_null()) {
        field = found->get<Field>();
    }
}

#define XIAOBOTS_READ(field) ReadField(row, #field, what.field);
#define XIAOBOTS_EVENT(Type, name, ...)                                       \
    static constexpr std::string_view kName = name;                           \
    NLOHMANN_DEFINE_TYPE_INTRUSIVE_ONLY_SERIALIZE(Type, __VA_ARGS__)          \
    friend void from_json(const nlohmann::json& row, Type& what) {            \
        NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(XIAOBOTS_READ, __VA_ARGS__)) \
    }

// The connection to the rover.
struct TelemetryConnected {
    std::uint64_t connection = 0;
    std::uint64_t generation = 0;
    bool simulated = false;
    XIAOBOTS_EVENT(TelemetryConnected, "telemetry_connected", connection, generation, simulated)
};
struct TelemetryStale {
    std::uint64_t connection = 0;
    std::uint64_t generation = 0;
    XIAOBOTS_EVENT(TelemetryStale, "telemetry_stale", connection, generation)
};
struct TelemetryConnectionError {
    std::uint64_t connection = 0;
    std::uint64_t generation = 0;
    std::string error;
    XIAOBOTS_EVENT(TelemetryConnectionError, "telemetry_connection_error", connection, generation, error)
};
struct ControlTransportError {
    std::uint64_t connection = 0;
    std::string error;
    XIAOBOTS_EVENT(ControlTransportError, "control_transport_error", connection, error)
};

// What the rover's board said.
struct BoardStatus {
    std::uint64_t connection = 0;
    std::uint64_t generation = 0;
    std::string text;
    int severity = 0;
    XIAOBOTS_EVENT(BoardStatus, "board_status", connection, generation, text, severity)
};
/// The rover locked or unlocked its motors, whoever asked for it.
struct BoardMotorStatus {
    std::uint64_t generation = 0;
    bool locked = false;
    XIAOBOTS_EVENT(BoardMotorStatus, "board_motor_status", generation, locked)
};
/// The rover drives in another speed gear now, whoever asked for it.
struct BoardSpeedGear {
    std::uint64_t generation = 0;
    std::string gear;
    XIAOBOTS_EVENT(BoardSpeedGear, "board_speed_gear", generation, gear)
};

// Locking and unlocking the motors.
struct UnlockIntent {
    std::uint64_t generation = 0;
    XIAOBOTS_EVENT(UnlockIntent, "unlock_intent", generation)
};
struct MotorRequested {
    std::uint64_t generation = 0;
    bool locked = false;
    XIAOBOTS_EVENT(MotorRequested, "motor_requested", generation, locked)
};
struct MotorRequestRejected {
    bool locked = false;
    std::uint64_t expected_generation = 0;
    std::uint64_t generation = 0;
    std::string reason;
    XIAOBOTS_EVENT(MotorRequestRejected, "motor_request_rejected", locked, expected_generation, generation, reason)
};
struct MotorWritten {
    std::uint64_t generation = 0;
    bool locked = false;
    XIAOBOTS_EVENT(MotorWritten, "motor_written", generation, locked)
};
/// The rover did not do what it was asked for.
struct MotorRequestFailed {
    std::uint64_t generation = 0;
    bool locked = false;
    std::string reason;
    XIAOBOTS_EVENT(MotorRequestFailed, "motor_request_failed", generation, locked, reason)
};

// Piloting.
struct ControllerConnected {
    std::string name;
    XIAOBOTS_EVENT(ControllerConnected, "controller_connected", name)
};
struct ControllerLost {
    std::string name;
    XIAOBOTS_EVENT(ControllerLost, "controller_lost", name)
};
struct PilotEnabled {
    std::uint64_t generation = 0;
    int strength_percent = 0;
    XIAOBOTS_EVENT(PilotEnabled, "pilot_enabled", generation, strength_percent)
};
struct PilotReleased {
    std::uint64_t generation = 0;
    std::string reason;
    XIAOBOTS_EVENT(PilotReleased, "pilot_released", generation, reason)
};
/// The controls do not count for a while. The laptop keeps the sticks, and centers them.
struct PilotPaused {
    std::uint64_t generation = 0;
    std::string reason;
    XIAOBOTS_EVENT(PilotPaused, "pilot_paused", generation, reason)
};
struct PilotResumed {
    std::uint64_t generation = 0;
    XIAOBOTS_EVENT(PilotResumed, "pilot_resumed", generation)
};
/// How far the operator pushes, from -1 to 1. Before version 1.2.0 these were whole numbers.
struct PilotInputChanged {
    std::uint64_t generation = 0;
    double forward = 0.0;
    double right = 0.0;
    double up = 0.0;
    XIAOBOTS_EVENT(PilotInputChanged, "pilot_input", generation, forward, right, up)
};
struct StickStrengthSet {
    int percent = 0;
    XIAOBOTS_EVENT(StickStrengthSet, "stick_strength", percent)
};
/// The gear that the operator wants from now on.
struct SpeedGearSet {
    std::string gear;
    XIAOBOTS_EVENT(SpeedGearSet, "speed_gear", gear)
};
struct SpeedGearWritten {
    std::uint64_t generation = 0;
    std::string gear;
    int sequence = 0;
    Bytes frame;
    XIAOBOTS_EVENT(SpeedGearWritten, "speed_gear_written", generation, gear, sequence, frame)
};
struct AssistSet {
    std::uint64_t generation = 0;
    std::uint64_t pilot_session = 0;
    bool enabled = false;
    int heading_limit_percent = 0;
    XIAOBOTS_EVENT(AssistSet, "heading_hold", generation, pilot_session, enabled, heading_limit_percent)
};
struct AssistLimitSet {
    int heading_limit_percent = 0;
    XIAOBOTS_EVENT(AssistLimitSet, "heading_hold_limit", heading_limit_percent)
};
/// The helm started or stopped asking the policy for motion. Replay uses it to put the
/// policy through exactly the same situations again.
struct EngagementChanged {
    std::uint64_t engagement = 0;
    int limit_percent = 0;
    XIAOBOTS_EVENT(EngagementChanged, "policy_engagement", engagement, limit_percent)
};
struct StickWritten {
    struct WireAxes {
        int x = 0;
        int y = 0;
        int z = 0;
        int r = 0;
        NLOHMANN_DEFINE_TYPE_INTRUSIVE_WITH_DEFAULT(WireAxes, x, y, z, r)
    };

    std::uint64_t generation = 0;
    std::uint64_t pilot_session = 0;
    bool motion_enabled = false;
    int sequence = 0;
    bool heading_hold_enabled = false;
    std::optional<int> heading_limit_percent;
    std::optional<float> heading_error_deg;
    std::string command_source;
    WireAxes wire_axes;
    Bytes frame;
    XIAOBOTS_EVENT(StickWritten, "stick_written", generation, pilot_session, motion_enabled, sequence,
                   heading_hold_enabled, heading_limit_percent, heading_error_deg, command_source, wire_axes, frame)
};

// Lights.
struct LightRequested {
    std::uint64_t generation = 0;
    bool on = false;
    int percent = 0;
    XIAOBOTS_EVENT(LightRequested, "light_requested", generation, on, percent)
};
struct LightWritten {
    std::uint64_t generation = 0;
    bool on = false;
    int percent = 0;
    int sequence = 0;
    Bytes frame;
    XIAOBOTS_EVENT(LightWritten, "light_written", generation, on, percent, sequence, frame)
};

// Recording.
struct RecordingPath {
    std::string directory;
    std::string reason;
    XIAOBOTS_EVENT(RecordingPath, "recording_path", directory, reason)
};
struct RecordingStarted {
    std::string reason;
    XIAOBOTS_EVENT(RecordingStarted, "recording_started", reason)
};
struct RecordingStopped {
    std::string reason;
    std::int64_t requested_host_us = 0;
    std::optional<std::string> error;
    XIAOBOTS_EVENT(RecordingStopped, "recording_stopped", reason, requested_host_us, error)
};
struct CollectionMark {
    std::string kind;
    XIAOBOTS_EVENT(CollectionMark, "collection_mark", kind)
};
struct VideoWarning {
    std::string detail;
    XIAOBOTS_EVENT(VideoWarning, "video_warning", detail)
};
struct ControlLogOverflow {
    std::uint64_t dropped = 0;
    XIAOBOTS_EVENT(ControlLogOverflow, "control_log_overflow", dropped)
};

#undef XIAOBOTS_EVENT
#undef XIAOBOTS_READ

struct Event {
    Time at{};
    std::variant<TelemetryConnected, TelemetryStale, TelemetryConnectionError, ControlTransportError, BoardStatus,
                 BoardMotorStatus, BoardSpeedGear, UnlockIntent, MotorRequested, MotorRequestRejected, MotorWritten,
                 MotorRequestFailed, ControllerConnected, ControllerLost, PilotEnabled, PilotReleased, PilotPaused,
                 PilotResumed, PilotInputChanged, StickStrengthSet, SpeedGearSet, SpeedGearWritten, AssistSet,
                 AssistLimitSet, EngagementChanged, StickWritten, LightRequested, LightWritten, RecordingPath,
                 RecordingStarted, RecordingStopped, CollectionMark, VideoWarning, ControlLogOverflow>
        what;
};

/// True when the event is one of the types in Whats.
template <class... Whats>
bool IsOneOf(const Event& event) {
    return (std::holds_alternative<Whats>(event.what) || ...);
}

std::string_view Name(const Event& event);

/// One line of control-events.jsonl.
nlohmann::json ToJson(const Event& event);
/// The event in such a line, or nullopt if this version of the app does not know its name.
std::optional<Event> EventFromJson(const nlohmann::json& row);

}  // namespace xiaobots::powerray
