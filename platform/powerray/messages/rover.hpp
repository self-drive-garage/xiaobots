#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "nlohmann/json.hpp"
#include "robotics/runtime/clock.hpp"

// Messages about the rover: the raw connection, what the rover reports, and the only
// object that can send something to it. All times are on the app's own clock.

namespace xiaobots::powerray {

using runtime::Time;
using Bytes = std::vector<std::uint8_t>;

/// A reported value and when it arrived.
template <class T>
struct Report {
    T value{};
    Time at{};

    bool operator==(const Report&) const = default;
};

/// Where a camera or rover stream comes from. Recordings keep it.
struct SourceInfo {
    bool simulated = false;
    std::string address;
    std::string transport;
    std::string interface;
};

// ---- The connection -----------------------------------------------------------------

struct RoverConnected {
    std::uint64_t connection = 0;  // 1 for the first connection, then 2, 3 ...
    bool simulated = false;
};
struct RoverBytes {
    Bytes bytes;
};
struct RoverLost {
    std::string reason;
};

/// Everything a rover connection produces, in the order it happened.
struct RoverStream {
    Time at{};
    std::variant<RoverConnected, RoverBytes, RoverLost> what;
};

/// Sends bytes to the rover over one connection. Whoever holds this can move the rover, so
/// it is itself a message, and the DAG can give it to only one node.
class RoverLink {
public:
    virtual ~RoverLink() = default;
    /// Sends everything or throws std::system_error.
    virtual void Write(std::span<const std::uint8_t> bytes) = 0;
    /// Ends the connection for the reader too, after a failed write.
    virtual void Close() = 0;
};

struct RoverWriter {
    std::uint64_t connection = 0;
    std::shared_ptr<RoverLink> link;
};

// ---- What the rover reports -----------------------------------------------------------

/// The rover's speed gears, with its own numbers. The maker gives 1, 2 and 4 knots for them.
/// The same stick position moves the rover at a different speed in each gear.
enum class SpeedGear : std::uint8_t { kLow = 0, kMedium = 1, kHigh = 2 };
inline constexpr std::array kSpeedGears = {SpeedGear::kLow, SpeedGear::kMedium, SpeedGear::kHigh};

/// "low", "medium" or "high", as in recordings and DAG files.
std::string_view Name(SpeedGear gear);
std::optional<SpeedGear> SpeedGearFromName(std::string_view name);

/// What the sticks ask for, in thousandths of their full travel. Positive is forward, turning
/// right and rising.
struct Motion {
    std::int16_t forward = 0;
    std::int16_t right = 0;
    std::int16_t up = 0;

    bool operator==(const Motion&) const = default;
};

/// Sticks that were sent to the rover, or that it says it has received.
struct StickReport {
    Time at{};
    Motion motion;

    bool operator==(const StickReport&) const = default;
};

/// An echo or a sent stick message counts as current for this long.
inline constexpr Time kStickFresh = std::chrono::milliseconds(500);

using Vector3 = std::array<std::optional<float>, 3>;

/// The newest inertial measurement and how well the stream is doing.
struct ImuReadout {
    std::uint64_t count = 0;
    std::optional<Time> at;
    std::optional<std::uint64_t> source_us;  // the rover's own clock
    Vector3 acceleration;                    // m/s^2
    Vector3 angular_velocity;                // rad/s
    Vector3 magnetic_field;                  // gauss
    std::optional<std::uint16_t> fields_updated;
    std::optional<double> source_hz;
    std::optional<double> arrival_hz;
    std::optional<double> fresh_hz;
    std::uint64_t source_gaps = 0;
};

/// How the rover lies in the water, as its own board works it out.
struct Attitude {
    float roll_rad = 0.0F;        // positive with the right side down
    float pitch_rad = 0.0F;       // positive with the nose up
    float yaw_rad = 0.0F;         // positive to the right; not checked against a compass
    float yaw_rate_rad_s = 0.0F;  // positive to the right

    bool operator==(const Attitude&) const = default;
};

struct Battery {
    std::optional<double> volts;
    std::optional<double> amps;  // of the whole rover
    std::optional<int> percent;

    bool operator==(const Battery&) const = default;
};

/// The motors in the order of the board's own numbers. In a right turn it runs the first one
/// faster than the second.
inline constexpr std::array<std::string_view, 3> kMotorNames = {"left", "right", "vertical"};

struct MotorReadout {
    std::uint16_t rpm = 0;  // of the propeller, without its direction
    /// Probably amperes: whole numbers whose sum is more than what the battery gives.
    std::optional<float> amps_candidate;

    bool operator==(const MotorReadout&) const = default;
};

/// What the rover's control board has reported. Forgotten when the connection ends or goes
/// quiet, so nothing old can be mistaken for the current state.
struct BoardReports {
    std::optional<Time> heartbeat;
    std::optional<Time> any_message;
    std::optional<bool> depth_hold;
    std::optional<Report<SpeedGear>> speed_gear;
    /// The real state of the motors. The board repeats it five times a second.
    std::optional<Report<bool>> motors_unlocked;
    std::optional<Report<int>> light_percent;
    std::optional<Report<Attitude>> attitude;
    std::optional<Report<float>> depth_m;  // a few centimeters off at the surface
    std::optional<Report<bool>> in_water;
    std::optional<Report<Battery>> battery;
    std::array<std::optional<Report<MotorReadout>>, kMotorNames.size()> motors;
    std::optional<StickReport> stick_echo;
    /// The board said that it gets no more sticks, or that it gets them again. It centers
    /// them itself meanwhile; the motors stay unlocked.
    std::optional<Report<bool>> sticks_lost;
    /// Why it refused to unlock its motors.
    std::optional<Report<std::string>> refusal;
    /// The newest text that the board itself calls a warning, or worse.
    std::optional<Report<std::string>> warning;
};

struct RoverState {
    std::string status = "Connecting";
    bool connected = false;
    std::uint64_t connection = 0;
    /// Goes up with every new connection and every time telemetry went stale. A command
    /// made for an older generation is refused.
    std::uint64_t generation = 0;
    std::uint64_t bytes = 0;
    std::optional<Time> last_byte;
    std::map<std::uint8_t, std::uint64_t> message_counts;
    ImuReadout imu;
    BoardReports board;
};

/// True while the rover's board is really talking to us.
bool Online(const RoverState& rover, Time now);

/// The rover's own attitude, for estimators and policies.
struct AttitudeSample {
    Time at{};
    std::uint64_t generation = 0;
    std::uint32_t source_ms = 0;  // since the rover was switched on
    Attitude attitude;
};

/// One inertial measurement from the rover's board, for estimators and policies.
struct ImuSample {
    Time at{};
    std::uint64_t generation = 0;
    std::uint64_t source_us = 0;
    std::uint16_t fields_updated = 0;
    Vector3 acceleration;
    Vector3 angular_velocity;
    Vector3 magnetic_field;
};

/// One verified rover message, ready for the recording.
struct TelemetrySample {
    std::string type;
    nlohmann::json row;
    std::optional<bool> motors_unlocked;        // in the board's status
    std::optional<SpeedGear> speed_gear;        // in the board's heartbeat
    std::optional<std::uint64_t> fresh_imu_us;  // the board's own time of six fresh axes
};

/// One network read: the original bytes and the messages that were completed by it.
struct TelemetryRecord {
    struct Read {
        Time at{};
        Bytes bytes;
    };

    Time at{};
    std::uint64_t connection = 0;
    std::uint64_t generation = 0;
    Bytes bytes;
    std::vector<TelemetrySample> samples;
    /// The start of the first message, when it arrived in earlier reads. A recording that
    /// begins here needs it to be complete.
    std::vector<Read> unfinished;
};

}  // namespace xiaobots::powerray
