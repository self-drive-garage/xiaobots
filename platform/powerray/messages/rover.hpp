#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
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

/// One stick message, in the rover's own axes: x rises, y turns right, z moves forward and
/// r is unused. Full travel is 1000.
struct StickReport {
    Time at{};
    std::array<std::int16_t, 4> axes{};
    std::uint16_t buttons = 0;

    static StickReport FromPayload(std::span<const std::uint8_t> payload, Time at);
    bool directional() const { return axes != std::array<std::int16_t, 4>{}; }
    bool centered() const { return !directional() && buttons == 0; }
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

/// What the rover's control board has reported. Forgotten when the connection ends or goes
/// quiet, so nothing old can be mistaken for the current state.
struct BoardReports {
    std::optional<Time> heartbeat;
    std::optional<Time> any_message;
    std::optional<bool> depth_hold;
    std::optional<Report<int>> light_percent;
    std::optional<Report<float>> roll_rad;
    std::array<std::optional<Report<std::uint16_t>>, 3> motor_rpm;
    std::optional<StickReport> stick_echo;
    std::optional<StickReport> last_directional_echo;
    std::optional<Time> echo_centered_since;
    std::optional<Report<bool>> locked;
    std::optional<Report<bool>> in_water;
    std::optional<Report<std::string>> rejection;
    std::optional<Time> motor_stop;
};

struct RoverState {
    std::string status = "Connecting";
    bool connected = false;
    std::uint64_t connection = 0;
    /// Goes up with every new connection and every time telemetry went stale. A command
    /// made for an older generation is refused.
    std::uint64_t generation = 0;
    /// Counts every report that ends steering, so that a stop is noticed even if the rover
    /// reports an unlock again right after it.
    std::uint64_t stop_events = 0;
    std::uint64_t bytes = 0;
    std::optional<Time> last_byte;
    std::map<std::uint8_t, std::uint64_t> message_counts;
    ImuReadout imu;
    BoardReports board;
};

/// True while the rover's board is really talking to us.
bool Online(const RoverState& rover, Time now);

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
    std::optional<bool> motors_locked;          // the board reported a lock or an unlock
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
