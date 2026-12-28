#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/imu_timing.hpp"
#include "platform/powerray/rover/mavlink.hpp"

namespace xiaobots::powerray {

/// Turns the rover's bytes into its current state and into rows for the recording. Live,
/// simulated and recorded dives all go through this one class.
class TelemetryDecoder {
public:
    void Connected(std::uint64_t connection, bool simulated = false);
    void Lost(const std::string& reason);

    /// Forgets the board's reports when they are too old, so that steering needs a new
    /// heartbeat and a new decision by the operator. Returns true when that happened.
    bool ExpireStale(Time now);

    TelemetryRecord Decode(std::span<const std::uint8_t> bytes, Time at);

    const RoverState& state() const { return state_; }

    /// The board's measurements since the last call.
    std::vector<ImuSample> TakeImu() { return std::exchange(imu_, {}); }
    std::vector<AttitudeSample> TakeAttitude() { return std::exchange(attitude_, {}); }

private:
    void Handle(const mavlink::Frame& frame, Time at, TelemetryRecord& record);
    /// Messages that say something about the rover, when its own board sends them.
    void HandleBoard(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleHeartbeat(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandlePvStatus(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleBattery(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleMotor(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleAttitude(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleDepth(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleManualControl(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleStatusText(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void HandleImu(const mavlink::Frame& frame, Time at, TelemetrySample& sample);
    void ForgetBoard();
    void ForgetUnfinished();
    std::vector<TelemetryRecord::Read> Unfinished() const;

    RoverState state_;
    ImuTiming timing_;
    mavlink::Decoder decoder_;
    std::vector<ImuSample> imu_;
    std::vector<AttitudeSample> attitude_;
    std::optional<bool> feels_water_;  // the last flag of the board, which can be late
    /// The reads that the unfinished frame came from: where each ended in the stream.
    struct ReadEnd {
        std::uint64_t offset;
        Time at;
    };
    std::deque<ReadEnd> read_ends_;
};

}  // namespace xiaobots::powerray
