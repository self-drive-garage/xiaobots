#pragma once

#include <optional>

#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Decodes the rover's stream for everything else: the state for the helm and the window,
/// attitude and inertial data for estimators and policies, and complete records for the
/// recording.
class Telemetry final : public runtime::Component {
public:
    explicit Telemetry(runtime::Setup& setup);

    void Step(Time now) override;
    void Stop(Time now) override { Step(now); }
    std::optional<Time> NextWake() const override;

private:
    void Handle(const RoverConnected& connected, Time at);
    void Handle(const RoverBytes& received, Time at);
    void Handle(const RoverLost& lost, Time at);
    void ExpireStale(Time now);
    void PublishState() { state_.Publish(decoder_.state()); }

    runtime::Queue<RoverStream> stream_;
    runtime::Output<RoverState> state_;
    runtime::Output<AttitudeSample> attitude_;
    runtime::Output<ImuSample> imu_;
    runtime::Output<TelemetryRecord> records_;
    runtime::Output<Event> events_;

    TelemetryDecoder decoder_;
    bool error_reported_ = false;
    Time next_check_{0};
};

}  // namespace xiaobots::powerray
