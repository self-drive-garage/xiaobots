#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/mavlink.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// A stand-in for the rover, to try the app without one. It answers like the real control
/// board, and it turns when it is told to, a little late and while a current pushes it.
///
/// This is not a model of the PowerRay. A real simulator can take its place in the DAG: it
/// only needs the same three outputs.
class SimulatedRover final : public runtime::Component {
public:
    explicit SimulatedRover(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    std::optional<Time> NextWake() const override { return next_step_; }

private:
    class Link;

    /// How the rover turns, in degrees and degrees per second to the right.
    struct Turning {
        std::array<float, 3> commands{};  // still on their way to the motors
        float rate = 0.0F;
        float heading = 0.0F;

        void Move(float command, float current);
    };

    void Handle(const Bytes& frame, Time now);
    void SendImu(Time now);
    void Send(mavlink::Id id, const Bytes& payload, Time now);
    /// Says whether the motors are locked, with the texts of the real board.
    void ReportMotors(Time now);

    runtime::Output<RoverStream> stream_;
    runtime::Output<RoverWriter> writer_;
    runtime::Output<SourceInfo> info_;

    std::shared_ptr<Link> link_;
    Time next_step_{};
    std::uint64_t steps_ = 0;
    std::uint8_t sequence_ = 0;

    bool locked_ = true;
    std::uint8_t light_percent_ = 0;
    float turn_command_ = 0.0F;
    Turning turning_;
};

}  // namespace xiaobots::powerray
