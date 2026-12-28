#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/board_messages.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// A stand-in for the rover, to try the app without one. It says what the real control board
/// says, and it moves when it is told to: a little late, and while a current turns it.
///
/// This is not a model of the PowerRay. A real simulator can take its place in the DAG: it
/// only needs the same three outputs.
///
/// Setting: "in_water". A rover that is not in the water refuses to unlock its motors.
class SimulatedRover final : public runtime::Component {
public:
    explicit SimulatedRover(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    std::optional<Time> NextWake() const override { return next_step_; }

private:
    class Link;

    /// Where the rover is and how it moves, in degrees and meters.
    struct Movement {
        std::array<Motion, 6> commands{};  // still on their way to the motors
        float heading = 0.0F;
        float turn_rate = 0.0F;
        float pitch = 0.0F;
        float depth = 0.0F;

        void Step(const Motion& command, float knots, float current);
    };

    void Handle(const Bytes& frame, Time now);
    void NoticeLostSticks(Time now);
    void SendReports(Time now);
    void SendAttitude(Time now);
    void SendImu(Time now);
    void SendPower(Time now);
    void Send(const mavlink::board::Message& message, Time now);
    Motion Command() const { return unlocked_ ? sticks_ : Motion{}; }

    runtime::Output<RoverStream> stream_;
    runtime::Output<RoverWriter> writer_;
    runtime::Output<SourceInfo> info_;

    bool in_water_;
    std::shared_ptr<Link> link_;
    Time next_step_{};
    std::uint64_t steps_ = 0;
    std::uint8_t sequence_ = 0;

    bool unlocked_ = false;
    SpeedGear gear_ = SpeedGear::kLow;
    std::uint8_t light_percent_ = 0;
    Motion sticks_;
    std::optional<Time> last_sticks_;
    bool sticks_lost_ = false;
    Movement movement_;
};

}  // namespace xiaobots::powerray
