#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "platform/powerray/control/lights.hpp"
#include "platform/powerray/control/motor_lock.hpp"
#include "platform/powerray/control/pilot.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// The only component that sends anything to the rover.
///
/// It follows the operator, or a policy that the operator has switched on. The operator
/// always wins: touching a control or pressing stop takes over at once. Whatever ends the
/// piloting, the last thing the rover hears is "sticks centered".
///
/// It needs a lane of its own, so that nothing slow, such as a full disk, can delay a stop.
class Helm final : public runtime::Component {
public:
    explicit Helm(runtime::Setup& setup);

    void Step(Time now) override;
    void MakeSafe(Time now) override;
    std::optional<Time> NextWake() const override { return next_step_; }

private:
    /// What the sticks should do right now, and why.
    struct Steering {
        std::uint64_t session = 0;
        std::uint64_t generation = 0;
        Motion motion;
        bool motion_enabled = false;
        std::optional<int> assist_limit_percent;  // while assist is switched on
        bool assisted = false;                    // the policy is steering
        std::optional<float> error_deg;
        std::string source = "neutral";
    };

    /// A connection starts silent, whatever happened on the one before it.
    struct Connection {
        std::uint64_t id = 0;
        std::shared_ptr<RoverLink> link;
        std::uint8_t next_sequence = 0;
        std::optional<Steering> last;  // set while the rover expects sticks from us
        Time last_sticks{};
        Time last_heartbeat{};
    };

    /// The sticks we have sent, to compare them with what the rover echoes.
    struct SentSticks {
        std::uint64_t generation = 0;
        StickReport last;
        std::optional<StickReport> last_directional;
        std::optional<Time> centered_since;
    };

    void Refresh(Time now);
    Pilot::Gate GateAt(Time now) const;
    MotorLock::OwnSticks OwnSticksAt(Time now) const;

    void Handle(const EnablePilot& command, Time now);
    void Handle(const ReleasePilot& command, Time now);
    void Handle(const PilotInput& command, Time now);
    void Handle(const SetStickStrength& command, Time now);
    void Handle(const SetAssist& command, Time now);
    void Handle(const SetAssistLimit& command, Time now);
    void Handle(const RequestMotors& command, Time now);
    void Handle(const RequestLight& command, Time now);

    Steering Steer(const Pilot::Session& session, Time now) const;
    void SendSticks(Time now);
    void SendCentered(Time now);
    void Send(const Steering& steering, Time now);
    void SendMotorRequest(Time now);
    void SendLightRequest(Time now);
    void DropConnection(const std::string& error, Time now);

    bool ConnectionIsCurrent() const { return connection_ && connection_->id == rover_->connection; }
    bool PolicyReady(Time now) const;
    std::string AssistStatus(Time now) const;
    void LogChanges(Time now);
    void PublishState(Time now);
    template <class What>
    void Log(Time at, What what) {
        events_.Publish({at, std::move(what)});
    }

    runtime::Queue<HelmCommand> commands_;
    runtime::Latest<RoverState> rover_input_;
    runtime::Latest<RoverWriter> writer_;
    runtime::Latest<MotionProposal> proposal_input_;
    runtime::Output<HelmState> state_;
    runtime::Output<Event> events_;

    runtime::MessagePtr<RoverState> rover_ = std::make_shared<RoverState>();
    runtime::MessagePtr<MotionProposal> proposal_;
    std::optional<Connection> connection_;
    std::uint64_t newest_connection_ = 0;

    MotorLock motors_;
    Pilot pilot_;
    Lights lights_;
    std::optional<SentSticks> sent_;
    std::optional<HelmRefusal> pilot_refusal_;
    std::optional<HelmRefusal> motor_refusal_;

    // What the log says already, so that every change is logged exactly once.
    struct Logged {
        std::uint64_t session = 0;
        std::uint64_t session_generation = 0;
        std::uint64_t engagement = 0;
        std::uint64_t motor_generation = 0;
        std::string motor_label;
    } logged_;
    Time next_step_{};
};

}  // namespace xiaobots::powerray
