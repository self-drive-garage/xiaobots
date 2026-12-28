#include "platform/powerray/control/helm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <format>
#include <stdexcept>
#include <system_error>
#include <variant>

#include "platform/powerray/rover/mavlink.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr std::size_t kCommandCapacity = 256;
constexpr Time kStepPeriod = 10ms;
constexpr Time kStickPeriod = 50ms;
constexpr Time kHeartbeatPeriod = 1s;

/// Strengths and limits are in percent, stick travel in thousandths.
constexpr int kPerPercent = 10;

Motion Limited(const Motion& motion, int limit) {
    const auto limited = [limit](std::int16_t value) {
        return static_cast<std::int16_t>(std::clamp<int>(value, -limit, limit));
    };
    return {limited(motion.forward), limited(motion.right), limited(motion.up)};
}

Motion FromAxes(const Axes& axes, int strength) {
    const auto travel = [strength](double axis) { return static_cast<std::int16_t>(std::lround(axis * strength)); };
    return {travel(axes.forward), travel(axes.right), travel(axes.up)};
}

int StrengthFrom(runtime::Settings& settings) {
    const int percent = settings.Get<int>("strength", kUsualStrength);
    if (!std::ranges::contains(kStickStrengths, percent)) {
        throw std::invalid_argument(std::format("\"strength\" cannot be {}", percent));
    }
    return percent;
}

SpeedGear GearFrom(runtime::Settings& settings) {
    const auto name = settings.Get<std::string>("gear", std::string(Name(SpeedGear::kMedium)));
    const std::optional<SpeedGear> gear = SpeedGearFromName(name);
    if (!gear) {
        throw std::invalid_argument(std::format("\"gear\" must be low, medium or high, not {}", name));
    }
    return *gear;
}

}  // namespace

Helm::Helm(runtime::Setup& setup)
    : commands_(setup.ports, "commands", kCommandCapacity, runtime::Need::Optional),
      rover_input_(setup.ports, "rover"),
      writer_(setup.ports, "writer"),
      proposal_input_(setup.ports, "proposal", runtime::Need::Optional),
      state_(setup.ports, "state"),
      events_(setup.ports, "events"),
      pilot_(StrengthFrom(setup.settings)),
      gear_(GearFrom(setup.settings)) {}

void Helm::Step(Time now) {
    next_step_ = now + kStepPeriod;
    if (const auto rover = rover_input_.Get()) {
        rover_ = rover;
    }
    proposal_ = proposal_input_.Get();
    if (const auto writer = writer_.Get(); writer && writer->connection != newest_connection_) {
        newest_connection_ = writer->connection;
        connection_.emplace();
        connection_->id = writer->connection;
        connection_->link = writer->link;
        sent_.reset();
        motors_.Reconnected(now);
    }

    Refresh(now);
    LogChanges(now);
    while (const auto command = commands_.Pop()) {
        std::visit([&](const auto& what) { Handle(what, now); }, *command);
        Refresh(now);
        LogChanges(now);
    }
    try {
        SendSticks(now);
        SendGear(now);
        SendMotorRequest(now);
        SendLightRequest(now);
    } catch (const std::system_error& error) {
        DropConnection(error.what(), now);
    }
    Refresh(now);
    LogChanges(now);
    PublishState(now);
}

void Helm::MakeSafe(Time now) {
    pilot_.End(kAppClosed);
    try {
        SendCentered(now);
    } catch (const std::system_error& error) {
        DropConnection(error.what(), now);
    }
    LogChanges(now);
}

// ---- State -----------------------------------------------------------------------------

void Helm::Refresh(Time now) {
    if (problem_ && Available(now) && Unlocked() && Unlocked() != problem_->unlocked) {
        problem_.reset();
    }
    if (const std::optional<MotorLock::Failure> failure = motors_.Update(*rover_, now)) {
        Log(now,
            MotorRequestFailed{.generation = rover_->generation, .locked = failure->locked, .reason = failure->reason});
        Tell(failure->reason);
    }
    const bool reported = std::exchange(reports_, Reports(now));
    if (reported && !reports_ && motors_.may_be_on()) {
        // This stays until the rover reports again.
        problem_ = {.text = "The connection to the rover broke off. A rover that hears nothing centers its sticks by "
                            "itself, but its motors may still be on.",
                    .unlocked = std::nullopt};
    }
    gear_.Update(*rover_, now);

    const bool had_the_sticks = pilot_.session().has_value();
    pilot_.Refresh(GateAt(now), now);
    if (had_the_sticks && !pilot_.session()) {
        gear_.Cancel();
        if (pilot_.end_reason() == kRoverLocked) {
            const auto& in_water = rover_->board.in_water;
            Tell(in_water && !in_water->value
                     ? "The rover came out of the water and locked its motors. Put it back in, then start again."
                     : "The rover has locked its motors. Start again to go on.");
        }
    }
}

std::optional<bool> Helm::Unlocked() const {
    return rover_->board.motors_unlocked.transform([](const Report<bool>& report) { return report.value; });
}

Pilot::Gate Helm::GateAt(Time now) const {
    return {.online = Available(now),
            .unlocked = Unlocked(),
            .unlocking = motors_.pending() == MotorRequest::kUnlock,
            .generation = rover_->generation};
}

bool Helm::PolicyReady(Time now) const { return proposal_ && proposal_->ready && now - proposal_->at < kProposalFresh; }

// ---- Commands --------------------------------------------------------------------------

void Helm::Handle(const StartDive& command, Time now) { TakeSticks(command.generation, /*may_unlock=*/true, now); }

void Helm::Handle(const TakeOver& command, Time now) { TakeSticks(command.generation, /*may_unlock=*/false, now); }

void Helm::TakeSticks(std::uint64_t generation, bool may_unlock, Time now) {
    if (pilot_.session() || motors_.pending() != MotorRequest::kNone) {
        return;  // It has started already, or the motors are being locked right now.
    }
    if (generation != rover_->generation || !Available(now) || !Reports(now)) {
        Refuse(false, generation, "The connection to the rover has changed. Start again.", now);
        return;
    }
    if (!may_unlock && Unlocked() != true) {
        Refuse(false, generation, "The motors have just been switched off. Start the dive to switch them on.", now);
        return;
    }
    problem_.reset();
    pilot_.Start(GateAt(now), now);
    Log(now, PilotEnabled{.generation = rover_->generation, .strength_percent = pilot_.strength_percent()});
    gear_.Request();
    if (Unlocked() != true) {
        motors_.Request(false, rover_->generation, now);
        Log(now, MotorRequested{.generation = rover_->generation, .locked = false});
    }
}

void Helm::Handle(const EndDive&, Time now) {
    pilot_.End(kDiveEnded);
    gear_.Cancel();
    problem_.reset();
    if (!ConnectionIsCurrent()) {
        Refuse(
            true, rover_->generation,
            "Not connected, so the lock could not be sent. The motors may still be on: keep clear of the propellers.",
            now);
        return;
    }
    motors_.Request(true, rover_->generation, now);
    Log(now, MotorRequested{.generation = rover_->generation, .locked = true});
}

void Helm::Refuse(bool locked, std::uint64_t expected_generation, std::string reason, Time now) {
    Log(now, MotorRequestRejected{.locked = locked,
                                  .expected_generation = expected_generation,
                                  .generation = rover_->generation,
                                  .reason = reason});
    Tell(std::move(reason));
}

void Helm::Handle(const StopMoving&, Time) { pilot_.StopMoving(); }

void Helm::Handle(const HandOver&, Time) {
    pilot_.End(kHandedOver);
    gear_.Cancel();
}

void Helm::Handle(const PilotInput& command, Time now) { pilot_.Input(command, now); }

void Helm::Handle(const SetStickStrength& command, Time now) {
    if (pilot_.SetStrength(command.percent)) {
        Log(now, StickStrengthSet{.percent = command.percent});
    }
}

void Helm::Handle(const SetSpeedGear& command, Time now) {
    if (command.gear != gear_.view().chosen) {
        Log(now, SpeedGearSet{.gear = std::string(Name(command.gear))});
    }
    gear_.Choose(command.gear);
    if (pilot_.session()) {
        gear_.Request();
    }
}

void Helm::Handle(const SetAssist& command, Time now) {
    pilot_.SetAssist(command.generation, command.on, PolicyReady(now));
}

void Helm::Handle(const SetAssistLimit& command, Time now) {
    if (pilot_.SetAssistLimit(command.percent)) {
        Log(now, AssistLimitSet{.heading_limit_percent = command.percent});
    }
}

void Helm::Handle(const RequestLight& command, Time now) {
    if (command.generation == rover_->generation && Online(*rover_, now)) {
        lights_.Request(command.on, command.generation, now);
        Log(now, LightRequested{.generation = command.generation, .on = command.on, .percent = command.on ? 100 : 0});
    }
}

// ---- Sending ---------------------------------------------------------------------------

Helm::Steering Helm::Steer(const Pilot::Session& session, Time now) const {
    Steering steering{.session = session.id, .generation = session.generation, .motion_enabled = session.can_steer()};
    if (session.assist) {
        steering.assist_limit_percent = pilot_.assist_limit_percent();
    }
    if (session.engagement != 0) {
        steering.assisted = true;
        steering.source = proposal_ ? proposal_->source : "policy";
        if (PolicyReady(now) && proposal_->engagement == session.engagement) {
            steering.motion = Limited(proposal_->motion, pilot_.assist_limit_percent() * kPerPercent);
            steering.error_deg = proposal_->error_deg;
        }
    } else if (session.can_steer()) {
        steering.motion = FromAxes(session.axes, pilot_.strength_percent() * kPerPercent);
        steering.source = "pilot";
    }
    return steering;
}

void Helm::SendSticks(Time now) {
    if (!connection_) {
        return;
    }
    if (!pilot_.session()) {
        SendCentered(now);
        return;
    }
    Steering steering = Steer(*pilot_.session(), now);
    const bool first = !connection_->last || connection_->last->session != steering.session;
    if (first) {
        SendCentered(now);
        steering.motion = {};
    }
    if (first || now - connection_->last_heartbeat >= kHeartbeatPeriod) {
        connection_->link->Write(mavlink::EncodeHeartbeat(connection_->next_sequence));
        ++connection_->next_sequence;
        connection_->last_heartbeat = now;
    }
    const bool let_go = !first && steering.motion == Motion{} && connection_->last->motion != Motion{};
    const bool took_over = !first && connection_->last->assisted && !steering.assisted;
    if (first || let_go || took_over || now - connection_->last_sticks >= kStickPeriod) {
        Send(steering, now);
    }
}

void Helm::SendCentered(Time now) {
    if (connection_ && connection_->last) {
        Send({.session = connection_->last->session, .generation = connection_->last->generation}, now);
        connection_->last.reset();
    }
}

void Helm::Send(const Steering& steering, Time now) {
    const std::uint8_t sequence = connection_->next_sequence;
    const Bytes frame = mavlink::EncodeSticks(sequence, steering.motion);
    connection_->link->Write(frame);
    ++connection_->next_sequence;
    connection_->last_sticks = now;
    connection_->last = steering;

    const Motion& motion = steering.motion;
    sent_ = {.at = now, .motion = motion};
    Log(now, StickWritten{.generation = steering.generation,
                          .pilot_session = steering.session,
                          .motion_enabled = steering.motion_enabled,
                          .sequence = sequence,
                          .heading_hold_enabled = steering.assist_limit_percent.has_value(),
                          .heading_limit_percent = steering.assist_limit_percent,
                          .heading_error_deg = steering.error_deg,
                          .command_source = steering.source,
                          .wire_axes = {.x = motion.up, .y = motion.right, .z = motion.forward},
                          .frame = frame});
}

void Helm::SendGear(Time now) {
    if (!ConnectionIsCurrent()) {
        return;
    }
    const std::optional<SpeedGear> gear = gear_.TakeRequest(now);
    if (!gear) {
        return;
    }
    const std::uint8_t sequence = connection_->next_sequence;
    const Bytes frame = mavlink::EncodeSpeedGear(sequence, *gear);
    connection_->link->Write(frame);
    ++connection_->next_sequence;
    Log(now,
        SpeedGearWritten{
            .generation = rover_->generation, .gear = std::string(Name(*gear)), .sequence = sequence, .frame = frame});
}

void Helm::SendMotorRequest(Time now) {
    if (!ConnectionIsCurrent()) {
        return;
    }
    const std::optional<bool> locked = motors_.TakeRequest(now);
    if (!locked) {
        return;
    }
    connection_->link->Write(mavlink::EncodeMotorLock(connection_->next_sequence, *locked));
    ++connection_->next_sequence;
    Log(now, MotorWritten{.generation = rover_->generation, .locked = *locked});
}

void Helm::SendLightRequest(Time now) {
    if (!ConnectionIsCurrent()) {
        return;
    }
    const std::optional<bool> on = lights_.TakeRequest(*rover_, now);
    if (!on) {
        return;
    }
    const std::uint8_t sequence = connection_->next_sequence;
    const Bytes frame = mavlink::EncodeLight(sequence, *on);
    connection_->link->Write(frame);
    ++connection_->next_sequence;
    lights_.Written(*on, rover_->generation, now);
    Log(now, LightWritten{.generation = rover_->generation,
                          .on = *on,
                          .percent = *on ? 100 : 0,
                          .sequence = sequence,
                          .frame = frame});
}

void Helm::DropConnection(const std::string& error, Time now) {
    Log(now, ControlTransportError{.connection = connection_->id, .error = error});
    connection_->link->Close();
    connection_.reset();
}

// ---- Reporting -------------------------------------------------------------------------

void Helm::LogChanges(Time now) {
    const std::optional<Pilot::Session>& session = pilot_.session();
    const std::uint64_t session_id = session ? session->id : 0;
    if (logged_.session != session_id) {
        if (logged_.session != 0) {
            Log(now, PilotReleased{.generation = logged_.generation, .reason = pilot_.end_reason()});
        }
        logged_ = {.session = session_id, .generation = session ? session->generation : 0};
    }
    if (session) {
        LogChanges(*session, now);
    }
    const std::uint64_t engagement = session ? session->engagement : 0;
    if (std::exchange(logged_engagement_, engagement) != engagement) {
        Log(now, EngagementChanged{.engagement = engagement, .limit_percent = pilot_.assist_limit_percent()});
    }
}

void Helm::LogChanges(const Pilot::Session& session, Time now) {
    if (std::exchange(logged_.paused, session.paused) != session.paused) {
        if (session.paused.empty()) {
            Log(now, PilotResumed{.generation = session.generation});
        } else {
            Log(now, PilotPaused{.generation = session.generation, .reason = session.paused});
        }
    }
    if (std::exchange(logged_.axes, session.axes) != session.axes) {
        const Axes& axes = session.axes;
        Log(now, PilotInputChanged{
                     .generation = session.generation, .forward = axes.forward, .right = axes.right, .up = axes.up});
    }
    if (std::exchange(logged_.assist, session.assist) != session.assist) {
        Log(now, AssistSet{.generation = session.generation,
                           .pilot_session = session.id,
                           .enabled = session.assist,
                           .heading_limit_percent = pilot_.assist_limit_percent()});
    }
}

std::string Helm::AssistStatus(Time now) const {
    const std::optional<Pilot::Session>& session = pilot_.session();
    const bool assist = session && session->assist;
    if (!Online(*rover_, now)) {
        return "Not connected";
    }
    if (assist && session->manual) {
        return "You are steering";
    }
    if (!proposal_) {
        return "Starting";
    }
    if (assist) {
        return proposal_->engagement == session->engagement ? proposal_->status : "Taking over";
    }
    if (!proposal_->ready) {
        return proposal_->status;
    }
    return session && session->can_steer() ? "Off" : "Off until you drive";
}

void Helm::PublishState(Time now) {
    const std::optional<Pilot::Session>& session = pilot_.session();
    HelmState state{.at = now, .generation = rover_->generation};
    state.motor_request = motors_.pending();
    state.motors_may_be_on = motors_.may_be_on() && !Reports(now);
    state.can_start = Available(now) && Reports(now) && !session && state.motor_request == MotorRequest::kNone;
    state.strength_percent = pilot_.strength_percent();
    state.assist_limit_percent = pilot_.assist_limit_percent();
    state.gear = gear_.view();
    state.light = lights_.View(*rover_, now);
    if (session) {
        const bool still_held = session->unlocked && session->must_let_go && session->manual;
        state.steering = true;
        state.paused = session->paused.empty() && still_held ? "let go of the controls first" : session->paused;
        state.can_move = session->unlocked && state.paused.empty();
        state.axes = session->axes;
        state.assist_on = session->assist;
        state.can_assist = session->can_steer() && PolicyReady(now);
        state.engagement = session->engagement;
    }
    if (proposal_input_.connected()) {
        state.policy = proposal_ ? proposal_->source : "policy";
        state.assist_status = AssistStatus(now);
    }
    if (problem_) {
        state.problem = problem_->text;
    }
    if (rover_->connected) {
        state.sent = sent_;
    }
    state_.Publish(std::move(state));
}

}  // namespace xiaobots::powerray
