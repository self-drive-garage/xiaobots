#include "platform/powerray/control/helm.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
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
    const auto travel = [strength](int axis) { return static_cast<std::int16_t>(axis * strength); };
    return {travel(axes.forward), travel(axes.right), travel(axes.up)};
}

}  // namespace

Helm::Helm(runtime::Setup& setup)
    : commands_(setup.ports, "commands", kCommandCapacity, runtime::Need::Optional),
      rover_input_(setup.ports, "rover"),
      writer_(setup.ports, "writer"),
      proposal_input_(setup.ports, "proposal", runtime::Need::Optional),
      state_(setup.ports, "state"),
      events_(setup.ports, "events") {}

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
    pilot_.Release();
    try {
        SendCentered(now);
    } catch (const std::system_error& error) {
        DropConnection(error.what(), now);
    }
    LogChanges(now);
}

// ---- State -----------------------------------------------------------------------------

void Helm::Refresh(Time now) {
    motors_.Update(*rover_, now, OwnSticksAt(now));
    pilot_.Refresh(GateAt(now), now);
}

Pilot::Gate Helm::GateAt(Time now) const {
    return {.online = Online(*rover_, now) && ConnectionIsCurrent(),
            .unlocked = motors_.View(*rover_, now).motion_permitted,
            .generation = rover_->generation,
            .stop_events = rover_->stop_events};
}

MotorLock::OwnSticks Helm::OwnSticksAt(Time now) const {
    MotorLock::OwnSticks own{.session = pilot_.LiveSession(rover_->generation, now), .centered = std::nullopt};
    if (own.session && sent_ && sent_->generation == rover_->generation && sent_->centered_since) {
        own.centered = {.first = *sent_->centered_since, .last = sent_->last.at};
    }
    return own;
}

bool Helm::PolicyReady(Time now) const { return proposal_ && proposal_->ready && now - proposal_->at < kProposalFresh; }

// ---- Commands --------------------------------------------------------------------------

void Helm::Handle(const EnablePilot& command, Time now) {
    const Pilot::Gate gate = GateAt(now);
    if (command.generation != gate.generation || !pilot_.Enable(gate, now)) {
        pilot_refusal_ = {command.generation, "Check the rover connection before enabling laptop controls."};
        return;
    }
    pilot_refusal_.reset();
    Log(now, PilotEnabled{.generation = gate.generation, .strength_percent = pilot_.strength_percent()});
}

void Helm::Handle(const ReleasePilot&, Time) { pilot_.Release(); }

void Helm::Handle(const PilotInput& command, Time now) {
    const Axes before = pilot_.session() ? pilot_.session()->axes : Axes{};
    if (pilot_.Input(command) && pilot_.session()->axes != before) {
        const Axes& axes = pilot_.session()->axes;
        Log(now, PilotInputChanged{
                     .generation = command.generation, .forward = axes.forward, .right = axes.right, .up = axes.up});
    }
}

void Helm::Handle(const SetStickStrength& command, Time now) {
    if (pilot_.SetStrength(command.percent)) {
        Log(now, StickStrengthSet{.percent = command.percent});
    }
}

void Helm::Handle(const SetAssist& command, Time now) {
    if (pilot_.SetAssist(command.generation, command.on, PolicyReady(now))) {
        Log(now, AssistSet{.generation = command.generation,
                           .pilot_session = pilot_.session()->id,
                           .enabled = command.on,
                           .heading_limit_percent = pilot_.assist_limit_percent()});
    }
}

void Helm::Handle(const SetAssistLimit& command, Time now) {
    if (pilot_.SetAssistLimit(command.percent)) {
        Log(now, AssistLimitSet{.heading_limit_percent = command.percent});
    }
}

void Helm::Handle(const RequestMotors& command, Time now) {
    const MotorView view = motors_.View(*rover_, now);
    const bool allowed = command.locked ? view.can_lock : view.can_unlock;
    if (command.generation != rover_->generation || !allowed) {
        motor_refusal_ = {command.generation, "Motor request expired or unavailable. Check the current rover status."};
        Log(now, MotorRequestRejected{.locked = command.locked,
                                      .expected_generation = command.generation,
                                      .generation = rover_->generation,
                                      .state = view.label,
                                      .reason = "expired or unavailable"});
        return;
    }
    motor_refusal_.reset();
    motors_.Request(command.locked, now);
    Log(now, MotorRequested{.generation = command.generation, .locked = command.locked});
    if (command.locked) {
        pilot_.Release();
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

    const StickReport sticks = StickReport::FromPayload(mavlink::PayloadOf(frame), now);
    const bool same_generation = sent_ && sent_->generation == steering.generation;
    SentSticks sent{.generation = steering.generation, .last = sticks};
    if (sticks.directional()) {
        sent.last_directional = sticks;
    } else {
        const bool continuous = same_generation && sent_->centered_since && now - sent_->last.at <= kStickFresh;
        sent.last_directional = same_generation ? sent_->last_directional : std::nullopt;
        sent.centered_since = continuous ? sent_->centered_since : now;
    }
    sent_ = sent;
    Log(now,
        StickWritten{.generation = steering.generation,
                     .pilot_session = steering.session,
                     .motion_enabled = steering.motion_enabled,
                     .sequence = sequence,
                     .heading_hold_enabled = steering.assist_limit_percent.has_value(),
                     .heading_limit_percent = steering.assist_limit_percent,
                     .heading_error_deg = steering.error_deg,
                     .command_source = steering.source,
                     .wire_axes = {.x = sticks.axes[0], .y = sticks.axes[1], .z = sticks.axes[2], .r = sticks.axes[3]},
                     .frame = frame});
}

void Helm::SendMotorRequest(Time now) {
    if (!ConnectionIsCurrent()) {
        return;
    }
    const std::optional<bool> locked = motors_.TakeRequest(*rover_, now, OwnSticksAt(now));
    if (!locked) {
        return;
    }
    try {
        connection_->link->Write(mavlink::EncodeMotorLock(connection_->next_sequence, *locked));
    } catch (const std::system_error& error) {
        throw std::system_error(error.code(), "Motor command delivery unconfirmed");
    }
    ++connection_->next_sequence;
    motors_.Written(now);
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
            Log(now, PilotReleased{.generation = logged_.session_generation});
        }
        logged_.session = session_id;
        logged_.session_generation = session ? session->generation : 0;
    }
    const std::uint64_t engagement = session ? session->engagement : 0;
    if (std::exchange(logged_.engagement, engagement) != engagement) {
        Log(now, EngagementChanged{.engagement = engagement, .limit_percent = pilot_.assist_limit_percent()});
    }
    const MotorView motors = motors_.View(*rover_, now);
    if (logged_.motor_label != motors.label || logged_.motor_generation != rover_->generation) {
        logged_.motor_label = motors.label;
        logged_.motor_generation = rover_->generation;
        Log(now, MotorStateChanged{.generation = rover_->generation, .state = motors.label, .detail = motors.note});
    }
}

std::string Helm::AssistStatus(Time now) const {
    const std::optional<Pilot::Session>& session = pilot_.session();
    const bool assist = session && session->assist;
    if (!Online(*rover_, now)) {
        return "Offline";
    }
    if (assist && session->manual) {
        return "Manual";
    }
    if (!proposal_) {
        return "Starting";
    }
    if (assist) {
        return proposal_->engagement == session->engagement ? proposal_->status : "Acquiring";
    }
    if (!proposal_->ready) {
        return proposal_->status;
    }
    return session && session->can_steer() ? "Off" : "Needs pilot";
}

void Helm::PublishState(Time now) {
    const std::optional<Pilot::Session>& session = pilot_.session();
    HelmState state{.at = now, .generation = rover_->generation};
    state.motors = motors_.View(*rover_, now);
    state.light = lights_.View(*rover_, now);
    state.can_enable = GateAt(now).online && !session;
    state.strength_percent = pilot_.strength_percent();
    state.assist_limit_percent = pilot_.assist_limit_percent();
    if (session) {
        state.enabled = true;
        state.can_move = session->unlocked;
        state.axes = session->axes;
        state.assist_on = session->assist;
        state.can_assist = session->can_steer() && PolicyReady(now);
        state.engagement = session->engagement;
    }
    if (proposal_input_.connected()) {
        state.policy = proposal_ ? proposal_->source : "policy";
        state.assist_status = AssistStatus(now);
    }
    if (rover_->connected && sent_ && sent_->generation == rover_->generation) {
        state.sent = sent_->last;
        state.last_directional_sent = sent_->last_directional;
    }
    state.pilot_refusal = pilot_refusal_;
    state.motor_refusal = motor_refusal_;
    state_.Publish(std::move(state));
}

}  // namespace xiaobots::powerray
