#include "platform/powerray/replay/recorded_helm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>

#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

template <class... Functions>
struct Overloaded : Functions... {
    using Functions::operator()...;
};

/// The helm does not wait longer than this for the motors. Older apps did not write down that
/// they had stopped waiting.
constexpr Time kLongestWait = std::chrono::seconds(3);

std::int16_t Stick(int value) { return static_cast<std::int16_t>(value); }

}  // namespace

RecordedHelm::RecordedHelm(runtime::Setup& setup)
    : state_output_(setup.ports, "state"),
      events_output_(setup.ports, "events"),
      folder_(system::UserPath(setup.settings.Require<std::string>("recording"))) {}

void RecordedHelm::Start(Time) {
    dive_.emplace(folder_);
    events_.emplace(dive_->FileFor("control_events"));
    next_ = events_->Next();
}

std::optional<Time> RecordedHelm::NextEvent() const {
    return next_ ? std::optional(dive_->ReplayTime(next_->at("host_us"))) : std::nullopt;
}

std::optional<Time> RecordedHelm::NextWake() const {
    const std::optional<Time> event = NextEvent();
    if (state_.motor_request == MotorRequest::kNone) {
        return event;
    }
    const Time given_up = asked_motors_ + kLongestWait;
    return event ? std::min(*event, given_up) : given_up;
}

void RecordedHelm::Step(Time now) {
    if (now >= asked_motors_ + kLongestWait) {
        state_.motor_request = MotorRequest::kNone;
    }
    while (const auto due = NextEvent()) {
        if (*due > now) {
            break;
        }
        if (auto event = EventFromJson(*next_)) {
            event->at = *due;
            Apply(*event);
            events_output_.Publish(*std::move(event));
        }
        next_ = events_->Next();
    }
    state_.at = now;
    state_output_.Publish(state_);
}

void RecordedHelm::Apply(const Event& event) {
    HelmState& state = state_;
    const auto let_go = [&state] {
        state.can_move = false;
        state.axes = {};
        state.assist_on = false;
    };
    std::visit(Overloaded{
                   [&](const PilotEnabled& enabled) {
                       state.steering = true;
                       state.paused.clear();
                       state.problem.clear();
                       state.strength_percent = enabled.strength_percent;
                   },
                   [&](const PilotReleased&) {
                       state.steering = false;
                       state.paused.clear();
                       let_go();
                   },
                   [&](const PilotPaused& paused) {
                       state.paused = paused.reason;
                       let_go();
                   },
                   [&](const PilotResumed&) { state.paused.clear(); },
                   [&](const PilotInputChanged& input) {
                       state.axes = {.forward = input.forward, .right = input.right, .up = input.up};
                   },
                   [&](const StickStrengthSet& set) { state.strength_percent = set.percent; },
                   [&](const SpeedGearSet& set) {
                       state.gear.chosen = SpeedGearFromName(set.gear).value_or(state.gear.chosen);
                   },
                   [&](const SpeedGearWritten& written) {
                       state.gear.chosen = SpeedGearFromName(written.gear).value_or(state.gear.chosen);
                   },
                   [&](const MotorRequested& requested) {
                       state.motor_request = requested.locked ? MotorRequest::kLock : MotorRequest::kUnlock;
                       state.problem.clear();
                       asked_motors_ = event.at;
                   },
                   [&](const MotorRequestRejected& rejected) { state.problem = rejected.reason; },
                   [&](const MotorRequestFailed& failed) {
                       state.motor_request = MotorRequest::kNone;
                       state.problem = failed.reason;
                   },
                   [&](const BoardMotorStatus& status) {
                       if (state.motor_request == (status.locked ? MotorRequest::kLock : MotorRequest::kUnlock)) {
                           state.motor_request = MotorRequest::kNone;
                       }
                   },
                   [&](const AssistSet& set) {
                       state.assist_on = set.enabled;
                       state.assist_limit_percent = set.heading_limit_percent;
                   },
                   [&](const AssistLimitSet& set) { state.assist_limit_percent = set.heading_limit_percent; },
                   [&](const EngagementChanged& changed) {
                       state.engagement = changed.engagement;
                       state.assist_limit_percent = changed.limit_percent;
                   },
                   [&](const LightWritten& written) { state.light.on = written.on; },
                   [&](const StickWritten& written) {
                       const auto& axes = written.wire_axes;
                       const Motion motion{.forward = Stick(axes.z), .right = Stick(axes.y), .up = Stick(axes.x)};
                       state.sent = {.at = event.at, .motion = motion};
                       // The first app did not write down whether motion was enabled.
                       state.can_move = written.motion_enabled || motion != Motion{};
                       state.steering |= state.can_move;  // The recording may begin after "pilot_enabled".
                   },
                   [](const auto&) {},
               },
               event.what);
}

}  // namespace xiaobots::powerray
