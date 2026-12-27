#include "platform/powerray/replay/recorded_helm.hpp"

#include <cstdint>
#include <string>
#include <utility>

#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {

RecordedHelm::RecordedHelm(runtime::Setup& setup)
    : state_output_(setup.ports, "state"),
      events_output_(setup.ports, "events"),
      folder_(system::UserPath(setup.settings.Require<std::string>("recording"))) {}

void RecordedHelm::Start(Time) {
    dive_.emplace(folder_);
    events_.emplace(dive_->FileFor("control_events"));
    next_ = events_->Next();
    state_.motors.label = "Recorded";
}

std::optional<Time> RecordedHelm::NextWake() const {
    return next_ ? std::optional(dive_->ReplayTime(next_->at("host_us"))) : std::nullopt;
}

void RecordedHelm::Step(Time now) {
    while (const auto due = NextWake()) {
        if (*due > now) {
            break;
        }
        Apply(*next_, *due);
        if (auto event = EventFromJson(*next_)) {
            event->at = *due;
            events_output_.Publish(*std::move(event));
        }
        next_ = events_->Next();
    }
    state_.at = now;
    state_output_.Publish(state_);
}

void RecordedHelm::Apply(const nlohmann::json& event, Time at) {
    const std::string name = event.at("event");
    if (name == "motor_state") {
        state_.motors.label = event.at("state");
        const std::string note = event.at("detail");
        state_.motors.note = note.ends_with("s ago.") ? "" : note;  // An age was true only at that moment.
    } else if (name == "pilot_enabled") {
        state_.enabled = true;
        state_.strength_percent = event.at("strength_percent");
    } else if (name == "pilot_released") {
        state_.enabled = false;
        state_.can_move = false;
        state_.axes = {};
        state_.assist_on = false;
    } else if (name == "pilot_input") {
        state_.axes = {.forward = event.at("forward"), .right = event.at("right"), .up = event.at("up")};
    } else if (name == "stick_strength") {
        state_.strength_percent = event.at("percent");
    } else if (name == "heading_hold") {
        state_.assist_on = event.at("enabled");
        state_.assist_limit_percent = event.at("heading_limit_percent");
    } else if (name == "heading_hold_limit") {
        state_.assist_limit_percent = event.at("heading_limit_percent");
    } else if (name == "policy_engagement") {
        state_.engagement = event.at("engagement");
        state_.assist_limit_percent = event.at("limit_percent");
    } else if (name == "light_written") {
        state_.light.on = event.at("on");
    } else if (name == "stick_written") {
        const nlohmann::json& axes = event.at("wire_axes");
        const auto axis = [&](const char* key) { return axes.at(key).get<std::int16_t>(); };
        state_.can_move = event.at("motion_enabled");
        state_.sent = StickReport{.at = at, .axes = {axis("x"), axis("y"), axis("z"), axis("r")}};
        if (state_.sent->directional()) {
            state_.last_directional_sent = state_.sent;
        }
    }
}

}  // namespace xiaobots::powerray
