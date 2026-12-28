#include "platform/powerray/control/pilot.hpp"

#include <algorithm>
#include <chrono>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kInputTimeout = 300ms;

}  // namespace

void Pilot::Refresh(const Gate& gate, Time now) {
    if (!session_) {
        return;
    }
    if (!gate.online || gate.generation != session_->generation) {
        End(kConnectionLost);
    } else if (session_->unlocked && gate.unlocked == false) {
        End(kRoverLocked);
    } else if (!session_->unlocked && gate.unlocked != true && !gate.unlocking) {
        End(kNotUnlocked);
    } else {
        if (gate.unlocked == true && !session_->unlocked) {
            StopMoving();
            session_->unlocked = true;
        }
        if (now - session_->last_input >= kInputTimeout) {
            Pause("no input from the window");
        }
    }
}

bool Pilot::Start(const Gate& gate, Time now) {
    if (!gate.online || session_) {
        return false;
    }
    session_ = {.id = ++last_session_, .generation = gate.generation, .last_input = now};
    return true;
}

void Pilot::End(std::string_view reason) {
    if (session_) {
        session_.reset();
        end_reason_ = reason;
    }
}

void Pilot::StopMoving() {
    if (session_) {
        session_->must_let_go = true;
        session_->axes = {};
        session_->assist = false;
        session_->engagement = 0;
    }
}

void Pilot::Pause(const std::string& reason) {
    session_->paused = reason;
    StopMoving();
}

void Pilot::Input(const PilotInput& input, Time now) {
    if (!session_ || session_->generation != input.generation || now - input.at >= kInputTimeout) {
        return;
    }
    Session& session = *session_;
    session.last_input = std::max(session.last_input, input.at);
    if (!input.paused.empty()) {
        Pause(input.paused);
        return;
    }
    session.paused.clear();
    // Two opposite keys cancel each other, but the operator is still at the controls.
    session.manual = !input.all_released || input.axes != Axes{};
    if (session.manual) {
        session.engagement = 0;
    } else if (session.unlocked) {
        session.must_let_go = false;
    }
    if (!session.manual && session.assist && session.engagement == 0) {
        Engage();
    }
    session.axes = session.can_steer() ? Axes{.forward = std::clamp(input.axes.forward, -1.0, 1.0),
                                              .right = std::clamp(input.axes.right, -1.0, 1.0),
                                              .up = std::clamp(input.axes.up, -1.0, 1.0)}
                                       : Axes{};
}

bool Pilot::SetStrength(int percent) {
    if (percent == strength_percent_ || !std::ranges::contains(kStickStrengths, percent)) {
        return false;
    }
    strength_percent_ = percent;
    return true;
}

bool Pilot::SetAssist(std::uint64_t generation, bool on, bool policy_ready) {
    if (!session_ || session_->generation != generation || (on && (!session_->can_steer() || !policy_ready))) {
        return false;
    }
    session_->assist = on;
    session_->engagement = 0;
    if (on && !session_->manual) {
        Engage();
    }
    return true;
}

bool Pilot::SetAssistLimit(int percent) {
    const bool in_use = session_ && session_->assist;
    if (in_use || percent == assist_limit_percent_ || !std::ranges::contains(kAssistLimits, percent)) {
        return false;
    }
    assist_limit_percent_ = percent;
    return true;
}

}  // namespace xiaobots::powerray
