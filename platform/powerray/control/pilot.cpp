#include "platform/powerray/control/pilot.hpp"

#include <algorithm>
#include <chrono>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr Time kInputTimeout = 300ms;

}  // namespace

std::optional<std::uint64_t> Pilot::LiveSession(std::uint64_t generation, Time now) const {
    const bool live = session_ && session_->generation == generation && now - session_->renewed < kInputTimeout;
    return live ? std::optional(session_->id) : std::nullopt;
}

void Pilot::Refresh(const Gate& gate, Time now) {
    if (!session_) {
        return;
    }
    const bool stopped = session_->unlocked && (!gate.unlocked || gate.stop_events != session_->stop_events);
    if (!gate.online || !LiveSession(gate.generation, now) || stopped) {
        session_.reset();
    } else if (gate.unlocked && !session_->unlocked) {
        session_->unlocked = true;
        session_->must_let_go = true;
        session_->stop_events = gate.stop_events;
    }
}

bool Pilot::Enable(const Gate& gate, Time now) {
    if (!gate.online || session_) {
        return false;
    }
    session_ = {.id = ++last_session_,
                .generation = gate.generation,
                .renewed = now,
                .unlocked = gate.unlocked,
                .must_let_go = !gate.unlocked,
                .stop_events = gate.stop_events};
    return true;
}

bool Pilot::Input(const PilotInput& input) {
    if (!session_ || session_->generation != input.generation) {
        return false;
    }
    Session& session = *session_;
    session.renewed = std::max(session.renewed, input.at);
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
    session.axes = session.can_steer() ? Axes{.forward = std::clamp(input.axes.forward, -1, 1),
                                              .right = std::clamp(input.axes.right, -1, 1),
                                              .up = std::clamp(input.axes.up, -1, 1)}
                                       : Axes{};
    return true;
}

bool Pilot::SetStrength(int percent) {
    const bool moving = session_ && session_->axes != Axes{};
    if (moving || !std::ranges::contains(kStickStrengths, percent)) {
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
    const bool in_use = session_ && (session_->assist || (session_->unlocked && session_->manual));
    if (in_use || !std::ranges::contains(kAssistLimits, percent)) {
        return false;
    }
    assist_limit_percent_ = percent;
    return true;
}

}  // namespace xiaobots::powerray
