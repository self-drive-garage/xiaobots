#pragma once

#include <cstdint>
#include <optional>

#include "platform/powerray/messages/control.hpp"

namespace xiaobots::powerray {

/// Who may steer from the laptop, and what the controls ask for.
///
/// Piloting is a session that the operator starts. It ends by itself when the operator's
/// input stops coming, when the rover goes quiet, or when the rover reports a stop.
class Pilot {
public:
    /// What the rover allows right now.
    struct Gate {
        bool online = false;
        bool unlocked = false;
        std::uint64_t generation = 0;
        std::uint64_t stop_events = 0;
    };

    struct Session {
        std::uint64_t id = 0;
        std::uint64_t generation = 0;
        Time renewed{};            // the newest input from the operator
        bool unlocked = false;     // the motors were usable during this session
        bool must_let_go = false;  // ignore keys that were already held at the unlock
        std::uint64_t stop_events = 0;
        Axes axes;
        bool manual = false;  // the operator touches the controls
        bool assist = false;
        std::uint64_t engagement = 0;  // not 0 while the policy steers

        bool can_steer() const { return unlocked && !must_let_go; }
    };

    /// Ends the session if it has to end. Call this before anything else.
    void Refresh(const Gate& gate, Time now);

    bool Enable(const Gate& gate, Time now);
    void Release() { session_.reset(); }
    /// False when the input belongs to no running session.
    bool Input(const PilotInput& input);
    /// These return false when the change is not possible right now.
    bool SetStrength(int percent);
    bool SetAssist(std::uint64_t generation, bool on, bool policy_ready);
    bool SetAssistLimit(int percent);

    const std::optional<Session>& session() const { return session_; }
    int strength_percent() const { return strength_percent_; }
    int assist_limit_percent() const { return assist_limit_percent_; }

    /// The session, while the operator's input is fresh.
    std::optional<std::uint64_t> LiveSession(std::uint64_t generation, Time now) const;

private:
    void Engage() { session_->engagement = ++last_engagement_; }

    std::optional<Session> session_;
    int strength_percent_ = kStickStrengths.front();
    int assist_limit_percent_ = 50;
    std::uint64_t last_session_ = 0;
    std::uint64_t last_engagement_ = 0;
};

}  // namespace xiaobots::powerray
