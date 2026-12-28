#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "platform/powerray/messages/control.hpp"

namespace xiaobots::powerray {

/// Whether the laptop has the sticks, and what the controls ask for.
///
/// The operator starts a session and ends it. If the controls stop counting for a moment, for
/// example because another window is in front, the session goes on with centered sticks, and
/// the next touch moves the rover again. It ends by itself only when the rover locks its
/// motors or goes quiet.
class Pilot {
public:
    /// What the rover allows right now.
    struct Gate {
        bool online = false;
        std::optional<bool> unlocked;  // what the rover reports
        bool unlocking = false;        // it was asked to, and has not answered yet
        std::uint64_t generation = 0;
    };

    struct Session {
        std::uint64_t id = 0;
        std::uint64_t generation = 0;
        Time last_input{};
        bool unlocked = false;    // the motors have been on during this session
        std::string paused;       // why the controls do not count, or empty
        bool must_let_go = true;  // ignore what was already held when it did not count
        Axes axes;
        bool manual = false;  // the operator touches the controls
        bool assist = false;
        std::uint64_t engagement = 0;  // not 0 while the policy steers

        bool can_steer() const { return unlocked && paused.empty() && !must_let_go; }
    };

    explicit Pilot(int strength_percent) : strength_percent_(strength_percent) {}

    /// Pauses or ends the session if that has to happen. Call this before anything else.
    void Refresh(const Gate& gate, Time now);

    bool Start(const Gate& gate, Time now);
    void End(std::string_view reason);
    /// Centers the sticks and switches the policy off, until a control is touched again.
    void StopMoving();
    /// Input that is too old, or that belongs to no running session, changes nothing.
    void Input(const PilotInput& input, Time now);
    /// These return false when the change is not possible right now.
    bool SetStrength(int percent);
    bool SetAssist(std::uint64_t generation, bool on, bool policy_ready);
    bool SetAssistLimit(int percent);

    const std::optional<Session>& session() const { return session_; }
    /// Why the last session ended.
    const std::string& end_reason() const { return end_reason_; }
    int strength_percent() const { return strength_percent_; }
    int assist_limit_percent() const { return assist_limit_percent_; }

private:
    void Pause(const std::string& reason);
    void Engage() { session_->engagement = ++last_engagement_; }

    std::optional<Session> session_;
    std::string end_reason_;
    int strength_percent_;
    int assist_limit_percent_ = 50;
    std::uint64_t last_session_ = 0;
    std::uint64_t last_engagement_ = 0;
};

// Why a session ended, as in recordings.
inline constexpr std::string_view kDiveEnded = "dive_ended";
inline constexpr std::string_view kHandedOver = "handed_over";
inline constexpr std::string_view kNotUnlocked = "not_unlocked";
inline constexpr std::string_view kRoverLocked = "rover_locked";
inline constexpr std::string_view kConnectionLost = "connection_lost";
inline constexpr std::string_view kAppClosed = "app_closed";

}  // namespace xiaobots::powerray
