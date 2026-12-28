#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "platform/powerray/messages/rover.hpp"

// Messages about steering: what the operator asks, what a policy proposes, and what the
// helm really does.

namespace xiaobots::powerray {

// ---- Estimates and policies -------------------------------------------------------------

/// The rover's heading, worked out by its own board. Nobody has checked yet where its zero
/// points to.
struct HeadingEstimate {
    Time at{};
    bool valid = false;       // yaw and rate can be used
    std::uint64_t epoch = 0;  // changes when older yaw values can no longer be compared
    float yaw_deg = 0.0F;     // from -180 to 180, more is to the right
    float rate_deg_s = 0.0F;
};

/// What a policy would like the rover to do. A policy never talks to the rover: the helm
/// decides whether to follow a proposal.
struct MotionProposal {
    Time at{};                     // time of the measurement it is based on
    std::uint64_t engagement = 0;  // the engagement it answers, 0 if none
    bool ready = false;            // the policy has what it needs and may be engaged
    Motion motion;
    std::optional<float> error_deg;
    std::string source;  // name for the recording, such as "heading_hold"
    std::string status;  // short text for the operator

    bool operator==(const MotionProposal&) const = default;
};

/// The helm ignores a proposal that is older than this. The rover reports its heading five
/// times a second, and one or two reports in a hundred come later than this.
inline constexpr Time kProposalFresh = std::chrono::milliseconds(500);

// ---- Commands from the operator ------------------------------------------------------------

/// Which way the operator is pushing, and how far: from -1 to 1 for each axis. A key pushes all
/// the way, and a controller's stick any part of it.
struct Axes {
    double forward = 0.0;
    double right = 0.0;
    double up = 0.0;

    bool operator==(const Axes&) const = default;
};

// Commands that make the rover do something carry the generation that was on the screen, so
// that a click on an outdated picture does nothing. Stopping always works.

/// Takes the sticks, sets the speed gear and asks the rover to unlock its motors.
struct StartDive {
    std::uint64_t generation = 0;
};
/// Takes the sticks from the handset, and sets the speed gear. Unlike StartDive, it never
/// switches the motors on: the handset may have switched them off a moment ago.
struct TakeOver {
    std::uint64_t generation = 0;
};
/// Centers the sticks, gives them back and asks the rover to lock its motors.
struct EndDive {};
/// Centers the sticks and switches the policy off. The laptop keeps the sticks, so the next
/// touch of a control moves the rover again.
struct StopMoving {};
/// Gives the sticks back to the handset. The motors stay as they are.
struct HandOver {};
/// Sent all the time. If it stops coming, the sticks are centered until it comes again.
struct PilotInput {
    Time at{};  // when the keys and the controller were read
    std::uint64_t generation = 0;
    Axes axes;
    bool all_released = false;
    /// Why the controls do not count at the moment, such as "another window is in front".
    std::string paused;
};
struct SetStickStrength {
    int percent = 0;
};
struct SetSpeedGear {
    SpeedGear gear{};
};
struct SetAssist {
    std::uint64_t generation = 0;
    bool on = false;
};
struct SetAssistLimit {
    int percent = 0;
};
struct RequestLight {
    std::uint64_t generation = 0;
    bool on = false;
};

using HelmCommand = std::variant<StartDive, TakeOver, EndDive, StopMoving, HandOver, PilotInput, SetStickStrength,
                                 SetSpeedGear, SetAssist, SetAssistLimit, RequestLight>;

// ---- The helm --------------------------------------------------------------------------------

inline constexpr std::array kStickStrengths = {25, 50, 75, 100};
inline constexpr int kUsualStrength = 75;
inline constexpr std::array kAssistLimits = {15, 25, 50, 75};

/// What the rover was asked to do with its motors and has not done yet.
enum class MotorRequest : std::uint8_t { kNone, kUnlock, kLock };

/// The speed gear that the operator wants. The rover's own report is in RoverState.
struct GearView {
    SpeedGear chosen = SpeedGear::kMedium;
    bool waiting = false;  // it was sent, and the rover does not report it yet
    bool ignored = false;  // it was sent several times, and the rover still reports another one

    bool operator==(const GearView&) const = default;
};

struct LightView {
    bool on = false;
    bool available = false;
    std::string status;

    bool operator==(const LightView&) const = default;
};

/// What the laptop does with the rover. Whether the motors are unlocked is in RoverState:
/// only the rover knows that.
struct HelmState {
    Time at{};
    std::uint64_t generation = 0;

    bool can_start = false;  // the rover is there, and the laptop does not have the sticks
    /// The laptop has the sticks. It sends them all the time, centered or not.
    bool steering = false;
    /// The motors are on too, so that the controls move the rover.
    bool can_move = false;
    std::string paused;  // why the controls do not count at the moment, or empty
    MotorRequest motor_request = MotorRequest::kNone;
    /// The rover is silent. When it was last heard, its motors were on or about to start.
    bool motors_may_be_on = false;
    /// Why the last start or lock did not work, or why the laptop lost the sticks. In words
    /// for the operator, and empty when all is well.
    std::string problem;

    Axes axes;
    int strength_percent = kUsualStrength;
    GearView gear;
    LightView light;

    // The policy. `engagement` is not 0 exactly while the helm wants proposals; it changes
    // every time the operator hands over, so that a policy starts afresh.
    std::string policy;  // its name, or empty when this mode has none
    bool assist_on = false;
    bool can_assist = false;
    int assist_limit_percent = 50;
    std::uint64_t engagement = 0;
    std::string assist_status;

    std::optional<StickReport> sent;
};

}  // namespace xiaobots::powerray
