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

/// Short-term heading from the gyro. It has no absolute reference and drifts slowly.
struct HeadingEstimate {
    Time at{};
    bool calibrated = false;  // the gyro's resting error is known
    bool valid = false;       // yaw and rate can be used
    std::uint64_t epoch = 0;  // changes when older yaw values can no longer be compared
    float yaw_deg = 0.0F;     // positive is to the right
    float rate_deg_s = 0.0F;
};

/// A motion command in thousandths of full stick travel. Positive is forward, turning
/// right and rising.
struct Motion {
    std::int16_t forward = 0;
    std::int16_t right = 0;
    std::int16_t up = 0;

    bool operator==(const Motion&) const = default;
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

/// The helm ignores a proposal that is older than this.
inline constexpr Time kProposalFresh = std::chrono::milliseconds(350);

// ---- Commands from the operator ------------------------------------------------------------

/// Which way the operator is pushing: -1, 0 or 1 for each axis.
struct Axes {
    int forward = 0;
    int right = 0;
    int up = 0;

    bool operator==(const Axes&) const = default;
};

// Commands carry the generation that was on the screen, so that a click on an outdated
// picture does nothing.
struct EnablePilot {
    std::uint64_t generation = 0;
};
struct ReleasePilot {};
/// Sent all the time while piloting. If it stops coming, the rover stops.
struct PilotInput {
    Time at{};  // when the keys were read
    std::uint64_t generation = 0;
    Axes axes;
    bool all_released = false;
};
struct SetStickStrength {
    int percent = 0;
};
struct SetAssist {
    std::uint64_t generation = 0;
    bool on = false;
};
struct SetAssistLimit {
    int percent = 0;
};
struct RequestMotors {
    std::uint64_t generation = 0;
    bool locked = true;
};
struct RequestLight {
    std::uint64_t generation = 0;
    bool on = false;
};

using HelmCommand = std::variant<EnablePilot, ReleasePilot, PilotInput, SetStickStrength, SetAssist, SetAssistLimit,
                                 RequestMotors, RequestLight>;

// ---- The helm --------------------------------------------------------------------------------

inline constexpr std::array kStickStrengths = {25, 50, 75};
inline constexpr std::array kAssistLimits = {15, 25, 50, 75};

struct MotorView {
    std::string label = "Offline";
    std::string note;
    std::string waiting_hint;
    bool motion_permitted = false;
    bool pending = false;
    std::optional<bool> locked;
    std::optional<Report<bool>> in_water;
    bool can_lock = false;
    bool can_unlock = false;

    bool operator==(const MotorView&) const = default;
};

struct LightView {
    bool on = false;
    bool available = false;
    std::string status;

    bool operator==(const LightView&) const = default;
};

/// A refused command, for the operator.
struct HelmRefusal {
    std::uint64_t generation = 0;
    std::string text;
};

struct HelmState {
    Time at{};
    std::uint64_t generation = 0;
    MotorView motors;
    LightView light;

    // The laptop pilot.
    bool can_enable = false;
    bool enabled = false;
    bool can_move = false;
    Axes axes;
    int strength_percent = kStickStrengths.front();

    // The policy. `engagement` is not 0 exactly while the helm wants proposals; it changes
    // every time the operator hands over, so that a policy starts afresh.
    std::string policy;  // its name, or empty when this mode has none
    bool assist_on = false;
    bool can_assist = false;
    int assist_limit_percent = 50;
    std::uint64_t engagement = 0;
    std::string assist_status;

    std::optional<StickReport> sent;
    std::optional<StickReport> last_directional_sent;

    std::optional<HelmRefusal> pilot_refusal;
    std::optional<HelmRefusal> motor_refusal;
};

}  // namespace xiaobots::powerray
