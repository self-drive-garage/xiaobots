#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "platform/powerray/cockpit/level.hpp"
#include "platform/powerray/cockpit/view.hpp"

// What the numbers mean for the operator. Nothing here draws anything.

namespace xiaobots::powerray {

/// What the rover's motors do, and who steers. Whether they are on is always what the rover
/// itself reports.
enum class Situation : std::uint8_t {
    kNotConnected,
    kMotorsOff,
    kStarting,
    kDriving,
    kPaused,    // the laptop has the sticks, and centers them
    kMotorsOn,  // but the laptop does not have the sticks
    kEnding,
};
Situation SituationOf(const View& view);
/// The motors are on, or about to start, or nobody knows. So there is something to end.
bool MotorsMayBeOn(const View& view);
/// In one or two words.
std::string_view Name(Situation situation);
Level LevelOf(Situation situation);

struct Alert {
    Level level{};
    std::string text;

    bool operator==(const Alert&) const = default;
};
/// Something that comes and goes, made steady enough for a person to read.
class Steady {
public:
    /// It counts when it has lasted for `before`, and until it has been away for `after`.
    Steady(Time before, Time after) : before_(before), after_(after) {}
    bool Update(bool present, Time now);

private:
    Time before_;
    Time after_;
    std::optional<Time> since_;
    std::optional<Time> counted_;
};

/// What the operator should know now.
class Alerts {
public:
    /// Call it for every frame. The most important alert comes first. `pushed_in_vain` is true
    /// for a moment after a control was touched that could not move the rover.
    std::vector<Alert> Update(const View& view, bool pushed_in_vain);

private:
    // The rover needs a moment to notice that the sticks are back.
    Steady not_heard_{std::chrono::seconds(1), Time::zero()};
    // In waves it rolls to and fro, sometimes several times a second.
    Steady on_its_side_{Time::zero(), std::chrono::seconds(2)};
};

/// One line of the list that a pilot goes through before a dive.
struct Check {
    Level level{};
    std::string name;
    std::string state;
    std::string advice;  // what to do about it, or empty

    bool operator==(const Check&) const = default;
};
std::vector<Check> ChecksBeforeDive(const View& view);

/// Whether the newest picture is from this moment.
bool PictureIsLive(const View& view);

}  // namespace xiaobots::powerray
