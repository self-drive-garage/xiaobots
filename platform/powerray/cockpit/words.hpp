#pragma once

#include <optional>
#include <string>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"

// Values as short texts for the operator.

namespace xiaobots::powerray {

/// "02:05"
std::string MinutesAndSeconds(Time duration);

/// For texts such as "0.1 s ago".
double SecondsSince(Time then, Time now);

/// What a stick message asks the rover to do: "Forward 25% + Turn left 50%", or "Neutral".
std::string Describe(const StickReport& sticks);
std::string DescribeMotion(const Motion& motion);
/// The same message in the rover's own axes: "x=0 y=-500 z=250 r=0", or "Neutral".
std::string DescribeRaw(const StickReport& sticks);

/// Whether the rover repeats what we sent. Says nothing unless both are recent.
std::optional<std::string> CompareSticks(const std::optional<StickReport>& sent, const std::optional<StickReport>& echo,
                                         Time now);

}  // namespace xiaobots::powerray
