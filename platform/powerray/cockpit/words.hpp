#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "platform/powerray/messages/rover.hpp"

// Values as short texts for the operator.

namespace xiaobots::powerray {

/// "02:05"
std::string MinutesAndSeconds(Time duration);

struct PolicyText {
    std::string name;
    std::string explanation;
};
/// How the window speaks of the policy with this name in recordings.
PolicyText DescribePolicy(const std::string& policy);

/// For texts such as "0.1 s ago".
double SecondsSince(Time then, Time now);

/// What a stick message asks the rover to do: "Forward 25% + Left 50%", or "Centered".
std::string Describe(const Motion& motion);

float Degrees(float radians);
/// "12° right" for a rover that lies on its right side a little, or "0°".
std::string DescribeRoll(const Attitude& attitude);
/// "30° down" for a rover that looks at the ground, or "0°".
std::string DescribePitch(const Attitude& attitude);

/// How long the app can record until the disk is full: "about 62 hours".
std::string RoomFor(std::uint64_t free_bytes);
/// Less than this is worth a warning.
bool LowSpace(std::uint64_t free_bytes);

/// A report's value, unless it is so old that showing it would be wrong.
template <class T>
std::optional<T> Current(const std::optional<Report<T>>& report, Time now) {
    constexpr Time kLongest = std::chrono::seconds(3);  // the slowest reports come once a second
    return report && now - report->at < kLongest ? std::optional(report->value) : std::nullopt;
}

}  // namespace xiaobots::powerray
