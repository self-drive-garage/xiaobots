#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace xiaobots::powerray {

/// The camera's own time stamps count 90,000 ticks per second and start again at this value,
/// about once a day. How they relate to this computer's clock is not known.
inline constexpr std::uint64_t kMediaClockRange = std::uint64_t{1} << 33U;

/// The time at which the picture in a VideoUnit is to be shown, or nullopt if the unit does
/// not contain a valid one.
std::optional<std::uint64_t> PresentationTime(std::span<const std::uint8_t> unit);

}  // namespace xiaobots::powerray
