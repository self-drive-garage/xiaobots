#pragma once

#include <cstdint>

namespace xiaobots::powerray {

/// How something stands, from the least to the most urgent. Each level has its own color, and
/// never a color alone: a symbol and a text say the same.
enum class Level : std::uint8_t {
    kNeutral,
    kGood,
    kCaution,  // the operator should know it
    kDanger,   // the operator has to act
};

}  // namespace xiaobots::powerray
