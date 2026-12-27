#pragma once

#include <cstddef>
#include <string>

namespace xiaobots::powerray {

/// How others can watch, for the operator.
struct LichtblickState {
    std::string address;      // for viewers, or empty if nobody can connect
    std::size_t viewers = 0;  // how many are connected
    std::string error;        // why the live view or the dive's MCAP file does not work, or empty

    bool operator==(const LichtblickState&) const = default;
};

}  // namespace xiaobots::powerray
