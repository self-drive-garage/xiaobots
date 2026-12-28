#pragma once

#include <cstdint>
#include <deque>
#include <optional>

#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Measures how often the rover sends inertial data: by the rover's own clock, by arrival
/// on this computer, and counting only messages with six fresh axes.
class ImuTiming {
public:
    /// Updates the rates and the gap counter in `readout`.
    void Add(Time arrival, std::uint64_t source_us, bool fresh, ImuReadout& readout);

private:
    std::optional<double> MedianPeriod() const;

    struct Arrival {
        Time at;
        bool fresh;
    };
    std::deque<Arrival> arrivals_;
    std::deque<std::uint64_t> source_periods_;
    std::optional<std::uint64_t> last_source_us_;
};

}  // namespace xiaobots::powerray
