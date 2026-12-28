#pragma once

#include <cstdint>
#include <optional>

#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Decides whether an unlock that the rover reports starts a new recording.
///
/// The rover may report the same unlock several times and late. After the operator has
/// stopped a recording, only a new unlock may start the next one.
class RecordingGate {
public:
    /// The operator asked for a lock or an unlock.
    void Request(std::uint64_t generation, Time at, bool locked);
    /// The operator stopped a recording.
    void Stop(Time at);
    /// The rover reported a lock or an unlock. Returns true when a recording should start.
    bool Report(std::uint64_t generation, Time at, bool locked);

private:
    std::uint64_t generation_ = 0;
    bool unlock_used_ = false;
    std::optional<Time> last_operator_action_;
};

}  // namespace xiaobots::powerray
