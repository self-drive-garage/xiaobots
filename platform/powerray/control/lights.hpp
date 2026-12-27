#pragma once

#include <cstdint>
#include <optional>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// The front lights. They work without piloting and with locked motors.
class Lights {
public:
    void Request(bool on, std::uint64_t generation, Time now) { requested_ = {on, generation, now}; }

    /// The request that has to be sent now, if any. It is handed out only once, so a failed
    /// or late request can never switch the lights by surprise.
    std::optional<bool> TakeRequest(const RoverState& rover, Time now);
    /// The request was sent completely.
    void Written(bool on, std::uint64_t generation, Time now) { written_ = {on, generation, now}; }

    LightView View(const RoverState& rover, Time now) const;

private:
    struct Change {
        bool on = false;
        std::uint64_t generation = 0;
        Time at{};
    };
    std::optional<Change> requested_;
    std::optional<Change> written_;
};

}  // namespace xiaobots::powerray
