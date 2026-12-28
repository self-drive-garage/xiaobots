#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Handles requests to lock and unlock the rover's motors.
///
/// Sending a request proves nothing. The rover says five times a second whether its motors
/// are unlocked, so a request has worked when that report says so.
///
/// An unlock without an answer may still be on its way. A lock is sent after it, so that the
/// motors cannot start when nobody expects it any more.
class MotorLock {
public:
    /// A request that did not work.
    struct Failure {
        bool locked = false;  // what was asked for
        std::string reason;   // in words for the operator
    };

    /// A lock may replace an unlock that is still waiting.
    void Request(bool locked, std::uint64_t generation, Time now) {
        waiting_ = {.locked = locked, .generation = generation, .queued = now, .sent = std::nullopt};
    }
    /// A lock that the rover has not confirmed yet is sent again over a new connection. An unlock
    /// is not: the motors must never start by surprise.
    void Reconnected(Time now) {
        if (waiting_ && waiting_->locked) {
            Request(true, waiting_->generation, now);
        }
    }
    /// Compares the request with the rover's reports. Returns a failure once.
    std::optional<Failure> Update(const RoverState& rover, Time now);
    /// The request that has to be sent now, if any. Each one is handed out only once.
    std::optional<bool> TakeRequest(Time now);

    MotorRequest pending() const;
    /// The rover said last that its motors are on, or an unlock was sent that it has not answered.
    bool may_be_on() const { return may_be_on_; }

private:
    struct Waiting {
        bool locked = false;
        std::uint64_t generation = 0;
        Time queued{};
        std::optional<Time> sent;
    };

    /// The rover said no to this unlock.
    static bool Refused(const Waiting& waiting, const RoverState& rover);
    /// Why waiting any longer makes no sense, or empty.
    static std::string WhyNot(const Waiting& waiting, const RoverState& rover, Time now);

    std::optional<Waiting> waiting_;
    std::optional<Time> last_report_;
    bool may_be_on_ = false;
};

}  // namespace xiaobots::powerray
