#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// Knows whether the motors may be used, and handles requests to lock and unlock them.
///
/// Sending an unlock proves nothing. Steering needs one of two things that happen after it:
///  - the rover reports "ARM BOOT", or
///  - the rover keeps echoing our own centered sticks for two seconds. Some firmware never
///    reports an unlock, and the community ROS 2 driver relies on the same echoes.
/// Any report that ends steering, such as "OUT OF WATER", cancels both.
class MotorLock {
public:
    /// What the laptop did itself, as proof that echoes answer our own messages.
    struct OwnSticks {
        struct Span {
            Time first{};
            Time last{};
        };
        std::optional<std::uint64_t> session;  // the pilot session, while it is alive
        std::optional<Span> centered;          // centered sticks were sent without a break
    };

    /// Call this before anything else whenever time has passed.
    void Update(const RoverState& rover, Time now, const OwnSticks& own);
    MotorView View(const RoverState& rover, Time now) const;

    /// Only when the view allows it. A lock may replace an unlock that is still waiting.
    void Request(bool locked, Time now);
    /// The request that has to be sent now, if any. Every request is handed out once. It is
    /// never sent again, not even when sending it failed.
    std::optional<bool> TakeRequest(const RoverState& rover, Time now, const OwnSticks& own);
    /// The request was sent completely.
    void Written(Time now);

private:
    struct PendingRequest {
        bool locked = false;
        Time queued{};
        std::optional<Time> sent;
    };

    // How far the echoes have proved an unlock.
    struct NoProof {};
    struct Waiting {
        std::optional<std::uint64_t> session;
    };
    struct Proved {
        std::uint64_t session = 0;
    };
    struct SentCommand {
        bool locked = false;
        Time at{};
        std::uint64_t stop_events = 0;  // counted before it was sent
        std::optional<Time> written;
        std::variant<NoProof, Waiting, Proved> echoes;
    };

    struct Rejected {
        std::string reason;
    };
    struct Interrupted {};
    struct TimedOut {
        bool locked = false;
        bool sent = false;
    };
    struct Notice {
        Time at{};
        std::variant<Rejected, Interrupted, TimedOut> what;
    };

    void UpdateEchoes(const RoverState& rover, Time now, const OwnSticks& own);
    void UpdateRequest(const RoverState& rover, Time now);
    void EndRequest(Time now, decltype(Notice::what) why);
    bool ProvedByEchoes() const;
    std::optional<bool> ReportedLock(const RoverState& rover, bool online) const;
    void Describe(const RoverState& rover, Time now, bool online, MotorView& view) const;

    std::uint64_t generation_ = 0;
    std::optional<PendingRequest> request_;
    std::optional<SentCommand> sent_;
    std::optional<Notice> notice_;
};

}  // namespace xiaobots::powerray
