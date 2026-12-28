#pragma once

#include <atomic>
#include <chrono>

namespace xiaobots::runtime {

/// Time since the app started. Messages, timeouts and recorded files all use it.
using Time = std::chrono::microseconds;

/// Calendar time. Only for file names and log rows, never for control.
using UtcTime = std::chrono::sys_time<std::chrono::microseconds>;

class Clock {
public:
    virtual ~Clock() = default;
    virtual Time Now() const = 0;
    virtual UtcTime Utc() const = 0;

    /// The calendar time when Now() was `time`.
    UtcTime UtcAt(Time time) const { return Utc() - (Now() - time); }
};

/// The real clock. It never jumps, even if the computer's calendar time is changed.
class SteadyClock final : public Clock {
public:
    Time Now() const override { return std::chrono::duration_cast<Time>(std::chrono::steady_clock::now() - start_); }

    UtcTime Utc() const override {
        return std::chrono::time_point_cast<std::chrono::microseconds>(std::chrono::system_clock::now());
    }

    /// The moment on the operating system's clock when Now() reaches `time`.
    std::chrono::steady_clock::time_point ToSystem(Time time) const { return start_ + time; }

private:
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

/// A clock that moves only when it is told to. Replay and tests use it, so a run gives
/// the same result every time and a 12 second timeout takes no time to test.
class ManualClock final : public Clock {
public:
    explicit ManualClock(Time start = Time::zero(), UtcTime utc_at_zero = {})
        : now_(start.count()), utc_at_zero_(utc_at_zero) {}

    Time Now() const override { return Time(now_.load()); }
    UtcTime Utc() const override { return utc_at_zero_ + Now(); }

    /// Moves forward to `time`. A time in the past changes nothing.
    void AdvanceTo(Time time) {
        if (time > Now()) {
            now_.store(time.count());
        }
    }

    void Advance(Time step) { AdvanceTo(Now() + step); }

private:
    std::atomic<Time::rep> now_;
    UtcTime utc_at_zero_;
};

}  // namespace xiaobots::runtime
