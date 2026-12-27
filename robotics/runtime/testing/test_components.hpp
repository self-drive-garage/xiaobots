#pragma once

#include <chrono>
#include <optional>

#include "robotics/runtime/component.hpp"

// Tiny components for the runtime's own tests.

namespace xiaobots::runtime::testing {

/// Publishes 1, 2, 3 ... one per period, `count` times.
class Counter final : public Component {
public:
    explicit Counter(Setup& setup)
        : out_(setup.ports, "out"),
          period_(setup.settings.Get<int>("period_ms", 10)),
          count_(setup.settings.Get<int>("count", 3)) {}

    void Step(Time now) override {
        while (sent_ < count_ && now >= next_) {
            out_.Publish(++sent_);
            next_ += period_;
        }
    }

    std::optional<Time> NextWake() const override { return sent_ < count_ ? std::optional(next_) : std::nullopt; }

private:
    Output<int> out_;
    std::chrono::milliseconds period_;
    int count_;
    int sent_ = 0;
    Time next_{0};
};

/// Publishes the double of every number.
class Doubler final : public Component {
public:
    explicit Doubler(Setup& setup) : in_(setup.ports, "in", 100), out_(setup.ports, "out") {}

    void Step(Time) override {
        while (const MessagePtr<int> number = in_.Pop()) {
            out_.Publish(2 * *number);
        }
    }

    void Stop(Time now) override { Step(now); }

private:
    Queue<int> in_;
    Output<int> out_;
};

}  // namespace xiaobots::runtime::testing
