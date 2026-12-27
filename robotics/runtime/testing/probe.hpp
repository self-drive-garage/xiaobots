#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "robotics/runtime/component.hpp"

namespace xiaobots::runtime::testing {

/// Collects everything that one output of a graph publishes, and when it arrived.
///
///     std::vector<Seen<HeadingEstimate>> headings;
///     registry.Add("HeadingProbe", [&](Setup& setup) {
///         return std::make_unique<Probe<HeadingEstimate>>(setup, headings);
///     });
///
/// In the DAG file its input is called "in".
template <class T>
struct Seen {
    Time at{};
    MessagePtr<T> message;
};

template <class T>
class Probe final : public Component {
public:
    Probe(Setup& setup, std::vector<Seen<T>>& seen) : in_(setup.ports, "in", kCapacity), seen_(seen) {}

    void Step(Time now) override {
        while (auto message = in_.Pop()) {
            seen_.push_back({now, std::move(message)});
        }
    }
    void Stop(Time now) override { Step(now); }

private:
    static constexpr std::size_t kCapacity = 100'000;
    Queue<T> in_;
    std::vector<Seen<T>>& seen_;
};

}  // namespace xiaobots::runtime::testing
