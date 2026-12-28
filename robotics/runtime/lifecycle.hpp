#pragma once

#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/graph.hpp"

namespace xiaobots::runtime {

/// Starts, steps and stops the components of a graph. Both ways of running a graph use it,
/// so an error is always handled in the same way: the first one is kept, the run ends, and
/// every component that was started is still made safe and stopped.
class Lifecycle {
public:
    using Nodes = std::vector<Graph::Node*>;

    Lifecycle(Graph& graph, const Clock& clock, std::stop_source stop);

    /// Starts every component in DAG order. If one fails, the rest is not started.
    void Start();
    /// The components that were started, in DAG order.
    const Nodes& started() const { return started_; }

    /// Steps `nodes` in order. Returns false when the run has to end.
    bool Step(const Nodes& nodes);
    void MakeSafe(const Nodes& nodes);
    /// Stops every started component in DAG order.
    void Stop();

    /// Throws std::runtime_error if any component failed.
    void ThrowFirstError() const;

    std::stop_token stop_token() const { return stop_.get_token(); }

private:
    bool Call(Graph::Node& node, void (Component::*action)(Time));

    Graph& graph_;
    const Clock& clock_;
    std::stop_source stop_;
    Nodes started_;
    mutable std::mutex mutex_;
    std::string first_error_;
};

/// The earliest moment at which one of `nodes` asked to be stepped.
std::optional<Time> EarliestWake(const Lifecycle::Nodes& nodes);

}  // namespace xiaobots::runtime
