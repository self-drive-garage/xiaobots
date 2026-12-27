#pragma once

#include <optional>
#include <stop_token>

#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/lifecycle.hpp"

namespace xiaobots::runtime {

/// The lane that runs on the thread that called RunRealTime. Windows need that thread.
inline constexpr const char* kMainLane = "main";

/// Runs the graph with real devices until a stop is requested. Every lane is one thread;
/// it sleeps until a message arrives or a component asked to be woken.
///
/// An error in any component stops the whole graph in the normal, safe way and is then
/// thrown from here.
void RunRealTime(Graph& graph, const SteadyClock& clock, std::stop_source stop);

/// Runs the graph on one thread, with a clock that jumps from one event to the next. The
/// same inputs always give the same result, usually much faster than real time.
class VirtualTimeRun {
public:
    /// Starts every component.
    VirtualTimeRun(Graph& graph, ManualClock& clock, std::stop_source stop);
    /// Stops the graph if Finish was not called, for example after a failed test.
    ~VirtualTimeRun();
    VirtualTimeRun(const VirtualTimeRun&) = delete;
    VirtualTimeRun& operator=(const VirtualTimeRun&) = delete;

    /// Runs up to and including `time`. Returns false if the run ended before that.
    bool RunUntil(Time time);

    /// Runs until a stop is requested or no component has anything left to do, then calls
    /// Finish. `speed` 1 keeps pace with a real clock, 0 does not wait at all.
    void RunToEnd(double speed);

    /// Stops the graph safely. Throws std::runtime_error if a component failed.
    void Finish();

private:
    /// Steps every component once. Returns false when the run has to end.
    bool StepAll() { return lifecycle_.Step(lifecycle_.started()); }
    std::optional<Time> NextEvent() const;

    ManualClock& clock_;
    Lifecycle lifecycle_;
    bool finished_ = false;
};

}  // namespace xiaobots::runtime
