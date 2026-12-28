#pragma once

#include <stop_token>
#include <thread>

namespace xiaobots::runtime {

/// Turns Ctrl+C (SIGINT) and SIGTERM into a normal, safe stop. Create it before any other
/// thread, so that every thread leaves these signals to it. Ctrl+C while the app is already
/// stopping ends it at once, in case something is stuck.
class StopOnSignal {
public:
    explicit StopOnSignal(std::stop_source stop);
    ~StopOnSignal();
    StopOnSignal(const StopOnSignal&) = delete;
    StopOnSignal& operator=(const StopOnSignal&) = delete;

private:
    std::jthread thread_;
};

}  // namespace xiaobots::runtime
