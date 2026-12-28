#include "robotics/runtime/executor.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xiaobots::runtime {
namespace {

void RunLane(Lifecycle& lifecycle, const Lifecycle::Nodes& nodes, Waker& waker, const SteadyClock& clock) {
    while (lifecycle.Step(nodes)) {
        const auto deadline = EarliestWake(nodes).transform([&](Time time) { return clock.ToSystem(time); });
        waker.Sleep(lifecycle.stop_token(), deadline);
    }
    lifecycle.MakeSafe(nodes);
}

}  // namespace

void RunRealTime(Graph& graph, const SteadyClock& clock, std::stop_source stop) {
    Lifecycle lifecycle(graph, clock, stop);
    lifecycle.Start();

    std::map<std::string, Lifecycle::Nodes> lanes;
    lanes[kMainLane];  // This thread always waits for the stop, even without a node of its own.
    for (Graph::Node* node : lifecycle.started()) {
        lanes[node->lane].push_back(node);
    }
    Waker unused;
    {
        std::vector<std::jthread> threads;
        try {
            for (const auto& [name, nodes] : lanes) {
                if (name != kMainLane) {
                    threads.emplace_back([&lifecycle, &nodes, &waker = graph.wakers().at(name), &clock] {
                        RunLane(lifecycle, nodes, waker, clock);
                    });
                }
            }
        } catch (const std::exception&) {
            stop.request_stop();  // Or the threads that did start would never end.
            throw;
        }
        const auto main_waker = graph.wakers().find(kMainLane);
        RunLane(lifecycle, lanes.at(kMainLane), main_waker == graph.wakers().end() ? unused : main_waker->second,
                clock);
    }  // Waits for the threads. After this, every component has been made safe.
    lifecycle.Stop();
    lifecycle.ThrowFirstError();
}

VirtualTimeRun::VirtualTimeRun(Graph& graph, ManualClock& clock, std::stop_source stop)
    : clock_(clock), lifecycle_(graph, clock, std::move(stop)) {
    lifecycle_.Start();
}

VirtualTimeRun::~VirtualTimeRun() {
    try {
        Finish();
    } catch (const std::exception&) {
        // Whoever wants to know about errors calls Finish.
    }
}

std::optional<Time> VirtualTimeRun::NextEvent() const {
    // Time always moves on, even if a component wants to run again right away.
    return EarliestWake(lifecycle_.started()).transform([&](Time time) {
        return std::max(time, clock_.Now() + Time(1));
    });
}

bool VirtualTimeRun::RunUntil(Time time) {
    while (StepAll()) {
        const std::optional<Time> next = NextEvent();
        if (!next || *next > time) {
            clock_.AdvanceTo(time);
            return true;
        }
        clock_.AdvanceTo(*next);
    }
    return false;
}

void VirtualTimeRun::RunToEnd(double speed) {
    using System = std::chrono::steady_clock;
    const System::time_point system_start = System::now();
    const Time start = clock_.Now();
    while (StepAll()) {
        const std::optional<Time> next = NextEvent();
        if (!next) {
            break;
        }
        clock_.AdvanceTo(*next);
        if (speed > 0.0) {
            const std::chrono::duration<double> elapsed = (clock_.Now() - start) / speed;
            std::this_thread::sleep_until(system_start + std::chrono::duration_cast<System::duration>(elapsed));
        }
    }
    Finish();
}

void VirtualTimeRun::Finish() {
    if (!finished_) {
        finished_ = true;
        lifecycle_.MakeSafe(lifecycle_.started());
        lifecycle_.Stop();
    }
    lifecycle_.ThrowFirstError();
}

}  // namespace xiaobots::runtime
