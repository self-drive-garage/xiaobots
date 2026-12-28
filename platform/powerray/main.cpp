// The PowerRay app. README.md describes it, and --help lists what it can do.
//
// All modes are this one program. The mode's DAG file says which components run and how they
// are connected, and whether they use the real clock or a virtual one.

#include <cstddef>
#include <exception>
#include <iostream>
#include <span>
#include <stop_token>

#include "platform/powerray/cockpit/desktop_window.hpp"
#include "platform/powerray/command_line.hpp"
#include "platform/powerray/components.hpp"
#include "platform/powerray/modes.hpp"
#include "platform/powerray/net/network_check.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/stop_on_signal.hpp"
#include "robotics/system/stay_awake.hpp"

namespace xiaobots::powerray {
namespace {

void Run(const runtime::DagSpec& dag) {
    const std::stop_source stop;
    const runtime::StopOnSignal signals(stop);
    const runtime::Registry components = Components(OpenDesktopWindow);
    if (dag.clock == runtime::ClockKind::Real) {
        // While the handset or the policy steers, nobody touches the computer, perhaps for minutes.
        const system::StayAwake awake("The PowerRay app is open");
        const runtime::SteadyClock clock;
        runtime::Graph graph(dag, components, clock, stop);
        runtime::RunRealTime(graph, clock, stop);
    } else {
        runtime::ManualClock clock(runtime::Time::zero(), runtime::SteadyClock().Utc());
        runtime::Graph graph(dag, components, clock, stop);
        runtime::VirtualTimeRun(graph, clock, stop).RunToEnd(dag.speed);
    }
}

void Main(std::span<const char* const> words) {
    const CommandLine line = ParseCommandLine(words);
    if (line.help) {
        std::cout << HelpText();
        return;
    }
    if (line.check_network) {
        std::cout << CheckNetwork() << "\n";
        return;
    }
    const runtime::DagSpec dag = runtime::ParseDag(runtime::ReadDag(ModeFile(line.mode)), line.arguments);
    if (line.print_dag) {
        std::cout << dag.document.dump(4) << "\n";
        return;
    }
    Run(dag);
}

}  // namespace
}  // namespace xiaobots::powerray

int main(int argc, char** argv) {
    try {
        xiaobots::powerray::Main(std::span<const char* const>(argv, static_cast<std::size_t>(argc)).subspan(1));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "PowerRay: " << error.what() << "\n";
        return 1;
    }
}
