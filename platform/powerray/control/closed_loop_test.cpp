#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <stop_token>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/control/heading.hpp"
#include "platform/powerray/control/heading_hold.hpp"
#include "platform/powerray/control/helm.hpp"
#include "platform/powerray/rover/simulated_rover.hpp"
#include "platform/powerray/rover/telemetry.hpp"
#include "platform/powerray/testing/scripted_operator.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/testing/probe.hpp"

// The complete steering loop: rover, telemetry, heading, policy and helm.

namespace xiaobots::powerray {
namespace {

using runtime::testing::Probe;
using runtime::testing::Seen;
using testing::ScriptedOperator;
using namespace std::chrono_literals;

constexpr const char* kDag = R"({
    "clock": "virtual",
    "nodes": {
        "rover": {"type": "SimulatedRover", "lane": "rover"},
        "telemetry": {"type": "Telemetry", "lane": "rover", "inputs": {"stream": "rover.stream"}},
        "heading": {"type": "Heading", "lane": "policy", "inputs": {"imu": "telemetry.imu"}},
        "policy": {
            "type": "HeadingHoldPolicy", "lane": "policy",
            "inputs": {"heading": "heading.estimate"}, "feedback": {"helm": "helm.state"}
        },
        "operator": {"type": "ScriptedOperator", "lane": "operator"},
        "helm": {
            "type": "Helm", "lane": "helm",
            "inputs": {
                "commands": "operator.commands", "rover": "telemetry.state", "writer": "rover.writer",
                "proposal": "policy.proposal"
            }
        },
        "probe": {"type": "Probe", "lane": "test", "inputs": {"in": "heading.estimate"}}
    }
})";

/// The largest distance from the heading at 4 s, while a current pushes the rover around.
float LargestDrift(bool hold_heading) {
    ScriptedOperator::Script script = {
        {3s, HelmCommand(RequestMotors{.generation = 1, .locked = false})},
        {3500ms, HelmCommand(EnablePilot{.generation = 1})},
        {3500ms, ScriptedOperator::HoldControls{}},
    };
    if (hold_heading) {
        script.push_back({4s, HelmCommand(SetAssist{.generation = 1, .on = true})});
    }
    std::vector<Seen<HeadingEstimate>> headings;
    runtime::Registry registry;
    registry.Add<SimulatedRover>("SimulatedRover");
    registry.Add<Telemetry>("Telemetry");
    registry.Add<Heading>("Heading");
    registry.Add<HeadingHoldPolicy>("HeadingHoldPolicy");
    registry.Add<Helm>("Helm");
    registry.Add("ScriptedOperator",
                 [&](runtime::Setup& setup) { return std::make_unique<ScriptedOperator>(setup, script); });
    registry.Add("Probe",
                 [&](runtime::Setup& setup) { return std::make_unique<Probe<HeadingEstimate>>(setup, headings); });

    runtime::ManualClock clock;
    const std::stop_source stop;
    runtime::Graph graph(runtime::ParseDag(nlohmann::json::parse(kDag)), registry, clock, stop);
    runtime::VirtualTimeRun run(graph, clock, stop);
    run.RunUntil(60s);
    run.Finish();

    std::optional<float> start;
    float largest = 0.0F;
    for (const auto& [at, heading] : headings) {
        if (at >= 4s) {
            EXPECT_TRUE(heading->valid) << at.count();
            start = start.value_or(heading->yaw_deg);
            largest = std::max(largest, std::abs(heading->yaw_deg - *start));
        }
    }
    EXPECT_GT(headings.size(), 500u);
    return largest;
}

TEST(ClosedLoopTest, HoldingTheHeadingResistsACurrent) {
    EXPECT_GT(LargestDrift(/*hold_heading=*/false), 20.0F);
    EXPECT_LT(LargestDrift(/*hold_heading=*/true), 4.0F);
}

}  // namespace
}  // namespace xiaobots::powerray
