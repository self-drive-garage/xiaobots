#include "platform/powerray/modes.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/cockpit/window.hpp"
#include "platform/powerray/components.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/recording/capture_check.hpp"
#include "platform/powerray/recording/testing_rows.hpp"
#include "platform/powerray/testing/ffmpeg_test.hpp"
#include "platform/powerray/testing/scripted_operator.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/testing/probe.hpp"
#include "robotics/system/testing/files.hpp"

// The whole app, except for its window, from the DAG files that it ships with.

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using nlohmann::json;
using runtime::testing::Probe;
using runtime::testing::Seen;
using testing::ReadManifest;
using testing::ReadRows;
using testing::ScriptedOperator;

/// Nothing here opens a window.
const OpenWindow kNoWindow;

/// What came out of a few nodes while a mode was running.
struct Seens {
    std::vector<Seen<TelemetryRecord>> records;
    std::vector<Seen<MotionProposal>> proposals;
    std::vector<Seen<VideoFrame>> frames;
};

runtime::Registry WithOperator(const ScriptedOperator::Script& script, Seens& seens) {
    runtime::Registry registry = Components(kNoWindow);
    registry.Add("Cockpit",
                 [script](runtime::Setup& setup) { return std::make_unique<ScriptedOperator>(setup, script); });
    registry.Add("RecordProbe",
                 [&](runtime::Setup& setup) { return std::make_unique<Probe<TelemetryRecord>>(setup, seens.records); });
    registry.Add("ProposalProbe", [&](runtime::Setup& setup) {
        return std::make_unique<Probe<MotionProposal>>(setup, seens.proposals);
    });
    registry.Add("FrameProbe",
                 [&](runtime::Setup& setup) { return std::make_unique<Probe<VideoFrame>>(setup, seens.frames); });
    return registry;
}

/// Runs a mode as fast as possible, until the script ends it.
Seens RunMode(const std::string& mode, const std::map<std::string, std::string>& arguments,
              const ScriptedOperator::Script& script) {
    Seens seens;
    json document = runtime::ReadDag(ModeFile(mode));
    json& nodes = document["nodes"];
    if (nodes["camera"]["type"] == "TestPatternCamera") {
        nodes["camera"]["config"]["size"] = "160x120";  // Saves time.
    }
    const auto add_probe = [&](const std::string& type, const std::string& source) {
        nodes[type] = {{"type", type}, {"lane", "test"}, {"inputs", {{"in", source}}}};
    };
    add_probe("RecordProbe", "telemetry.records");
    add_probe("ProposalProbe", "policy.proposal");
    add_probe("FrameProbe", "camera.frame");

    runtime::ManualClock clock(Time::zero(), std::chrono::sys_days(2026y / 12 / 6) + 15h);
    const std::stop_source stop;
    runtime::Graph graph(runtime::ParseDag(document, arguments), WithOperator(script, seens), clock, stop);
    runtime::VirtualTimeRun(graph, clock, stop).RunToEnd(/*speed=*/0);
    return seens;
}

TEST(ModesTest, EveryModeFitsTogether) {
    const std::vector<std::string> names = ModeNames();
    EXPECT_EQ(names, (std::vector<std::string>{"autonomous", "collect", "replay", "simulation"}));
    for (const std::string& name : names) {
        const json document = runtime::ReadDag(ModeFile(name));
        EXPECT_FALSE(document.at("description").get<std::string>().empty()) << name;
        std::map<std::string, std::string> needed;
        for (const auto& [argument, value] : document.at("arguments").items()) {
            if (value.is_null()) {
                needed[argument] = "something";
            }
        }
        const runtime::ManualClock clock;
        EXPECT_NO_THROW(
            runtime::Graph(runtime::ParseDag(document, needed), Components(kNoWindow), clock, std::stop_source()))
            << name;
    }
    EXPECT_THROW(ModeFile("dance"), std::invalid_argument);
}

/// The nodes in which two modes are not the same.
std::set<std::string> Different(const std::string& mode, const std::string& other) {
    const json nodes = runtime::ReadDag(ModeFile(mode)).at("nodes");
    const json others = runtime::ReadDag(ModeFile(other)).at("nodes");
    std::set<std::string> names;
    for (const json& all : {nodes, others}) {
        for (const auto& [name, node] : all.items()) {
            if (nodes.value(name, json()) != others.value(name, json())) {
                names.insert(name);
            }
        }
    }
    return names;
}

TEST(ModesTest, AreOneAppWithAFewDifferentNodes) {
    using Names = std::set<std::string>;
    EXPECT_EQ(Different("collect", "autonomous"), (Names{"heading", "policy", "helm", "cockpit"}));
    EXPECT_EQ(Different("autonomous", "simulation"), (Names{"camera", "rover"}));
    EXPECT_EQ(Different("autonomous", "replay"), (Names{"camera", "rover", "helm", "recorder", "journal", "cockpit"}));
}

/// A dive of 15 seconds: forward by hand, then the policy holds the heading while a current
/// pushes, and then a turn by hand, which takes over from the policy.
const ScriptedOperator::Script kDive = {
    {1s, UnlockIntent{.generation = 1}},
    {1500ms, HelmCommand(RequestMotors{.generation = 1, .locked = false})},
    {2500ms, HelmCommand(EnablePilot{.generation = 1})},
    {2500ms, ScriptedOperator::HoldControls{}},
    {3s, ScriptedOperator::HoldControls{.forward = 1}},
    {5s, ScriptedOperator::HoldControls{}},
    {5500ms, HelmCommand(SetAssist{.generation = 1, .on = true})},
    {14s, ScriptedOperator::HoldControls{.right = -1}},
    {15s, ScriptedOperator::HoldControls{}},
    {16s, HelmCommand(RequestMotors{.generation = 1, .locked = true})},
    {17s, ScriptedOperator::EndRun{}},
};

using DiveTest = testing::FfmpegTest;

TEST_F(DiveTest, ASimulatedDiveIsCompleteAndTheReplaySeesTheSame) {
    const std::filesystem::path output = system::testing::NewFolder();
    const Seens live = RunMode("simulation", {{"output", output.string()}}, kDive);

    std::filesystem::path dive;
    for (const auto& entry : std::filesystem::directory_iterator(output)) {
        if (entry.is_directory()) {
            EXPECT_TRUE(dive.empty()) << "more than one recording";
            dive = entry.path();
        }
    }
    ASSERT_FALSE(dive.empty());
    EXPECT_EQ(dive.filename(), "2026-12-06_15-00-01.000000Z");
    const json manifest = ReadManifest(dive);
    EXPECT_EQ(manifest["status"], "complete") << manifest.dump(2);
    EXPECT_EQ(manifest["mode"], "simulation");
    EXPECT_EQ(manifest["dag"]["nodes"]["rover"]["type"], "SimulatedRover");
    EXPECT_GT(manifest["collection"]["active_windows"], 0);
    const std::string report = CheckCapture(dive, /*simulated=*/true);
    EXPECT_TRUE(report.starts_with("Storage verified")) << report;

    const Time start(manifest["start_host_us"].get<Time::rep>());
    EXPECT_EQ(start, 1s);
    const Seens replay = RunMode("replay", {{"recording", dive.string()}}, {{16s, ScriptedOperator::EndRun{}}});

    // The same rover messages at the same times.
    std::vector<json> replayed;
    for (const auto& [at, record] : replay.records) {
        for (const TelemetrySample& sample : record->samples) {
            replayed.push_back(sample.row);
            replayed.back()["host_receive_us"] = at.count() + start.count();
        }
    }
    EXPECT_EQ(replayed, ReadRows(dive / "telemetry-samples.jsonl"));

    // Every recorded picture at its time.
    std::vector<std::int64_t> frame_times;
    std::ranges::transform(replay.frames, std::back_inserter(frame_times),
                           [&](const auto& frame) { return (frame.at + start).count(); });
    EXPECT_EQ(frame_times, testing::Column<std::int64_t>(ReadRows(dive / "video-chunks.jsonl"), "host_us"));

    // The policy proposes again exactly what it proposed, and the helm sent, during the dive.
    std::size_t steered = 0;
    for (const json& event : ReadRows(dive / "control-events.jsonl")) {
        if (event["event"] != "stick_written" || event["command_source"] != "heading_hold") {
            continue;
        }
        const Time at = Time(event["host_us"].get<Time::rep>()) - start;
        const auto after = std::ranges::upper_bound(replay.proposals, at, {}, &Seen<MotionProposal>::at);
        ASSERT_NE(after, replay.proposals.begin());
        const MotionProposal& proposal = *std::prev(after)->message;
        EXPECT_EQ(proposal.motion.right, event["wire_axes"]["y"].get<int>()) << at.count();
        ++steered;
    }
    EXPECT_GT(steered, 100U);
}

}  // namespace
}  // namespace xiaobots::powerray
