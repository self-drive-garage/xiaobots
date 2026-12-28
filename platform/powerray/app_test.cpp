#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/cockpit/testing_window.hpp"
#include "platform/powerray/components.hpp"
#include "platform/powerray/modes.hpp"
#include "platform/powerray/recording/testing_rows.hpp"
#include "platform/powerray/testing/ffmpeg_test.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/system/testing/files.hpp"

// A person uses the finished app, with its real DAG files and its real window. Only the
// screen is missing.

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using nlohmann::json;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using testing::ReadManifest;
using testing::ReadRows;

runtime::DagSpec DagOf(const std::string& mode, const std::map<std::string, std::string>& arguments) {
    json document = runtime::ReadDag(ModeFile(mode));
    json& camera = document["nodes"]["camera"];
    if (camera["type"] == "TestPatternCamera") {
        camera["config"]["size"] = "160x120";  // Saves time.
    }
    document["nodes"]["lichtblick"]["config"].erase("port");  // The app may be running on this computer.
    return runtime::ParseDag(document, arguments);
}

class App {
public:
    App(const std::string& mode, const std::map<std::string, std::string>& arguments)
        : graph_(DagOf(mode, arguments), Components([this](const std::string& title) {
                     auto window = std::make_unique<testing::PretendWindow>(title);
                     window_ = window.get();
                     return window;
                 }),
                 clock_, stop_),
          run_(graph_, clock_, stop_),
          person(*window_, [this] { NextFrame(); }) {}

    void NextFrame() {
        run_.RunUntil(clock_.Now() + 25ms);
        EXPECT_THAT(UnreadableTexts(*window_), IsEmpty());
    }
    testing::PretendWindow& window() const { return *window_; }
    /// Time passes until something that starts with `text` is on the screen.
    void WaitFor(const std::string& text, runtime::Time longest = 5s) {
        const runtime::Time end = clock_.Now() + longest;
        while (!person.Sees(text)) {
            ASSERT_LT(clock_.Now(), end) << "cannot see '" << text << "' in:\n" << person.Screen();
            NextFrame();
        }
    }
    /// The same for something that another program does. It knows only real time.
    void WaitForProgram(const std::string& text) {
        const auto end = std::chrono::steady_clock::now() + 20s;
        while (!person.Sees(text)) {
            ASSERT_LT(std::chrono::steady_clock::now(), end) << "cannot see '" << text << "' in:\n" << person.Screen();
            std::this_thread::sleep_for(10ms);
            NextFrame();
        }
    }

private:
    testing::PretendWindow* window_ = nullptr;
    runtime::ManualClock clock_{0s, std::chrono::sys_days(std::chrono::year(2026) / 12 / 6)};
    std::stop_source stop_;
    runtime::Graph graph_;
    runtime::VirtualTimeRun run_;

public:
    testing::Person person;
};

std::filesystem::path OnlyDiveIn(const std::filesystem::path& folder) {
    std::filesystem::path dive;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        if (entry.is_directory()) {
            EXPECT_TRUE(dive.empty()) << "more than one dive";
            dive = entry.path();
        }
    }
    return dive;
}

/// The events of a dive, to check what happened after what.
class Story {
public:
    explicit Story(const std::filesystem::path& dive) : rows_(ReadRows(dive / "control-events.jsonl")) {}

    /// Moves on to the next event with this name and value. Fails if there is none.
    void Then(const std::string& event, const std::string& field, const json& value) {
        const auto found = std::find_if(next_, rows_.cend(), [&](const json& row) {
            return row["event"] == event && row.value(field, json()) == value;
        });
        ASSERT_NE(found, rows_.cend()) << event << " with " << field << " = " << value << " is missing or too early";
        next_ = std::next(found);
    }
    std::ptrdiff_t Count(const std::string& event) const {
        return std::ranges::count_if(rows_, [&](const json& row) { return row["event"] == event; });
    }

private:
    std::vector<json> rows_;
    std::vector<json>::const_iterator next_ = rows_.begin();
};

using AppTest = testing::FfmpegTest;

TEST_F(AppTest, ADiveIsRecordedWhileTheMotorsAreOn) {
    const std::filesystem::path output = system::testing::NewFolder();
    {
        App app("simulation", {{"output", output.string()}});
        app.window().size = {1220.0F, 1300.0F};
        app.WaitFor("Motors off");
        app.WaitFor("Live");
        EXPECT_TRUE(app.person.Sees("Simulation"));
        app.person.Click("Dive notes…");
        app.person.Click("Pool, lane 1");
        app.person.Type("Pool lane");
        app.person.Click("The same word for dives that belong together");
        app.person.Type("morning");
        app.person.Click("Save");
        app.person.Click("Start dive");
        app.person.Click("Yes, start the motors");
        app.WaitFor("Driving");
        app.WaitFor("00:0");

        app.person.Click("Details");
        app.person.Click("1 Sync");
        const std::vector keys = {ImGuiKey_W, ImGuiKey_A, ImGuiKey_F};
        std::ranges::for_each(keys, [&](ImGuiKey key) { app.person.Hold(key); });
        app.person.Press(ImGuiKey_2);
        app.WaitFor("1, 1 with movement", 15s);
        app.WaitFor("3.0 m");
        EXPECT_TRUE(app.person.Sees("Forward 75% + Left 75% + Dive 75%"));
        EXPECT_TRUE(app.person.Sees("30° down"));
        std::ranges::for_each(keys, [&](ImGuiKey key) { app.person.Release(key); });
        app.WaitFor("Centered");

        app.person.Click("End dive");
        app.WaitFor("Last recording, 00:1");
        EXPECT_TRUE(app.person.Sees("Motors off"));
        EXPECT_TRUE(app.person.Sees("Complete"));
        app.person.Click("Check files");
        app.WaitForProgram("Storage verified");
    }

    const std::filesystem::path dive = OnlyDiveIn(output);
    const json manifest = ReadManifest(dive);
    EXPECT_EQ(manifest["status"], "complete");
    EXPECT_EQ(manifest["collection"]["site"], "Pool lane");
    EXPECT_EQ(manifest["collection"]["dive_group"], "morning");
    EXPECT_EQ(manifest["collection"]["sync_marks"], 1);
    EXPECT_EQ(manifest["collection"]["mark_count"], 2);
    const json window = ReadRows(dive / "candidate-windows.jsonl").at(0);
    EXPECT_EQ(window["simulated"], true);
    EXPECT_EQ(window["future_changes_us"][0][1], json({750, -750, -750}));

    const json centered = {{"x", 0}, {"y", 0}, {"z", 0}, {"r", 0}};
    const json moving = {{"x", -750}, {"y", -750}, {"z", 750}, {"r", 0}};
    Story story(dive);
    story.Then("motor_requested", "locked", false);
    story.Then("motor_written", "locked", false);
    story.Then("recording_started", "reason", "board_unlock");
    story.Then("stick_written", "wire_axes", moving);
    story.Then("stick_written", "wire_axes", centered);
    story.Then("motor_requested", "locked", true);
    story.Then("board_motor_status", "locked", true);
    story.Then("recording_stopped", "reason", "board_lock");

    std::vector<json> echoes;
    for (const json& row : ReadRows(dive / "telemetry-samples.jsonl")) {
        if (row["type"] == "MANUAL_CONTROL" && (echoes.empty() || echoes.back() != row["wire_axes"])) {
            echoes.push_back(row["wire_axes"]);
        }
    }
    EXPECT_THAT(echoes, ElementsAre(centered, json({{"x", 750}, {"y", 0}, {"z", -750}, {"r", -750}}), centered));

    // The same dive again. There is nothing to press now.
    App replay("replay", {{"recording", dive.string()}});
    replay.window().size = {1220.0F, 1300.0F};
    replay.person.Click("Details");
    replay.WaitFor("Replay 00:06", 7s);
    EXPECT_TRUE(replay.person.Sees("Driving"));
    EXPECT_TRUE(replay.person.Sees("Forward 75% + Left 75% + Dive 75%"));
    EXPECT_TRUE(replay.person.Sees("The policy proposes"));
    for (const char* control : {"Start dive", "End dive", "Take over", "Record", "Dive notes…", "1 Sync",
                                "Check network", "Another folder…"}) {
        EXPECT_FALSE(replay.person.Sees(control)) << control;
    }
}

TEST_F(AppTest, ARecordingCanBeStartedAndStoppedByHand) {
    const std::filesystem::path output = system::testing::NewFolder();
    {
        App app("simulation", {{"output", output.string()}});
        app.WaitFor("Motors off");
        app.WaitFor("Live");
        app.person.Click("Record");
        app.WaitFor("00:00");
        app.person.Click("Start dive");
        app.person.Click("Yes, start the motors");
        app.WaitFor("Driving");
        app.person.Hold(ImGuiKey_R);
        app.WaitFor("00:03");  // Without any video, the dive would be marked as partial.
        app.person.Click("00:03");
        app.WaitFor("Record");
        app.person.Release(ImGuiKey_R);
        for (int i = 0; i < 40; ++i) {
            app.NextFrame();
        }
        EXPECT_TRUE(app.person.Sees("Driving"));
        EXPECT_TRUE(app.person.Sees("Record")) << "it does not start again by itself";
        app.person.Click("End dive");
        app.WaitFor("Last recording, 00:03");
        EXPECT_TRUE(app.person.Sees("Complete"));
    }
    Story story(OnlyDiveIn(output));
    story.Then("recording_started", "reason", "manual");
    story.Then("motor_written", "locked", false);
    story.Then("recording_stopped", "reason", "manual");
    EXPECT_EQ(story.Count("recording_started"), 1);
    EXPECT_EQ(story.Count("recording_stopped"), 1);
}

}  // namespace
}  // namespace xiaobots::powerray
