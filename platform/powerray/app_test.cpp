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

TEST_F(AppTest, UnlockingRecordsADiveUntilTheMotorsAreLocked) {
    const std::filesystem::path output = system::testing::NewFolder();
    {
        App app("simulation", {{"output", output.string()}});
        app.WaitFor("Live");
        app.WaitFor("Locked");
        app.person.Click("Dive setup…");
        app.person.Click("Pool • lane 1 or reef • bend A");
        app.person.Type("Pool lane");
        app.person.Click("Defaults to the recording folder name");
        app.person.Type("morning");
        app.person.Click("Save setup");
        app.person.Click("Enable laptop controls");
        app.person.Click("Unlock motors…");
        app.WaitFor("■  Stop recording");
        app.person.Click("Confirm and unlock");
        app.WaitFor("Hold a button or key to move.");

        app.person.Click("1  Sync");
        app.person.Hold(ImGuiKey_W);
        app.person.Hold(ImGuiKey_A);
        app.person.Press(ImGuiKey_2);
        app.WaitFor("1 windows · 1 active", 15s);
        EXPECT_TRUE(app.person.Sees("Mac sent · Forward 25% + Turn left 25%"));
        EXPECT_TRUE(app.person.Sees("Rover echoed · x=0 y=-250 z=250 r=0"));
        EXPECT_TRUE(app.person.Sees("Stick history · Latest axes agree"));
        app.person.Release(ImGuiKey_W);
        app.person.Release(ImGuiKey_A);
        app.WaitFor("Mac sent · Neutral");
        app.WaitFor("Rover echoed · Neutral");
        app.person.Click("Stick history · Latest axes agree");
        app.WaitFor("Last directional input sent · Forward 25% + Turn left 25%");

        app.person.Click("Lock motors");
        app.WaitFor("complete · ");
        app.person.Find("Open capture");
        app.person.Click("Check capture");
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
    EXPECT_EQ(window["future_changes_us"][0][1], json({250, -250, 0}));

    const json neutral = {{"x", 0}, {"y", 0}, {"z", 0}, {"r", 0}};
    const json turn = {{"x", 0}, {"y", -250}, {"z", 250}, {"r", 0}};
    Story story(dive);
    story.Then("recording_started", "reason", "unlock_pressed");
    story.Then("motor_requested", "locked", false);
    story.Then("motor_written", "locked", false);
    story.Then("board_motor_status", "locked", false);
    story.Then("stick_written", "wire_axes", turn);
    story.Then("stick_written", "wire_axes", neutral);
    story.Then("motor_requested", "locked", true);
    story.Then("recording_stopped", "reason", "lock_pressed");

    std::vector<json> echoes;
    std::vector<json> texts;
    for (const json& row : ReadRows(dive / "telemetry-samples.jsonl")) {
        if (row["type"] == "MANUAL_CONTROL" && (echoes.empty() || echoes.back() != row["wire_axes"])) {
            echoes.push_back(row["wire_axes"]);
        } else if (row["type"] == "STATUSTEXT") {
            texts.push_back(row["text"]);
        }
    }
    EXPECT_THAT(echoes, ElementsAre(neutral, turn, neutral));
    EXPECT_THAT(texts, Contains("ARM BOOT"));

    // The same dive again. There is nothing to press now.
    App replay("replay", {{"recording", dive.string()}});
    replay.WaitFor("Recorded  /  00:05", 6s);
    EXPECT_TRUE(replay.person.Sees("Live"));
    EXPECT_TRUE(replay.person.Sees("Unlocked"));
    EXPECT_TRUE(replay.person.Sees("Mac sent · Forward 25% + Turn left 25%"));
    EXPECT_TRUE(replay.person.Sees("Policy proposes · "));
    for (const char* control : {"Pilot controls", "Lock motors", "Unlock motors…", "●  Record locally", "Dive setup…",
                                "Check network", "Free"}) {
        EXPECT_FALSE(replay.person.Sees(control)) << control;
    }
}

TEST_F(AppTest, ARecordingStartedByHandGoesOnUntilItIsStopped) {
    const std::filesystem::path output = system::testing::NewFolder();
    {
        App app("simulation", {{"output", output.string()}});
        app.WaitFor("Live");
        app.person.Click("●  Record locally");
        app.WaitFor("■  Stop recording");
        app.person.Click("Enable laptop controls");
        app.person.Click("Unlock motors…");
        app.person.Click("Confirm and unlock");
        app.WaitFor("Hold a button or key to move.");
        app.person.Hold(ImGuiKey_R);
        app.WaitFor("Rover echoed · x=250 y=0 z=0 r=0");
        app.WaitFor("00:02");  // Without any video, the dive would be marked as partial.
        app.person.Release(ImGuiKey_R);
        app.person.Click("Stop & release");
        app.WaitFor("Rover echoed · Neutral");
        app.person.Click("■  Stop recording");
        app.WaitFor("complete · ");
    }
    Story story(OnlyDiveIn(output));
    story.Then("recording_started", "reason", "manual");
    story.Then("motor_written", "locked", false);
    story.Then("pilot_released", "generation", 1);
    story.Then("recording_stopped", "reason", "manual");
    EXPECT_EQ(story.Count("recording_started"), 1);
    EXPECT_EQ(story.Count("recording_stopped"), 1);
}

}  // namespace
}  // namespace xiaobots::powerray
