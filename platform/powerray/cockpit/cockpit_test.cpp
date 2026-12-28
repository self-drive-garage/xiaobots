#include "platform/powerray/cockpit/cockpit.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/cockpit/testing_window.hpp"
#include "platform/powerray/control/helm.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/rover/testing_link.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/testing/bench.hpp"

// A person uses the real window, in its smallest size, together with the real helm. The test
// plays the rest of the app: the rover, the camera, the policy and the recorder.

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::testing::TakeAll;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr Axes kNeutral;

/// The rest of the app, as one component. The test publishes and reads through its ports.
class RestOfTheApp final : public runtime::Component {
public:
    explicit RestOfTheApp(runtime::Setup& setup) : ports_(setup.ports) {}
    void Step(Time) override {}

private:
    static constexpr std::size_t kCapacity = 100'000;
    runtime::PortTable& ports_;

public:
    runtime::Output<VideoFrame> camera_frame{ports_, "camera_frame"};
    runtime::Output<CameraStatus> camera_status{ports_, "camera_status"};
    runtime::Output<SourceInfo> camera_info{ports_, "camera_info"};
    runtime::Output<SourceInfo> rover_info{ports_, "rover_info"};
    runtime::Output<RoverState> rover{ports_, "rover"};
    runtime::Output<RoverWriter> writer{ports_, "writer"};
    runtime::Output<MotionProposal> proposal{ports_, "proposal"};
    runtime::Output<RecorderState> recorder{ports_, "recorder"};
    runtime::Output<JournalState> journal{ports_, "journal"};
    runtime::Output<LichtblickState> lichtblick{ports_, "lichtblick"};

    runtime::Latest<HelmState> helm{ports_, "helm"};
    runtime::Queue<RecorderCommand> recording{ports_, "recording", kCapacity};
    runtime::Queue<Event> events{ports_, "events", kCapacity};
};

runtime::DagSpec Dag() {
    return runtime::ParseDag(nlohmann::json::parse(R"({
        "clock": "virtual",
        "nodes": {
            "rest": {
                "type": "RestOfTheApp",
                "lane": "main",
                "feedback": {
                    "helm": "helm.state",
                    "recording": "cockpit.recording",
                    "events": ["cockpit.events", "helm.events"]
                }
            },
            "cockpit": {
                "type": "Cockpit",
                "lane": "main",
                "inputs": {
                    "camera_frame": "rest.camera_frame",
                    "camera_status": "rest.camera_status",
                    "camera_info": "rest.camera_info",
                    "rover_info": "rest.rover_info",
                    "rover": "rest.rover",
                    "recorder": "rest.recorder",
                    "journal": "rest.journal",
                    "proposal": "rest.proposal",
                    "lichtblick": "rest.lichtblick"
                },
                "feedback": {"helm": "helm.state"},
                "config": {"title": "Test"}
            },
            "helm": {
                "type": "Helm",
                "lane": "main",
                "inputs": {
                    "commands": "cockpit.commands",
                    "rover": "rest.rover",
                    "writer": "rest.writer",
                    "proposal": "rest.proposal"
                }
            }
        }
    })"));
}

class App {
public:
    /// `locked` is what the rover has reported about its motors, if anything.
    explicit App(std::optional<bool> locked) {
        rover.connected = true;
        rover.connection = rover.generation = 1;
        rover.board.heartbeat = Now();
        Report(locked);
        rest_->rover_info.Publish(SourceInfo{.simulated = false, .address = {}, .transport = {}, .interface = "en0"});
        rest_->writer.Publish({.connection = 1, .link = link});
        recorder.folder = "/dives";
        NextFrame();
        NextFrame();
    }

    Time Now() const { return clock_.Now(); }

    /// The window is drawn once more. The rest of the app keeps talking meanwhile.
    void NextFrame() {
        rover.board.any_message = Now();
        rest_->rover.Publish(rover);
        rest_->recorder.Publish(recorder);
        rest_->proposal.Publish({.at = Now(),
                                 .engagement = Helm().engagement,
                                 .ready = policy_ready,
                                 .motion = {},
                                 .error_deg = 0.0F,
                                 .source = "heading_hold",
                                 .status = policy_ready ? "Holding" : "Keep still 2 s"});
        run_.RunUntil(Now() + 25ms);
        EXPECT_THAT(UnreadableTexts(window()), IsEmpty());
    }
    void Wait(Time duration) {
        for (const Time end = Now() + duration; Now() < end;) {
            NextFrame();
        }
    }
    /// The app closes. After this, the window is gone.
    void Finish() { run_.Finish(); }

    // ---- The rover
    void Report(std::optional<bool> locked) {
        rover.board.locked =
            locked.transform([&](bool value) { return xiaobots::powerray::Report<bool>{value, Now()}; });
    }

    // ---- What happened
    testing::PretendWindow& window() const { return *window_; }
    HelmState Helm() const {
        const auto state = rest_->helm.Get();
        return state ? *state : HelmState{};
    }
    bool stopped() const { return stop_.stop_requested(); }
    RestOfTheApp& rest() const { return *rest_; }
    template <class What>
    std::vector<What> TakeRecorderCommands() {
        std::vector<What> found;
        for (const RecorderCommand& command : TakeAll(rest_->recording)) {
            if (const auto* what = std::get_if<What>(&command.what)) {
                found.push_back(*what);
            }
        }
        return found;
    }

    // ---- The operator
    void Enable() {
        person.Click("Enable laptop controls");
        NextFrame();
        EXPECT_TRUE(Helm().enabled);
        EXPECT_EQ(Helm().axes, kNeutral);
    }
    void Hold(ImGuiKey key) {
        person.Hold(key);
        NextFrame();
    }
    void Release(ImGuiKey key) {
        person.Release(key);
        NextFrame();
    }
    /// The limit of the policy has the same buttons as the stick strength, and is beside it.
    void ClickPolicyLimit(int percent) {
        const bool is_also_a_strength = std::ranges::contains(kStickStrengths, percent);
        person.Click(std::format("{}%", percent), is_also_a_strength ? 1 : 0);
    }

    RoverState rover;
    RecorderState recorder;
    bool policy_ready = true;
    std::shared_ptr<testing::FakeLink> link = std::make_shared<testing::FakeLink>();

private:
    runtime::Registry Components() {
        runtime::Registry registry;
        registry.Add<powerray::Helm>("Helm");
        registry.Add("RestOfTheApp", [this](runtime::Setup& setup) {
            auto rest = std::make_unique<RestOfTheApp>(setup);
            rest_ = rest.get();
            return rest;
        });
        registry.Add("Cockpit", [this](runtime::Setup& setup) {
            return std::make_unique<Cockpit>(setup, [this](const std::string& title) {
                auto window = std::make_unique<testing::PretendWindow>(title);
                window_ = window.get();
                return window;
            });
        });
        return registry;
    }

    RestOfTheApp* rest_ = nullptr;
    testing::PretendWindow* window_ = nullptr;
    runtime::ManualClock clock_{10s};  // Leaves room for reports from earlier.
    std::stop_source stop_;
    runtime::Graph graph_{Dag(), Components(), clock_, stop_};
    runtime::VirtualTimeRun run_{graph_, clock_, stop_};

public:
    testing::Person person{window(), [this] { NextFrame(); }};
};

// ---- Steering ---------------------------------------------------------------------------

TEST(CockpitTest, HeldKeysSteerAndSpaceLetsGo) {
    App app(/*locked=*/false);
    app.Hold(ImGuiKey_W);
    app.person.Click("Enable laptop controls");
    EXPECT_FALSE(app.Helm().enabled) << "a key was already held";
    app.Release(ImGuiKey_W);
    app.Enable();

    for (const ImGuiKey key : {ImGuiKey_W, ImGuiKey_A, ImGuiKey_R}) {
        app.person.Hold(key);
    }
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = 1, .right = -1, .up = 1}));
    for (const ImGuiKey key : {ImGuiKey_W, ImGuiKey_A, ImGuiKey_R}) {
        app.person.Release(key);
    }
    for (const ImGuiKey key : {ImGuiKey_S, ImGuiKey_D, ImGuiKey_F}) {
        app.person.Hold(key);
    }
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = -1, .right = 1, .up = -1}));
    for (const ImGuiKey key : {ImGuiKey_S, ImGuiKey_D, ImGuiKey_F}) {
        app.person.Release(key);
    }
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kNeutral);

    app.person.Hold(ImGuiKey_W);
    app.Hold(ImGuiKey_Space);
    EXPECT_FALSE(app.Helm().enabled);
    EXPECT_EQ(app.Helm().axes, kNeutral);
}

TEST(CockpitTest, AHeldButtonSteersUntilTheMouseLeavesIt) {
    App app(/*locked=*/false);
    app.Enable();
    const ImVec2 button = app.person.Find("Turn right  D");
    app.person.MoveTo(button);
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, Axes{.right = 1});
    app.person.MoveTo({3.0F, 3.0F});
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kNeutral);
    app.person.MoveTo(button);
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kNeutral) << "coming back is not a new press";
    app.person.ReleaseMouse();
    app.NextFrame();
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, Axes{.right = 1});
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kNeutral);

    // The same place on the screen now belongs to "Enable laptop controls".
    app.person.Click("Stop & release");
    EXPECT_FALSE(app.Helm().enabled);
}

TEST(CockpitTest, StopActsWhenTheMouseGoesDown) {
    App app(/*locked=*/false);
    app.Enable();
    app.Hold(ImGuiKey_W);
    app.person.MoveTo(app.person.Find("Stop & release"));
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_FALSE(app.Helm().enabled);
}

TEST(CockpitTest, StickStrengthChangesOnlyBetweenMovements) {
    App app(/*locked=*/false);
    EXPECT_EQ(app.Helm().strength_percent, 25);
    app.person.Click("50%");
    EXPECT_EQ(app.Helm().strength_percent, 50);
    app.Enable();
    app.person.MoveTo(app.person.Find("75%"));
    app.person.HoldMouse();
    app.NextFrame();
    // A key that goes down at the end of the click comes first.
    app.person.Hold(ImGuiKey_W);
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().strength_percent, 50);
    EXPECT_EQ(app.Helm().axes, Axes{.forward = 1});
    app.person.Click("75%");
    EXPECT_EQ(app.Helm().strength_percent, 50);
    app.Release(ImGuiKey_W);
    app.person.Click("75%");
    EXPECT_EQ(app.Helm().strength_percent, 75);
    app.person.Click("25%");
    EXPECT_EQ(app.Helm().strength_percent, 25);
}

TEST(CockpitTest, AKeyHeldSinceBeforeTheUnlockDoesNotStartAMovement) {
    for (const std::optional<bool> locked : {std::optional<bool>(), std::optional(true)}) {
        App app(locked);
        app.Enable();
        EXPECT_FALSE(app.Helm().can_move);
        app.Hold(ImGuiKey_W);
        app.person.Click("Unlock motors…");
        EXPECT_TRUE(app.Helm().enabled);
        EXPECT_EQ(app.Helm().axes, kNeutral);
        app.person.Click("Cancel");
        app.Report(false);
        app.NextFrame();
        app.NextFrame();
        EXPECT_TRUE(app.Helm().can_move);
        EXPECT_TRUE(app.person.Sees("Release the movement keys and mouse button to start."));
        EXPECT_EQ(app.Helm().axes, kNeutral);
        app.Release(ImGuiKey_W);
        app.Hold(ImGuiKey_W);
        EXPECT_EQ(app.Helm().axes, Axes{.forward = 1});
    }
}

TEST(CockpitTest, DoesNotResumeAfterLosingTheKeyboard) {
    App app(/*locked=*/false);
    app.Enable();
    app.Hold(ImGuiKey_W);
    app.window().input.focused = false;
    app.NextFrame();
    EXPECT_FALSE(app.Helm().enabled);
    app.window().input.focused = true;
    app.Release(ImGuiKey_W);
    EXPECT_FALSE(app.Helm().enabled);

    app.Enable();
    app.person.Click("Folder…");
    app.Hold(ImGuiKey_D);
    EXPECT_FALSE(app.Helm().enabled);
    EXPECT_EQ(app.Helm().axes, kNeutral);
}

TEST(CockpitTest, LeavingLetsGoAndEndsTheApp) {
    App app(/*locked=*/false);
    EXPECT_EQ(app.window().title(), "PowerRay Test");
    app.Enable();
    app.Hold(ImGuiKey_W);
    app.Wait(100ms);
    EXPECT_EQ(testing::AxesOf(app.link->sent.back()), (testing::WireAxes{0, 0, 250, 0}));
    app.window().input.close_requested = true;
    app.NextFrame();
    EXPECT_TRUE(app.stopped());
    app.Finish();
    EXPECT_EQ(testing::AxesOf(app.link->sent.back()), testing::WireAxes{});
}

// ---- Lights and the policy --------------------------------------------------------------

TEST(CockpitTest, LightsWorkWhileTheMotorsAreLocked) {
    App app(/*locked=*/true);
    const ImVec2 beside = app.person.Find("Hold heading");
    app.person.Click("LED lights");
    ASSERT_THAT(app.link->sent, ::testing::SizeIs(1));
    EXPECT_EQ(app.link->Take().front(), (Bytes{0xfe, 4, 0, 255, 190, 170, 100, 0, 0, 0, 0x17, 0x68}));
    EXPECT_FALSE(app.Helm().enabled);
    const ImVec2 now = app.person.Find("Hold heading");
    EXPECT_EQ(now.x, beside.x) << "it moved while the text beside it changed";
    app.person.Click("LED lights");
    EXPECT_EQ(app.link->Take().front().at(6), 0);
}

TEST(CockpitTest, ThePolicyGivesWayToEveryManualInput) {
    App app(/*locked=*/true);
    app.Enable();
    app.person.Click("Hold heading");
    EXPECT_FALSE(app.Helm().assist_on) << "the motors are locked";
    app.Report(false);
    app.NextFrame();
    app.person.Click("Hold heading");
    EXPECT_TRUE(app.Helm().assist_on);
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Auto-turn up to 50% when idle"));

    for (const ImGuiKey key : {ImGuiKey_W, ImGuiKey_A, ImGuiKey_S, ImGuiKey_D, ImGuiKey_R, ImGuiKey_F}) {
        app.Hold(key);
        EXPECT_EQ(app.Helm().assist_status, "Manual");
        app.Release(key);
        EXPECT_EQ(app.Helm().assist_status, "Acquiring");
    }
    // Opposite keys cancel each other, but a person is steering.
    app.person.Hold(ImGuiKey_A);
    app.Hold(ImGuiKey_D);
    EXPECT_EQ(app.Helm().axes, kNeutral);
    EXPECT_EQ(app.Helm().assist_status, "Manual");
    app.person.Release(ImGuiKey_A);
    app.Release(ImGuiKey_D);

    // The policy waits until the mouse is up, even if it has left the button.
    app.person.MoveTo(app.person.Find("Forward  W"));
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().assist_status, "Manual");
    app.person.MoveTo({3.0F, 3.0F});
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kNeutral);
    EXPECT_EQ(app.Helm().assist_status, "Manual");
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().assist_status, "Acquiring");
    app.NextFrame();
    EXPECT_EQ(app.Helm().assist_status, "Holding");

    // It stays off after the operator has left the controls.
    app.window().input.focused = false;
    app.NextFrame();
    EXPECT_FALSE(app.Helm().assist_on);
    app.window().input.focused = true;
    app.Enable();
    EXPECT_FALSE(app.Helm().assist_on);
}

TEST(CockpitTest, ThePolicyNeedsItsMeasurements) {
    App app(/*locked=*/false);
    app.policy_ready = false;
    app.Enable();
    app.person.Click("Hold heading");
    EXPECT_FALSE(app.Helm().assist_on);
    EXPECT_TRUE(app.person.Sees("Keep still 2 s"));
}

TEST(CockpitTest, ThePolicyLimitIsIndependentOfTheStickStrength) {
    App app(/*locked=*/false);
    EXPECT_EQ(app.Helm().assist_limit_percent, 50);
    for (const int percent : kAssistLimits) {
        app.ClickPolicyLimit(percent);
        EXPECT_EQ(app.Helm().assist_limit_percent, percent);
        EXPECT_EQ(app.Helm().strength_percent, 25);
    }
    app.Enable();
    app.person.Hold(ImGuiKey_A);
    app.Hold(ImGuiKey_D);
    app.ClickPolicyLimit(25);
    EXPECT_EQ(app.Helm().assist_limit_percent, 75) << "it changed while a person was steering";
    app.person.Release(ImGuiKey_A);
    app.Release(ImGuiKey_D);
    app.ClickPolicyLimit(25);
    app.person.Click("75%");
    EXPECT_EQ(app.Helm().assist_limit_percent, 25);
    EXPECT_EQ(app.Helm().strength_percent, 75);

    app.person.Click("Hold heading");
    app.ClickPolicyLimit(75);
    EXPECT_EQ(app.Helm().assist_limit_percent, 25) << "it changed while the policy was steering";
    app.person.Click("Hold heading");
    app.ClickPolicyLimit(75);
    EXPECT_EQ(app.Helm().assist_limit_percent, 75);
}

// ---- The motors --------------------------------------------------------------------------

TEST(CockpitTest, UnlockingAsksFirst) {
    App app(/*locked=*/true);
    app.person.Click("Unlock motors…");
    app.person.Click("Cancel");
    EXPECT_FALSE(app.Helm().motors.pending);
    TakeAll(app.rest().events);
    app.person.Click("Unlock motors…");
    EXPECT_FALSE(app.Helm().motors.pending);
    app.person.Click("Confirm and unlock");
    EXPECT_TRUE(app.Helm().motors.pending);
    EXPECT_FALSE(app.Helm().motors.motion_permitted) << "the rover has not confirmed it";

    std::vector<std::string_view> events;
    for (const Event& event : TakeAll(app.rest().events)) {
        events.push_back(Name(event));
    }
    // The state is first "Unlock queued" and then "Unlock sent".
    EXPECT_THAT(events, ElementsAre("unlock_intent", "motor_requested", "motor_state", "motor_written", "motor_state"));
}

TEST(CockpitTest, NoKeyCanConfirmTheUnlock) {
    for (const ImGuiKey key : {ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_Escape}) {
        App app(/*locked=*/true);
        app.person.Click("Unlock motors…");
        app.NextFrame();
        EXPECT_TRUE(app.person.Sees("Confirm and unlock"));
        app.person.Press(key);
        EXPECT_FALSE(app.person.Sees("Confirm and unlock")) << ImGui::GetKeyName(key);
        EXPECT_FALSE(app.Helm().motors.pending) << ImGui::GetKeyName(key);
    }
}

TEST(CockpitTest, LockingDoesNotAsk) {
    App app(/*locked=*/false);
    app.Enable();
    app.person.Click("Lock motors");
    EXPECT_TRUE(app.Helm().motors.pending);
    EXPECT_EQ(app.Helm().motors.label, "Lock sent");
    EXPECT_FALSE(app.Helm().enabled);
}

TEST(CockpitTest, TheUnlockQuestionBelongsToOneConnection) {
    for (const bool reconnected : {false, true}) {
        App app(/*locked=*/true);
        app.person.Click("Unlock motors…");
        app.NextFrame();
        EXPECT_TRUE(app.person.Sees("Confirm and unlock"));
        if (reconnected) {
            ++app.rover.generation;
        } else {
            app.rover.connected = false;
        }
        app.NextFrame();
        app.NextFrame();
        EXPECT_FALSE(app.person.Sees("Confirm and unlock"));
        EXPECT_EQ(app.person.Sees("Offline"), !reconnected);
        EXPECT_FALSE(app.Helm().motors.pending);
    }
}

// ---- What it shows -----------------------------------------------------------------------

TEST(CockpitTest, ShowsWhetherThePictureIsLive) {
    App app(/*locked=*/true);
    EXPECT_TRUE(app.person.Sees("Waiting for video"));
    EXPECT_TRUE(app.person.Sees("Connecting to camera…"));
    app.rest().camera_status.Publish({"The camera does not answer"});
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("The camera does not answer"));

    app.rest().camera_frame.Publish({.at = app.Now(), .id = 7, .width = 4, .height = 2, .rgb = Bytes(4 * 2 * 3)});
    app.NextFrame();
    EXPECT_EQ(app.window().picture_id, 7U);
    EXPECT_TRUE(app.person.Sees("Live"));
    EXPECT_TRUE(app.person.Sees("4 × 2   ·   7 frames"));
    app.Wait(1s);
    EXPECT_FALSE(app.person.Sees("Live"));
    EXPECT_TRUE(app.person.Sees("Feed stalled · last frame"));
}

TEST(CockpitTest, OldReportsKeepTheirAgeAndMissingSpeedsAreNotZero) {
    App app(/*locked=*/true);
    app.rover.board.in_water = Report<bool>{false, app.Now() - 6s};
    app.rover.board.motor_rpm = {Report<std::uint16_t>{0, app.Now()}, Report<std::uint16_t>{400, app.Now() - 6s},
                                 Report<std::uint16_t>{240, app.Now()}};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Last water report · dry · 6 s ago"));
    EXPECT_TRUE(app.person.Sees("Motor RPM · 0 / — / 240"));
    EXPECT_TRUE(app.person.Sees("Mac sent · No stick frame sent"));
    EXPECT_TRUE(app.person.Sees("Rover echoed · No echo received"));
}

TEST(CockpitTest, RollExpiresAndDepthHoldFollowsTheRover) {
    App app(/*locked=*/true);
    app.rover.board.depth_hold = true;
    app.rover.board.roll_rad = Report<float>{-0.5F, app.Now()};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Roll · -28.6°     Depth hold · On"));
    app.rover.board.depth_hold = false;
    app.rover.board.roll_rad = Report<float>{0.0F, app.Now()};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Roll · +0.0°     Depth hold · Off"));
    app.rover.board.depth_hold.reset();
    app.Wait(2s);
    EXPECT_TRUE(app.person.Sees("Roll · —     Depth hold · —"));
}

TEST(CockpitTest, LongTextsStillFit) {
    App app(/*locked=*/false);
    const StickReport sticks{.at = app.Now(), .axes = {-750, 750, 750, 0}};
    app.rover.board.stick_echo = app.rover.board.last_directional_echo = sticks;
    app.rover.board.light_percent = Report<int>{100, app.Now()};
    app.rover.board.motor_rpm.fill(Report<std::uint16_t>{65535, app.Now()});
    app.recorder.error =
        "Could not start recording · Could not create /Volumes/An external disk with a long name/Dives in "
        "December 2026/Biscayne Bay: No space left on device";
    app.recorder.last = {.directory = "/dives/1",
                         .detail =
                             "partial · 0 candidates · 0 active · 0 marks · The disk was too slow: 1234 pictures and "
                             "5678 rover messages were lost · 2 camera interruption(s)",
                         .needs_review = true};
    app.person.Click("Unlock motors…");
    app.person.Click("Cancel");
    app.recorder.error.clear();
    app.recorder.notes.site = std::string(200, 'W');
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("partial · 0 candidates · 0 active"));
}

TEST(CockpitTest, SaysHowToWatchWithLichtblickAndWhoDoes) {
    App app(/*locked=*/true);
    EXPECT_FALSE(app.person.Sees("Lichtblick"));
    app.rest().lichtblick.Publish({.address = "ws://localhost:8765", .viewers = 0, .error = {}});
    app.person.MoveTo(app.person.Find("Lichtblick"));
    app.Wait(1s);
    EXPECT_TRUE(app.person.Sees("To watch live, ")) << app.person.Screen();
    app.rest().lichtblick.Publish({.address = "ws://localhost:8765", .viewers = 2, .error = {}});
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Lichtblick · 2"));
    app.rest().lichtblick.Publish({.address = {}, .viewers = 0, .error = "Another program uses port 8765"});
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Another program uses port 8765"));
}

// ---- Recording ---------------------------------------------------------------------------

TEST(CockpitTest, RecordsAndMarksMoments) {
    App app(/*locked=*/true);
    app.person.Click("●  Record locally");
    EXPECT_THAT(app.TakeRecorderCommands<StartRecording>(), ::testing::SizeIs(1));
    const Time start = app.Now();
    app.recorder.active = {
        .start = start, .directory = "/dives/1", .video_bytes = 12'000'000, .imu_messages = 34, .coverage = {}};
    app.recorder.active->coverage.waiting = "Waiting for video";
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("12 MB  ·  34 IMU"));
    EXPECT_TRUE(app.person.Sees("Waiting for video"));

    app.person.Click("1  Sync");
    app.person.Press(ImGuiKey_2);
    app.person.Press(ImGuiKey_Keypad3);
    EXPECT_TRUE(app.person.Sees("00:00  3  Depart"));
    std::vector<std::string> kinds;
    for (const AddMark& mark : app.TakeRecorderCommands<AddMark>()) {
        EXPECT_EQ(mark.dive_start, start);
        kinds.push_back(mark.kind);
    }
    EXPECT_THAT(kinds, ElementsAre("sync", "pass", "depart"));

    app.person.Click("Unlock motors…");
    app.person.Press(ImGuiKey_4);
    EXPECT_THAT(app.TakeRecorderCommands<AddMark>(), IsEmpty()) << "a question is open";
    app.person.Click("Cancel");
    app.person.Click("■  Stop recording");
    EXPECT_THAT(app.TakeRecorderCommands<StopRecording>(), ::testing::SizeIs(1));
}

TEST(CockpitTest, TypingNotesNeverSteers) {
    App app(/*locked=*/false);
    app.Enable();
    app.Hold(ImGuiKey_W);
    app.person.Click("Dive setup…");
    EXPECT_FALSE(app.Helm().enabled);
    app.Release(ImGuiKey_W);
    app.person.Click("Pool • lane 1 or reef • bend A");
    app.person.Hold(ImGuiKey_D);
    app.person.Type("Deep reef");
    EXPECT_EQ(app.Helm().axes, kNeutral);
    app.Release(ImGuiKey_D);
    app.person.Click("Visibility, current, trim, changes to the camera");
    std::string long_note;
    for (int i = 0; i < 250; ++i) {
        long_note += "é";
    }
    app.person.Type(long_note);
    app.person.Click("Save setup");
    EXPECT_FALSE(app.Helm().enabled);
    const std::vector<SetDiveNotes> saved = app.TakeRecorderCommands<SetDiveNotes>();
    ASSERT_THAT(saved, ::testing::SizeIs(1));
    EXPECT_EQ(saved[0].notes.site, "Deep reef");
    EXPECT_EQ(saved[0].notes.notes, long_note.substr(0, 200 * std::string("é").size()));
}

TEST(CockpitTest, TheRecordingFolderHasToBeAnAbsolutePath) {
    App app(/*locked=*/true);
    app.person.Click("Folder…");
    app.person.Click("/dives");
    app.person.Press(ImGuiKey_Home);
    app.person.Press(ImGuiKey_Delete);
    app.person.Click("Done");
    EXPECT_TRUE(app.person.Sees("Done"));
    EXPECT_THAT(app.TakeRecorderCommands<SetRecordingFolder>(), IsEmpty());
    app.person.Click("dives");
    app.person.Press(ImGuiKey_Home);
    app.person.Type("/deep ");
    app.person.Click("Done");
    const std::vector<SetRecordingFolder> chosen = app.TakeRecorderCommands<SetRecordingFolder>();
    ASSERT_THAT(chosen, ::testing::SizeIs(1));
    EXPECT_EQ(chosen[0].folder, "/deep dives");
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Done"));

    app.person.Click("Folder…");
    app.person.Press(ImGuiKey_Escape);
    EXPECT_FALSE(app.person.Sees("Done"));
    EXPECT_THAT(app.TakeRecorderCommands<SetRecordingFolder>(), IsEmpty());
}

}  // namespace
}  // namespace xiaobots::powerray
