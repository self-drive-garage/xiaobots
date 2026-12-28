#include "platform/powerray/cockpit/cockpit.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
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
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/testing_link.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/dag.hpp"
#include "robotics/runtime/executor.hpp"
#include "robotics/runtime/graph.hpp"
#include "robotics/runtime/testing/bench.hpp"

// A person uses the real window, in its smallest size, together with the real helm. The test
// plays the rest of the app: the rover, the camera, the policy, the recorder and a controller.

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;
using runtime::testing::TakeAll;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

constexpr Axes kCentered;
constexpr Axes kForward = {.forward = 1};

// Where a controller's stick can be.
constexpr Thumbstick kUp = {.x = 0.0, .y = 1.0};
constexpr Thumbstick kDown = {.x = 0.0, .y = -1.0};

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
    runtime::Queue<HelmCommand> commands{ports_, "commands", kCapacity};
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
                    "commands": "cockpit.commands",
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
    /// The rover is under water and does what it is told, unless a test changes that.
    explicit App(bool unlocked = false) : motors_unlocked(unlocked) {
        rover.connected = true;
        rover.connection = rover.generation = 1;
        rover.board.speed_gear = {SpeedGear::kLow, Now()};
        rover.board.in_water = {true, Now()};
        rest_->rover_info.Publish(SourceInfo{.simulated = false, .address = {}, .transport = {}, .interface = "en0"});
        rest_->writer.Publish({.connection = 1, .link = link});
        recorder.folder = "/dives";
        recorder.free_bytes = 200'000'000'000;
        Wait(500ms);
    }

    Time Now() const { return clock_.Now(); }

    /// The window is drawn once more. The rest of the app keeps talking meanwhile.
    void NextFrame() {
        AnswerAsTheRover();
        rest_->rover.Publish(rover);
        rest_->recorder.Publish(recorder);
        rest_->proposal.Publish({.at = Now(),
                                 .engagement = Helm().engagement,
                                 .ready = policy_ready,
                                 .motion = {},
                                 .error_deg = 0.0F,
                                 .source = "heading_hold",
                                 .status = policy_ready ? "On course" : "No heading from the rover"});
        run_.RunUntil(Now() + 25ms);
        EXPECT_THAT(UnreadableTexts(window()), IsEmpty());
    }
    void Wait(Time duration) {
        for (const Time end = Now() + duration; Now() < end && !stopped();) {
            NextFrame();
        }
    }

    // ---- What happened
    testing::PretendWindow& window() const { return *window_; }
    HelmState Helm() const {
        const auto state = rest_->helm.Get();
        return state ? *state : HelmState{};
    }
    bool stopped() const { return stop_.stop_requested(); }
    RestOfTheApp& rest() const { return *rest_; }
    /// The messages of this type that went to the rover. Forgets all others since the last call.
    std::vector<Bytes> TakeSent(Id id) {
        std::vector<Bytes> found = std::exchange(sent_, {});
        std::erase_if(found, [id](const Bytes& frame) { return testing::IdOf(frame) != id; });
        return found;
    }
    /// The commands of this type to the helm. Forgets all others since the last call.
    template <class What>
    std::vector<What> TakeCommands() {
        std::vector<What> found;
        for (const HelmCommand& command : TakeAll(rest_->commands)) {
            if (const auto* what = std::get_if<What>(&command)) {
                found.push_back(*what);
            }
        }
        return found;
    }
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
    /// Up to the moment when the keys move the rover.
    void StartDive() {
        person.Click("Start dive");
        person.Click("Yes, start the motors");
        Wait(100ms);
        EXPECT_TRUE(Helm().can_move) << person.Screen();
        EXPECT_TRUE(person.Sees("Driving"));
    }
    void Hold(ImGuiKey key) {
        person.Hold(key);
        NextFrame();
    }
    void Release(ImGuiKey key) {
        person.Release(key);
        NextFrame();
    }
    void Focus(bool focused) {
        window().input.focused = focused;
        NextFrame();
    }
    /// The connected controller. If there is none, one comes.
    Gamepad& Controller() {
        std::optional<Gamepad>& gamepad = window().input.gamepad;
        if (!gamepad) {
            gamepad = Gamepad{.name = "PS4 Controller", .left = {}, .right = {}, .held = {}};
        }
        return *gamepad;
    }
    void Sticks(Thumbstick left, Thumbstick right = {}) {
        Controller().left = left;
        Controller().right = right;
        NextFrame();
    }
    void Hold(PadButton button) { HoldFor(button, 25ms); }
    void HoldFor(PadButton button, Time duration) {
        Controller().held.insert(button);
        Wait(duration);
    }
    void Release(PadButton button) {
        Controller().held.erase(button);
        NextFrame();
    }
    void Press(PadButton button, Time duration = 25ms) {
        HoldFor(button, duration);
        Release(button);
    }
    void LoseTheController() {
        window().input.gamepad.reset();
        NextFrame();
    }
    void CloseWindow() {
        window().input.close_requested = true;
        NextFrame();
    }
    /// The connection breaks off, and with it goes everything that the rover has reported.
    void LoseTheRover() {
        talks = false;
        rover.board = {};
        ++rover.generation;
        Wait(50ms);
    }
    void FindTheRoverAgain() {
        talks = true;
        rover.board.speed_gear = {SpeedGear::kMedium, Now()};
        Wait(50ms);
    }

    RoverState rover;
    bool motors_unlocked;
    bool obeys = true;
    bool talks = true;
    RecorderState recorder;
    bool policy_ready = true;
    std::shared_ptr<testing::FakeLink> link = std::make_shared<testing::FakeLink>();

private:
    void AnswerAsTheRover() {
        for (Bytes& frame : link->Take()) {
            const std::uint8_t sequence = frame.at(2);
            if (obeys && frame == mavlink::EncodeMotorLock(sequence, false)) {
                motors_unlocked = true;
            } else if (obeys && frame == mavlink::EncodeMotorLock(sequence, true)) {
                motors_unlocked = false;
            }
            for (const SpeedGear gear : kSpeedGears) {
                if (obeys && frame == mavlink::EncodeSpeedGear(sequence, gear)) {
                    rover.board.speed_gear->value = gear;
                }
            }
            sent_.push_back(std::move(frame));
        }
        if (!talks) {
            return;
        }
        rover.board.heartbeat = rover.board.any_message = Now();
        rover.board.motors_unlocked = {motors_unlocked, Now()};
        rover.board.speed_gear->at = Now();
    }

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

    std::vector<Bytes> sent_;
    RestOfTheApp* rest_ = nullptr;
    testing::PretendWindow* window_ = nullptr;
    runtime::ManualClock clock_{10s};  // Leaves room for reports from earlier.
    std::stop_source stop_;
    runtime::Graph graph_{Dag(), Components(), clock_, stop_};
    runtime::VirtualTimeRun run_{graph_, clock_, stop_};

public:
    testing::Person person{window(), [this] { NextFrame(); }};
};

// ---- Starting and ending a dive ------------------------------------------------------------

TEST(CockpitTest, OneClickAndOneAnswerStartADive) {
    App app;
    EXPECT_EQ(app.window().title(), "PowerRay Test");
    EXPECT_TRUE(app.person.Sees("Motors off"));
    app.person.Click("Start dive");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Start the motors?"));
    EXPECT_THAT(app.TakeSent(Id::PvCommand), IsEmpty()) << "nobody has said yes yet";
    std::vector<std::string_view> events;
    std::ranges::transform(TakeAll(app.rest().events), std::back_inserter(events),
                           [](const Event& event) { return Name(event); });
    EXPECT_THAT(events, ElementsAre("unlock_intent"));

    app.obeys = false;
    app.person.Click("Yes, start the motors");
    EXPECT_TRUE(app.person.Sees("Starting"));
    EXPECT_FALSE(app.Helm().can_move);
    app.motors_unlocked = true;
    app.Wait(100ms);
    EXPECT_TRUE(app.person.Sees("Driving"));
    EXPECT_TRUE(app.Helm().can_move);
}

TEST(CockpitTest, NoKeyCanStartTheMotors) {
    App app;
    for (const ImGuiKey key : {ImGuiKey_Enter, ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_Escape}) {
        app.person.Click("Start dive");
        app.NextFrame();
        EXPECT_TRUE(app.person.Sees("Start the motors?"));
        app.person.Press(key);
        EXPECT_FALSE(app.person.Sees("Start the motors?")) << ImGui::GetKeyName(key);
        EXPECT_FALSE(app.Helm().steering) << ImGui::GetKeyName(key);
        app.Wait(500ms);  // Otherwise the next click would be part of a double click.
    }
    app.person.Click("Start dive");
    app.person.Click("Not yet");
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Start the motors?"));
    EXPECT_THAT(app.TakeSent(Id::PvCommand), IsEmpty());
}

TEST(CockpitTest, TheStartQuestionBelongsToOneConnection) {
    App app;
    app.person.Click("Start dive");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Start the motors?"));
    ++app.rover.generation;
    app.Wait(50ms);
    EXPECT_FALSE(app.person.Sees("Start the motors?"));

    app.rover.connected = false;
    app.Wait(50ms);
    EXPECT_TRUE(app.person.Sees("Not connected"));
    app.person.Click("Start dive");
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Start the motors?"));
}

TEST(CockpitTest, SaysWhyTheMotorsDidNotStart) {
    App app;
    app.obeys = false;
    app.person.Click("Start dive");
    app.person.Click("Yes, start the motors");
    app.rover.board.refusal = {"NOT INTO WATER", app.Now()};
    app.Wait(50ms);
    EXPECT_TRUE(app.person.Sees("The rover says that it is not in the water.")) << app.person.Screen();
    EXPECT_TRUE(app.person.Sees("Motors off"));
    EXPECT_TRUE(app.person.Sees("Start dive"));
}

TEST(CockpitTest, EndingADiveTakesOneClickAndADoubleClickDoesNotStartAnother) {
    App app;
    app.StartDive();
    app.Hold(ImGuiKey_W);
    app.person.Click("End dive");
    EXPECT_FALSE(app.Helm().steering);
    app.person.HoldMouse();
    app.NextFrame();
    app.person.ReleaseMouse();
    app.Wait(100ms);
    EXPECT_TRUE(app.person.Sees("Motors off"));
    EXPECT_FALSE(app.motors_unlocked);
    EXPECT_FALSE(app.person.Sees("Start the motors?"));
}

TEST(CockpitTest, TakesOverWhenTheMotorsAreOnAlready) {
    App app(/*unlocked=*/true);
    EXPECT_TRUE(app.person.Sees("Motors on"));
    EXPECT_TRUE(app.person.Sees("The motors are on, but the laptop does not steer."));
    app.person.Click("Take over");
    app.Wait(50ms);
    EXPECT_TRUE(app.person.Sees("Driving"));
    EXPECT_THAT(app.TakeCommands<TakeOver>(), SizeIs(1)) << "another command could switch the motors on";
    EXPECT_THAT(app.TakeSent(Id::PvCommand), IsEmpty()) << "the motors are on, so there is nothing to ask";
}

TEST(CockpitTest, SwitchesMotorsOffThatWereOnAlready) {
    App app(/*unlocked=*/true);
    app.person.Click("End dive");
    app.Wait(50ms);
    EXPECT_FALSE(app.motors_unlocked);
    EXPECT_TRUE(app.person.Sees("Motors off"));
}

TEST(CockpitTest, ASilentRoverCanStillBeSentALock) {
    App app;
    app.StartDive();
    app.TakeSent(Id::PvCommand);
    app.LoseTheRover();
    EXPECT_TRUE(app.person.Sees("Not connected"));
    EXPECT_TRUE(app.person.Sees("The connection to the rover broke off.")) << app.person.Screen();
    app.person.Click("End dive");
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1));
    EXPECT_TRUE(app.person.Sees("Ending"));
    EXPECT_FALSE(app.person.Sees("End dive"));
    app.Wait(3s);
    EXPECT_TRUE(app.person.Sees("The rover did not confirm that its motors are locked.")) << app.person.Screen();
    app.person.Click("End dive");
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1)) << "it can be tried again";
    app.Wait(3s);

    app.CloseWindow();
    app.NextFrame();
    EXPECT_FALSE(app.stopped());
    EXPECT_TRUE(app.person.Sees("The motors may still be on"));
    app.person.Click("Close anyway");
    EXPECT_TRUE(app.stopped());
}

// ---- Steering --------------------------------------------------------------------------------

TEST(CockpitTest, HeldKeysMoveTheRover) {
    App app;
    app.StartDive();
    for (const ImGuiKey key : {ImGuiKey_W, ImGuiKey_A, ImGuiKey_R}) {
        app.person.Hold(key);
    }
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = 1, .right = -1, .up = 1}));
    app.NextFrame();
    EXPECT_THAT(app.person.Lit(), ElementsAre("Forward", "Left", "Rise", "75%", "Medium"));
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
    EXPECT_EQ(app.Helm().axes, kCentered);
}

TEST(CockpitTest, SpaceAndEscapeStopAndTheNextKeyMovesAgain) {
    App app;
    app.StartDive();
    for (const ImGuiKey stop : {ImGuiKey_Space, ImGuiKey_Escape}) {
        app.Hold(ImGuiKey_W);
        EXPECT_EQ(app.Helm().axes, kForward);
        app.person.Press(stop);
        EXPECT_EQ(app.Helm().axes, kCentered) << "W is still held";
        EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
        app.Release(ImGuiKey_W);
        app.Hold(ImGuiKey_W);
        EXPECT_EQ(app.Helm().axes, kForward) << "it moves again without another start";
        app.Release(ImGuiKey_W);
    }
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1)) << "only the unlock at the start";
}

TEST(CockpitTest, AClickOnStopStopsKeysAndPolicy) {
    App app;
    app.StartDive();
    app.Hold(ImGuiKey_W);
    app.person.Click("Stop");
    EXPECT_EQ(app.Helm().axes, kCentered) << "W is still held";
    app.Release(ImGuiKey_W);
    app.person.Click("Hold heading");
    EXPECT_TRUE(app.Helm().assist_on);
    app.person.MoveTo(app.person.Find("Stop"));
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_FALSE(app.Helm().assist_on);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kCentered) << "the mouse still holds it";
    app.person.ReleaseMouse();
    app.NextFrame();
    app.Release(ImGuiKey_W);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, AKeyOnTheScreenMovesTheRoverUntilTheMouseLeavesIt) {
    App app;
    app.StartDive();
    const ImVec2 key = app.person.Find("Right");
    app.person.MoveTo(key);
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, Axes{.right = 1});
    app.person.MoveTo({3.0F, 3.0F});
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kCentered);
    app.person.MoveTo(key);
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kCentered) << "coming back is not a new press";
    app.person.ReleaseMouse();
    app.NextFrame();
    app.person.HoldMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, Axes{.right = 1});
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kCentered);
}

TEST(CockpitTest, AKeyThatIsHeldDuringTheStartDoesNotMoveTheRover) {
    App app;
    app.person.Click("Start dive");
    app.Hold(ImGuiKey_W);
    app.person.Click("Yes, start the motors");
    app.Wait(200ms);
    EXPECT_TRUE(app.motors_unlocked);
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
    app.Release(ImGuiKey_W);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, AKeyBeforeTheDiveSaysWhatIsMissing) {
    App app;
    app.person.Press(ImGuiKey_W);
    EXPECT_TRUE(app.person.Sees("The motors are off. Start the dive first."));
    EXPECT_FALSE(app.Helm().steering);
    app.Wait(4s);
    EXPECT_FALSE(app.person.Sees("The motors are off. Start the dive first."));
}

// On 2026-12-27 a click beside the window and the Shift key each ended the control for good.
TEST(CockpitTest, AnotherWindowInFrontOnlyPausesTheDive) {
    App app;
    app.StartDive();
    app.Hold(ImGuiKey_W);
    app.Focus(false);
    app.Wait(5s);
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_TRUE(app.Helm().steering) << "the rover still gets centered sticks";
    EXPECT_TRUE(app.person.Sees("Paused"));
    EXPECT_TRUE(app.person.Sees("Paused: another window is in front. Click this one to go on."));
    app.Release(ImGuiKey_W);
    app.Focus(true);
    app.Wait(500ms);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1)) << "only the unlock at the start";
}

TEST(CockpitTest, AKeyThatIsHeldWhenTheWindowComesBackHasToBeLetGo) {
    App app;
    app.StartDive();
    app.Hold(ImGuiKey_W);
    app.Focus(false);
    app.Release(ImGuiKey_W);  // GLFW says so, although the key is still down.
    app.Focus(true);
    app.Wait(100ms);
    app.person.Hold(ImGuiKey_W);  // macOS repeats the key, and GLFW calls it a new press.
    for (int i = 0; i < 40; ++i) {
        app.NextFrame();
        EXPECT_EQ(app.Helm().axes, kCentered);
    }
    EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
    app.Release(ImGuiKey_W);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, ShiftDoesNotMatterAndOtherModifiersOnlyPause) {
    App app;
    app.StartDive();
    app.Hold(ImGuiMod_Shift);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
    app.Release(ImGuiMod_Shift);
    EXPECT_EQ(app.Helm().axes, kForward);
    for (const ImGuiKey modifier : {ImGuiMod_Ctrl, ImGuiMod_Super, ImGuiMod_Alt}) {
        app.Hold(modifier);
        EXPECT_EQ(app.Helm().axes, kCentered);
        EXPECT_TRUE(app.Helm().steering);
        app.Release(modifier);
        app.Release(ImGuiKey_W);
        app.Hold(ImGuiKey_W);
        EXPECT_EQ(app.Helm().axes, kForward);
    }
}

TEST(CockpitTest, PowerChangesWithAClickOrAKeyAlsoWhileMoving) {
    App app;
    EXPECT_EQ(app.Helm().strength_percent, 75);
    app.person.Click("100%");
    EXPECT_EQ(app.Helm().strength_percent, 100);
    app.StartDive();
    app.Hold(ImGuiKey_W);
    app.Wait(100ms);
    EXPECT_EQ(testing::SticksIn(app.TakeSent(Id::ManualControl).back()), Motion{.forward = 1000});
    app.person.Press(ImGuiKey_Minus);
    app.person.Press(ImGuiKey_KeypadSubtract);
    app.Wait(100ms);
    EXPECT_EQ(testing::SticksIn(app.TakeSent(Id::ManualControl).back()), Motion{.forward = 500});
    app.person.Press(ImGuiKey_Equal);
    EXPECT_EQ(app.Helm().strength_percent, 75);
    for (int i = 0; i < 5; ++i) {
        app.person.Press(ImGuiKey_KeypadAdd);
    }
    EXPECT_EQ(app.Helm().strength_percent, 100);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, TheGearIsAButtonAndTheRoverHasToConfirmIt) {
    App app;
    app.StartDive();
    EXPECT_EQ(app.rover.board.speed_gear->value, SpeedGear::kMedium) << "it starts in Low by itself";
    app.person.Click("High");
    app.Wait(50ms);
    EXPECT_EQ(app.rover.board.speed_gear->value, SpeedGear::kHigh);
    app.obeys = false;
    app.person.Click("Low");
    app.Wait(6s);
    EXPECT_TRUE(app.person.Sees("The rover does not take the gear Low. It stays in High.")) << app.person.Screen();
}

// ---- With a controller -------------------------------------------------------------------------

/// What the window says about the keys and buttons for its own buttons, such as "Lights: L".
std::vector<std::string> Prompts(const App& app) {
    std::vector<std::string> prompts;
    for (const ui::Shown& shown : app.window().shown()) {
        if (!shown.press.empty()) {
            prompts.push_back(shown.text + ": " + shown.press);
        }
    }
    return prompts;
}

TEST(CockpitTest, AWholeDiveWorksWithTheControllerAlone) {
    App app;
    app.Sticks({});
    EXPECT_TRUE(app.person.Sees("Controller"));
    app.Press(PadButton::kOptions);
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Start the motors?"));
    app.Press(PadButton::kCross, 1100ms);
    app.Wait(100ms);
    EXPECT_TRUE(app.person.Sees("Driving")) << app.person.Screen();

    app.Sticks({.x = 0.35, .y = 0.55}, kDown);
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = 0.5, .right = 0.25, .up = -1.0}));
    app.Wait(100ms);
    EXPECT_EQ(testing::SticksIn(app.TakeSent(Id::ManualControl).back()),
              (Motion{.forward = 375, .right = 188, .up = -750}));
    EXPECT_THAT(app.person.Lit(), ElementsAre("Forward", "Turn", "Dive", "75%", "Medium"));
    app.Sticks({});
    EXPECT_EQ(app.Helm().axes, kCentered);

    app.HoldFor(PadButton::kOptions, 5s);
    app.Release(PadButton::kOptions);
    EXPECT_TRUE(app.person.Sees("Motors off"));
    EXPECT_FALSE(app.motors_unlocked);
    EXPECT_FALSE(app.person.Sees("Start the motors?")) << "it was one press";
}

TEST(CockpitTest, NoShortPressOfTheControllerSwitchesTheMotors) {
    App app;
    app.Sticks({});
    app.Hold(PadButton::kCross);
    app.Press(PadButton::kOptions);
    app.Wait(2s);
    EXPECT_TRUE(app.person.Sees("Start the motors?"));
    EXPECT_FALSE(app.Helm().steering) << "it was held before the question came";
    app.Release(PadButton::kCross);
    for (int i = 0; i < 5; ++i) {
        app.Press(PadButton::kCross, 900ms);
    }
    EXPECT_TRUE(app.person.Sees("Start the motors?"));
    EXPECT_FALSE(app.Helm().steering);
    app.HoldFor(PadButton::kCross, 500ms);
    app.Focus(false);
    app.Release(PadButton::kCross);
    app.HoldFor(PadButton::kCross, 2s);
    EXPECT_FALSE(app.Helm().steering) << "nobody may see the question behind another window";
    EXPECT_TRUE(app.person.Sees("Click this window first"));
    app.Focus(true);
    app.Wait(2s);
    EXPECT_FALSE(app.Helm().steering) << "all of the press has to be in front of the pilot";
    app.Release(PadButton::kCross);
    app.Press(PadButton::kCircle);
    EXPECT_FALSE(app.person.Sees("Start the motors?"));
    EXPECT_THAT(app.TakeSent(Id::PvCommand), IsEmpty());

    app.StartDive();
    for (int i = 0; i < 5; ++i) {
        app.Press(PadButton::kOptions, 900ms);
        app.Press(PadButton::kOptions);
    }
    EXPECT_TRUE(app.Helm().can_move);
}

TEST(CockpitTest, NotYetWinsAlsoAtTheMomentWhenTheMotorsWouldStart) {
    for (const Time held : {900ms, 925ms, 950ms}) {
        App app;
        app.Sticks({});
        app.Press(PadButton::kOptions);
        app.person.MoveTo(app.person.Find("Not yet"));
        app.HoldFor(PadButton::kCross, held + 25ms);
        app.person.HoldMouse();
        app.NextFrame();
        app.person.ReleaseMouse();
        app.Wait(100ms);
        EXPECT_FALSE(app.person.Sees("Start the motors?"));
        EXPECT_FALSE(app.Helm().steering) << held.count();
    }
}

TEST(CockpitTest, AShortPressTakesTheSticksFromTheHandset) {
    App app(/*unlocked=*/true);
    app.Sticks({});
    app.NextFrame();
    EXPECT_THAT(Prompts(app), Contains("Take over: Press OPTIONS"));
    EXPECT_THAT(Prompts(app), Contains("End dive: Hold OPTIONS"));
    app.Press(PadButton::kOptions, 700ms);
    EXPECT_FALSE(app.Helm().steering) << "a long press that was broken off";
    app.Focus(false);
    app.Press(PadButton::kOptions);
    EXPECT_FALSE(app.Helm().steering) << "nobody may see this window";
    app.NextFrame();
    EXPECT_THAT(Prompts(app), Not(Contains("Take over: Press OPTIONS")));
    app.Focus(true);
    app.Press(PadButton::kOptions);
    app.Wait(50ms);
    EXPECT_TRUE(app.person.Sees("Driving"));
    EXPECT_THAT(app.TakeCommands<TakeOver>(), SizeIs(1)) << "another command could switch the motors on";
}

TEST(CockpitTest, ALongPressEndsWhatTheHandsetHasStarted) {
    App app(/*unlocked=*/true);
    app.Sticks({});
    app.Focus(false);
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_TRUE(app.person.Sees("Motors off"));
    EXPECT_FALSE(app.motors_unlocked);
    EXPECT_THAT(app.TakeSent(Id::ManualControl), IsEmpty()) << "the laptop never had the sticks";
}

TEST(CockpitTest, TheControllerCanLockASilentRoverFromBehindAnotherWindow) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.TakeSent(Id::PvCommand);
    app.Focus(false);
    app.LoseTheRover();
    EXPECT_TRUE(app.person.Sees("Not connected"));
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1));
}

TEST(CockpitTest, MotorsThatAreAboutToStartDoNotCountAsOff) {
    // The pilot gives the sticks to the handset before the rover has answered.
    App app;
    app.Sticks({});
    app.obeys = false;
    app.person.Click("Start dive");
    app.person.Click("Yes, start the motors");
    app.person.Click("Details");
    app.person.Click("Give the sticks to the handset");
    app.Wait(50ms);
    EXPECT_FALSE(app.Helm().steering);
    EXPECT_TRUE(app.person.Sees("Starting")) << app.person.Screen();
    EXPECT_FALSE(app.person.Sees("Start dive"));

    app.CloseWindow();
    app.NextFrame();
    EXPECT_FALSE(app.stopped());
    app.person.Click("Go on driving");

    app.TakeSent(Id::PvCommand);
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_THAT(app.TakeCommands<EndDive>(), SizeIs(1));
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(1)) << "the lock follows the unlock";
    EXPECT_TRUE(app.person.Sees("Motors off"));
}

TEST(CockpitTest, ALongPressEndsTheDiveWhateverHappensMeanwhile) {
    // The rover comes back with its motors on, and the laptop does not have the sticks any more.
    for (const Time silent : {0ms, 100ms, 500ms, 900ms}) {
        App app;
        app.Sticks({});
        app.StartDive();
        app.Focus(false);
        app.LoseTheRover();
        app.HoldFor(PadButton::kOptions, silent);
        app.FindTheRoverAgain();
        EXPECT_TRUE(app.person.Sees("Motors on")) << app.person.Screen();
        app.HoldFor(PadButton::kOptions, 1100ms - silent);
        app.Release(PadButton::kOptions);
        EXPECT_FALSE(app.motors_unlocked) << silent.count();
        EXPECT_FALSE(app.Helm().steering);
    }
}

TEST(CockpitTest, ALongPressTriesAgainWhenTheRoverDidNotStop) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.obeys = false;
    app.TakeSent(Id::PvCommand);
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_TRUE(app.person.Sees("Ending"));
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_THAT(app.TakeSent(Id::PvCommand), SizeIs(2)) << "nobody has to wait for the first answer";
    app.Wait(3s);
    EXPECT_TRUE(app.person.Sees("Motors on")) << app.person.Screen();
    EXPECT_TRUE(app.person.Sees("The rover did not confirm that its motors are locked."));
    app.obeys = true;
    TakeAll(app.rest().events);
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_FALSE(app.motors_unlocked);
    for (const Event& event : TakeAll(app.rest().events)) {
        EXPECT_NE(Name(event), "pilot_enabled") << "it must not take over instead";
    }
}

TEST(CockpitTest, AHeldButtonGoesOnWhenAnotherWindowComesToTheFront) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Sticks(kUp);
    app.Hold(PadButton::kCircle);
    app.Focus(false);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered);
    app.Release(PadButton::kCircle);

    app.HoldFor(PadButton::kOptions, 500ms);
    app.Focus(true);
    app.Wait(600ms);
    EXPECT_FALSE(app.motors_unlocked) << "nobody has to press for longer because of that";
}

TEST(CockpitTest, EveryButtonOfTheControllerDoesWhatTheWindowSays) {
    App app;
    app.Sticks({});
    app.StartDive();
    const auto press = [&](PadButton button) {
        app.Press(button);
        return app.Helm();
    };
    EXPECT_EQ(press(PadButton::kUp).strength_percent, 100);
    EXPECT_EQ(press(PadButton::kUp).strength_percent, 100);
    EXPECT_EQ(press(PadButton::kDown).strength_percent, 75);
    EXPECT_EQ(press(PadButton::kR1).gear.chosen, SpeedGear::kHigh);
    EXPECT_EQ(press(PadButton::kR1).gear.chosen, SpeedGear::kHigh);
    EXPECT_EQ(press(PadButton::kL1).gear.chosen, SpeedGear::kMedium);
    EXPECT_EQ(press(PadButton::kL1).gear.chosen, SpeedGear::kLow);
    EXPECT_TRUE(press(PadButton::kTriangle).light.on);
    EXPECT_FALSE(press(PadButton::kTriangle).light.on);
    EXPECT_TRUE(press(PadButton::kSquare).assist_on);
    EXPECT_FALSE(press(PadButton::kSquare).assist_on);
    EXPECT_THAT(Prompts(app), ElementsAre("Lights: Triangle", "Hold heading: Square", "End dive: Hold OPTIONS"));
}

TEST(CockpitTest, TheCircleStopsUntilTheSticksHaveBeenLetGo) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Press(PadButton::kSquare);
    EXPECT_TRUE(app.Helm().assist_on);
    app.Hold(PadButton::kCircle);
    EXPECT_FALSE(app.Helm().assist_on);
    EXPECT_THAT(app.person.Lit(), Contains("Stop"));
    app.Release(PadButton::kCircle);
    app.Sticks(kUp);
    app.Hold(PadButton::kCircle);
    EXPECT_EQ(app.Helm().axes, kCentered);
    app.Release(PadButton::kCircle);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered) << "the stick is still pushed";
    EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
    app.Sticks({});
    app.Sticks(kUp);
    EXPECT_EQ(app.Helm().axes, kForward);
    app.person.Click("Stop");
    EXPECT_EQ(app.Helm().axes, kCentered);
}

TEST(CockpitTest, TheKeysThatStopAlsoStopAStuckStick) {
    App app;
    app.Sticks({});
    app.StartDive();
    for (const ImGuiKey stop : {ImGuiKey_Space, ImGuiKey_Escape}) {
        app.Sticks({});
        app.Sticks(kUp);
        EXPECT_EQ(app.Helm().axes, kForward);
        app.person.Press(stop);
        app.Wait(5s);
        EXPECT_EQ(app.Helm().axes, kCentered) << "the controller still says that its stick is pushed";
        app.Hold(ImGuiKey_S);
        EXPECT_EQ(app.Helm().axes, Axes{.forward = -1}) << "the first press of a key counts already";
        app.Release(ImGuiKey_S);
        EXPECT_EQ(app.Helm().axes, kCentered);
    }
}

TEST(CockpitTest, StopWinsAgainstAKeyThatIsPressedAtTheSameMoment) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Sticks(kUp);
    app.person.Hold(ImGuiKey_Space);
    app.Hold(ImGuiKey_W);
    app.Release(ImGuiKey_Space);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered);
}

TEST(CockpitTest, TheControllerSteersWhateverWindowIsInFront) {
    App app;
    app.Sticks({});
    app.NextFrame();
    EXPECT_THAT(Prompts(app), Contains("Start dive: Press OPTIONS"));
    app.Focus(false);
    app.Press(PadButton::kOptions);
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Start the motors?")) << "a dive only starts in front of the pilot";
    EXPECT_THAT(Prompts(app), Not(Contains("Start dive: Press OPTIONS")));
    app.Focus(true);
    app.StartDive();
    app.Focus(false);
    app.Wait(5s);
    EXPECT_TRUE(app.person.Sees("Driving"));
    app.Sticks(kUp);
    app.Wait(5s);
    EXPECT_EQ(app.Helm().axes, kForward);
    app.Press(PadButton::kTriangle);
    EXPECT_TRUE(app.Helm().light.on);
    app.Press(PadButton::kOptions, 1100ms);
    EXPECT_FALSE(app.Helm().steering);
}

TEST(CockpitTest, AQuestionPausesTheControllerToo) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Sticks(kUp);
    app.CloseWindow();
    EXPECT_EQ(app.Helm().axes, kCentered);
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Paused: a question is open."));
    app.person.Click("Go on driving");
    EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
    app.Sticks({});
    app.Sticks(kUp);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, TheRoverStopsWhenTheControllerGoesAway) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Sticks(kUp);
    app.LoseTheController();
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_TRUE(app.person.Sees("The controller has gone away.")) << app.person.Screen();
    app.Sticks(kUp);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered) << "it came back with a pushed stick";
    EXPECT_TRUE(app.person.Sees("Paused: let go of the controls first."));
    EXPECT_FALSE(app.person.Sees("The controller has gone away."));
    app.Sticks({});
    app.Sticks(kUp);
    EXPECT_EQ(app.Helm().axes, kForward);

    app.LoseTheController();
    app.Sticks(kUp);
    app.Hold(ImGuiKey_S);
    EXPECT_EQ(app.Helm().axes, Axes{.forward = -1}) << "the keys do not have to wait for the stick";
    app.LoseTheController();
    EXPECT_EQ(app.Helm().axes, Axes{.forward = -1}) << "the pilot goes on with the keys";
    EXPECT_FALSE(app.person.Sees("The controller has gone away."));

    std::vector<std::string_view> events;
    for (const Event& event : TakeAll(app.rest().events)) {
        if (IsOneOf<ControllerConnected, ControllerLost>(event)) {
            events.push_back(Name(event));
        }
    }
    EXPECT_THAT(events, ElementsAre("controller_connected", "controller_lost", "controller_connected",
                                    "controller_lost", "controller_connected", "controller_lost"));
}

TEST(CockpitTest, ThePolicyStopsWithTheControllerThatWatchedIt) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Press(PadButton::kSquare);
    EXPECT_TRUE(app.Helm().assist_on);
    app.LoseTheController();
    EXPECT_FALSE(app.Helm().assist_on) << "the pilot has nothing in hand to stop it";

    app.Sticks({});
    app.person.Press(ImGuiKey_W);
    app.person.Press(ImGuiKey_H);
    EXPECT_TRUE(app.Helm().assist_on);
    app.LoseTheController();
    EXPECT_TRUE(app.Helm().assist_on) << "the pilot sits at the keys";
}

TEST(CockpitTest, AKeyTakesOverFromTheControllerAndTheOtherWayAround) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Sticks(kUp);
    app.Hold(ImGuiKey_S);
    EXPECT_EQ(app.Helm().axes, Axes{.forward = -1}) << "the stick may be stuck";
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Back"));
    EXPECT_TRUE(app.person.Sees("Right")) << "the window shows the keys";
    app.Release(ImGuiKey_S);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_TRUE(app.person.Sees("Driving")) << "the stuck stick keeps nobody from steering";
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
    app.Release(ImGuiKey_W);

    app.Sticks({});
    app.Sticks({}, kUp);
    EXPECT_EQ(app.Helm().axes, Axes{.up = 1});
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Right")) << "the window shows the sticks";
}

TEST(CockpitTest, AKeyTakesOverFromAControllerThatHangs) {
    // It may be out of reach, until macOS notices. What was held then stays held.
    for (const PadButton stuck : {PadButton::kCircle, PadButton::kCross, PadButton::kR1}) {
        App app;
        app.Sticks({});
        app.StartDive();
        app.Hold(stuck);
        app.Sticks(kUp);
        for (int i = 0; i < 3; ++i) {
            app.Hold(ImGuiKey_S);
            EXPECT_EQ(app.Helm().axes, Axes{.forward = -1});
            app.Wait(1s);
            EXPECT_EQ(app.Helm().axes, Axes{.forward = -1});
            app.Release(ImGuiKey_S);
            app.Wait(1s);
            EXPECT_EQ(app.Helm().axes, kCentered);
        }
    }
}

TEST(CockpitTest, TheCircleAlsoStopsTheKeys) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
    app.Press(PadButton::kCircle);
    app.Wait(1s);
    EXPECT_EQ(app.Helm().axes, kCentered) << "W is still held";
    app.Release(ImGuiKey_W);
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);
}

TEST(CockpitTest, ThePolicyGivesWayToTheController) {
    App app;
    app.Sticks({});
    app.StartDive();
    app.Press(PadButton::kSquare);
    app.Wait(50ms);
    EXPECT_EQ(app.Helm().assist_status, "On course");
    app.Sticks({}, kDown);
    EXPECT_EQ(app.Helm().assist_status, "You are steering");
    EXPECT_EQ(app.Helm().axes, Axes{.up = -1});
    app.Sticks({.x = 0.02, .y = 0.01});
    app.Wait(50ms);
    EXPECT_EQ(app.Helm().assist_status, "On course");
}

TEST(CockpitTest, AStickBeforeTheDiveSaysWhatIsMissing) {
    App app;
    app.Sticks({});
    app.Sticks(kUp);
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("The motors are off. Start the dive first."));
    EXPECT_FALSE(app.Helm().steering);
}

TEST(CockpitTest, ThePilotChoosesTheStickThatDrives) {
    App app;
    app.window().size = {1220.0F, 1400.0F};
    app.person.Click("Details");
    EXPECT_FALSE(app.person.Sees("Right stick"));
    app.Sticks({});
    app.person.Click("Right stick");
    app.StartDive();
    app.Sticks(kUp, kDown);
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = -1, .up = 1}));
    app.person.Click("Left stick");
    EXPECT_EQ(app.Helm().axes, kCentered) << "nothing jumps while the sticks are pushed";
    app.Sticks({});
    app.Sticks(kUp, kDown);
    EXPECT_EQ(app.Helm().axes, (Axes{.forward = 1, .up = -1}));
}

// ---- Leaving -----------------------------------------------------------------------------------

TEST(CockpitTest, ClosingTheWindowBetweenDivesEndsTheApp) {
    App app;
    app.CloseWindow();
    EXPECT_TRUE(app.stopped());
}

TEST(CockpitTest, ClosingTheWindowDuringADiveEndsTheDiveFirst) {
    App app;
    app.StartDive();
    app.CloseWindow();
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("End the dive and close?"));
    app.person.Click("Go on driving");
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward);

    app.CloseWindow();
    EXPECT_FALSE(app.stopped());
    app.person.Click("End the dive and close");
    app.Wait(50ms);
    EXPECT_FALSE(app.motors_unlocked);
    EXPECT_TRUE(app.stopped());
}

TEST(CockpitTest, AsksBeforeItClosesWhileTheHandsetHasTheMotorsOn) {
    App app(/*unlocked=*/true);
    app.CloseWindow();
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Close with the motors on?"));
    app.person.Click("Keep the window open");
    EXPECT_FALSE(app.person.Sees("Close with the motors on?"));
    EXPECT_FALSE(app.stopped());

    app.CloseWindow();
    app.person.Click("Close anyway");
    EXPECT_TRUE(app.stopped());
    EXPECT_THAT(app.TakeSent(Id::PvCommand), IsEmpty()) << "whoever drives goes on driving";
}

TEST(CockpitTest, SaysSoWhenTheMotorsDoNotStopBeforeLeaving) {
    App app;
    app.StartDive();
    app.obeys = false;
    app.CloseWindow();
    app.person.Click("End the dive and close");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Ending the dive…"));
    app.Wait(3s);
    EXPECT_TRUE(app.person.Sees("The motors may still be on"));
    EXPECT_FALSE(app.stopped());
    app.person.Click("Close anyway");
    EXPECT_TRUE(app.stopped());
}

// ---- Lights and the policy --------------------------------------------------------------------

TEST(CockpitTest, LightsWorkBeforeTheDiveWithAClickOrAKey) {
    App app;
    app.person.Click("Lights");
    EXPECT_THAT(app.TakeSent(Id::PvLightControl), ElementsAre(mavlink::EncodeLight(0, true)));
    app.person.Press(ImGuiKey_L);
    EXPECT_THAT(app.TakeSent(Id::PvLightControl), ElementsAre(mavlink::EncodeLight(1, false)));
    EXPECT_FALSE(app.Helm().steering);
}

TEST(CockpitTest, ThePolicyGivesWayToEveryKey) {
    App app;
    app.person.Click("Hold heading");
    EXPECT_FALSE(app.Helm().assist_on) << "the motors are off";
    app.StartDive();
    app.person.Click("Hold heading");
    EXPECT_TRUE(app.Helm().assist_on);
    app.Wait(50ms);
    EXPECT_TRUE(app.person.Sees("Hold heading: On course"));

    for (const ImGuiKey key : {ImGuiKey_W, ImGuiKey_A, ImGuiKey_S, ImGuiKey_D, ImGuiKey_R, ImGuiKey_F}) {
        app.Hold(key);
        EXPECT_EQ(app.Helm().assist_status, "You are steering");
        app.Release(key);
        EXPECT_EQ(app.Helm().assist_status, "Taking over");
    }
    // Opposite keys cancel each other, but a person is steering.
    app.person.Hold(ImGuiKey_A);
    app.Hold(ImGuiKey_D);
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_EQ(app.Helm().assist_status, "You are steering");
    app.person.Release(ImGuiKey_A);
    app.Release(ImGuiKey_D);

    // The policy waits until the mouse is up, even if it has left the key.
    app.person.MoveTo(app.person.Find("Forward"));
    app.person.HoldMouse();
    app.NextFrame();
    app.person.MoveTo({3.0F, 3.0F});
    app.NextFrame();
    EXPECT_EQ(app.Helm().axes, kCentered);
    EXPECT_EQ(app.Helm().assist_status, "You are steering");
    app.person.ReleaseMouse();
    app.Wait(50ms);
    EXPECT_EQ(app.Helm().assist_status, "On course");

    app.person.Press(ImGuiKey_H);
    EXPECT_FALSE(app.Helm().assist_on);
    app.person.Press(ImGuiKey_H);
    EXPECT_TRUE(app.Helm().assist_on);
    app.Focus(false);
    app.Focus(true);
    EXPECT_FALSE(app.Helm().assist_on) << "after a pause the pilot decides again";
}

TEST(CockpitTest, ThePolicyNeedsItsMeasurements) {
    App app;
    app.policy_ready = false;
    app.StartDive();
    app.person.MoveTo(app.person.Find("Hold heading"));
    app.Wait(1s);
    EXPECT_TRUE(app.person.Sees("Turns the rover back")) << app.person.Screen();
    EXPECT_THAT(app.person.Screen(), ::testing::HasSubstr("No heading from the rover."));
    app.person.Click("Hold heading");
    EXPECT_FALSE(app.Helm().assist_on);
}

TEST(CockpitTest, ThePolicysLimitIsInTheDetails) {
    App app;
    EXPECT_EQ(app.Helm().assist_limit_percent, 50);
    app.person.Click("Details");
    app.person.Click("15%");
    EXPECT_EQ(app.Helm().assist_limit_percent, 15);
    EXPECT_EQ(app.Helm().strength_percent, 75);
    app.StartDive();
    app.person.Click("Hold heading");
    app.person.Click("75%", /*skip=*/1);
    EXPECT_EQ(app.Helm().assist_limit_percent, 15) << "it changed while the policy was steering";
}

TEST(CockpitTest, TheHandsetCanHaveTheSticksBack) {
    App app;
    app.StartDive();
    app.person.Click("Details");
    app.person.Click("Give the sticks to the handset");
    app.Wait(50ms);
    EXPECT_FALSE(app.Helm().steering);
    EXPECT_TRUE(app.motors_unlocked);
    EXPECT_TRUE(app.person.Sees("Take over"));
}

// ---- What it shows ------------------------------------------------------------------------------

TEST(CockpitTest, ShowsThePictureOrWhyThereIsNone) {
    App app;
    EXPECT_TRUE(app.person.Sees("Connecting to the camera…"));
    app.rest().camera_status.Publish({"The camera does not answer"});
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("The camera does not answer"));

    app.rest().camera_frame.Publish({.at = app.Now(), .id = 7, .width = 4, .height = 2, .rgb = Bytes(4 * 2 * 3)});
    app.NextFrame();
    EXPECT_EQ(app.window().picture_id, 7U);
    EXPECT_FALSE(app.person.Sees("The camera does not answer"));
    app.Wait(3s);
    EXPECT_TRUE(app.person.Sees("The picture stopped 3 s ago"));
}

TEST(CockpitTest, ShowsHowTheRoverIsDoing) {
    App app;
    EXPECT_TRUE(app.person.Sees("No heading"));
    app.window().size = {1220.0F, 790.0F};
    app.rover.board.depth_m = {2.46F, app.Now()};
    app.rover.board.battery = {Battery{.volts = 15.9, .amps = 6.2, .percent = 64}, app.Now()};
    app.rover.board.attitude = {Attitude{.roll_rad = 0.2F, .pitch_rad = -0.5F, .yaw_rad = -0.5F}, app.Now()};
    app.NextFrame();
    for (const char* text : {"2.5 m", "8 ft", "64%", "6 A", "11° right", "29° down", "331°"}) {
        EXPECT_TRUE(app.person.Sees(text)) << text;
    }
    app.person.MoveTo(app.person.Find("331°"));
    app.Wait(1s);
    EXPECT_TRUE(app.person.Sees("Which way the rover looks"));
    app.rover.board.depth_m->value = -0.03F;
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("0.0 m")) << "nothing is above the water";
    app.Wait(3s);
    for (const char* text : {"0.0 m", "64%", "331°"}) {
        EXPECT_FALSE(app.person.Sees(text)) << text << " is old";
    }
}

TEST(CockpitTest, SaysHowToWatchWithLichtblickAndWhoDoes) {
    App app;
    app.window().size = {1220.0F, 1400.0F};
    app.person.Click("Details");
    EXPECT_FALSE(app.person.Sees("Live view in Lichtblick"));
    app.rest().lichtblick.Publish({.address = "ws://localhost:8765", .viewers = 2, .error = {}});
    app.person.Click("Live view in Lichtblick");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("ws://localhost:8765"));
    EXPECT_TRUE(app.person.Sees("Watching now"));
    app.rest().lichtblick.Publish({.address = {}, .viewers = 0, .error = "Another program uses port 8765"});
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Another program uses port 8765"));
}

TEST(CockpitTest, EverythingCanBeReadInEverySizeAndByNight) {
    App app;
    app.rover.board.attitude = {Attitude{.roll_rad = -3.0F, .pitch_rad = -1.2F, .yaw_rad = 3.1F}, app.Now()};
    app.rover.board.depth_m = {88.8F, app.Now()};
    app.rover.board.battery = {Battery{.volts = 13.9, .amps = 12.0, .percent = 9}, app.Now()};
    app.rover.board.stick_echo = {.at = app.Now(), .motion = {.forward = -125, .right = -1000, .up = -1000}};
    app.rover.board.motors.fill(Report<MotorReadout>{{.rpm = 65535, .amps_candidate = 12.0F}, app.Now()});
    app.StartDive();
    const std::string long_name(200, 'W');
    app.recorder.active = {.start = app.Now() - 6000s,
                           .directory = "/dives/" + long_name,
                           .video_bytes = 1,
                           .imu_messages = 1,
                           .coverage = {}};
    app.recorder.active->coverage.alerts = 3;
    app.recorder.active->coverage.alert_detail = "The disk was too slow: 1234 pictures and 5678 messages were lost";
    app.recorder.error = "Could not create /Volumes/An external disk with a long name/Dives in December: No space left";
    for (const ImVec2 size : {testing::kSmallestWindow, ImVec2(1220.0F, 790.0F), ImVec2(2200.0F, 1300.0F)}) {
        app.window().size = size;
        // NextFrame checks every text on the screen.
        app.person.Click("Details");
        app.person.Click("Night");
        app.person.Click("Details");
        app.person.Click("Day");
        EXPECT_TRUE(app.person.Sees("Could not create")) << app.person.Screen();
        app.Focus(false);
        app.Focus(true);
        app.Sticks({});
        app.Sticks({.x = -1.0, .y = 1.0}, {.x = 1.0, .y = -1.0});
        app.person.Click("Details");
        app.person.Click("Details");
        app.LoseTheController();
        EXPECT_TRUE(app.person.Sees("The controller has gone away."));
        app.person.Press(ImGuiKey_W);  // There is only room for three alerts.
    }
    app.recorder.active.reset();
    app.recorder.last = {.directory = "/dives/1",
                         .duration = 3000s,
                         .coverage = {},
                         .problems = {"The disk was too slow: 1234 pictures and 5678 messages were lost",
                                      "The camera was away for 12 s"}};
    app.person.Click("End dive");
    app.window().size = testing::kSmallestWindow;
    app.Wait(500ms);
    EXPECT_TRUE(app.person.Sees("The disk was too slow"));
}

// ---- Recording ------------------------------------------------------------------------------------

TEST(CockpitTest, RecordsAndMarksMoments) {
    App app;
    EXPECT_FALSE(app.person.Sees("1 Sync"));
    app.person.Click("Record");
    EXPECT_THAT(app.TakeRecorderCommands<StartRecording>(), SizeIs(1));
    const Time start = app.Now() - 83s;
    app.recorder.active = {
        .start = start, .directory = "/dives/1", .video_bytes = 1, .imu_messages = 1, .coverage = {}};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("01:23"));

    app.person.Click("1 Sync");
    app.person.Press(ImGuiKey_2);
    app.person.Press(ImGuiKey_Keypad3);
    std::vector<std::string> kinds;
    for (const AddMark& mark : app.TakeRecorderCommands<AddMark>()) {
        EXPECT_EQ(mark.dive_start, start);
        kinds.push_back(mark.kind);
    }
    EXPECT_THAT(kinds, ElementsAre("sync", "pass", "depart"));

    app.person.Click("Start dive");
    app.person.Press(ImGuiKey_4);
    EXPECT_THAT(app.TakeRecorderCommands<AddMark>(), IsEmpty()) << "a question is open";
    app.person.Click("Not yet");
    const std::string_view time = "01:2";
    const auto button = std::ranges::find_if(app.window().shown(),
                                             [&](const ui::Shown& shown) { return shown.text.starts_with(time); });
    ASSERT_NE(button, app.window().shown().end());
    app.person.MoveTo((button->min + button->max) / 2.0F);
    app.person.HoldMouse();
    app.Wait(1s);  // The time on the button changes meanwhile.
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_THAT(app.TakeRecorderCommands<StopRecording>(), SizeIs(1));
}

TEST(CockpitTest, ADoubleClickOnRecordDoesNotStopItAgain) {
    App app;
    app.person.Click("Record");
    app.recorder.active = {
        .start = app.Now(), .directory = "/dives/1", .video_bytes = 1, .imu_messages = 1, .coverage = {}};
    app.NextFrame();
    app.person.HoldMouse();
    app.NextFrame();
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_THAT(app.TakeRecorderCommands<StopRecording>(), IsEmpty());
    app.Wait(500ms);
    app.person.HoldMouse();
    app.NextFrame();
    app.person.ReleaseMouse();
    app.NextFrame();
    EXPECT_THAT(app.TakeRecorderCommands<StopRecording>(), SizeIs(1));
}

TEST(CockpitTest, BetweenDivesTheCardSaysHowTheLastOneWasRecorded) {
    App app;
    EXPECT_TRUE(app.person.Sees("Before the dive"));
    app.recorder.last = {
        .directory = "/dives/1", .duration = 754s, .coverage = {.windows = 71, .active_windows = 44}, .problems = {}};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Last recording, 12:34"));
    EXPECT_TRUE(app.person.Sees("Complete"));
    EXPECT_TRUE(app.person.Sees("71 training windows, 44 with movement"));
    app.recorder.last->problems = {"The camera was away for 12 s"};
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("The camera was away for 12 s"));
    EXPECT_FALSE(app.person.Sees("Complete"));
    app.person.Click("Hide");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Before the dive"));

    app.StartDive();
    EXPECT_FALSE(app.person.Sees("Before the dive")) << "nothing covers the picture during a dive";
}

TEST(CockpitTest, KeepsNotesForTheNextDives) {
    App app;
    app.person.Click("Dive notes…");
    app.person.Click("Pool, lane 1");
    app.person.Type("Deep reef");
    app.person.Click("Visibility, current, changes to the camera");
    std::string long_note;
    for (int i = 0; i < 250; ++i) {
        long_note += "é";
    }
    app.person.Type(long_note);
    app.person.Click("Save");
    const std::vector<SetDiveNotes> saved = app.TakeRecorderCommands<SetDiveNotes>();
    ASSERT_THAT(saved, SizeIs(1));
    EXPECT_EQ(saved[0].notes.site, "Deep reef");
    EXPECT_EQ(saved[0].notes.notes, long_note.substr(0, 200 * std::string("é").size()));

    app.person.Click("Dive notes…");
    app.person.Click("Cancel");
    EXPECT_THAT(app.TakeRecorderCommands<SetDiveNotes>(), IsEmpty());
}

TEST(CockpitTest, TypingNeverSteersAndAFolderHasToBeAnAbsolutePath) {
    App app;
    app.window().size = {1220.0F, 1400.0F};
    app.StartDive();
    app.person.Click("Details");
    app.person.Click("Another folder…");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Paused: a question is open."));
    app.person.Click("/dives");
    app.person.Press(ImGuiKey_Home);
    app.person.Press(ImGuiKey_Delete);
    app.person.Hold(ImGuiKey_D);
    app.person.Type("d");
    EXPECT_EQ(app.Helm().axes, kCentered);
    app.Release(ImGuiKey_D);
    app.person.Click("Use this folder");
    app.NextFrame();
    EXPECT_TRUE(app.person.Sees("Use this folder")) << "\"ddives\" is not an absolute path";
    app.person.Press(ImGuiKey_Escape);
    app.NextFrame();
    EXPECT_FALSE(app.person.Sees("Use this folder"));
    EXPECT_THAT(app.TakeRecorderCommands<SetRecordingFolder>(), IsEmpty());

    app.person.Click("Another folder…");
    app.person.Click("/dives");
    app.person.Press(ImGuiKey_Home);
    app.person.Type("/deep");
    app.person.Click("Use this folder");
    const std::vector<SetRecordingFolder> chosen = app.TakeRecorderCommands<SetRecordingFolder>();
    ASSERT_THAT(chosen, SizeIs(1));
    EXPECT_EQ(chosen[0].folder, "/deep/dives");
    app.Hold(ImGuiKey_W);
    EXPECT_EQ(app.Helm().axes, kForward) << "the dive goes on";
}

// ---- Replay ------------------------------------------------------------------------------------------

/// The window alone. Nobody listens to it, as in a replay.
struct ReplayWindow {
    explicit ReplayWindow(runtime::Setup& setup)
        : cockpit(setup, [this](const std::string& title) {
              auto opened = std::make_unique<testing::PretendWindow>(title);
              window = opened.get();
              return opened;
          }) {}
    void Start(Time now) { cockpit.Start(now); }
    void Step(Time now) { cockpit.Step(now); }
    std::optional<Time> NextWake() const { return cockpit.NextWake(); }

    testing::PretendWindow* window = nullptr;
    Cockpit cockpit;
};

TEST(CockpitTest, AReplayShowsTheDiveWithoutAnyButtonForTheRover) {
    runtime::testing::Bench<ReplayWindow> bench;
    auto& rover = bench.Sender<RoverState>("rover");
    auto& helm = bench.Sender<HelmState>("helm");
    bench.Start();
    bench.clock().AdvanceTo(75s);
    RoverState recorded{.connected = true};
    recorded.board.heartbeat = recorded.board.any_message = 75s;
    recorded.board.motors_unlocked = {true, 75s};
    recorded.board.speed_gear = {SpeedGear::kLow, 75s};
    rover.Publish(recorded);
    helm.Publish({.at = 75s, .steering = true, .can_move = true, .axes = kForward, .strength_percent = 50});
    bench.RunFor(100ms);

    const testing::Person person(*bench.component().window, [&] { bench.RunFor(25ms); });
    bench.component().window->input.gamepad =
        Gamepad{.name = "PS4 Controller", .left = {}, .right = kDown, .held = {PadButton::kOptions}};
    bench.RunFor(100ms);
    EXPECT_TRUE(person.Sees("Replay 01:15"));
    EXPECT_TRUE(person.Sees("Driving"));
    EXPECT_THAT(person.Lit(), ElementsAre("Forward", "50%", "Low")) << "the gear that the rover reported";
    for (const char* text : {"Start dive", "End dive", "Take over", "Record", "Before the dive"}) {
        EXPECT_FALSE(person.Sees(text)) << text;
    }
    bench.component().window->input.close_requested = true;
    bench.RunFor(25ms);
    EXPECT_TRUE(bench.stop().stop_requested()) << "there is no dive to end first";
}

}  // namespace
}  // namespace xiaobots::powerray
