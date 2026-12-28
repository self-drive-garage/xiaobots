#include "platform/powerray/control/helm.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "platform/powerray/rover/testing_frames.hpp"
#include "platform/powerray/rover/testing_link.hpp"
#include "robotics/runtime/testing/bench.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

constexpr Motion kCentered = {};
constexpr Axes kForward = {.forward = 1};

/// Plays the rover, the operator and the policy around a helm, in virtual time. The rover's
/// answers are real protocol bytes that go through the real decoder.
class HelmTest : public ::testing::Test {
protected:
    HelmTest() { Connect(); }

    // ---- The rover
    void Connect() {
        link = std::make_shared<testing::FakeLink>();
        decoder.Connected(++connection);
        rover.Publish(decoder.state());
        writer.Publish({.connection = connection, .link = link});
        bench.Step();
    }
    void FromRover(const Bytes& bytes) {
        decoder.Decode(bytes, Now());
        rover.Publish(decoder.state());
        bench.Step();
    }
    /// What the rover repeats all the time.
    void ReportMotors(bool unlocked) {
        FromRover(testing::Heartbeat(gear));
        FromRover(testing::PvStatus(unlocked));
    }
    std::uint64_t Generation() const { return decoder.state().generation; }

    // ---- The operator
    void Command(HelmCommand command) {
        commands.Publish(std::move(command));
        bench.Step();
    }
    /// Starts a dive with a rover that does what it is asked for, up to the point where the
    /// controls move it.
    void Dive() {
        ReportMotors(false);
        Command(StartDive{Generation()});
        Wait(10ms);
        gear = SpeedGear::kMedium;
        ReportMotors(true);
        Steer({});
        ASSERT_TRUE(State().can_move);
        link->Take();
        TakeEvents();
    }
    void Steer(const Axes& axes) { SteerIn(Generation(), axes); }
    void SteerIn(std::uint64_t generation, const Axes& axes) {
        Command(PilotInput{.at = Now(), .generation = generation, .axes = axes, .all_released = axes == Axes{}});
    }
    /// Time passes while the operator holds the controls like this.
    void Hold(const Axes& axes, Time duration) {
        const std::uint64_t generation = Generation();
        for (const Time end = Now() + duration; Now() < end;) {
            SteerIn(generation, axes);
            Wait(25ms);
        }
    }
    /// Time passes while the window has a reason not to pass the controls on.
    void Pause(const std::string& reason, Time duration) {
        for (const Time end = Now() + duration; Now() < end;) {
            Command(PilotInput{.at = Now(), .generation = Generation(), .axes = {}, .paused = reason});
            Wait(25ms);
        }
    }
    void Wait(Time duration) {
        for (const Time end = Now() + duration; Now() < end;) {
            bench.RunFor(std::min<Time>(25ms, end - Now()));
            if (decoder.ExpireStale(Now())) {
                rover.Publish(decoder.state());
                bench.Step();
            }
        }
    }

    // ---- What came out
    Time Now() { return bench.clock().Now(); }
    const HelmState& State() {
        while (const auto state = states.Pop()) {
            last_state = *state;
        }
        return last_state;
    }
    std::vector<Motion> TakeSticks() {
        std::vector<Motion> sticks;
        for (const Bytes& frame : link->Take()) {
            if (testing::IdOf(frame) == Id::ManualControl) {
                sticks.push_back(testing::SticksIn(frame));
            }
        }
        return sticks;
    }
    /// The kinds of messages since the last call.
    std::vector<Id> TakeKinds() {
        std::vector<Id> kinds;
        for (const Bytes& frame : link->Take()) {
            kinds.push_back(testing::IdOf(frame));
        }
        return kinds;
    }
    /// The newest stick message since the last call.
    Motion LastSticks() {
        const std::vector<Motion> sticks = TakeSticks();
        EXPECT_THAT(sticks, Not(IsEmpty()));
        return sticks.empty() ? Motion{} : sticks.back();
    }
    std::vector<Event> TakeEvents() { return runtime::testing::TakeAll(events); }
    std::vector<std::string> TakeEventNames() {
        std::vector<std::string> names;
        for (const Event& event : TakeEvents()) {
            names.emplace_back(Name(event));
        }
        return names;
    }
    template <class What>
    std::vector<What> TakeEvents() {
        std::vector<What> found;
        for (const Event& event : TakeEvents()) {
            if (const auto* what = std::get_if<What>(&event.what)) {
                found.push_back(*what);
            }
        }
        return found;
    }

    runtime::testing::Bench<Helm> bench;
    runtime::Output<HelmCommand>& commands = bench.Sender<HelmCommand>("commands");
    runtime::Output<RoverState>& rover = bench.Sender<RoverState>("rover");
    runtime::Output<RoverWriter>& writer = bench.Sender<RoverWriter>("writer");
    runtime::Output<MotionProposal>& proposals = bench.Sender<MotionProposal>("proposal");
    runtime::Queue<HelmState>& states = bench.Receiver<HelmState>("state");
    runtime::Queue<Event>& events = bench.Receiver<Event>("events");

    TelemetryDecoder decoder;
    SpeedGear gear = SpeedGear::kLow;  // of the rover
    std::uint64_t connection = 0;
    std::shared_ptr<testing::FakeLink> link;
    HelmState last_state;
};

// ---- Starting and ending a dive -------------------------------------------------------------

TEST_F(HelmTest, SendsNothingUntilTheOperatorStarts) {
    ReportMotors(true);  // Unlocked with the handset.
    Hold(kForward, 2s);
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_TRUE(State().can_start);
}

TEST_F(HelmTest, OneCommandTakesTheSticksSetsTheGearAndUnlocksTheMotors) {
    EXPECT_FALSE(State().can_start);  // Nothing is known about the rover yet.
    ReportMotors(false);
    EXPECT_TRUE(State().can_start);
    TakeEvents();

    Command(StartDive{Generation()});
    EXPECT_THAT(link->Take(),
                ElementsAre(mavlink::EncodeHeartbeat(0), mavlink::EncodeSticks(1, {}),
                            mavlink::EncodeSpeedGear(2, SpeedGear::kMedium), mavlink::EncodeMotorLock(3, false)));
    EXPECT_TRUE(State().steering);
    EXPECT_FALSE(State().can_start || State().can_move);
    EXPECT_EQ(State().motor_request, MotorRequest::kUnlock);
    EXPECT_THAT(TakeEventNames(), ElementsAre("pilot_enabled", "motor_requested", "stick_written", "speed_gear_written",
                                              "motor_written"));

    // Only the rover's own report counts, not what it said before the request.
    Hold(kForward, 100ms);
    ReportMotors(false);
    EXPECT_FALSE(State().can_move);
    ReportMotors(true);
    EXPECT_EQ(State().motor_request, MotorRequest::kNone);
    EXPECT_THAT(TakeSticks(), Each(kCentered));

    Hold({}, 25ms);
    EXPECT_TRUE(State().can_move);
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));
    EXPECT_EQ(State().problem, "");
}

TEST_F(HelmTest, IgnoresAKeyThatWasAlreadyHeldAtTheUnlock) {
    ReportMotors(false);
    Command(StartDive{Generation()});
    Hold(kForward, 100ms);
    ReportMotors(true);
    Hold(kForward, 500ms);
    EXPECT_THAT(TakeSticks(), Each(kCentered));
    EXPECT_FALSE(State().can_move);
    EXPECT_EQ(State().paused, "let go of the controls first");
    Steer({});
    EXPECT_TRUE(State().can_move);
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));
}

TEST_F(HelmTest, ARefusalGivesTheSticksBackAndSaysWhy) {
    ReportMotors(false);
    Command(StartDive{Generation()});
    Hold({}, 100ms);
    link->Take();
    TakeEvents();
    FromRover(testing::StatusText("NOT INTO WATER"));
    EXPECT_FALSE(State().steering);
    EXPECT_TRUE(State().can_start);
    EXPECT_THAT(State().problem, HasSubstr("not in the water"));
    EXPECT_THAT(TakeEventNames(), ElementsAre("motor_request_failed", "pilot_released", "stick_written"));
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    Hold(kForward, 1s);
    EXPECT_THAT(link->Take(), IsEmpty());  // Above all, it does not try to unlock again by itself.

    // The operator tries again, now under water.
    Command(StartDive{Generation()});
    EXPECT_EQ(State().problem, "");
    Wait(10ms);
    ReportMotors(true);
    Steer({});
    EXPECT_TRUE(State().can_move);
}

TEST_F(HelmTest, AnUnlockWithoutAnAnswerDoesNotLastForever) {
    ReportMotors(false);
    Command(StartDive{Generation()});
    Hold({}, 2900ms);
    ReportMotors(false);
    EXPECT_TRUE(State().steering);
    link->Take();
    Hold({}, 100ms);
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(State().problem, HasSubstr("did not unlock"));
    const auto released = TakeEvents<PilotReleased>();
    ASSERT_THAT(released, SizeIs(1));
    EXPECT_EQ(released[0].reason, "not_unlocked");

    // The unlock may only be late, so a lock follows it.
    const std::vector<Bytes> frames = link->Take();
    EXPECT_EQ(frames.back(), mavlink::EncodeMotorLock(frames.back().at(2), true));
    EXPECT_EQ(State().motor_request, MotorRequest::kLock);
    EXPECT_FALSE(State().can_start);
    Wait(100ms);
    ReportMotors(false);
    EXPECT_TRUE(State().can_start);
    EXPECT_THAT(State().problem, HasSubstr("did not unlock"));
    Hold({}, 1s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, AStartThatTheRoverDidNotAnswerCannotSwitchItsMotorsOnLater) {
    ReportMotors(false);
    Command(StartDive{Generation()});
    link->Take();
    Wait(3100ms);  // The unlock waits in the network, or the answer does.
    EXPECT_FALSE(State().steering);
    EXPECT_TRUE(State().motors_may_be_on);
    EXPECT_THAT(State().problem, HasSubstr("motors may still be on"));
    std::vector<Bytes> frames = link->Take();
    EXPECT_EQ(frames.back(), mavlink::EncodeMotorLock(frames.back().at(2), true));

    Connect();
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeMotorLock(0, true)));
    Wait(100ms);
    ReportMotors(true);
    EXPECT_FALSE(State().motors_may_be_on) << "the rover itself says so now";
    EXPECT_FALSE(State().steering);
    ReportMotors(false);
    EXPECT_EQ(State().motor_request, MotorRequest::kNone);
    EXPECT_EQ(State().problem, "");
}

TEST_F(HelmTest, TakesOverFromTheHandsetWithoutAnotherUnlock) {
    ReportMotors(true);
    // The handset may have started the motors while the laptop still asked its question.
    for (const HelmCommand& command : {HelmCommand(TakeOver{Generation()}), HelmCommand(StartDive{Generation()})}) {
        TakeKinds();
        Command(command);
        EXPECT_THAT(TakeKinds(), ElementsAre(Id::Heartbeat, Id::ManualControl, Id::SetMode));
        Steer({});
        EXPECT_TRUE(State().can_move);
        Command(command);  // Once more changes nothing.
        EXPECT_THAT(TakeEvents<PilotEnabled>(), SizeIs(1));
        Command(HandOver{});
    }
}

TEST_F(HelmTest, TakingOverNeverSwitchesTheMotorsOn) {
    ReportMotors(true);
    ReportMotors(false);  // The handset switches them off just before the click.
    TakeEvents();
    Command(TakeOver{Generation()});
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(State().problem, HasSubstr("have just been switched off"));
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_THAT(TakeEventNames(), ElementsAre("motor_request_rejected"));

    Command(StartDive{Generation()});
    Command(TakeOver{Generation()});  // This comes too late to matter.
    EXPECT_TRUE(State().steering);
    EXPECT_EQ(State().problem, "");
}

TEST_F(HelmTest, DoesNotStartBeforeTheRoverHasReportedItsMotors) {
    FromRover(testing::Heartbeat());
    EXPECT_FALSE(State().can_start);
    Command(StartDive{Generation()});
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, AClickOnAnOutdatedPictureStartsNothing) {
    ReportMotors(false);
    const std::uint64_t before = Generation();
    Connect();
    ReportMotors(false);
    Command(StartDive{before});
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_THAT(TakeEvents<MotorRequestRejected>(), SizeIs(1));
}

TEST_F(HelmTest, EndingADiveCentersTheSticksAndLocksTheMotors) {
    Dive();
    Hold(kForward, 100ms);
    link->Take();
    TakeEvents();
    Command(EndDive{});
    EXPECT_FALSE(State().steering || State().can_start);
    EXPECT_EQ(State().motor_request, MotorRequest::kLock);
    const auto frames = link->Take();
    ASSERT_THAT(frames, SizeIs(2));
    EXPECT_EQ(testing::SticksIn(frames[0]), kCentered);
    EXPECT_EQ(testing::IdOf(frames[1]), Id::PvCommand);
    EXPECT_EQ(mavlink::PayloadOf(frames[1])[0], mavlink::kLockCommand);
    EXPECT_THAT(TakeEventNames(), ElementsAre("motor_requested", "pilot_released", "stick_written", "motor_written"));

    // A new start has to wait, or the old lock would end it.
    Command(StartDive{Generation()});
    EXPECT_FALSE(State().steering);
    Wait(100ms);
    ReportMotors(false);
    EXPECT_EQ(State().motor_request, MotorRequest::kNone);
    EXPECT_EQ(State().problem, "");
    EXPECT_TRUE(State().can_start);
}

TEST_F(HelmTest, SaysSoWhenTheLockIsNotConfirmed) {
    Dive();
    Command(EndDive{});
    for (int i = 0; i < 31; ++i) {
        Wait(100ms);
        ReportMotors(true);
    }
    EXPECT_THAT(State().problem, HasSubstr("Keep clear of the propellers"));
    EXPECT_TRUE(State().can_start);
    Command(EndDive{});  // It can be tried again at once.
    EXPECT_EQ(State().problem, "");
    EXPECT_EQ(State().motor_request, MotorRequest::kLock);
}

TEST_F(HelmTest, SendsTheLockAgainWhenTheConnectionBrokeRightThen) {
    Dive();
    link->broken = true;
    Command(EndDive{});
    EXPECT_TRUE(link->closed);
    Wait(1s);
    Connect();
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeMotorLock(0, true)));
    Wait(100ms);
    ReportMotors(true);
    EXPECT_EQ(State().motor_request, MotorRequest::kLock);
    ReportMotors(false);
    EXPECT_EQ(State().motor_request, MotorRequest::kNone);
    EXPECT_EQ(State().problem, "");
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, ALockNeedsNoPilotAndNoFreshReports) {
    ReportMotors(false);
    Wait(5s);
    EXPECT_FALSE(State().motors_may_be_on);
    EXPECT_EQ(State().problem, "");
    ReportMotors(true);
    EXPECT_FALSE(State().motors_may_be_on) << "the rover says it itself";
    Wait(5s);
    ASSERT_FALSE(Online(decoder.state(), Now()));
    EXPECT_TRUE(State().motors_may_be_on);
    EXPECT_THAT(State().problem, HasSubstr("motors may still be on"));
    Command(EndDive{});
    EXPECT_THAT(TakeKinds(), ElementsAre(Id::PvCommand));
    Wait(4s);
    EXPECT_THAT(State().problem, HasSubstr("did not confirm"));
    EXPECT_TRUE(State().motors_may_be_on) << "it can be tried again";

    decoder.Lost("closed");
    rover.Publish(decoder.state());
    link->broken = true;
    Command(EndDive{});
    Command(EndDive{});
    EXPECT_THAT(State().problem, HasSubstr("Not connected"));
    const auto rejected = TakeEvents<MotorRequestRejected>();
    ASSERT_THAT(rejected, SizeIs(1));
    EXPECT_TRUE(rejected[0].locked);
}

TEST_F(HelmTest, HandingOverLeavesTheMotorsAsTheyAre) {
    Dive();
    Hold(kForward, 100ms);
    link->Take();
    Command(HandOver{});
    EXPECT_THAT(TakeKinds(), ElementsAre(Id::ManualControl));
    EXPECT_FALSE(State().steering);
    EXPECT_TRUE(State().can_start);
    Hold(kForward, 1s);
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_EQ(State().problem, "");
}

// ---- Driving ------------------------------------------------------------------------------

TEST_F(HelmTest, TheStickStrengthCanChangeWhileMoving) {
    Dive();
    EXPECT_EQ(State().strength_percent, 75);
    const Axes steer = {.forward = 1, .right = -1, .up = 1};
    Hold(steer, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750, .right = -750, .up = 750}));
    Command(SetStickStrength{100});
    Hold(steer, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 1000, .right = -1000, .up = 1000}));
    Command(SetStickStrength{60});  // Not one of the choices.
    EXPECT_EQ(State().strength_percent, 100);
}

TEST_F(HelmTest, KeepsTheSticksWhileTheKeysDoNotCount) {
    Dive();
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));
    TakeEvents();

    Pause("another window is in front", 1s);
    EXPECT_TRUE(State().steering);
    EXPECT_FALSE(State().can_move);
    EXPECT_EQ(State().paused, "another window is in front");
    std::vector<Id> kinds;
    std::vector<Motion> sticks;
    for (const Bytes& frame : link->Take()) {
        kinds.push_back(testing::IdOf(frame));
        if (kinds.back() == Id::ManualControl) {
            sticks.push_back(testing::SticksIn(frame));
        }
    }
    EXPECT_THAT(sticks, AllOf(SizeIs(::testing::Ge(20)), Each(kCentered)));
    EXPECT_THAT(kinds, Contains(Id::Heartbeat));
    // The rover keeps its motors unlocked too, whatever it says about the sticks.
    FromRover(testing::StatusText("MANUAL CONTROL LOST (at t=747184ms)"));
    ReportMotors(true);

    // A key that is still held does not move the rover. The next one does, without an unlock.
    Hold(kForward, 200ms);
    EXPECT_THAT(TakeSticks(), Each(kCentered));
    Hold({}, 50ms);
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));

    const std::vector<Event> log = TakeEvents();
    std::vector<std::string> names;
    for (const Event& event : log) {
        if (!IsOneOf<StickWritten>(event)) {
            names.emplace_back(Name(event));
        }
        if (const auto* paused = std::get_if<PilotPaused>(&event.what)) {
            EXPECT_EQ(paused->reason, "another window is in front");
        }
    }
    EXPECT_THAT(names, ElementsAre("pilot_paused", "pilot_input", "pilot_resumed", "pilot_input"));
}

TEST_F(HelmTest, CentersTheSticksWhenTheInputStopsComing) {
    Dive();
    Steer(kForward);
    Wait(290ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));
    Wait(10ms);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_EQ(State().paused, "no input from the window");
    Wait(1s);
    EXPECT_THAT(TakeSticks(), AllOf(SizeIs(20), Each(kCentered)));

    Hold({}, 50ms);
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 750}));
}

TEST_F(HelmTest, AControllersStickMovesTheRoverAPartOfTheWay) {
    Dive();
    Hold({.forward = 0.5, .right = -0.01, .up = 1.0}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 375, .right = -8, .up = 750}));
    Command(SetStickStrength{100});
    Hold({.forward = 0.5, .right = -0.01, .up = 1.0}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 500, .right = -10, .up = 1000}));
    Hold({.forward = 7.0, .right = -7.0}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 1000, .right = -1000})) << "there is nothing beyond the end";
}

TEST_F(HelmTest, OldInputDoesNotMoveTheRover) {
    Dive();
    // The window hung, and its input arrives late.
    const PilotInput late{.at = Now(), .generation = Generation(), .axes = kForward};
    Wait(250ms);
    Command(late);
    EXPECT_EQ(State().axes, kForward);
    Wait(50ms);
    EXPECT_EQ(State().axes, Axes{});
    Command(late);
    EXPECT_EQ(State().axes, Axes{});
    EXPECT_EQ(State().paused, "no input from the window");
}

TEST_F(HelmTest, StoppingCentersAtOnceAndTheNextKeyMovesAgain) {
    Dive();
    Hold(kForward, 100ms);
    link->Take();
    Command(StopMoving{});
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_TRUE(State().steering);
    Hold(kForward, 200ms);  // The same key is still down.
    EXPECT_THAT(TakeSticks(), Each(kCentered));
    Steer({});
    Hold({.right = 1}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.right = 750}));
}

TEST_F(HelmTest, EndsWhenTheRoverLocksItsMotorsItself) {
    Dive();
    Hold(kForward, 100ms);
    link->Take();
    TakeEvents();
    FromRover(testing::StatusText("OUT OF WATER"));
    EXPECT_TRUE(State().steering);
    ReportMotors(false);
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_THAT(State().problem, HasSubstr("came out of the water"));
    const auto released = TakeEvents<PilotReleased>();
    ASSERT_THAT(released, SizeIs(1));
    EXPECT_EQ(released[0].reason, "rover_locked");
    Hold(kForward, 500ms);
    EXPECT_THAT(link->Take(), IsEmpty());

    // Someone unlocks it with the handset, so there is no problem any more.
    ReportMotors(true);
    EXPECT_EQ(State().problem, "");
    EXPECT_FALSE(State().steering);
}

TEST_F(HelmTest, StopsWhenTheRoverGoesQuietEvenIfTheKeyIsHeld) {
    Dive();
    const std::uint64_t before = Generation();
    Hold(kForward, 2900ms);
    EXPECT_THAT(TakeSticks(), Contains(Motion{.forward = 750}));
    Hold(kForward, 200ms);
    EXPECT_EQ(LastSticks(), kCentered);
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(State().problem, HasSubstr("broke off"));
    EXPECT_THAT(State().problem, HasSubstr("motors may still be on"));

    ReportMotors(true);
    EXPECT_EQ(State().problem, "") << "the rover's own report says more";
    EXPECT_NE(Generation(), before);
    Command(StartDive{before});  // A click on the old picture.
    EXPECT_FALSE(State().steering);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, ANewConnectionStartsSilentAndWithoutAPilot) {
    Dive();
    Steer(kForward);
    EXPECT_TRUE(State().sent.has_value());
    const std::uint64_t before = Generation();
    decoder.Lost("closed");
    rover.Publish(decoder.state());
    bench.Step();
    EXPECT_FALSE(State().steering);
    EXPECT_FALSE(State().sent.has_value());

    Connect();
    ReportMotors(true);
    SteerIn(before, kForward);
    Steer(kForward);
    Wait(1s);
    EXPECT_FALSE(State().steering);
    EXPECT_FALSE(State().sent.has_value());
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, CentersTheSticksWhenTheAppCloses) {
    Dive();
    Hold(kForward, 100ms);
    link->Take();
    bench.component().MakeSafe(Now());
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    bench.component().MakeSafe(Now());
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, ClosesTheConnectionWhenItCannotSend) {
    Dive();
    Steer(kForward);
    link->Take();
    link->broken = true;
    Hold(kForward, 100ms);
    EXPECT_TRUE(link->closed);
    EXPECT_FALSE(State().steering);
    const auto errors = TakeEvents<ControlTransportError>();
    ASSERT_THAT(errors, SizeIs(1));
    EXPECT_EQ(errors[0].connection, 1u);

    // The same connection is not used again, even if it seems to work.
    link->broken = false;
    Command(StartDive{Generation()});
    Command(EndDive{});
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

// ---- The speed gear -------------------------------------------------------------------------

TEST_F(HelmTest, SendsTheGearAgainUntilTheRoverReportsIt) {
    ReportMotors(true);
    Command(SetSpeedGear{SpeedGear::kHigh});
    EXPECT_THAT(link->Take(), IsEmpty());  // The handset may be steering.
    EXPECT_EQ(State().gear, (GearView{.chosen = SpeedGear::kHigh}));

    const auto gears_during = [&](Time duration) {
        for (const Time end = Now() + duration; Now() < end;) {
            Hold({}, 100ms);
            ReportMotors(true);
        }
        std::vector<Bytes> gears;
        for (const Bytes& frame : link->Take()) {
            if (testing::IdOf(frame) == Id::SetMode) {
                gears.emplace_back(mavlink::PayloadOf(frame).begin(), mavlink::PayloadOf(frame).end());
            }
        }
        return gears;
    };
    const Bytes high = {2, 0, 0, 0, 2, 0xff};
    Command(StartDive{Generation()});
    EXPECT_THAT(gears_during(2500ms), ElementsAre(high, high, high));
    EXPECT_TRUE(State().gear.waiting);
    gear = SpeedGear::kHigh;
    EXPECT_THAT(gears_during(2s), IsEmpty());
    EXPECT_EQ(State().gear, (GearView{.chosen = SpeedGear::kHigh}));

    // The handset may choose another gear. The laptop does not fight over it.
    gear = SpeedGear::kLow;
    EXPECT_THAT(gears_during(3s), IsEmpty());
    // The rover does not follow at all.
    Command(SetSpeedGear{SpeedGear::kMedium});
    EXPECT_THAT(gears_during(10s), SizeIs(5));
    EXPECT_EQ(State().gear, (GearView{.chosen = SpeedGear::kMedium, .waiting = false, .ignored = true}));

    // Every new start sets the gear again.
    Command(HandOver{});
    EXPECT_FALSE(State().gear.ignored);
    Command(StartDive{Generation()});
    EXPECT_THAT(gears_during(100ms), SizeIs(1));
}

TEST(HelmSettingsTest, TheDagFileSetsGearAndStrengthForTheStart) {
    runtime::testing::Bench<Helm> bench({{"gear", "low"}, {"strength", 100}});
    runtime::Queue<HelmState>& states = bench.Receiver<HelmState>("state");
    bench.Step();
    const auto state = states.Pop();
    EXPECT_EQ(state->gear.chosen, SpeedGear::kLow);
    EXPECT_EQ(state->strength_percent, 100);
    EXPECT_THROW(runtime::testing::Bench<Helm>({{"gear", "turbo"}}), std::invalid_argument);
    EXPECT_THROW(runtime::testing::Bench<Helm>({{"strength", 80}}), std::invalid_argument);
}

// ---- Lights -----------------------------------------------------------------------------

TEST_F(HelmTest, LightsWorkWithLockedMotorsAndFollowTheRoversReports) {
    FromRover(testing::Heartbeat());
    EXPECT_EQ(State().light,
              (LightView{.on = false, .available = true, .status = "The rover has not reported them yet"}));
    Command(RequestLight{Generation(), true});
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeLight(0, true)));
    EXPECT_EQ(State().light.status, "The rover was told");

    Wait(10ms);
    FromRover(testing::PvStatus(false, 15));
    EXPECT_EQ(State().light, (LightView{.on = true, .available = true, .status = "The rover reports 15%"}));
    Wait(1s);
    EXPECT_EQ(State().light.status, "The rover last reported 15%");

    Command(RequestLight{Generation(), false});
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeLight(1, false)));
    EXPECT_FALSE(State().steering);
    const auto written = TakeEvents<LightWritten>();
    ASSERT_THAT(written, SizeIs(2));
    EXPECT_EQ(written[1].frame, mavlink::EncodeLight(1, false));
    EXPECT_EQ(written[1].percent, 0);
    Wait(1s);
    EXPECT_EQ(State().light.status, "The rover has not confirmed it");
}

TEST_F(HelmTest, OldOrFailedLightRequestsAreNeverSent) {
    Command(RequestLight{Generation(), true});  // The rover is not there yet.
    FromRover(testing::Heartbeat());
    Command(RequestLight{Generation() + 1, true});
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_THAT(TakeEvents<LightRequested>(), IsEmpty());

    link->broken = true;
    Command(RequestLight{Generation(), true});
    EXPECT_FALSE(State().light.on);
    Connect();
    FromRover(testing::Heartbeat());
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_FALSE(State().light.on);
}

// ---- The policy -------------------------------------------------------------------------

class HelmPolicyTest : public HelmTest {
protected:
    HelmPolicyTest() {
        Dive();
        Propose({});
    }
    /// The policy answers the current engagement with a fresh proposal.
    void Propose(const Motion& motion) {
        proposals.Publish(MotionProposal{.at = Now(),
                                         .engagement = State().engagement,
                                         .ready = true,
                                         .motion = motion,
                                         .error_deg = 1.5F,
                                         .source = "test_policy",
                                         .status = "Busy"});
        bench.Step();
    }
    void Engage() {
        Command(SetAssist{Generation(), true});
        ASSERT_NE(State().engagement, 0u);
        link->Take();
        TakeEvents();
    }
};

TEST_F(HelmPolicyTest, FollowsAProposalWithinTheOperatorsLimit) {
    Command(SetAssistLimit{25});
    Engage();
    Propose({.forward = 900, .right = -100, .up = -900});
    Hold({}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.forward = 250, .right = -100, .up = -250}));
    EXPECT_EQ(State().assist_status, "Busy");
    EXPECT_EQ(State().policy, "test_policy");
    Command(SetAssistLimit{75});  // Not while the policy steers.
    EXPECT_EQ(State().assist_limit_percent, 25);

    const auto written = TakeEvents<StickWritten>().back();
    EXPECT_EQ(written.command_source, "test_policy");
    EXPECT_TRUE(written.heading_hold_enabled);
    EXPECT_EQ(written.heading_limit_percent, 25);
    EXPECT_EQ(written.heading_error_deg, 1.5F);
}

TEST_F(HelmPolicyTest, TheOperatorTakesOverAtOnceAndHandsBackAfresh) {
    Engage();
    const std::uint64_t engagement = State().engagement;
    Propose({.right = 300});
    Hold({}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.right = 300}));

    Steer(kForward);
    EXPECT_THAT(TakeSticks(), ElementsAre(Motion{.forward = 750}));
    EXPECT_EQ(State().engagement, 0u);
    EXPECT_TRUE(State().assist_on);
    EXPECT_EQ(State().assist_status, "You are steering");

    // The old proposal was meant for the old engagement.
    Steer({});
    EXPECT_NE(State().engagement, engagement);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_EQ(State().assist_status, "Taking over");
    Propose({.right = -200});
    Hold({}, 100ms);
    EXPECT_EQ(LastSticks(), (Motion{.right = -200}));
}

TEST_F(HelmPolicyTest, TwoOppositeKeysAlsoStopThePolicy) {
    Engage();
    Propose({.right = 300});
    Hold({}, 100ms);
    link->Take();
    Command(PilotInput{.at = Now(), .generation = Generation(), .axes = {}, .all_released = false});
    EXPECT_EQ(State().engagement, 0u);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
}

TEST_F(HelmPolicyTest, CentersTheSticksWhenProposalsAreOldOrThePolicyIsNotReady) {
    Engage();
    Propose({.right = 300});
    Hold({}, 450ms);
    EXPECT_EQ(LastSticks(), (Motion{.right = 300}));
    Hold({}, 50ms);
    EXPECT_EQ(LastSticks(), kCentered);

    Propose({.right = 300});
    proposals.Publish(MotionProposal{
        .at = Now(), .engagement = State().engagement, .ready = false, .motion = {.right = 300}, .status = "Blind"});
    Hold({}, 100ms);
    EXPECT_EQ(LastSticks(), kCentered);
    EXPECT_EQ(State().assist_status, "Blind");
}

TEST_F(HelmPolicyTest, CannotBeSwitchedOnWithoutAPilotWhoLetGo) {
    Command(HandOver{});
    Command(SetAssist{Generation(), true});
    EXPECT_FALSE(State().assist_on);
    EXPECT_EQ(State().assist_status, "Off until you drive");

    Command(StartDive{Generation()});
    Hold(kForward, 50ms);  // Held since before the start.
    Propose({});
    Command(SetAssist{Generation(), true});
    EXPECT_FALSE(State().assist_on);
    Steer({});
    EXPECT_TRUE(State().can_assist);
    EXPECT_EQ(State().assist_status, "Off");
    Command(SetAssist{Generation(), true});
    EXPECT_TRUE(State().assist_on);
}

TEST_F(HelmPolicyTest, StaysOffAfterAStopOrAPauseUntilItIsSwitchedOnAgain) {
    for (const bool pause : {false, true}) {
        Engage();
        Propose({.right = 300});
        Hold({}, 100ms);
        link->Take();
        if (pause) {
            Pause("another window is in front", 100ms);
        } else {
            Command(StopMoving{});
        }
        EXPECT_FALSE(State().assist_on);
        EXPECT_EQ(State().engagement, 0u);
        Hold({}, 200ms);
        EXPECT_THAT(TakeSticks(), Each(kCentered));
        EXPECT_FALSE(State().assist_on);
        const auto changes = TakeEvents<AssistSet>();
        ASSERT_THAT(changes, SizeIs(1));
        EXPECT_FALSE(changes[0].enabled);
        Propose({});
    }
}

TEST_F(HelmPolicyTest, LogsEveryEngagementForReplay) {
    Engage();
    Steer(kForward);
    Steer({});
    Command(SetAssist{Generation(), false});
    std::vector<std::uint64_t> engagements;
    for (const EngagementChanged& change : TakeEvents<EngagementChanged>()) {
        EXPECT_EQ(change.limit_percent, 50);
        engagements.push_back(change.engagement);
    }
    EXPECT_THAT(engagements, ElementsAre(0, 2, 0));
}

// ---- Rules that always hold --------------------------------------------------------------------

/// Random operators, rovers and connections. Whatever they do, every message that leaves the
/// laptop has to keep a few simple rules.
class HelmRandomTest : public HelmTest, public ::testing::WithParamInterface<unsigned> {
protected:
    bool Chance(double probability) { return std::bernoulli_distribution(probability)(random); }
    int Pick(int low, int high) { return std::uniform_int_distribution(low, high)(random); }
    /// All the way like a key, or a part of it like a controller's stick.
    double Push() { return Chance(0.5) ? Pick(-1, 1) : Pick(-100, 100) / 100.0; }

    void RoverLives() {
        if (Chance(0.001)) {
            motors_on = !motors_on;  // The handset, or the rover itself.
        }
        if (Chance(0.0005)) {
            quiet_until = Now() + std::chrono::milliseconds(Pick(100, 5000));
        }
        if (Chance(0.0005)) {
            link->broken = true;
        }
        if (link->broken && Chance(0.02)) {
            Connect();
            sticks = {};
            sticks_sent = Now();
        }
        if (Now() >= quiet_until && Chance(0.2)) {
            ReportMotors(motors_on);
        }
    }

    void OperatorActs() {
        if (Chance(0.1)) {
            controls = Chance(0.4) ? Axes{} : Axes{.forward = Push(), .right = Push(), .up = Push()};
        }
        if (Chance(0.02)) {
            in_front = !in_front;
        }
        if (Chance(0.97)) {  // Now and then the window is late.
            input = {.at = Now(), .generation = Generation()};
            if (in_front) {
                input.axes = controls;
                input.all_released = controls == Axes{};
            } else {
                input.paused = "another window is in front";
            }
            Command(input);
        }
        if (Chance(0.02)) {
            may_unlock = true;
            Command(StartDive{Generation()});
            Listen();
            may_unlock = false;
        }
        if (Chance(0.02)) {
            Command(TakeOver{Generation()});
        }
        if (Chance(0.02)) {
            Command(SetAssist{Generation(), true});
        }
        if (Chance(0.2)) {
            const auto travel = [&] { return static_cast<std::int16_t>(Pick(-1000, 1000)); };
            proposals.Publish(MotionProposal{.at = Now(),
                                             .engagement = State().engagement,
                                             .ready = Chance(0.95),
                                             .motion = {travel(), travel(), travel()}});
        }
        if (Chance(0.004)) {
            Stop(StopMoving{});
        }
        if (Chance(0.001)) {
            Stop(HandOver{});
        }
        if (Chance(0.002)) {
            lock_sent = false;
            Stop(EndDive{});
            EXPECT_TRUE(lock_sent || link->broken);
        }
    }
    /// Stopping works at once, whatever else is going on.
    void Stop(const HelmCommand& how) {
        Command(how);
        Listen();
        EXPECT_TRUE(sticks == kCentered || link->broken);
    }

    /// Reads what was sent since the last call. The rover does what it is asked for, mostly.
    void Listen() {
        for (const Bytes& frame : link->Take()) {
            if (testing::IdOf(frame) == Id::ManualControl) {
                sticks = testing::SticksIn(frame);
                sticks_sent = Now();
            } else if (testing::IdOf(frame) == Id::PvCommand) {
                const bool lock = frame == mavlink::EncodeMotorLock(frame.at(2), true);
                EXPECT_TRUE(lock || may_unlock) << "Nobody asked for the motors";
                lock_sent = lock_sent || lock;
                motors_on = lock ? false : Chance(0.8);
            }
        }
    }

    void CheckTheSticks() {
        if (link->broken) {
            return;
        }
        if (State().steering) {
            EXPECT_LE(Now() - sticks_sent, 60ms) << "The rover does not hear from the laptop";
        }
        if (sticks == kCentered) {
            return;
        }
        ++moves;
        const auto& unlocked = decoder.state().board.motors_unlocked;
        EXPECT_TRUE(unlocked && unlocked->value) << "The motors are off";
        EXPECT_TRUE(State().steering) << "The laptop does not have the sticks";
        EXPECT_TRUE(input.axes != Axes{} || State().assist_on) << "Nobody touches a control, and the policy is off";
        EXPECT_EQ(input.paused, "");
        EXPECT_LT(Now() - input.at, 310ms) << "The window is stuck";
    }

    std::mt19937 random{GetParam()};
    // The rover.
    bool motors_on = false;
    Time quiet_until{};
    // The operator.
    Axes controls;
    bool in_front = true;
    PilotInput input;
    bool may_unlock = false;
    // What the rover has heard.
    Motion sticks;
    Time sticks_sent{};
    bool lock_sent = false;
    int moves = 0;
};

TEST_P(HelmRandomTest, KeepsTheRules) {
    for (int i = 0; i < 5'000 && !HasFailure(); ++i) {
        RoverLives();
        OperatorActs();
        Wait(std::chrono::milliseconds(Pick(1, 25)));
        Listen();
        CheckTheSticks();
    }
    EXPECT_GT(moves, 250);
}

INSTANTIATE_TEST_SUITE_P(Seeds, HelmRandomTest, ::testing::Range(0U, 10U));

}  // namespace
}  // namespace xiaobots::powerray
