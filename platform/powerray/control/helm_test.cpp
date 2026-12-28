#include "platform/powerray/control/helm.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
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
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using testing::WireAxes;

constexpr WireAxes kCentered = {0, 0, 0, 0};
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
    void Unlock() {
        FromRover(testing::Heartbeat());
        FromRover(testing::StatusText("ARM BOOT"));
        ASSERT_EQ(State().motors.locked, false);
    }
    std::uint64_t Generation() const { return decoder.state().generation; }

    // ---- The operator
    void Command(HelmCommand command) {
        commands.Publish(std::move(command));
        bench.Step();
    }
    void Enable() { Command(EnablePilot{Generation()}); }
    void Steer(const Axes& axes) { SteerIn(Generation(), axes); }
    void SteerIn(std::uint64_t generation, const Axes& axes) {
        Command(PilotInput{.at = Now(), .generation = generation, .axes = axes, .all_released = axes == Axes{}});
    }
    /// Time passes while the operator keeps the same keys pressed.
    void Hold(const Axes& axes, Time duration) {
        const std::uint64_t generation = Generation();
        for (const Time end = Now() + duration; Now() < end;) {
            SteerIn(generation, axes);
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
    std::vector<WireAxes> TakeSticks() {
        std::vector<WireAxes> sticks;
        for (const Bytes& frame : link->Take()) {
            if (testing::IdOf(frame) == mavlink::Id::ManualControl) {
                sticks.push_back(testing::AxesOf(frame));
            }
        }
        return sticks;
    }
    /// The newest stick message since the last call.
    WireAxes LastSticks() {
        const std::vector<WireAxes> sticks = TakeSticks();
        EXPECT_THAT(sticks, Not(IsEmpty()));
        return sticks.empty() ? WireAxes{} : sticks.back();
    }
    std::vector<Event> TakeEvents() { return runtime::testing::TakeAll(events); }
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
    std::uint64_t connection = 0;
    std::shared_ptr<testing::FakeLink> link;
    HelmState last_state;
};

// ---- Piloting ---------------------------------------------------------------------------

TEST_F(HelmTest, SendsNothingUntilTheOperatorTakesOver) {
    Unlock();
    Wait(2s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, UsesTheStickStrengthOnlyForANewMovement) {
    Unlock();
    EXPECT_EQ(State().strength_percent, 25);
    Command(SetStickStrength{50});
    Enable();
    const Axes steer = {.forward = 1, .right = -1, .up = 1};
    Hold(steer, 100ms);
    EXPECT_EQ(LastSticks(), (WireAxes{500, -500, 500, 0}));
    Command(SetStickStrength{75});
    EXPECT_EQ(State().strength_percent, 50);
    Hold(steer, 100ms);
    EXPECT_THAT(TakeSticks(), Each(WireAxes{500, -500, 500, 0}));

    Steer({});
    Command(SetStickStrength{75});
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    Hold({.forward = -1, .right = 1, .up = -1}, 100ms);
    EXPECT_EQ(LastSticks(), (WireAxes{-750, 750, -750, 0}));
    Command(ReleasePilot{});
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_EQ(State().strength_percent, 75);
}

TEST_F(HelmTest, KeepsTheSticksCenteredUntilTheMotorsAreReportedUnlocked) {
    Enable();
    EXPECT_FALSE(State().enabled);  // No heartbeat from the rover yet.
    EXPECT_EQ(State().pilot_refusal->text, "Check the rover connection before enabling laptop controls.");
    FromRover(testing::Heartbeat());
    Enable();
    EXPECT_TRUE(State().enabled);
    EXPECT_FALSE(State().can_move);
    EXPECT_FALSE(State().pilot_refusal.has_value());

    link->Take();
    Hold(kForward, 1250ms);
    int heartbeats = 0;
    std::vector<WireAxes> sticks;
    for (const Bytes& frame : link->Take()) {
        if (testing::IdOf(frame) == mavlink::Id::Heartbeat) {
            ++heartbeats;
        } else {
            sticks.push_back(testing::AxesOf(frame));
        }
    }
    EXPECT_EQ(heartbeats, 1);
    EXPECT_THAT(sticks, SizeIs(25));
    EXPECT_THAT(sticks, Each(kCentered));
}

TEST_F(HelmTest, IgnoresAKeyThatWasAlreadyHeldAtTheUnlock) {
    FromRover(testing::Heartbeat());
    Enable();
    Hold(kForward, 100ms);
    FromRover(testing::StatusText("ARM BOOT"));
    EXPECT_TRUE(State().can_move);
    Hold(kForward, 500ms);
    EXPECT_THAT(TakeSticks(), Each(kCentered));
    Steer({});
    Hold(kForward, 100ms);
    EXPECT_EQ(LastSticks(), (WireAxes{0, 0, 250, 0}));
}

TEST_F(HelmTest, EndsPilotingWhenTheRoverReportsAStop) {
    for (const char* report : {"MANUAL CONTROL LOST", "OUT OF WATER"}) {
        Unlock();
        Enable();
        Hold(kForward, 100ms);
        EXPECT_EQ(LastSticks(), (WireAxes{0, 0, 250, 0}));
        FromRover(testing::StatusText(report));
        EXPECT_FALSE(State().enabled);
        EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
        Hold(kForward, 500ms);
        EXPECT_THAT(link->Take(), IsEmpty());
    }
}

TEST_F(HelmTest, AStopCountsEvenIfTheHelmSeesItOnlyTogetherWithTheNextUnlock) {
    Unlock();
    Enable();
    Steer(kForward);
    decoder.Decode(testing::StatusText("MANUAL CONTROL LOST"), Now());
    bench.clock().Advance(1ms);
    FromRover(testing::StatusText("ARM BOOT"));
    EXPECT_EQ(State().motors.locked, false);
    EXPECT_FALSE(State().enabled);
}

TEST_F(HelmTest, StopsWhenTheOperatorsInputStopsComing) {
    Unlock();
    Enable();
    Steer(kForward);
    Wait(290ms);
    EXPECT_EQ(LastSticks(), (WireAxes{0, 0, 250, 0}));
    Wait(10ms);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_FALSE(State().enabled);
    Hold(kForward, 200ms);
    EXPECT_THAT(link->Take(), IsEmpty());
    EXPECT_THAT(TakeEvents<PilotReleased>(), SizeIs(1));
}

TEST_F(HelmTest, OldInputDoesNotKeepTheRoverMoving) {
    Unlock();
    Enable();
    // The window hung, and its input arrives late.
    const PilotInput late{.at = Now(), .generation = Generation(), .axes = kForward};
    Wait(290ms);
    Command(late);
    EXPECT_TRUE(State().enabled);
    Wait(20ms);
    EXPECT_FALSE(State().enabled);
}

TEST_F(HelmTest, StopsWhenTheRoverGoesQuietEvenIfTheKeyIsHeld) {
    Unlock();
    Enable();
    const std::uint64_t before = Generation();
    Hold(kForward, 2900ms);
    EXPECT_THAT(TakeSticks(), Contains(WireAxes{0, 0, 250, 0}));
    Hold(kForward, 200ms);
    EXPECT_EQ(LastSticks(), kCentered);
    EXPECT_FALSE(State().enabled);

    Unlock();
    EXPECT_NE(Generation(), before);
    Command(EnablePilot{before});  // A click on the old picture.
    EXPECT_FALSE(State().enabled);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, ANewConnectionStartsSilentAndWithoutAPilot) {
    Unlock();
    Enable();
    Steer(kForward);
    const std::uint64_t before = Generation();
    decoder.Lost("closed");
    rover.Publish(decoder.state());
    bench.Step();
    EXPECT_FALSE(State().enabled);
    EXPECT_FALSE(State().sent.has_value());

    Connect();
    Unlock();
    SteerIn(before, kForward);
    Steer(kForward);
    Wait(1s);
    EXPECT_FALSE(State().enabled);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, CentersTheSticksWhenTheAppCloses) {
    Unlock();
    Enable();
    Hold(kForward, 100ms);
    link->Take();
    bench.component().MakeSafe(Now());
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    bench.component().MakeSafe(Now());
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, ClosesTheConnectionWhenItCannotSend) {
    Unlock();
    Enable();
    Steer(kForward);
    EXPECT_TRUE(State().sent.has_value());
    link->Take();
    link->broken = true;
    Hold(kForward, 100ms);
    EXPECT_TRUE(link->closed);
    EXPECT_FALSE(State().enabled);
    const auto errors = TakeEvents<ControlTransportError>();
    ASSERT_THAT(errors, SizeIs(1));
    EXPECT_EQ(errors[0].connection, 1u);

    // The same connection is not used again, even if it seems to work.
    link->broken = false;
    Enable();
    Command(RequestMotors{Generation(), true});
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, RemembersWhatWasSentUntilTheConnectionChanges) {
    Unlock();
    EXPECT_FALSE(State().sent.has_value());
    Enable();
    Hold(kForward, 100ms);
    Command(ReleasePilot{});
    ASSERT_TRUE(State().sent.has_value());
    EXPECT_TRUE(State().sent->centered());
    EXPECT_EQ(State().last_directional_sent->axes, (WireAxes{0, 0, 250, 0}));
    Connect();
    EXPECT_FALSE(State().sent.has_value());
    EXPECT_FALSE(State().last_directional_sent.has_value());
}

// ---- Motors -----------------------------------------------------------------------------

TEST_F(HelmTest, MotorCommandsNeedAnAnswerAndAreNeverRepeated) {
    FromRover(testing::Heartbeat());
    FromRover(testing::StatusText("MANUAL CONTROL LOST"));
    EXPECT_EQ(State().motors.locked, true);
    const std::uint64_t first = Generation();
    const auto expect_command = [&](std::uint8_t sequence, bool locked) {
        EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeMotorLock(sequence, locked)));
    };

    Command(RequestMotors{first, false});
    expect_command(0, false);
    // An echo of the command confirms nothing.
    FromRover(testing::MotorCommand(mavlink::kUnlockCommand, mavlink::kLaptop));
    FromRover(testing::MotorCommand(mavlink::kUnlockCommand));
    FromRover(testing::Heartbeat());
    EXPECT_TRUE(State().motors.pending);
    EXPECT_EQ(State().motors.locked, std::nullopt);
    Wait(10ms);
    FromRover(testing::StatusText("NOT INTO WATER"));
    EXPECT_FALSE(State().motors.pending);
    EXPECT_EQ(State().motors.note, "Rover reported NOT INTO WATER.");
    EXPECT_EQ(State().motors.in_water->value, false);
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());

    // The operator asks again, now under water.
    Command(RequestMotors{first, false});
    expect_command(1, false);
    Wait(10ms);
    FromRover(testing::StatusText("ARM BOOT"));
    EXPECT_EQ(State().motors.locked, false);
    EXPECT_FALSE(State().motors.pending);
    Command(RequestMotors{first, true});
    expect_command(2, true);
    EXPECT_EQ(State().motors.locked, std::nullopt);
    Wait(10ms);
    FromRover(testing::StatusText("MANUAL CONTROL LOST (at t=747184ms)"));
    EXPECT_EQ(State().motors.locked, true);

    // The answer to this one gets lost with the connection.
    Command(RequestMotors{first, false});
    expect_command(3, false);
    EXPECT_TRUE(State().motors.pending);
    Connect();
    FromRover(testing::Heartbeat());
    EXPECT_FALSE(State().motors.pending);
    EXPECT_EQ(State().motors.locked, std::nullopt);
    Command(RequestMotors{first, false});
    EXPECT_TRUE(State().motor_refusal.has_value());
    Wait(1s);
    EXPECT_THAT(link->Take(), IsEmpty());
}

TEST_F(HelmTest, LockingTheMotorsEndsPiloting) {
    Unlock();
    Enable();
    Hold(kForward, 100ms);
    link->Take();
    TakeEvents();
    Command(RequestMotors{Generation(), true});
    EXPECT_FALSE(State().enabled);
    const auto frames = link->Take();
    ASSERT_THAT(frames, SizeIs(2));
    EXPECT_EQ(testing::AxesOf(frames[0]), kCentered);
    EXPECT_EQ(testing::IdOf(frames[1]), mavlink::Id::PvCommand);

    std::vector<std::string> names;
    for (const Event& event : TakeEvents()) {
        names.emplace_back(Name(event));
    }
    EXPECT_THAT(names, ElementsAre("motor_requested", "pilot_released", "motor_state", "stick_written", "motor_written",
                                   "motor_state"));
}

// Some rovers never say "ARM BOOT". They do echo our sticks, and never without water.
TEST_F(HelmTest, EchoesOfCenteredSticksUnlockSteeringAgainAfterEveryDryTrip) {
    // Answers everything that the helm sent, as such a rover does.
    int unlock_commands = 0;
    std::vector<WireAxes> sticks;
    const auto answer = [&] {
        for (const Bytes& frame : link->Take()) {
            if (testing::IdOf(frame) == mavlink::Id::ManualControl) {
                sticks.push_back(testing::AxesOf(frame));
                FromRover(testing::Sticks(sticks.back()));
            } else if (testing::IdOf(frame) == mavlink::Id::PvCommand) {
                ++unlock_commands;
            } else {
                FromRover(testing::Heartbeat());
            }
        }
    };
    const auto hold = [&](const Axes& axes, Time duration) {
        for (const Time end = Now() + duration; Now() < end;) {
            Hold(axes, 25ms);
            answer();
        }
    };

    FromRover(testing::Heartbeat());
    FromRover(testing::StatusText("OUT OF WATER"));
    for (int dive = 1; dive <= 2; ++dive) {
        SCOPED_TRACE(dive);
        Enable();
        hold(kForward, 2500ms);  // Back in the water, but nothing happens by itself.
        EXPECT_FALSE(State().can_move);
        EXPECT_EQ(unlock_commands, 0);

        Command(RequestMotors{Generation(), false});
        hold(kForward, 1900ms);
        EXPECT_FALSE(State().can_move);
        hold(kForward, 200ms);
        EXPECT_TRUE(State().can_move);
        EXPECT_EQ(State().motors.label, "Steering ready");
        EXPECT_EQ(std::exchange(unlock_commands, 0), 1);
        EXPECT_THAT(std::exchange(sticks, {}), Each(kCentered));

        hold({}, 50ms);
        hold(kForward, 200ms);
        EXPECT_THAT(sticks, Contains(WireAxes{0, 0, 250, 0}));
        EXPECT_TRUE(State().can_move);  // Echoes of real steering do not end it.

        FromRover(testing::StatusText("OUT OF WATER"));
        EXPECT_FALSE(State().enabled);
        answer();
        EXPECT_EQ(sticks.back(), kCentered);
        sticks.clear();
        FromRover(testing::Sticks(kCentered));  // The handset can go on sending sticks.
        Wait(500ms);
        EXPECT_THAT(link->Take(), IsEmpty());
    }
}

// ---- Lights -----------------------------------------------------------------------------

TEST_F(HelmTest, LightsWorkWithLockedMotorsAndFollowTheRoversReports) {
    FromRover(testing::Heartbeat());
    EXPECT_EQ(State().light, (LightView{.on = false, .available = true, .status = "No report"}));
    Command(RequestLight{Generation(), true});
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeLight(0, true)));
    EXPECT_EQ(State().light.status, "On sent");

    Wait(10ms);
    Bytes status(21);
    status[14] = 15;
    FromRover(testing::BoardFrame(mavlink::Id::PvStatus, status));
    EXPECT_EQ(State().light, (LightView{.on = true, .available = true, .status = "Reported 15%"}));
    Wait(1s);
    EXPECT_EQ(State().light.status, "Stale 15%");

    Command(RequestLight{Generation(), false});
    EXPECT_THAT(link->Take(), ElementsAre(mavlink::EncodeLight(1, false)));
    EXPECT_FALSE(State().enabled);
    const auto written = TakeEvents<LightWritten>();
    ASSERT_THAT(written, SizeIs(2));
    EXPECT_EQ(written[1].frame, mavlink::EncodeLight(1, false));
    EXPECT_EQ(written[1].percent, 0);
    Wait(1s);
    EXPECT_EQ(State().light.status, "Off unconfirmed");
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
        Unlock();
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
        Enable();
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
    EXPECT_EQ(LastSticks(), (WireAxes{-250, -100, 250, 0}));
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
    EXPECT_EQ(LastSticks(), (WireAxes{0, 300, 0, 0}));

    Steer(kForward);
    EXPECT_THAT(TakeSticks(), ElementsAre(WireAxes{0, 0, 250, 0}));
    EXPECT_EQ(State().engagement, 0u);
    EXPECT_TRUE(State().assist_on);
    EXPECT_EQ(State().assist_status, "Manual");

    // The old proposal was meant for the old engagement.
    Steer({});
    EXPECT_NE(State().engagement, engagement);
    EXPECT_THAT(TakeSticks(), ElementsAre(kCentered));
    EXPECT_EQ(State().assist_status, "Acquiring");
    Propose({.right = -200});
    Hold({}, 100ms);
    EXPECT_EQ(LastSticks(), (WireAxes{0, -200, 0, 0}));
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
    Hold({}, 300ms);
    EXPECT_EQ(LastSticks(), (WireAxes{0, 300, 0, 0}));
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
    Command(SetAssist{Generation(), true});
    EXPECT_FALSE(State().assist_on);
    EXPECT_EQ(State().assist_status, "Needs pilot");
    Wait(10ms);
    FromRover(testing::StatusText("MANUAL CONTROL LOST"));
    Enable();
    Command(SetAssist{Generation(), true});
    EXPECT_FALSE(State().assist_on);
    Wait(10ms);
    FromRover(testing::StatusText("ARM BOOT"));
    Hold(kForward, 50ms);
    Propose({});
    Command(SetAssist{Generation(), true});
    EXPECT_FALSE(State().assist_on);
    Steer({});
    EXPECT_TRUE(State().can_assist);
    EXPECT_EQ(State().assist_status, "Off");
    Command(SetAssist{Generation(), true});
    EXPECT_TRUE(State().assist_on);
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

}  // namespace
}  // namespace xiaobots::powerray
