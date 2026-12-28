#include "platform/powerray/cockpit/assessment.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr Time kNow = 100s;

template <class T>
std::optional<Report<T>> JustNow(T value) {
    return Report<T>{std::move(value), kNow};
}

/// Starts with a rover that is under water and does what the laptop asks. Each test changes
/// what it is about.
class AssessmentTest : public ::testing::Test {
protected:
    AssessmentTest() {
        rover.connected = true;
        rover.board.heartbeat = rover.board.any_message = kNow;
        rover.board.motors_unlocked = JustNow(true);
        rover.board.in_water = JustNow(true);
        rover.board.attitude = JustNow(Attitude{});
        rover.board.battery = JustNow(Battery{.volts = 16.2, .amps = 6.0, .percent = 88});
        rover.board.speed_gear = JustNow(SpeedGear::kMedium);
        helm.steering = helm.can_move = true;
        recorder.free_bytes = 200'000'000'000;
        recorder.active.emplace();
    }

    View Look() const {
        View view{.now = kNow,
                  .camera = std::make_shared<const CameraStatus>(),
                  .rover_info = std::make_shared<const SourceInfo>(),
                  .rover = std::make_shared<const RoverState>(rover),
                  .helm = std::make_shared<const HelmState>(helm),
                  .recorder = std::make_shared<const RecorderState>(recorder)};
        view.replay = replay;
        view.controller = controller;
        if (picture_at) {
            view.picture = std::make_shared<const VideoFrame>(VideoFrame{.at = *picture_at});
        }
        if (journal) {
            view.journal = std::make_shared<const JournalState>(*journal);
        }
        return view;
    }
    /// What somebody sees who looks at the window for the first time after it was like this for
    /// two seconds.
    std::vector<Alert> Shown(bool pushed_in_vain = false) const {
        Alerts alerts;
        View view = Look();
        view.now = kNow - 2s;
        alerts.Update(view, false);
        return alerts.Update(Look(), pushed_in_vain);
    }
    void MotorsOff() {
        rover.board.motors_unlocked = JustNow(false);
        helm.steering = helm.can_move = false;
    }
    void Roll(float degrees) {
        rover.board.attitude = JustNow(Attitude{.roll_rad = degrees * std::numbers::pi_v<float> / 180.0F});
    }
    void ChargeTo(int percent) { rover.board.battery = JustNow(Battery{.percent = percent}); }

    RoverState rover;
    HelmState helm;
    RecorderState recorder;
    std::optional<Time> picture_at = kNow;
    std::optional<JournalState> journal;
    ControllerView controller;
    bool replay = false;
};

// ---- The situation -----------------------------------------------------------------------

TEST_F(AssessmentTest, TheRoverItselfSaysWhetherItsMotorsAreOn) {
    const auto shown = [this] {
        return std::pair(std::string(Name(SituationOf(Look()))), LevelOf(SituationOf(Look())));
    };
    EXPECT_EQ(shown(), std::pair("Driving", Level::kGood));
    helm.paused = "a question is open";
    EXPECT_EQ(shown(), std::pair("Paused", Level::kCaution));
    helm.steering = false;
    EXPECT_EQ(shown(), std::pair("Motors on", Level::kCaution)) << "nobody steers, but the propellers can turn";
    rover.board.motors_unlocked = JustNow(false);
    EXPECT_EQ(shown(), std::pair("Motors off", Level::kNeutral));
    helm.steering = true;
    EXPECT_EQ(shown(), std::pair("Motors off", Level::kNeutral));
    helm.motor_request = MotorRequest::kUnlock;
    EXPECT_EQ(shown(), std::pair("Starting", Level::kNeutral));
    helm.steering = false;
    EXPECT_EQ(shown(), std::pair("Starting", Level::kNeutral)) << "they are about to start, whoever has the sticks";
    helm.motor_request = MotorRequest::kLock;
    EXPECT_EQ(shown(), std::pair("Ending", Level::kNeutral));
}

TEST_F(AssessmentTest, WithoutReportsNothingIsKnownAboutTheMotors) {
    rover.board.motors_unlocked.reset();
    EXPECT_EQ(SituationOf(Look()), Situation::kNotConnected);
    rover.board.motors_unlocked = JustNow(false);
    rover.board.heartbeat = rover.board.any_message = kNow - 10s;
    EXPECT_EQ(SituationOf(Look()), Situation::kNotConnected);
}

// ---- Alerts ------------------------------------------------------------------------------

TEST_F(AssessmentTest, ANormalDiveHasNoAlerts) {
    EXPECT_THAT(Shown(), IsEmpty());
    MotorsOff();
    recorder.active.reset();
    EXPECT_THAT(Shown(), IsEmpty());
}

TEST_F(AssessmentTest, WarnsWhileTheRoverLiesOnItsSide) {
    const Alert on_its_side{Level::kCaution, "The rover is on its side. Let go of the controls until it is upright."};
    Roll(44.0F);
    EXPECT_THAT(Shown(), IsEmpty());
    Roll(-70.0F);
    EXPECT_THAT(Shown(), ElementsAre(on_its_side));
    MotorsOff();
    EXPECT_THAT(Shown(), IsEmpty()) << "it may lie on the deck";
}

// In the waves of 2026-12-27 it rolled over and back up to four times a second.
TEST_F(AssessmentTest, AnAlertDoesNotFlickerWhenTheRoverRollsInTheWaves) {
    Alerts alerts;
    View view = Look();
    const auto shown_after = [&](Time time, float roll) {
        const Time now = view.now + time;
        Roll(roll);
        rover.board.attitude->at = now;
        rover.board.heartbeat = rover.board.any_message = now;
        view = Look();
        view.now = now;
        return !alerts.Update(view, false).empty();
    };
    EXPECT_FALSE(shown_after(0s, 5.0F));
    EXPECT_TRUE(shown_after(100ms, 60.0F));
    for (int wave = 0; wave < 10; ++wave) {
        EXPECT_TRUE(shown_after(200ms, 10.0F));
        EXPECT_TRUE(shown_after(200ms, 60.0F));
    }
    EXPECT_TRUE(shown_after(2s, 10.0F));
    EXPECT_FALSE(shown_after(100ms, 10.0F)) << "it has been upright for more than two seconds";
}

TEST_F(AssessmentTest, WarnsAboutAnEmptyBattery) {
    ChargeTo(31);
    EXPECT_THAT(Shown(), IsEmpty());
    ChargeTo(30);
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The battery is at 30%. Head back."}));
    ChargeTo(15);
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kDanger, "The battery is at 15%. Bring the rover up now."}));
}

TEST_F(AssessmentTest, SaysWhenTheRoverDoesNotHearTheLaptop) {
    rover.board.sticks_lost = Report<bool>{true, kNow - 10s};
    EXPECT_THAT(Alerts().Update(Look(), false), IsEmpty()) << "the laptop may have just started to send sticks";
    ASSERT_THAT(Shown(), ::testing::SizeIs(1));
    EXPECT_EQ(Shown()[0].level, Level::kDanger);
    EXPECT_THAT(Shown()[0].text, HasSubstr("does not hear the laptop"));
    rover.board.sticks_lost->value = false;
    EXPECT_THAT(Shown(), IsEmpty());
}

TEST_F(AssessmentTest, SaysWhoSteers) {
    helm.paused = "another window is in front. Click this one to go on";
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "Paused: another window is in front. Click this one to go "
                                                            "on."}));
    helm.steering = false;
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The motors are on, but the laptop does not steer. Click "
                                                            "Take over, or End dive."}));
    replay = true;
    EXPECT_THAT(Shown(), IsEmpty()) << "there is nothing to click";
}

TEST_F(AssessmentTest, SaysWhenTheControllerHasGoneAwayDuringADive) {
    controller.lost = true;
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The controller has gone away. Press its PS button, or use "
                                                            "the keys."}));
    MotorsOff();
    EXPECT_THAT(Shown(), IsEmpty()) << "between two dives nobody needs it";
}

TEST_F(AssessmentTest, SaysThatTheMotorsAreOffWhenAControlIsTouched) {
    EXPECT_THAT(Shown(/*pushed_in_vain=*/true), IsEmpty());
    MotorsOff();
    EXPECT_THAT(Shown(true), ElementsAre(Alert{Level::kNeutral, "The motors are off. Start the dive first."}));
}

TEST_F(AssessmentTest, SaysWhenTheRoverStaysInAnotherGear) {
    helm.gear = {.chosen = SpeedGear::kHigh, .waiting = true};
    EXPECT_THAT(Shown(), IsEmpty());
    helm.gear = {.chosen = SpeedGear::kHigh, .ignored = true};
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The rover does not take the gear High. It stays in "
                                                            "Medium."}));
}

TEST_F(AssessmentTest, WarnsWhenTheDiveIsNotRecordedWell) {
    recorder.error = "The disk is gone";
    journal = JournalState{.error = "No journal"};
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The disk is gone"}, Alert{Level::kCaution, "No journal"}));
    recorder.error.clear();
    journal.reset();
    recorder.free_bytes = 1'000'000'000;
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The disk has room for only about 18 minutes."}));
}

TEST_F(AssessmentTest, RepeatsWhatTheRoverWarnsAboutForAMoment) {
    rover.board.warning = JustNow<std::string>("IMPACT DETECTED");
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The rover has hit something."}));
    rover.board.warning = JustNow<std::string>("SOMETHING NEW");
    EXPECT_THAT(Shown(), ElementsAre(Alert{Level::kCaution, "The rover says: SOMETHING NEW"}));
    rover.board.warning->at = kNow - 6s;
    EXPECT_THAT(Shown(), IsEmpty());
    rover.board.warning = JustNow<std::string>("OUT OF WATER");
    EXPECT_THAT(Shown(), IsEmpty()) << "the helm explains this one";
}

TEST_F(AssessmentTest, TheMostUrgentAlertComesFirst) {
    Roll(80.0F);
    helm.gear.ignored = true;
    ChargeTo(5);
    helm.problem = "It broke";
    std::vector<Level> levels;
    std::ranges::transform(Shown(), std::back_inserter(levels), &Alert::level);
    EXPECT_THAT(levels, ElementsAre(Level::kDanger, Level::kDanger, Level::kCaution, Level::kCaution));
    EXPECT_EQ(Shown()[0].text, "It broke");
}

// ---- Before a dive -------------------------------------------------------------------------

TEST_F(AssessmentTest, SaysWhatToLookAtBeforeADive) {
    MotorsOff();
    EXPECT_THAT(ChecksBeforeDive(Look()),
                ElementsAre(Check{Level::kGood, "Rover", "Connected", ""}, Check{Level::kGood, "Camera", "Live", ""},
                            Check{Level::kGood, "Battery", "88%", ""}, Check{Level::kGood, "Water", "In the water", ""},
                            Check{Level::kGood, "Disk", "Room for about 61 hours", ""}));

    rover.board.in_water = JustNow(false);
    rover.board.battery.reset();
    picture_at = kNow - 1s;
    recorder.free_bytes = 1'000'000'000;
    EXPECT_THAT(ChecksBeforeDive(Look()), ElementsAre(Check{Level::kGood, "Rover", "Connected", ""},
                                                      Check{Level::kCaution, "Camera", "The picture has stopped", ""},
                                                      Check{Level::kNeutral, "Battery", "Not known yet", ""},
                                                      Check{Level::kCaution, "Water", "Out of the water",
                                                            "The rover starts its motors only under water."},
                                                      Check{Level::kCaution, "Disk", "Room for about 18 minutes", ""}));
}

TEST_F(AssessmentTest, AControllerIsOnTheListOnlyIfThereIsOne) {
    MotorsOff();
    controller = {.connected = true, .name = "Pad", .counts = true};
    EXPECT_EQ(ChecksBeforeDive(Look()).back(), (Check{Level::kGood, "Controller", "Connected", ""}));
    controller.counts = false;
    EXPECT_EQ(ChecksBeforeDive(Look()).back(), (Check{Level::kCaution, "Controller", "Let go of its sticks", ""}));
}

TEST_F(AssessmentTest, SaysHowToConnect) {
    rover = {};
    picture_at.reset();
    const std::vector<Check> checks = ChecksBeforeDive(Look());
    ASSERT_THAT(checks, ::testing::SizeIs(3)) << "without a rover, its battery and the water are not known";
    EXPECT_EQ(checks[0].state, "Not connected");
    EXPECT_THAT(checks[0].advice, HasSubstr("join the Wi-Fi"));
    EXPECT_EQ(checks[1].state, "No picture yet");
}

}  // namespace
}  // namespace xiaobots::powerray
