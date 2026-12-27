#include "platform/powerray/control/motor_lock.hpp"

#include <chrono>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

RoverState Connected(Time now) {
    RoverState rover{.status = "Connected", .connected = true, .connection = 1, .generation = 1};
    rover.board.heartbeat = now;
    return rover;
}

// Echoes prove an unlock only together with our own centered sticks, for two seconds after
// the unlock was really sent.
class EchoProofTest : public ::testing::Test {
protected:
    EchoProofTest() {
        rover.board.stick_echo = StickReport{.at = kNow};
        rover.board.echo_centered_since = 100us;
    }
    bool Permitted(Time now, const MotorLock::OwnSticks& sticks) {
        motors.Update(rover, now, sticks);
        return motors.View(rover, now).motion_permitted;
    }
    void SendUnlock() {
        motors.Update(rover, 400us, own);
        motors.Request(false, 400us);
        EXPECT_EQ(motors.TakeRequest(rover, 400us, own), false);
    }

    static constexpr Time kNow = 3100ms;
    MotorLock motors;
    RoverState rover = Connected(kNow);
    MotorLock::OwnSticks own{.session = 7, .centered = MotorLock::OwnSticks::Span{100us, kNow}};
};

TEST_F(EchoProofTest, NeedsAnUnlockThatWasSentCompletely) {
    EXPECT_FALSE(Permitted(kNow, own));
    SendUnlock();
    EXPECT_FALSE(Permitted(kNow, own));
    motors.Written(1s);
    EXPECT_TRUE(Permitted(kNow, own));
    EXPECT_EQ(motors.View(rover, kNow).label, "Steering ready");
    EXPECT_EQ(motors.View(rover, kNow).locked, std::nullopt);
}

TEST_F(EchoProofTest, NeedsTwoSecondsOfFreshCenteredSticksOnBothSides) {
    SendUnlock();
    motors.Written(1s);
    using Span = MotorLock::OwnSticks::Span;
    EXPECT_FALSE(Permitted(kNow, {.session = 7, .centered = std::nullopt}));
    EXPECT_FALSE(Permitted(kNow, {.session = 7, .centered = Span{100us, kNow - 600ms}}));
    EXPECT_FALSE(Permitted(kNow, {.session = 7, .centered = Span{kNow - 100ms, kNow}}));
    rover.board.echo_centered_since = kNow - 1900ms;
    EXPECT_FALSE(Permitted(kNow, own));
    rover.board.echo_centered_since = kNow - 2000ms;
    EXPECT_TRUE(Permitted(kNow, own));
}

TEST_F(EchoProofTest, EndsWhenEchoesStopAndDoesNotComeBack) {
    SendUnlock();
    motors.Written(1s);
    ASSERT_TRUE(Permitted(kNow, own));
    const Time later = kNow + 5s;
    rover.board.heartbeat = later;
    EXPECT_FALSE(Permitted(later, own));
    rover.board.stick_echo->at = later;
    EXPECT_FALSE(Permitted(later, own));
}

TEST_F(EchoProofTest, EndsWithThePilotSessionAStopOrALockReport) {
    const auto prove = [&] {
        motors = {};
        rover = Connected(kNow);
        rover.board.stick_echo = StickReport{.at = kNow};
        rover.board.echo_centered_since = 100us;
        SendUnlock();
        motors.Written(1s);
        return Permitted(kNow, own);
    };
    ASSERT_TRUE(prove());
    EXPECT_FALSE(Permitted(kNow, {.session = 8, .centered = own.centered}));
    ASSERT_TRUE(prove());
    ++rover.stop_events;
    EXPECT_FALSE(Permitted(kNow, own));
    ASSERT_TRUE(prove());
    rover.board.locked = {true, kNow};
    EXPECT_FALSE(Permitted(kNow, own));
}

TEST(MotorLockTest, ALockReplacesAnUnlockAndEachRequestIsSentOnce) {
    const RoverState rover = Connected(1s);
    MotorLock motors;
    motors.Update(rover, 1s, {});
    motors.Request(false, 1s);
    EXPECT_FALSE(motors.View(rover, 1s).can_unlock);
    EXPECT_TRUE(motors.View(rover, 1s).can_lock);
    motors.Request(true, 1s);
    EXPECT_EQ(motors.TakeRequest(rover, 1s, {}), true);
    EXPECT_EQ(motors.TakeRequest(rover, 1s, {}), std::nullopt);
    EXPECT_FALSE(motors.View(rover, 1s).can_lock);
    EXPECT_FALSE(motors.View(rover, 1s).can_unlock);
}

TEST(MotorLockTest, AnUnansweredRequestEndsWithoutConfirmingAnything) {
    RoverState rover = Connected(1s);
    MotorLock motors;
    motors.Update(rover, 1s, {});
    motors.Request(false, 1s);
    EXPECT_EQ(motors.TakeRequest(rover, 1s, {}), false);
    rover.board.heartbeat = 5s;
    motors.Update(rover, 5s, {});
    const MotorView view = motors.View(rover, 5s);
    EXPECT_FALSE(view.pending);
    EXPECT_EQ(view.locked, std::nullopt);
    EXPECT_EQ(view.label, "Unlock unconfirmed");
    EXPECT_EQ(view.note, "Unlock · no confirming motor report.");
    EXPECT_EQ(motors.TakeRequest(rover, 5s, {}), std::nullopt);
}

TEST(MotorLockTest, ARequestThatWasNeverSentExpires) {
    RoverState rover = Connected(1s);
    MotorLock motors;
    motors.Update(rover, 1s, {});
    motors.Request(true, 1s);
    rover.board.heartbeat = 5s;
    EXPECT_EQ(motors.TakeRequest(rover, 5s, {}), std::nullopt);
    EXPECT_EQ(motors.View(rover, 5s).note, "Lock · request expired before sending.");
}

TEST(MotorLockTest, AnUnlockReportCountsOnlyWhileNothingNewerContradictsIt) {
    RoverState rover = Connected(10s);
    rover.board.locked = {false, 5s};
    MotorLock motors;
    const auto permitted = [&] {
        motors.Update(rover, 10s, {});
        return motors.View(rover, 10s).motion_permitted;
    };
    EXPECT_TRUE(permitted());
    EXPECT_EQ(motors.View(rover, 10s).note, "Reported by the rover 5 s ago.");

    rover.board.motor_stop = 6s;
    EXPECT_FALSE(permitted());
    rover.board.motor_stop = 4s;
    EXPECT_TRUE(permitted());

    rover.board.rejection = {"NOT ACTIVATED", 6s};
    EXPECT_FALSE(permitted());
    rover.board.rejection.reset();

    rover.board.in_water = {false, 6s};
    EXPECT_FALSE(permitted());
    EXPECT_EQ(motors.View(rover, 10s).label, "Dry reported");
    rover.board.in_water = {true, 6s};
    EXPECT_TRUE(permitted());

    // Nothing counts once the rover is quiet.
    rover.board.heartbeat = -5s;
    EXPECT_FALSE(permitted());
    EXPECT_EQ(motors.View(rover, 10s).label, "Waiting for rover");
}

TEST(MotorLockTest, ExplainsWhyAnUnlockWasRefusedOrInterrupted) {
    RoverState rover = Connected(1s);
    MotorLock motors;
    const auto unlock = [&](Time at) {
        rover.board.heartbeat = at;
        motors.Update(rover, at, {});
        motors.Request(false, at);
        EXPECT_EQ(motors.TakeRequest(rover, at, {}), false);
    };
    unlock(1s);
    rover.board.rejection = {"NOT ACTIVATED", 2s};
    motors.Update(rover, 2s, {});
    EXPECT_EQ(motors.View(rover, 2s).label, "Unlock rejected");
    EXPECT_EQ(motors.View(rover, 2s).waiting_hint, "Rover activation is required.");

    unlock(3s);
    ++rover.stop_events;
    motors.Update(rover, 4s, {});
    EXPECT_EQ(motors.View(rover, 4s).label, "Unlock interrupted");
}

}  // namespace
}  // namespace xiaobots::powerray
