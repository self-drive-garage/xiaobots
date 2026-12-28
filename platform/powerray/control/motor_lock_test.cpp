#include "platform/powerray/control/motor_lock.hpp"

#include <chrono>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

class MotorLockTest : public ::testing::Test {
protected:
    /// The rover's newest report. It is alive as long as it reports anything.
    void Report(bool unlocked, Time at) {
        rover.board.heartbeat = at;
        rover.board.motors_unlocked = {unlocked, at};
    }

    RoverState rover{.status = "Connected", .connected = true, .connection = 1, .generation = 1};
    MotorLock motors;
};

TEST_F(MotorLockTest, ALockReplacesAnUnlockAndEachRequestIsSentOnce) {
    Report(false, 1s);
    motors.Request(false, 1, 1s);
    EXPECT_EQ(motors.pending(), MotorRequest::kUnlock);
    motors.Request(true, 1, 1s);
    EXPECT_EQ(motors.pending(), MotorRequest::kLock);
    EXPECT_EQ(motors.TakeRequest(1s), true);
    EXPECT_EQ(motors.TakeRequest(1s), std::nullopt);
}

TEST_F(MotorLockTest, OnlyAReportFromAfterTheRequestConfirmsIt) {
    Report(true, 1s);
    motors.Request(false, 1, 1s);
    EXPECT_FALSE(motors.Update(rover, 1s));
    EXPECT_EQ(motors.pending(), MotorRequest::kUnlock);  // Not even sent yet.
    motors.TakeRequest(1s);
    EXPECT_FALSE(motors.Update(rover, 1s));
    EXPECT_EQ(motors.pending(), MotorRequest::kUnlock);
    Report(false, 1100ms);
    EXPECT_FALSE(motors.Update(rover, 1100ms));
    EXPECT_EQ(motors.pending(), MotorRequest::kUnlock);
    Report(true, 1200ms);
    EXPECT_FALSE(motors.Update(rover, 1200ms));
    EXPECT_EQ(motors.pending(), MotorRequest::kNone);
}

TEST_F(MotorLockTest, ExplainsWhyTheRoverDidNotUnlock) {
    const auto fail = [&](Time at) {
        const auto failure = motors.Update(rover, at);
        EXPECT_FALSE(motors.Update(rover, at));
        return failure ? failure->reason : "";
    };
    rover.board.refusal = {"NOT INTO WATER", 500ms};
    const auto ask = [&](Time at) {
        Report(false, at);
        motors.Request(false, rover.generation, at);
        motors.TakeRequest(at);
        EXPECT_FALSE(motors.Update(rover, at));  // An old refusal means nothing.
    };
    ask(1s);
    rover.board.refusal = {"NOT INTO WATER", 1100ms};
    EXPECT_EQ(fail(1100ms), "The rover says that it is not in the water. Put it under water, then start again.");
    ask(2s);
    rover.board.refusal = {"NOT ACTIVATED", 2100ms};
    EXPECT_EQ(fail(2100ms), "The rover says that it is not activated. Activate it with the maker's app first.");
    ask(3s);
    Report(false, 6s);
    EXPECT_EQ(fail(6s), "The rover did not unlock its motors, and did not say why. Start again.");
    ask(7s);
    ++rover.generation;
    EXPECT_EQ(fail(7s), "The connection to the rover broke off. Start again when it is back.");
}

TEST_F(MotorLockTest, ALockFollowsAnUnlockWithoutAnAnswer) {
    const auto ask = [&](Time at) {
        Report(false, at);
        motors.Request(false, rover.generation, at);
        motors.TakeRequest(at);
    };
    ask(1s);
    Report(false, 4s);
    ASSERT_FALSE(motors.Update(rover, 4s)->locked);
    EXPECT_EQ(motors.pending(), MotorRequest::kLock);
    EXPECT_EQ(motors.TakeRequest(4s), true);
    Report(false, 4100ms);
    EXPECT_FALSE(motors.Update(rover, 4100ms));
    EXPECT_EQ(motors.pending(), MotorRequest::kNone);

    ask(5s);
    ++rover.generation;
    EXPECT_TRUE(motors.Update(rover, 5s));
    EXPECT_EQ(motors.TakeRequest(5s), true) << "the unlock may still arrive";

    // A rover that has said no does not start its motors later.
    ask(6s);
    rover.board.refusal = {"NOT INTO WATER", 6100ms};
    EXPECT_TRUE(motors.Update(rover, 6100ms));
    EXPECT_EQ(motors.pending(), MotorRequest::kNone);
    // Nor does one that has never heard of it.
    motors.Request(false, rover.generation, 7s);
    ++rover.generation;
    EXPECT_TRUE(motors.Update(rover, 7s));
    EXPECT_EQ(motors.pending(), MotorRequest::kNone);
}

TEST_F(MotorLockTest, KnowsWhetherTheMotorsMayBeOn) {
    const auto look = [&](Time now) {
        motors.Update(rover, now);
        return motors.may_be_on();
    };
    EXPECT_FALSE(look(0s));
    Report(true, 1s);  // The handset.
    EXPECT_TRUE(look(1s));
    Report(false, 2s);
    EXPECT_FALSE(look(2s));

    motors.Request(false, 1, 3s);
    EXPECT_FALSE(look(3s)) << "it was not sent yet";
    motors.TakeRequest(3s);
    EXPECT_TRUE(look(3s));
    Report(false, 3100ms);
    EXPECT_TRUE(look(3100ms)) << "the rover may not have read the unlock yet";
    EXPECT_TRUE(look(7s)) << "it is silent, and only the old report is left";
    rover.board = {};
    EXPECT_TRUE(look(8s));
    Report(false, 9s);
    EXPECT_FALSE(look(9s));
}

TEST_F(MotorLockTest, ALockWaitsThroughAShortInterruption) {
    Report(true, 1s);
    motors.Request(true, 1, 1s);
    ++rover.generation;
    rover.connected = false;
    EXPECT_FALSE(motors.Update(rover, 3s));
    EXPECT_EQ(motors.TakeRequest(3s), true);
    const auto failure = motors.Update(rover, 6s);
    ASSERT_TRUE(failure);
    EXPECT_TRUE(failure->locked);
    EXPECT_EQ(failure->reason, "The rover did not confirm that its motors are locked. Keep clear of the propellers.");

    motors.Request(true, 1, 7s);
    EXPECT_EQ(motors.Update(rover, 10s)->reason,
              "The lock could not be sent. The motors may still be on: keep clear of the propellers.");
}

TEST_F(MotorLockTest, SendsOnlyALockAgainOverANewConnection) {
    Report(true, 1s);
    motors.Request(true, 1, 1s);
    motors.TakeRequest(1s);
    motors.Reconnected(3500ms);
    EXPECT_EQ(motors.TakeRequest(3500ms), true);
    EXPECT_FALSE(motors.Update(rover, 6s));  // The rover has three seconds again.
    EXPECT_EQ(motors.pending(), MotorRequest::kLock);

    motors.Request(false, 1, 7s);
    motors.TakeRequest(7s);
    motors.Reconnected(8s);
    EXPECT_EQ(motors.TakeRequest(8s), std::nullopt);
}

}  // namespace
}  // namespace xiaobots::powerray
