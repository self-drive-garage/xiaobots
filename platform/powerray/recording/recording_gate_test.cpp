#include "platform/powerray/recording/recording_gate.hpp"

#include <chrono>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

TEST(RecordingGateTest, ARepeatedUnlockStartsNothingUntilThereIsANewOne) {
    RecordingGate gate;
    EXPECT_TRUE(gate.Report(1, 10us, false));  // Unlocked with the handset.
    gate.Stop(20us);
    EXPECT_FALSE(gate.Report(1, 15us, true));  // An old lock report that arrives late.
    EXPECT_FALSE(gate.Report(1, 25us, false));
    gate.Request(1, 30us, false);
    EXPECT_FALSE(gate.Report(1, 29us, false));  // From before the request.
    EXPECT_TRUE(gate.Report(1, 31us, false));
    EXPECT_FALSE(gate.Report(1, 32us, false));
    gate.Request(1, 40us, true);
    EXPECT_FALSE(gate.Report(1, 45us, false));  // A late unlock after the lock.
    EXPECT_FALSE(gate.Report(1, 50us, true));   // Now it is really locked.
    EXPECT_TRUE(gate.Report(1, 55us, false));
    gate.Request(2, 60us, false);
    EXPECT_FALSE(gate.Report(1, 65us, false));  // From the connection before.
    EXPECT_TRUE(gate.Report(2, 66us, false));
}

}  // namespace
}  // namespace xiaobots::powerray
