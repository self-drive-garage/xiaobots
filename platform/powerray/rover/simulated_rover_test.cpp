#include "platform/powerray/rover/simulated_rover.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "robotics/runtime/testing/bench.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::StartsWith;

/// The simulated rover, read through the decoder that a real rover uses.
struct Rover {
    explicit Rover(nlohmann::json settings = nlohmann::json::object()) : bench(std::move(settings)) {
        bench.Start();
        link = writers.Pop()->link;
        After(500ms);
    }

    void After(Time duration) {
        bench.RunFor(duration);
        while (const auto message = stream.Pop()) {
            if (const auto* connected = std::get_if<RoverConnected>(&message->what)) {
                decoder.Connected(connected->connection, connected->simulated);
            } else if (const auto* received = std::get_if<RoverBytes>(&message->what)) {
                for (const TelemetrySample& sample : decoder.Decode(received->bytes, message->at).samples) {
                    if (sample.type == "STATUSTEXT") {
                        said.emplace_back(sample.row["severity"].get<int>(), sample.row["text"].get<std::string>());
                    }
                }
            }
        }
    }
    /// Keeps the sticks there, the way the helm does it.
    void Drive(const Motion& motion, Time duration) {
        for (Time passed{}; passed < duration; passed += 50ms) {
            link->Write(mavlink::EncodeSticks(0, motion));
            After(50ms);
        }
    }

    const BoardReports& board() const { return decoder.state().board; }
    float yaw() const { return board().attitude->value.yaw_rad; }
    float depth() const { return board().depth_m->value; }

    runtime::testing::Bench<SimulatedRover> bench;
    runtime::Queue<RoverStream>& stream = bench.Receiver<RoverStream>("stream");
    runtime::Queue<RoverWriter>& writers = bench.Receiver<RoverWriter>("writer");
    runtime::Queue<SourceInfo>& info = bench.Receiver<SourceInfo>("info");
    std::shared_ptr<RoverLink> link;
    TelemetryDecoder decoder;
    std::vector<std::pair<int, std::string>> said;  // with how serious it is
};

TEST(SimulatedRoverTest, ReportsEverythingThatTheRealBoardReports) {
    Rover rover;
    EXPECT_TRUE(rover.info.Pop()->simulated);
    EXPECT_TRUE(Online(rover.decoder.state(), 500ms));
    EXPECT_EQ(rover.decoder.state().status, "Simulated");
    EXPECT_EQ(rover.board().motors_unlocked->value, false);
    EXPECT_EQ(rover.board().speed_gear->value, SpeedGear::kLow);
    EXPECT_EQ(rover.board().light_percent->value, 0);
    EXPECT_EQ(rover.board().in_water->value, true);
    EXPECT_EQ(rover.board().battery->value.percent, 97);
    EXPECT_NEAR(rover.board().battery->value.volts.value(), 16.65, 0.02);
    EXPECT_FLOAT_EQ(rover.depth(), 0.0F);
    EXPECT_EQ(rover.decoder.state().imu.count, 6u);
    EXPECT_THAT(rover.said, IsEmpty());
}

TEST(SimulatedRoverTest, DoesWhatItIsTold) {
    Rover rover;
    rover.link->Write(mavlink::EncodeSpeedGear(0, SpeedGear::kMedium));
    rover.link->Write(mavlink::EncodeMotorLock(1, /*locked=*/false));
    rover.link->Write(mavlink::EncodeLight(2, /*on=*/true));
    const Motion motion{.forward = 750, .right = 250, .up = -500};
    rover.Drive(motion, 1500ms);
    EXPECT_EQ(rover.board().motors_unlocked->value, true);
    EXPECT_EQ(rover.board().speed_gear->value, SpeedGear::kMedium);
    EXPECT_EQ(rover.board().light_percent->value, 100);
    EXPECT_EQ(rover.board().stick_echo->motion, motion);
    EXPECT_GT(rover.board().motors[0]->value.rpm, rover.board().motors[1]->value.rpm) << "it turns right";
    EXPECT_THAT(rover.said, IsEmpty());

    rover.link->Write(mavlink::EncodeMotorLock(3, /*locked=*/true));
    rover.After(300ms);
    EXPECT_EQ(rover.board().motors_unlocked->value, false);
}

TEST(SimulatedRoverTest, MovesOnlyWhileItsMotorsAreUnlocked) {
    const Motion right_and_down{.right = 750, .up = -750};
    Rover locked;
    locked.Drive(right_and_down, 2s);
    EXPECT_LT(locked.yaw(), 0.1F);
    EXPECT_FLOAT_EQ(locked.depth(), 0.0F);

    Rover unlocked;
    unlocked.link->Write(mavlink::EncodeMotorLock(0, /*locked=*/false));
    unlocked.Drive(right_and_down, 2s);
    EXPECT_GT(unlocked.yaw(), 0.4F);
    EXPECT_GT(unlocked.depth(), 0.05F);
    EXPECT_LT(unlocked.board().attitude->value.pitch_rad, -0.3F) << "it dives nose first";
}

TEST(SimulatedRoverTest, AHigherGearIsFaster) {
    const auto yaw_after_a_turn = [](SpeedGear gear) {
        Rover rover;
        rover.link->Write(mavlink::EncodeSpeedGear(0, gear));
        rover.link->Write(mavlink::EncodeMotorLock(1, /*locked=*/false));
        rover.Drive({.right = 500}, 2s);
        return rover.yaw();
    };
    EXPECT_GT(yaw_after_a_turn(SpeedGear::kMedium), 1.5F * yaw_after_a_turn(SpeedGear::kLow));
}

TEST(SimulatedRoverTest, CentersTheSticksWhenNothingComesButStaysUnlocked) {
    Rover rover;
    rover.link->Write(mavlink::EncodeMotorLock(0, /*locked=*/false));
    rover.Drive({.right = 750}, 1s);
    rover.After(2s);
    EXPECT_THAT(rover.said, ElementsAre(Pair(2, StartsWith("MANUAL CONTROL LOST (at t="))));
    EXPECT_EQ(rover.board().sticks_lost->value, true);
    EXPECT_EQ(rover.board().motors_unlocked->value, true);
    EXPECT_LT(rover.board().attitude->value.yaw_rate_rad_s, 0.2F);

    rover.Drive({.right = 750}, 1s);
    EXPECT_THAT(rover.said.back(), Pair(6, StartsWith("MANUAL CONTROL REGAINED after ")));
    EXPECT_EQ(rover.board().sticks_lost->value, false);
    EXPECT_GT(rover.board().attitude->value.yaw_rate_rad_s, 0.3F);
}

TEST(SimulatedRoverTest, RefusesToUnlockOutOfTheWater) {
    Rover rover({{"in_water", false}});
    rover.link->Write(mavlink::EncodeMotorLock(0, /*locked=*/false));
    rover.After(500ms);
    EXPECT_EQ(rover.board().motors_unlocked->value, false);
    EXPECT_EQ(rover.board().refusal->value, "NOT INTO WATER");
    EXPECT_EQ(rover.board().in_water->value, false);
}

}  // namespace
}  // namespace xiaobots::powerray
