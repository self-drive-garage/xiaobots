#include "platform/powerray/rover/simulated_rover.hpp"

#include <array>
#include <chrono>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "robotics/runtime/testing/bench.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;
using ::testing::Pair;

/// Reads the simulated rover through the decoder that a real rover uses.
class SimulatedRoverTest : public ::testing::Test {
protected:
    SimulatedRoverTest() {
        bench.Start();
        link = writers.Pop()->link;
    }

    const RoverState& After(Time duration) {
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
        return decoder.state();
    }

    runtime::testing::Bench<SimulatedRover> bench;
    runtime::Queue<RoverStream>& stream = bench.Receiver<RoverStream>("stream");
    runtime::Queue<RoverWriter>& writers = bench.Receiver<RoverWriter>("writer");
    runtime::Queue<SourceInfo>& info = bench.Receiver<SourceInfo>("info");
    std::shared_ptr<RoverLink> link;
    TelemetryDecoder decoder;
    std::vector<std::pair<int, std::string>> said;  // with how serious it is
};

TEST_F(SimulatedRoverTest, AnswersLikeTheRealControlBoard) {
    EXPECT_TRUE(info.Pop()->simulated);
    const RoverState& rover = After(1s);
    EXPECT_TRUE(Online(rover, 1s));
    EXPECT_EQ(rover.status, "Simulated");
    EXPECT_EQ(rover.board.locked->value, true);
    EXPECT_EQ(rover.board.light_percent->value, 0);

    link->Write(mavlink::EncodeMotorLock(0, /*locked=*/false));
    link->Write(mavlink::EncodeLight(1, /*on=*/true));
    link->Write(mavlink::EncodeSticks(2, {.forward = 250}));
    After(300ms);
    EXPECT_EQ(rover.board.locked->value, false);
    EXPECT_EQ(rover.board.light_percent->value, 100);
    EXPECT_EQ(rover.board.stick_echo->axes, (std::array<std::int16_t, 4>{0, 0, 250, 0}));
    EXPECT_THAT(said, ElementsAre(Pair(2, "MANUAL CONTROL LOST"), Pair(6, "ARM BOOT")));
}

TEST_F(SimulatedRoverTest, TurnsOnlyWhileItsMotorsAreUnlocked) {
    const RoverState& rover = After(500ms);
    const float at_rest = *rover.imu.angular_velocity[2];
    link->Write(mavlink::EncodeSticks(0, {.right = 500}));
    After(1s);
    EXPECT_FLOAT_EQ(*rover.imu.angular_velocity[2], at_rest);

    link->Write(mavlink::EncodeMotorLock(1, /*locked=*/false));
    After(1s);
    EXPECT_GT(*rover.imu.angular_velocity[2], at_rest + 0.4F);
}

}  // namespace
}  // namespace xiaobots::powerray
