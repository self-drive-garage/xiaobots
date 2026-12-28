#include "platform/powerray/rover/telemetry.hpp"

#include <chrono>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/rover/testing_frames.hpp"
#include "robotics/runtime/testing/bench.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;

class TelemetryTest : public ::testing::Test {
protected:
    void Send(decltype(RoverStream::what) what) {
        stream.Publish({bench.clock().Now(), std::move(what)});
        bench.Step();
    }
    std::vector<std::string> EventNames() {
        std::vector<std::string> names;
        for (const Event& event : runtime::testing::TakeAll(events)) {
            names.emplace_back(Name(event));
        }
        return names;
    }

    runtime::testing::Bench<Telemetry> bench;
    runtime::Output<RoverStream>& stream = bench.Sender<RoverStream>("stream");
    runtime::Queue<RoverState>& state = bench.Receiver<RoverState>("state");
    runtime::Queue<AttitudeSample>& attitude = bench.Receiver<AttitudeSample>("attitude");
    runtime::Queue<ImuSample>& imu = bench.Receiver<ImuSample>("imu");
    runtime::Queue<TelemetryRecord>& records = bench.Receiver<TelemetryRecord>("records");
    runtime::Queue<Event>& events = bench.Receiver<Event>("events");
};

TEST_F(TelemetryTest, PublishesStateImuRecordsAndEvents) {
    Send(RoverConnected{.connection = 1, .simulated = true});
    Bytes read = testing::Heartbeat();
    read.append_range(testing::Imu(500));
    read.append_range(testing::StatusText("IMPACT DETECTED"));
    read.append_range(testing::AttitudeReport({.yaw_rad = 1.0F}));
    read.append_range(testing::PvStatus(true));
    Send(RoverBytes{read});

    EXPECT_THAT(EventNames(),
                ElementsAre("telemetry_connected", "board_speed_gear", "board_status", "board_motor_status"));
    const auto states = runtime::testing::TakeAll(state);
    ASSERT_EQ(states.size(), 2u);
    EXPECT_EQ(states[1].board.motors_unlocked->value, true);
    EXPECT_EQ(runtime::testing::TakeAll(imu).size(), 1u);
    const auto turned = runtime::testing::TakeAll(attitude);
    ASSERT_EQ(turned.size(), 1u);
    EXPECT_EQ(turned[0].attitude.yaw_rad, 1.0F);
    const auto saved = runtime::testing::TakeAll(records);
    ASSERT_EQ(saved.size(), 1u);
    EXPECT_EQ(saved[0].bytes, read);
    EXPECT_EQ(saved[0].samples.size(), 5u);

    // The board repeats its state all the time. Only a change is an event.
    Send(RoverBytes{testing::Heartbeat()});
    Send(RoverBytes{testing::PvStatus(true)});
    EXPECT_TRUE(EventNames().empty());
    Send(RoverBytes{testing::Heartbeat(SpeedGear::kMedium)});
    Send(RoverBytes{testing::PvStatus(false)});
    const auto changes = runtime::testing::TakeAll(events);
    ASSERT_EQ(changes.size(), 2u);
    EXPECT_EQ(std::get<BoardSpeedGear>(changes[0].what).gear, "medium");
    EXPECT_TRUE(std::get<BoardMotorStatus>(changes[1].what).locked);
}

TEST_F(TelemetryTest, ReportsTheFirstFailureAndEveryLostConnectionOnly) {
    Send(RoverLost{"no route"});
    Send(RoverLost{"no route"});
    EXPECT_THAT(EventNames(), ElementsAre("telemetry_connection_error"));
    Send(RoverConnected{.connection = 1});
    Send(RoverLost{"closed"});
    Send(RoverLost{"no route"});
    EXPECT_THAT(EventNames(), ElementsAre("telemetry_connected", "telemetry_connection_error"));
    EXPECT_EQ(runtime::testing::TakeAll(state).back().status, "Reconnecting · no route");
}

TEST_F(TelemetryTest, NoticesOnItsOwnThatTheBoardWentQuiet) {
    Send(RoverConnected{.connection = 1});
    EXPECT_FALSE(bench.component().NextWake().has_value());
    Send(RoverBytes{testing::Heartbeat()});
    EventNames();
    bench.RunFor(2900ms);
    EXPECT_TRUE(EventNames().empty());
    bench.RunFor(200ms);
    EXPECT_THAT(EventNames(), ElementsAre("telemetry_stale"));
    const auto states = runtime::testing::TakeAll(state);
    EXPECT_EQ(states.back().generation, 2u);
    EXPECT_FALSE(states.back().board.heartbeat.has_value());
}

}  // namespace
}  // namespace xiaobots::powerray
