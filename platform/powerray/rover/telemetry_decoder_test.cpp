#include "platform/powerray/rover/telemetry_decoder.hpp"

#include <chrono>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/messages/little_endian.hpp"
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/testing_frames.hpp"

// The hexadecimal frames below are original messages from PowerRay dives.

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;
using testing::BoardFrame;
using testing::Damaged;
using testing::Hex;
using testing::StatusText;

constexpr mavlink::Sender kOtherComponent{2, 2};

class TelemetryDecoderTest : public ::testing::Test {
protected:
    TelemetryDecoderTest() { decoder.Connected(1); }

    TelemetryRecord Decode(const Bytes& bytes, int at_us) { return decoder.Decode(bytes, Time(at_us)); }
    const BoardReports& board() const { return decoder.state().board; }

    TelemetryDecoder decoder;
};

TEST_F(TelemetryDecoderTest, DecodesAnImuFrameSplitOverTwoReads) {
    const Bytes frame = Hex(
        "fe3e150201694e61bc00000000000000803f000000c0c3f51c41cdcccc3dcdcc4c3e9a9999becdcccc3e0000003f9a99193f00407a44"
        "00000000000000000000f041ff01e159");
    EXPECT_TRUE(Decode(Damaged(frame, 24), 8).samples.empty());
    EXPECT_TRUE(Decode(Bytes(frame.begin(), frame.begin() + 19), 9).samples.empty());
    const TelemetryRecord record = Decode(Bytes(frame.begin() + 19, frame.end()), 10);
    ASSERT_EQ(record.samples.size(), 1u);
    const nlohmann::json& row = record.samples[0].row;
    EXPECT_EQ(row["type"], "HIGHRES_IMU");
    EXPECT_EQ(row["source_time_us"], 12'345'678);
    EXPECT_EQ(row["host_receive_us"], 10);
    EXPECT_EQ(row["sequence"], 21);
    EXPECT_EQ(row["fields_updated"], 511);
    EXPECT_EQ(row["six_axes_fresh_finite"], true);
    EXPECT_EQ(decoder.state().imu.acceleration, (Vector3{1.0F, -2.0F, 9.81F}));
    EXPECT_EQ(decoder.state().imu.count, 1u);
    EXPECT_EQ(record.samples[0].fresh_imu_us, 12'345'678u);
    EXPECT_EQ(decoder.TakeImu().size(), 1u);
}

TEST_F(TelemetryDecoderTest, KeepsUnknownAxesAsNullAndNeverJoinsTwoConnections) {
    Bytes payload;
    AppendLittleEndian<std::uint64_t>(payload, 1'000'000);
    AppendLittleEndian(payload, std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < 12; ++i) {
        AppendLittleEndian(payload, 0.5F);
    }
    AppendLittleEndian<std::uint16_t>(payload, 0x38);  // Only the gyro was updated.
    const Bytes frame = BoardFrame(Id::HighresImu, payload);

    Decode(Bytes(frame.begin(), frame.begin() + 3), 100);
    decoder.Connected(2);
    EXPECT_TRUE(Decode(Bytes(frame.begin() + 3, frame.end()), 200).samples.empty());
    const TelemetryRecord record = Decode(frame, 300);
    ASSERT_EQ(record.samples.size(), 1u);
    const nlohmann::json& row = record.samples[0].row;
    EXPECT_EQ(row["connection"], 2);
    EXPECT_EQ(row["six_axes_fresh_finite"], false);
    EXPECT_EQ(row["fields_updated"], 0x38);
    EXPECT_TRUE(row["acceleration_m_s2"][0].is_null());
    EXPECT_FALSE(record.samples[0].fresh_imu_us.has_value());
}

TEST_F(TelemetryDecoderTest, ReadsTheRealLockState) {
    const Bytes locked = Hex("fe153702019600c0002015160500e5eb4c3f0000000000000000002433");
    const Bytes unlocked = Hex("fe158b02019600a400207b4e0708b00000000000000001000000005e6b");
    EXPECT_FALSE(board().motors_unlocked.has_value());

    TelemetrySample sample = Decode(locked, 10).samples.at(0);
    EXPECT_EQ(sample.row["motors_unlocked"], false);
    EXPECT_EQ(sample.row["light_percent"], 0);
    EXPECT_EQ(sample.motors_unlocked, false);
    Decode(locked, 20);
    EXPECT_EQ(board().motors_unlocked, (Report<bool>{false, Time(20)}));

    sample = Decode(unlocked, 30).samples.at(0);
    EXPECT_EQ(sample.row["motors_unlocked"], true);
    EXPECT_EQ(sample.motors_unlocked, true);
    EXPECT_EQ(board().motors_unlocked, (Report<bool>{true, Time(30)}));

    // Only the board itself knows, and only 0 and 1 mean anything.
    Decode(testing::PvStatus(false, 0, kOtherComponent), 40);
    Decode(Damaged(testing::PvStatus(false), 20), 50);
    Bytes nonsense(21);
    nonsense[16] = 7;
    EXPECT_FALSE(Decode(BoardFrame(Id::PvStatus, nonsense), 60).samples.at(0).row.contains("motors_unlocked"));
    EXPECT_EQ(board().motors_unlocked, (Report<bool>{true, Time(30)}));

    decoder.Connected(2);
    EXPECT_FALSE(board().motors_unlocked.has_value());
}

TEST_F(TelemetryDecoderTest, LosingTheSticksDoesNotLockTheMotors) {
    Decode(testing::PvStatus(true), 100);
    const TelemetryRecord lost = Decode(
        Hex("fe33160201fd024d414e55414c20434f4e54524f4c204c4f53542028617420743d3734373138346d732900000000000000000000"
            "0000000000eee2"),
        200);
    EXPECT_EQ(lost.samples.at(0).row["text"], "MANUAL CONTROL LOST (at t=747184ms)");
    EXPECT_EQ(lost.samples.at(0).row["severity"], 2);
    EXPECT_FALSE(lost.samples.at(0).motors_unlocked.has_value());
    EXPECT_EQ(board().sticks_lost, (Report<bool>{true, Time(200)}));
    EXPECT_EQ(board().motors_unlocked->value, true);

    Decode(
        Hex("fe332a0201fd064d414e55414c20434f4e54524f4c2052454741494e4544206166746572203838366d7300000000000000000000"
            "0000000000e392"),
        300);
    EXPECT_EQ(board().sticks_lost, (Report<bool>{false, Time(300)}));
    // That was good news, so the last warning is still the one before.
    EXPECT_EQ(board().warning, (Report<std::string>{"MANUAL CONTROL LOST", Time(200)}));
}

TEST_F(TelemetryDecoderTest, KnowsWhyTheRoverDidNotUnlock) {
    const Bytes refused = Hex(
        "fe33a20201fd024e4f5420494e544f205741544552000000000000000000000000000000000000000000000000000000000000000000"
        "000000eeee");
    Decode(StatusText("NOT INTO WATER", {1, 1}), 1);
    Decode(StatusText("NOT INTO WATER", kOtherComponent), 2);
    Decode(Damaged(refused, 30), 3);
    Decode(StatusText("PROBABLY NOT INTO WATER"), 4);
    EXPECT_FALSE(board().refusal || board().in_water);

    EXPECT_EQ(Decode(refused, 5).samples.at(0).row["rejection_reason"], "NOT INTO WATER");
    EXPECT_EQ(board().refusal, (Report<std::string>{"NOT INTO WATER", Time(5)}));
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(5)}));
    Decode(StatusText("NOT ACTIVATED"), 6);
    EXPECT_EQ(board().refusal, (Report<std::string>{"NOT ACTIVATED", Time(6)}));

    // When it unlocks after all, both are out of date.
    Decode(testing::PvStatus(false), 7);
    EXPECT_TRUE(board().refusal && board().in_water);
    Decode(testing::PvStatus(true), 8);
    EXPECT_FALSE(board().refusal || board().in_water);
}

TEST_F(TelemetryDecoderTest, ReplacesBytesThatAreNoAscii) {
    const TelemetryRecord record = Decode(StatusText("LEAK \xc3\x28\xff!"), 1);
    EXPECT_EQ(record.samples.at(0).row["text"], "LEAK ?(?!");
    EXPECT_NO_THROW(record.samples.at(0).row.dump());
    EXPECT_EQ(decoder.state().board.warning->value, "LEAK ?(?!");
}

TEST_F(TelemetryDecoderTest, ReadsDepthAndWaterWhereMavlinkHasAVelocity) {
    const Bytes deep = Hex("fe1c8c020120776412004ccdea3f00000000000000005e5eb33d0000803f0d1d0040ed5d");
    const Bytes no_water = Hex("fe1c31020120263410007d286f3d000000000000000000000000000000001484893df8f8");
    // The flag can be late, so "no water" means nothing before there was some.
    Decode(no_water, 10);
    EXPECT_FALSE(board().in_water.has_value());
    EXPECT_NEAR(board().depth_m->value, 0.067, 0.001);

    const nlohmann::json row = Decode(deep, 20).samples.at(0).row;
    EXPECT_NEAR(row["depth_m"].get<double>(), 2.0018, 0.0001);
    EXPECT_EQ(row["water_flag"], 1.0);
    EXPECT_FALSE(row.contains("ned_velocity_m_s"));
    EXPECT_EQ(board().depth_m->at, Time(20));
    EXPECT_EQ(board().in_water, (Report<bool>{true, Time(20)}));

    // The text comes first when the rover surfaces. The flag must not take it back.
    Decode(StatusText("OUT OF WATER"), 30);
    Decode(deep, 31);
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(30)}));
    Decode(no_water, 40);
    Decode(deep, 50);
    EXPECT_EQ(board().in_water, (Report<bool>{true, Time(50)}));
    Decode(no_water, 60);
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(60)}));

    Decode(testing::DepthReport(9.0F, true, kOtherComponent), 70);
    EXPECT_EQ(board().depth_m->at, Time(60));
    // At two meters the pressure is 20 kPa higher than that of the air.
    const Bytes pressure = Hex("fe208402018d3178d54700000000000000007c5efb3f00000000948c154a371cf0427c5efb3fe968");
    EXPECT_NEAR(Decode(pressure, 80).samples.at(0).row["absolute_pressure_kpa"].get<double>(), 120.055, 0.001);
}

TEST_F(TelemetryDecoderTest, ReadsTheBatteryAndKeepsUnknownValuesUnknown) {
    const nlohmann::json row =
        Decode(Hex("fe1f960201010000000000000000000000000000f83f87000000000000000000000000005d7d46"), 10)
            .samples.at(0)
            .row;
    EXPECT_EQ(row["battery_volts"], 16.376);
    EXPECT_EQ(row["battery_amps"], 1.35);
    EXPECT_EQ(row["battery_percent"], 93);
    EXPECT_EQ(board().battery, (Report<Battery>{{.volts = 16.376, .amps = 1.35, .percent = 93}, Time(10)}));

    Bytes unknown(31);
    unknown[14] = unknown[15] = 0xff;
    unknown[16] = unknown[17] = 0xff;
    unknown[30] = 0xff;
    Decode(BoardFrame(Id::SysStatus, unknown, kOtherComponent), 20);
    EXPECT_EQ(board().battery->at, Time(10));
    EXPECT_TRUE(Decode(BoardFrame(Id::SysStatus, unknown), 30).samples.at(0).row["battery_volts"].is_null());
    EXPECT_EQ(board().battery, (Report<Battery>{{}, Time(30)}));
}

TEST_F(TelemetryDecoderTest, ReadsTheGearAndDepthHoldFromTheHeartbeat) {
    const Bytes high_on = Hex("fe093f02010002000000020c010303a754");
    const Bytes low_off = Hex("fe093602010000000000020c000303db81");
    EXPECT_FALSE(board().speed_gear || board().depth_hold);
    TelemetrySample sample = Decode(high_on, 10).samples.at(0);
    EXPECT_EQ(sample.row["depth_hold"], true);
    EXPECT_EQ(sample.row["speed_gear"], "high");
    EXPECT_EQ(sample.speed_gear, SpeedGear::kHigh);
    Decode(high_on, 15);
    EXPECT_EQ(board().heartbeat, Time(15));

    EXPECT_TRUE(Decode(Damaged(low_off, 16), 20).samples.empty());
    const TelemetryRecord laptop = Decode(testing::Heartbeat(SpeedGear::kLow, mavlink::kLaptop), 30);
    EXPECT_FALSE(laptop.samples.at(0).row.contains("depth_hold"));
    EXPECT_EQ(board().speed_gear, (Report<SpeedGear>{SpeedGear::kHigh, Time(15)}));
    EXPECT_EQ(board().depth_hold, true);

    sample = Decode(low_off, 40).samples.at(0);
    EXPECT_EQ(sample.speed_gear, SpeedGear::kLow);
    EXPECT_EQ(board().depth_hold, false);
    // Only the lowest bit counts for depth hold, and a fourth gear is not known.
    const nlohmann::json row = Decode(BoardFrame(Id::Heartbeat, {3, 0, 0, 0, 2, 12, 0x80, 3, 3}), 50).samples.at(0).row;
    EXPECT_EQ(row["depth_hold"], false);
    EXPECT_EQ(row["custom_mode"], 3);
    EXPECT_FALSE(row.contains("speed_gear"));
    EXPECT_FALSE(board().speed_gear.has_value());
}

TEST_F(TelemetryDecoderTest, OnlyTheBoardsOwnStickMessagesAreEchoes) {
    Decode(testing::Sticks({}, 0, 2, mavlink::kLaptop), 10);
    Decode(testing::Sticks({}, 0, /*target=*/1), 20);
    EXPECT_TRUE(Decode(Damaged(testing::Sticks({}), 18), 30).samples.empty());
    EXPECT_FALSE(board().stick_echo.has_value());

    const nlohmann::json row = Decode(Hex("fe0b2502014502010000000000000000028155"), 40).samples.at(0).row;
    EXPECT_EQ(row["board_echo"], true);
    EXPECT_EQ(row["wire_axes"], (nlohmann::json{{"x", 258}, {"y", 0}, {"z", 0}, {"r", 0}}));
    EXPECT_EQ(board().stick_echo, (StickReport{.at = Time(40), .motion = {.forward = 258}}));
    Decode(Hex("fe0b620201450000000000000000000002ea26"), 50);
    EXPECT_EQ(board().stick_echo, (StickReport{.at = Time(50)}));

    // An unrelated command from a real dive.
    const nlohmann::json command = Decode(Hex("fe02500201a00400c714"), 60).samples.at(0).row;
    EXPECT_EQ(command["command"], 4);
    EXPECT_EQ(command["board_echo"], true);
}

TEST_F(TelemetryDecoderTest, ReadsHowTheRoverLiesInTheWater) {
    // Diving forward, with the nose 23 degrees down and turning left.
    Decode(Hex("fe1ca802011e1add1100567418bea7c1cdbe75c6d63f835981bfe2ad6ebf1fdb5cbe897a"), 10);
    ASSERT_TRUE(board().attitude.has_value());
    const Attitude& measured = board().attitude->value;
    EXPECT_NEAR(measured.roll_rad, -0.1489, 0.0001);
    EXPECT_NEAR(measured.pitch_rad, -0.4019, 0.0001);
    EXPECT_NEAR(measured.yaw_rad, 1.6779, 0.0001);
    EXPECT_NEAR(measured.yaw_rate_rad_s, -0.2157, 0.0001);

    Decode(testing::AttitudeReport({.roll_rad = 0.5F}, 0, kOtherComponent), 20);
    EXPECT_TRUE(Decode(Damaged(testing::AttitudeReport({.roll_rad = 0.5F}), 10), 30).samples.empty());
    EXPECT_EQ(board().attitude->at, Time(10));

    Decode(testing::AttitudeReport({.yaw_rad = std::numeric_limits<float>::quiet_NaN()}), 40);
    EXPECT_FALSE(board().attitude.has_value());

    const std::vector<AttitudeSample> samples = decoder.TakeAttitude();
    ASSERT_EQ(samples.size(), 1u);
    EXPECT_EQ(samples[0].source_ms, 1'170'714u);
    EXPECT_EQ(samples[0].generation, 1u);
    EXPECT_TRUE(decoder.TakeAttitude().empty());
}

TEST_F(TelemetryDecoderTest, MotorSpeedsKeepZeroAndTheirChannel) {
    const Bytes at_rest =
        Hex("fe2817020198000080410000000000000000b90e0000000000000000000000000000070200000000c60000000100e70b");
    const Bytes running =
        Hex("fe2883020198000080410000803f0000a0406c0f00000000000000000000000000008a275522f843c4000000020086b0");
    nlohmann::json row = Decode(at_rest, 100).samples.at(0).row;
    EXPECT_EQ(row["type"], "ESC_INFO");
    EXPECT_EQ(row["rpm_c"], 0);
    EXPECT_EQ(row["esc_index"], 1);
    EXPECT_EQ(row["volts"], 16.0);
    EXPECT_EQ(board().motors[1], (Report<MotorReadout>{{.rpm = 0, .amps_candidate = 0.0F}, Time(100)}));

    row = Decode(running, 110).samples.at(0).row;
    EXPECT_EQ(row["rpm_c"], 17'400);
    EXPECT_EQ(row["amps_candidate"], 5.0);
    EXPECT_EQ(board().motors[2], (Report<MotorReadout>{{.rpm = 17'400, .amps_candidate = 5.0F}, Time(110)}));

    Bytes fourth(40);
    fourth[38] = 3;
    Decode(BoardFrame(Id::EscInfo, fourth), 120);
    Decode(BoardFrame(Id::EscInfo, Bytes(40), {3, 1}), 130);
    EXPECT_TRUE(Decode(Damaged(at_rest, 38), 140).samples.empty());
    EXPECT_FALSE(board().motors[0].has_value());
    decoder.Connected(2);
    EXPECT_FALSE(board().motors[1].has_value());
}

TEST_F(TelemetryDecoderTest, LightPercentMustBeAPercentFromTheBoard) {
    Decode(testing::PvStatus(false, 15, kOtherComponent), 10);
    EXPECT_FALSE(board().light_percent.has_value());
    EXPECT_EQ(Decode(testing::PvStatus(false, 15), 40).samples.at(0).row["light_percent"], 15);
    Decode(testing::PvStatus(false, 101), 50);
    EXPECT_EQ(board().light_percent, (Report<int>{15, Time(40)}));
}

TEST_F(TelemetryDecoderTest, ARecordCarriesTheEarlierReadsOfItsFirstMessage) {
    const Bytes before = testing::PvStatus(false);
    const Bytes split = testing::PvStatus(true);
    Bytes first = before;
    first.insert(first.end(), split.begin(), split.begin() + 4);
    EXPECT_TRUE(Decode(first, 10).unfinished.empty());
    Decode(Bytes(split.begin() + 4, split.begin() + 17), 20);
    const TelemetryRecord record = Decode(Bytes(split.begin() + 17, split.end()), 30);
    ASSERT_EQ(record.unfinished.size(), 2u);
    EXPECT_EQ(record.unfinished[0].at, Time(10));
    EXPECT_EQ(record.unfinished[0].bytes, Bytes(split.begin(), split.begin() + 4));
    EXPECT_EQ(record.unfinished[1].at, Time(20));
    EXPECT_EQ(record.unfinished[1].bytes, Bytes(split.begin() + 4, split.begin() + 17));
    EXPECT_EQ(record.samples.at(0).motors_unlocked, true);
    EXPECT_TRUE(Decode(before, 40).unfinished.empty());
}

TEST_F(TelemetryDecoderTest, OldReportsAreForgottenWhenTheBoardGoesQuiet) {
    Decode(testing::Heartbeat(), 0);
    EXPECT_TRUE(Online(decoder.state(), 2999ms));
    EXPECT_FALSE(decoder.ExpireStale(2999ms));
    EXPECT_FALSE(Online(decoder.state(), 3s));  // Nothing at all for three seconds.

    for (int second = 1; second <= 11; ++second) {
        Decode(StatusText("STILL HERE"), second * 1'000'000);
    }
    EXPECT_TRUE(Online(decoder.state(), 11'999ms));
    EXPECT_FALSE(Online(decoder.state(), 12s));  // Traffic, but no heartbeat for twelve.
    Decode(testing::PvStatus(true), 11'500'000);
    Decode(Bytes{0xfe, 9}, 11'600'000);
    EXPECT_TRUE(decoder.ExpireStale(12s));
    EXPECT_FALSE(board().motors_unlocked.has_value());
    EXPECT_EQ(decoder.state().generation, 2u);
    EXPECT_TRUE(Decode(testing::Heartbeat(), 12'000'000).unfinished.empty());
    EXPECT_FALSE(decoder.ExpireStale(12s));
}

TEST(ImuTimingTest, SourceRateDoesNotDependOnArrivalBursts) {
    ImuTiming timing;
    ImuReadout readout;
    for (std::uint64_t i = 0; i < 11; ++i) {
        timing.Add(500ms * static_cast<int>(i / 5), i * 100'000, i % 2 == 0, readout);
    }
    EXPECT_EQ(readout.source_hz, 10.0);
    EXPECT_EQ(readout.arrival_hz, 10.0);
    EXPECT_EQ(readout.fresh_hz, 5.0);
    timing.Add(Time(1'000'001), 401'000'000, true, readout);
    EXPECT_EQ(readout.source_gaps, 1u);
    EXPECT_FALSE(readout.source_hz.has_value());
    timing.Add(Time(1'000'002), 3, true, readout);
    EXPECT_EQ(readout.source_gaps, 2u);
}

}  // namespace
}  // namespace xiaobots::powerray
