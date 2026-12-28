#include "platform/powerray/rover/telemetry_decoder.hpp"

#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <string>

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

TEST_F(TelemetryDecoderTest, ReadsBoardEventsFromARealDive) {
    Decode(Hex("fe099402010000000000020c010303d543"), 100);
    EXPECT_EQ(board().heartbeat, Time(100));
    EXPECT_EQ(board().locked, std::nullopt);

    const TelemetryRecord lost = Decode(
        Hex("fe33160201fd024d414e55414c20434f4e54524f4c204c4f53542028617420743d3734373138346d732900000000000000000000"
            "0000000000eee2"),
        200);
    EXPECT_EQ(lost.samples.at(0).row["text"], "MANUAL CONTROL LOST (at t=747184ms)");
    EXPECT_EQ(lost.samples.at(0).row["thrusters_locked"], true);
    EXPECT_EQ(lost.samples.at(0).motors_locked, true);

    // "MANUAL CONTROL REGAINED" does not say that the motors are unlocked.
    Decode(
        Hex("fe332a0201fd064d414e55414c20434f4e54524f4c2052454741494e4544206166746572203838366d7300000000000000000000"
            "0000000000e392"),
        300);
    EXPECT_EQ(board().locked, (Report<bool>{true, Time(200)}));

    const TelemetryRecord dry = Decode(
        Hex("fe332d0201fd024f5554204f4620574154455200000000000000000000000000000000000000000000000000000000000000000000"
            "000000003ab2"),
        400);
    EXPECT_EQ(dry.samples.at(0).row["in_water"], false);
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(400)}));
    EXPECT_FALSE(board().rejection.has_value());

    decoder.Connected(2);
    EXPECT_EQ(decoder.state().generation, 2u);
    EXPECT_FALSE(board().locked || board().in_water || board().heartbeat);
}

TEST_F(TelemetryDecoderTest, OnlyExactBoardTextsChangeTheMotorState) {
    Decode(StatusText("ARM BOOT", {1, 1}), 1);
    Decode(StatusText("ARM BOOT", kOtherComponent), 2);
    Decode(Damaged(StatusText("ARM BOOT"), 30), 3);
    Decode(StatusText("NOT ARM BOOT"), 4);
    Decode(StatusText("ARM BOOT (at t=soon)"), 4);
    EXPECT_FALSE(board().locked.has_value());
    Decode(StatusText("ARM BOOT"), 5);
    EXPECT_EQ(board().locked, (Report<bool>{false, Time(5)}));
    EXPECT_FALSE(board().in_water.has_value());

    Decode(StatusText("NOT INTO WATER"), 6);
    EXPECT_EQ(board().rejection, (Report<std::string>{"NOT INTO WATER", Time(6)}));
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(6)}));
    Decode(StatusText("NOT ACTIVATED"), 7);
    EXPECT_EQ(board().rejection, (Report<std::string>{"NOT ACTIVATED", Time(7)}));
    EXPECT_EQ(board().locked, (Report<bool>{false, Time(5)}));
}

TEST_F(TelemetryDecoderTest, AWetReportDoesNotUnlock) {
    Decode(StatusText("OUT OF WATER"), 10);
    Decode(StatusText("MANUAL CONTROL REGAINED"), 20);
    Decode(StatusText("IN WATER", {1, 1}), 30);
    EXPECT_EQ(board().in_water, (Report<bool>{false, Time(10)}));
    Decode(StatusText("IN WATER"), 40);
    EXPECT_EQ(board().in_water, (Report<bool>{true, Time(40)}));
    EXPECT_EQ(board().motor_stop, Time(10));
    EXPECT_FALSE(board().locked.has_value());
    EXPECT_EQ(decoder.state().stop_events, 1u);
}

TEST_F(TelemetryDecoderTest, ACommandEchoOnlyInvalidatesTheOppositeReport) {
    const Bytes unlock = testing::MotorCommand(mavlink::kUnlockCommand);
    const Bytes lock = testing::MotorCommand(mavlink::kLockCommand);
    Decode(unlock, 100);
    EXPECT_FALSE(board().locked.has_value());

    Decode(StatusText("ARM BOOT"), 200);
    Decode(unlock, 210);
    Decode(testing::MotorCommand(mavlink::kLockCommand, mavlink::kLaptop), 220);
    Decode(testing::MotorCommand(mavlink::kLockCommand, {2, 190}), 230);
    EXPECT_TRUE(Decode(Damaged(lock, 8), 240).samples.empty());
    // An unrelated command from a real dive.
    const TelemetryRecord other = Decode(Hex("fe02500201a00400c714"), 250);
    EXPECT_EQ(other.samples.at(0).row["command"], 4);
    EXPECT_EQ(other.samples.at(0).row["board_echo"], true);
    EXPECT_EQ(board().locked, (Report<bool>{false, Time(200)}));

    EXPECT_EQ(Decode(lock, 260).samples.at(0).row["prior_lock_report_invalidated"], true);
    EXPECT_FALSE(board().locked.has_value());

    Decode(StatusText("MANUAL CONTROL LOST"), 300);
    Decode(lock, 310);
    EXPECT_EQ(board().locked, (Report<bool>{true, Time(300)}));
    Decode(unlock, 320);
    EXPECT_FALSE(board().locked.has_value());
}

TEST_F(TelemetryDecoderTest, CenteredEchoesMustBeContinuousAndFromTheBoard) {
    Decode(testing::Sticks({}, 0, 2, mavlink::kLaptop), 10);
    Decode(Damaged(testing::Sticks({}), 18), 20);
    EXPECT_FALSE(board().stick_echo.has_value());

    const Bytes centered = Hex("fe0b620201450000000000000000000002ea26");
    Decode(Hex("fe0b2502014502010000000000000000028155"), 90);
    EXPECT_EQ(board().last_directional_echo->axes, (std::array<std::int16_t, 4>{258, 0, 0, 0}));
    Decode(centered, 100);
    Decode(centered, 200);
    EXPECT_EQ(board().echo_centered_since, Time(100));
    Decode(centered, 700'000);
    EXPECT_EQ(board().echo_centered_since, Time(700'000));

    Decode(testing::Sticks({}, 0, /*target=*/1), 710'000);
    EXPECT_FALSE(board().echo_centered_since.has_value());
    EXPECT_EQ(board().stick_echo->at, Time(700'000));

    Decode(centered, 720'000);
    Decode(testing::Sticks({}, /*buttons=*/1), 730'000);
    EXPECT_FALSE(board().echo_centered_since.has_value());

    Decode(centered, 740'000);
    Decode(StatusText("OUT OF WATER"), 750'000);
    EXPECT_FALSE(board().echo_centered_since.has_value());

    Decode(centered, 760'000);
    Decode(testing::Sticks({0, 0, 0, -250}), 770'000);
    EXPECT_EQ(board().last_directional_echo->axes, (std::array<std::int16_t, 4>{0, 0, 0, -250}));
    EXPECT_FALSE(board().echo_centered_since.has_value());

    decoder.Connected(2);
    EXPECT_FALSE(board().stick_echo || board().last_directional_echo);
}

TEST_F(TelemetryDecoderTest, RollNeedsAValidBoardAttitude) {
    Decode(Hex("fe1c8402011e01ab02001a154dbe95ea8a3d4940333fecd2eabd8a378abc3b66873d8c9a"), 10);
    ASSERT_TRUE(board().roll_rad.has_value());
    EXPECT_NEAR(board().roll_rad->value, -0.20027581, 1e-7);
    const std::optional<Report<float>> measured = board().roll_rad;

    const auto attitude = [](float roll) {
        Bytes payload(4);
        AppendLittleEndian(payload, roll);
        payload.resize(28);
        return payload;
    };
    Decode(BoardFrame(Id::Attitude, attitude(0.5F), kOtherComponent), 20);
    Decode(BoardFrame(Id::LocalPositionNed, attitude(0.5F)), 30);
    EXPECT_TRUE(Decode(Damaged(BoardFrame(Id::Attitude, attitude(0.5F)), 10), 40).samples.empty());
    EXPECT_EQ(board().roll_rad, measured);

    Decode(BoardFrame(Id::Attitude, attitude(std::numeric_limits<float>::quiet_NaN())), 50);
    EXPECT_FALSE(board().roll_rad.has_value());
    Decode(BoardFrame(Id::Attitude, attitude(0.0F)), 60);
    EXPECT_EQ(board().roll_rad, (Report<float>{0.0F, Time(60)}));
    decoder.Connected(2);
    EXPECT_FALSE(board().roll_rad.has_value());
}

TEST_F(TelemetryDecoderTest, DepthHoldFollowsTheBoardHeartbeat) {
    const Bytes on = Hex("fe093f02010002000000020c010303a754");
    const Bytes off = Hex("fe09fe02010000000000020c00030309ab");
    EXPECT_FALSE(board().depth_hold.has_value());
    EXPECT_EQ(Decode(on, 10).samples.at(0).row["depth_hold"], true);
    EXPECT_TRUE(Decode(Damaged(off, 16), 20).samples.empty());
    const TelemetryRecord laptop = Decode(testing::Heartbeat(false, mavlink::kLaptop), 30);
    EXPECT_FALSE(laptop.samples.at(0).row.contains("depth_hold"));
    EXPECT_EQ(board().depth_hold, true);
    EXPECT_EQ(board().heartbeat, Time(10));

    // Only the lowest bit counts.
    Bytes other_bits(9);
    other_bits[6] = 0x80;
    EXPECT_EQ(Decode(BoardFrame(Id::Heartbeat, other_bits), 40).samples.at(0).row["depth_hold"], false);
    EXPECT_EQ(Decode(off, 50).samples.at(0).row["depth_hold"], false);
    EXPECT_EQ(board().heartbeat, Time(50));
    decoder.Connected(2);
    EXPECT_FALSE(board().depth_hold || board().heartbeat);
}

TEST_F(TelemetryDecoderTest, MotorSpeedsKeepZeroAndTheirChannel) {
    const Bytes real =
        Hex("fe2817020198000080410000000000000000b90e0000000000000000000000000000070200000000c60000000100e70b");
    const TelemetryRecord record = Decode(real, 100);
    EXPECT_EQ(record.samples.at(0).row["type"], "ESC_INFO");
    EXPECT_EQ(record.samples.at(0).row["rpm_c"], 0);
    EXPECT_EQ(record.samples.at(0).row["esc_index"], 1);
    EXPECT_EQ(board().motor_rpm[1], (Report<std::uint16_t>{0, Time(100)}));

    const auto esc = [](std::uint8_t index, mavlink::Sender sender) {
        Bytes payload(40);
        payload[32] = 0x40;  // 40,000 rpm
        payload[33] = 0x9c;
        payload[38] = index;
        return BoardFrame(Id::EscInfo, payload, sender);
    };
    EXPECT_TRUE(Decode(Damaged(real, 38), 110).samples.empty());
    Decode(esc(2, mavlink::kBoard), 120);
    Decode(esc(2, {3, 1}), 130);
    Decode(esc(3, mavlink::kBoard), 140);
    EXPECT_FALSE(board().motor_rpm[0].has_value());
    EXPECT_EQ(board().motor_rpm[1], (Report<std::uint16_t>{0, Time(100)}));
    EXPECT_EQ(board().motor_rpm[2], (Report<std::uint16_t>{40'000, Time(120)}));
    decoder.Connected(2);
    EXPECT_FALSE(board().motor_rpm[1].has_value());
}

TEST_F(TelemetryDecoderTest, LightPercentMustBeAPercentFromTheBoard) {
    const auto light = [](std::uint8_t percent, mavlink::Sender sender = mavlink::kBoard) {
        Bytes payload(21);
        payload[14] = percent;
        return BoardFrame(Id::PvStatus, payload, sender);
    };
    Decode(light(15, kOtherComponent), 10);
    Decode(Damaged(light(15), 20), 20);
    EXPECT_FALSE(board().light_percent.has_value());
    EXPECT_EQ(Decode(light(15), 40).samples.at(0).row["light_percent"], 15);
    Decode(light(101), 50);
    EXPECT_EQ(board().light_percent, (Report<int>{15, Time(40)}));
    decoder.Connected(2);
    EXPECT_FALSE(board().light_percent.has_value());
}

TEST_F(TelemetryDecoderTest, ARecordCarriesTheEarlierReadsOfItsFirstMessage) {
    const Bytes lost = StatusText("MANUAL CONTROL LOST");
    const Bytes arm = StatusText("ARM BOOT");
    Bytes first = lost;
    first.insert(first.end(), arm.begin(), arm.begin() + 4);
    EXPECT_TRUE(Decode(first, 10).unfinished.empty());
    Decode(Bytes(arm.begin() + 4, arm.begin() + 17), 20);
    const TelemetryRecord record = Decode(Bytes(arm.begin() + 17, arm.end()), 30);
    ASSERT_EQ(record.unfinished.size(), 2u);
    EXPECT_EQ(record.unfinished[0].at, Time(10));
    EXPECT_EQ(record.unfinished[0].bytes, Bytes(arm.begin(), arm.begin() + 4));
    EXPECT_EQ(record.unfinished[1].at, Time(20));
    EXPECT_EQ(record.unfinished[1].bytes, Bytes(arm.begin() + 4, arm.begin() + 17));
    EXPECT_EQ(record.samples.at(0).row["text"], "ARM BOOT");
    EXPECT_TRUE(Decode(lost, 40).unfinished.empty());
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
    Decode(StatusText("ARM BOOT"), 11'500'000);
    Decode(Bytes{0xfe, 9}, 11'600'000);
    EXPECT_TRUE(decoder.ExpireStale(12s));
    EXPECT_FALSE(board().locked.has_value());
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
