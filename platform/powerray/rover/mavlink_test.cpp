#include "platform/powerray/rover/mavlink.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/rover/testing_frames.hpp"

namespace xiaobots::powerray::mavlink {
namespace {

using ::testing::ElementsAre;

// Frames from an independent MAVLink implementation.
TEST(MavlinkTest, SentFramesMatchIndependentFixtures) {
    EXPECT_THAT(EncodeSticks(0, {}),
                ElementsAre(0xfe, 11, 0, 255, 190, 69, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0x91, 0xff));
    EXPECT_THAT(EncodeSticks(197, {.forward = 280, .right = 175, .up = -140}),
                ElementsAre(0xfe, 11, 197, 255, 190, 69, 0x74, 0xff, 0xaf, 0, 0x18, 1, 0, 0, 0, 0, 2, 0x99, 0x1d));
    EXPECT_THAT(EncodeHeartbeat(254), ElementsAre(0xfe, 9, 254, 255, 190, 0, 0, 0, 0, 0, 6, 0, 0x81, 0, 3, 0x0a, 0x7e));
    EXPECT_THAT(EncodeLight(42, true), ElementsAre(0xfe, 4, 42, 255, 190, 170, 100, 0, 0, 0, 0x1e, 0x7b));
    EXPECT_THAT(EncodeLight(255, false), ElementsAre(0xfe, 4, 255, 255, 190, 170, 0, 0, 0, 0, 0x85, 0x58));
}

// Payloads and checksums from the ROS 2 driver at sequence 42. A positive turn in ROS means
// left; ours means right.
TEST(MavlinkTest, SingleAxesMatchTheRosDriver) {
    const auto payload = [](const Motion& motion) {
        const Bytes frame = EncodeSticks(42, motion);
        return Bytes(frame.begin() + 6, frame.end());
    };
    EXPECT_THAT(payload({.right = -250}), ElementsAre(0, 0, 0x06, 0xff, 0, 0, 0, 0, 0, 0, 2, 0x86, 0xa4));
    EXPECT_THAT(payload({.right = 250}), ElementsAre(0, 0, 0xfa, 0, 0, 0, 0, 0, 0, 0, 2, 0x68, 0x4c));
    EXPECT_THAT(payload({.up = 250}), ElementsAre(0xfa, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0xfa, 0x3f));
    EXPECT_THAT(payload({.up = -250}), ElementsAre(0x06, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0x35, 0x27));
}

// The maker's app sends these, according to the source of the ROS 2 driver.
TEST(MavlinkTest, SpeedGearsMatchTheMakersApp) {
    using testing::Hex;
    EXPECT_EQ(EncodeSpeedGear(0, SpeedGear::kLow), Hex("fe0600ffbe0b0000000002ffa58d"));
    EXPECT_EQ(EncodeSpeedGear(0, SpeedGear::kMedium), Hex("fe0600ffbe0b0100000002ff7012"));
    EXPECT_EQ(EncodeSpeedGear(0, SpeedGear::kHigh), Hex("fe0600ffbe0b0200000002ff1eba"));
}

TEST(MavlinkTest, SticksNeverGoBeyondFullTravel) {
    constexpr std::int16_t kLow = std::numeric_limits<std::int16_t>::min();
    constexpr std::int16_t kHigh = std::numeric_limits<std::int16_t>::max();
    EXPECT_EQ(EncodeSticks(4, {.forward = kLow, .right = kHigh, .up = kLow}),
              EncodeSticks(4, {.forward = -1000, .right = 1000, .up = -1000}));
}

TEST(MavlinkTest, RefusesToEncodeNonsense) {
    const Bytes payload(3);
    EXPECT_THROW(Encode({.id = Id::Heartbeat, .payload = payload}), std::invalid_argument);
    EXPECT_THROW(Encode({.id = static_cast<Id>(77), .payload = payload}), std::invalid_argument);
}

std::vector<int> Sequences(Decoder& decoder, std::span<const std::uint8_t> bytes) {
    std::vector<int> sequences;
    decoder.Push(bytes, [&](const Frame& frame) { sequences.push_back(frame.sequence); });
    return sequences;
}

TEST(DecoderTest, FindsFramesAcrossReadsAndNoise) {
    Bytes stream = {1, 2, 3};
    const auto append = [&stream](const Bytes& bytes) { stream.insert(stream.end(), bytes.begin(), bytes.end()); };
    append(EncodeHeartbeat(10));
    Bytes damaged = EncodeSticks(11, {});
    damaged[8] ^= 1U;
    append(damaged);
    append({0xfe, 2, 12, 2, 1, 99, 0, 0, 0, 0});  // A type nobody knows is skipped as a whole.
    append(EncodeMotorLock(13, true));

    Decoder whole;
    EXPECT_THAT(Sequences(whole, stream), ElementsAre(10, 13));
    EXPECT_TRUE(whole.unfinished().empty());

    Decoder bytewise;
    std::vector<int> found;
    for (const std::uint8_t byte : stream) {
        found.append_range(Sequences(bytewise, std::span(&byte, 1)));
    }
    EXPECT_THAT(found, ElementsAre(10, 13));
}

TEST(DecoderTest, KeepsTheStartOfAnUnfinishedFrame) {
    const Bytes frame = EncodeHeartbeat(1);
    Decoder decoder;
    EXPECT_TRUE(Sequences(decoder, std::span(frame).first(7)).empty());
    EXPECT_EQ(decoder.unfinished().size(), 7u);
    EXPECT_THAT(Sequences(decoder, std::span(frame).subspan(7)), ElementsAre(1));

    EXPECT_TRUE(Sequences(decoder, std::span(frame).first(7)).empty());
    decoder.Reset();
    EXPECT_TRUE(Sequences(decoder, std::span(frame).subspan(7)).empty());
}

}  // namespace
}  // namespace xiaobots::powerray::mavlink
