#include "platform/powerray/camera/access_units.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

Bytes Packet(unsigned id, bool start, bool key) {
    Bytes packet(AccessUnits::kPacket, 0xff);
    packet[0] = 0x47;
    packet[1] = static_cast<std::uint8_t>(id >> 8U | (start ? 0x40U : 0U));
    packet[2] = static_cast<std::uint8_t>(id);
    packet[3] = 0x30;
    packet[4] = 1;
    packet[5] = key ? 0x40 : 0;
    return packet;
}

/// The second picture is a key picture made of two packets.
const std::vector<Bytes> kPackets = {
    Packet(256, true, false),  // before the tables, so it cannot be decoded
    Packet(0, true, false),    //
    Packet(4096, true, false), Packet(256, true, true),   Packet(256, false, false),
    Packet(0, true, false),    Packet(4096, true, false), Packet(256, true, false),
};

Bytes Join(std::size_t first, std::size_t last) {
    Bytes bytes;
    for (std::size_t i = first; i < last; ++i) {
        bytes.append_range(kPackets.at(i));
    }
    return bytes;
}

TEST(AccessUnits, ReturnsOnlyWholeUnitsWithTheTablesAndTheKeyFlag) {
    AccessUnits units;
    std::vector<VideoStream> complete;
    for (std::size_t i = 0; i < kPackets.size(); ++i) {
        complete.append_range(units.Add(kPackets[i], Time(i)));
    }
    ASSERT_EQ(complete.size(), 1U);
    EXPECT_EQ(complete[0].at, Time(3));
    const auto& unit = std::get<VideoUnit>(complete[0].what);
    EXPECT_TRUE(unit.key);
    EXPECT_EQ(unit.bytes, Join(1, 5));
}

TEST(AccessUnits, DoesNotCareWhereTheBytesAreCut) {
    const Bytes stream = Join(0, kPackets.size());
    for (const std::size_t size : {1U, 7U, 187U, 189U, 1000U}) {
        AccessUnits units;
        std::vector<VideoStream> complete;
        for (std::size_t at = 0; at < stream.size(); at += size) {
            const auto piece = std::span(stream).subspan(at, std::min(size, stream.size() - at));
            complete.append_range(units.Add(piece, Time(0)));
        }
        ASSERT_EQ(complete.size(), 1U) << size;
        EXPECT_EQ(std::get<VideoUnit>(complete[0].what).bytes, Join(1, 5)) << size;
    }
}

TEST(AccessUnits, RejectsAnythingElse) {
    AccessUnits units;
    EXPECT_THROW(units.Add(Bytes(AccessUnits::kPacket, 0x11), Time(0)), std::runtime_error);
}

}  // namespace
}  // namespace xiaobots::powerray
