#include "platform/powerray/camera/access_units.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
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

/// A packet that carries `content`. Whatever does not fill it is made up for in front of it, the
/// way FFmpeg does it.
Bytes PacketWith(const Bytes& content, unsigned id = 256) {
    Bytes packet(AccessUnits::kPacket, 0xff);
    packet[0] = 0x47;
    packet[1] = static_cast<std::uint8_t>(id >> 8U);
    packet[2] = static_cast<std::uint8_t>(id);
    const std::size_t unused = packet.size() - 4 - content.size();
    packet[3] = unused > 0 ? 0x30 : 0x10;
    if (unused > 0) {
        packet[4] = static_cast<std::uint8_t>(unused - 1);
    }
    std::ranges::copy(content, packet.end() - static_cast<std::ptrdiff_t>(content.size()));
    return packet;
}

TEST(H264Picture, IsWhatIsLeftWithoutPacketsTablesAndHeader) {
    const Bytes header = {0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5, 0x21, 0, 1, 0, 1};
    Bytes picture(300);
    std::iota(picture.begin(), picture.end(), std::uint8_t{0});
    Bytes start = header;
    start.append_range(std::span(picture).first(170));
    Bytes only_flags = PacketWith({});
    only_flags[3] = 0x20;

    Bytes unit = PacketWith(Bytes(184), 0);
    unit.append_range(PacketWith(Bytes(184), 4096));
    unit.append_range(PacketWith(start));
    unit.append_range(only_flags);
    unit.append_range(PacketWith(Bytes(picture.begin() + 170, picture.end())));
    EXPECT_EQ(H264Picture(unit), picture);

    for (const std::size_t size : {std::size_t{0}, 2 * AccessUnits::kPacket, unit.size() - 1}) {
        EXPECT_EQ(H264Picture(std::span(unit).first(size)), std::nullopt) << size;
    }
    const std::size_t third = 2 * AccessUnits::kPacket;
    for (const std::size_t damaged : {third, third + 4, third + 6}) {
        Bytes bytes = unit;
        bytes[damaged] = 0xfe;
        EXPECT_EQ(H264Picture(bytes), std::nullopt) << damaged;
    }
}

TEST(AccessUnits, RejectsAnythingElse) {
    AccessUnits units;
    EXPECT_THROW(units.Add(Bytes(AccessUnits::kPacket, 0x11), Time(0)), std::runtime_error);
}

}  // namespace
}  // namespace xiaobots::powerray
