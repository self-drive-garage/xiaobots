#include "platform/powerray/recording/media_clock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace xiaobots::powerray {
namespace {

constexpr std::size_t kPacket = 188;  // of an MPEG transport stream

}  // namespace

std::optional<std::uint64_t> PresentationTime(std::span<const std::uint8_t> unit) {
    // A unit starts with two packets of tables. The third packet has the video header, which
    // contains the time stamp.
    if (unit.size() < 3 * kPacket || unit.size() % kPacket != 0) {
        return std::nullopt;
    }
    const std::span<const std::uint8_t> packet = unit.subspan(2 * kPacket, kPacket);
    const bool starts_video = packet[0] == 0x47 && (packet[1] & 0xdfU) == 0x41 && packet[2] == 0;
    const unsigned content = packet[3] >> 4U;
    if (!starts_video || (content != 1 && content != 3)) {
        return std::nullopt;
    }
    const std::size_t offset = content == 1 ? 4 : 5 + std::size_t{packet[4]};
    if (offset + 9 > kPacket) {
        return std::nullopt;
    }
    const std::span<const std::uint8_t> header = packet.subspan(offset);
    constexpr std::array<std::uint8_t, 3> kHeaderStart = {0, 0, 1};
    if (!std::ranges::equal(header.first(3), kHeaderStart) || header[3] >> 4U != 0xe || (header[6] & 0xf0U) != 0x80) {
        return std::nullopt;
    }
    // Either only the time to show the picture, or also the time to decode it.
    const unsigned flags = header[7] >> 6U;
    if (flags != 2 && flags != 3) {
        return std::nullopt;
    }
    const std::size_t length = header[8];
    const std::size_t size = std::size_t{header[4]} << 8U | header[5];
    if (length < (flags == 2 ? 5U : 10U) || (size != 0 && size < 3 + length) || 9 + length > header.size()) {
        return std::nullopt;
    }
    const std::span<const std::uint8_t> time = header.subspan(9);
    if ((time[0] & 0xf1U) != (flags << 4U | 1U) || (time[2] & 1U) == 0 || (time[4] & 1U) == 0) {
        return std::nullopt;
    }
    // 3 + 15 + 15 bits, each group followed by a marker bit.
    const auto fifteen_bits = [&](std::size_t at) { return (std::uint64_t{time[at]} << 8U | time[at + 1]) >> 1U; };
    return (std::uint64_t{time[0]} & 0x0eU) << 29U | fifteen_bits(1) << 15U | fifteen_bits(3);
}

}  // namespace xiaobots::powerray
