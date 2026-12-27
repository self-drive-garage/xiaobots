#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "platform/powerray/camera/access_units.hpp"
#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray::testing {

/// The H.264 header that the PowerRay's camera sends with every key picture.
inline constexpr std::array<std::uint8_t, 44> kPowerRayHeader = {
    0x27, 0x4d, 0x00, 0x2a, 0x9a, 0x64, 0x02, 0x80, 0x2d, 0xd3, 0x50, 0x10, 0x10, 0x14, 0x00,
    0x00, 0x0f, 0xa0, 0x00, 0x03, 0x0d, 0x43, 0xa1, 0x80, 0x0f, 0x99, 0x00, 0x03, 0xe6, 0x36,
    0xef, 0x2e, 0x34, 0x30, 0x01, 0xf3, 0x20, 0x00, 0x7c, 0xc6, 0xdd, 0xe5, 0xc2, 0x80};

/// The first bytes of a key picture with this header.
inline Bytes KeyPicture(const Bytes& header) {
    Bytes picture = {0, 0, 0, 1, 0x09, 0x10, 0, 0, 0, 1};
    picture.append_range(header);
    picture.append_range(Bytes{0, 0, 0, 1, 0x28, 0xee, 0x3c, 0x80, 0, 0, 0, 1, 0x25, 0x88});
    return picture;
}

/// A picture of the PowerRay's camera that fits into one packet.
inline VideoStream Picture(Time at, bool key) {
    Bytes start = {0x47, 0x41, 0, 0x10, 0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0};
    if (key) {
        start.append_range(KeyPicture({kPowerRayHeader.begin(), kPowerRayHeader.end()}));
    }
    Bytes packet(AccessUnits::kPacket, 0xff);
    std::ranges::copy(start, packet.begin());
    return {.at = at, .what = VideoUnit{.key = key, .bytes = packet}};
}

}  // namespace xiaobots::powerray::testing
