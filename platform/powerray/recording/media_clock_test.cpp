#include "platform/powerray/recording/media_clock.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

constexpr std::size_t kThirdPacket = 376;

std::vector<std::uint8_t> UnitWith(const std::vector<std::uint8_t>& third_packet) {
    std::vector<std::uint8_t> unit(3 * 188);
    std::ranges::copy(third_packet, unit.begin() + kThirdPacket);
    return unit;
}

TEST(MediaClockTest, SkipsOtherFieldsAndRejectsDamagedUnits) {
    const auto unit = UnitWith({0x47, 0x41, 0,    0x36, 7, 0x50, 0,    6, 0x28, 0x53, 0x7e, 0,    0,
                                0,    1,    0xe0, 0,    0, 0x80, 0x80, 5, 0x21, 0,    0x31, 0xa1, 0x4d});
    EXPECT_EQ(PresentationTime(unit), 807078u);
    for (std::size_t size = 0; size < unit.size(); ++size) {
        ASSERT_EQ(PresentationTime(std::span(unit).first(size)), std::nullopt);
    }
    const std::pair<std::size_t, std::uint8_t> damages[] = {{1, 0xc1}, {4, 255}, {19, 0}, {20, 4}, {23, 0x30}};
    for (const auto& [index, value] : damages) {
        auto damaged = unit;
        damaged[kThirdPacket + index] = value;
        EXPECT_EQ(PresentationTime(damaged), std::nullopt) << index;
    }
}

TEST(MediaClockTest, UsesTheTimeToShowNotTheTimeToDecode) {
    auto unit = UnitWith(
        {0x47, 0x41, 0, 0x10, 0, 0, 1, 0xe0, 0, 0, 0x80, 0xc0, 10, 0x3f, 255, 255, 255, 255, 0x11, 0, 1, 0, 1});
    EXPECT_EQ(PresentationTime(unit), kMediaClockRange - 1);
    std::ranges::copy(std::vector<std::uint8_t>{0x31, 0, 1, 0, 1}, unit.begin() + 389);
    EXPECT_EQ(PresentationTime(unit), 0u);
}

}  // namespace
}  // namespace xiaobots::powerray
