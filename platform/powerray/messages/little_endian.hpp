#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace xiaobots::powerray {

static_assert(std::endian::native == std::endian::little, "this code runs on little-endian computers only");

/// Reads a number from the rover's byte order.
template <class T>
T ReadLittleEndian(std::span<const std::uint8_t> bytes, std::size_t offset) {
    if (offset + sizeof(T) > bytes.size()) {
        throw std::out_of_range("message is too short");
    }
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

/// Appends a number in the rover's byte order.
template <class T>
void AppendLittleEndian(std::vector<std::uint8_t>& bytes, T value) {
    const auto raw = std::bit_cast<std::array<std::uint8_t, sizeof(T)>>(value);
    bytes.insert(bytes.end(), raw.begin(), raw.end());
}

}  // namespace xiaobots::powerray
