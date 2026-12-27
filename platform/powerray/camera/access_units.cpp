#include "platform/powerray/camera/access_units.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace xiaobots::powerray {
namespace {

// The numbers that ffmpeg.cpp asks for, except for the first, which is fixed.
constexpr unsigned kProgramTable = 0;
constexpr unsigned kStreamTable = 4096;
constexpr unsigned kVideo = 256;

constexpr std::uint8_t kSync = 0x47;
constexpr std::size_t kLargestUnit = std::size_t{16} * 1024 * 1024;

/// The packet says that decoding can start here.
bool IsKey(std::span<const std::uint8_t> packet) {
    const bool has_flags = (packet[3] & 0x20U) != 0 && packet[4] >= 1;
    return has_flags && (packet[5] & 0x40U) != 0;
}

unsigned IdOf(std::span<const std::uint8_t> packet) { return (packet[1] & 0x1fU) << 8U | packet[2]; }

/// The part of the stream that a packet carries, or nullopt if the packet is damaged.
std::optional<std::span<const std::uint8_t>> ContentOf(std::span<const std::uint8_t> packet) {
    const bool has_flags = (packet[3] & 0x20U) != 0;
    const bool has_content = (packet[3] & 0x10U) != 0;
    const std::size_t start = has_flags ? 5 + std::size_t{packet[4]} : 4;
    if (packet[0] != kSync || start > packet.size()) {
        return std::nullopt;
    }
    return packet.subspan(has_content ? start : packet.size());
}

}  // namespace

std::vector<VideoStream> AccessUnits::Add(std::span<const std::uint8_t> bytes, Time now) {
    unfinished_packet_.append_range(bytes);
    std::vector<VideoStream> complete;
    std::span<const std::uint8_t> left = unfinished_packet_;
    while (left.size() >= kPacket) {
        if (auto unit = AddPacket(left.first(kPacket), now)) {
            complete.push_back(std::move(*unit));
        }
        left = left.subspan(kPacket);
    }
    unfinished_packet_ = Bytes(left.begin(), left.end());
    return complete;
}

std::optional<VideoStream> AccessUnits::AddPacket(std::span<const std::uint8_t> packet, Time now) {
    if (packet[0] != kSync) {
        throw std::runtime_error("Misaligned FFmpeg transport stream");
    }
    const bool start = (packet[1] & 0x40U) != 0;
    const unsigned id = IdOf(packet);
    if (id != kVideo) {
        if (start && (id == kProgramTable || id == kStreamTable)) {
            std::ranges::copy(packet, (id == kProgramTable ? program_table_ : stream_table_).emplace().begin());
        }
        return std::nullopt;
    }
    std::optional<VideoStream> complete;
    if (start) {
        if (!unit_.bytes.empty()) {
            complete = VideoStream{.at = unit_at_, .what = std::exchange(unit_, {})};
        }
        if (!program_table_ || !stream_table_) {
            return complete;
        }
        unit_.bytes.append_range(*program_table_);
        unit_.bytes.append_range(*stream_table_);
        unit_.key = IsKey(packet);
        unit_at_ = now;
    }
    if (!unit_.bytes.empty()) {
        if (unit_.bytes.size() > kLargestUnit) {
            throw std::runtime_error("Oversized video access unit");
        }
        unit_.bytes.append_range(packet);
    }
    return complete;
}

std::optional<Bytes> H264Picture(std::span<const std::uint8_t> unit) {
    Bytes video;
    for (; unit.size() >= AccessUnits::kPacket; unit = unit.subspan(AccessUnits::kPacket)) {
        const std::span<const std::uint8_t> packet = unit.first(AccessUnits::kPacket);
        const auto content = ContentOf(packet);
        if (!content) {
            return std::nullopt;
        }
        if (IdOf(packet) == kVideo) {
            video.append_range(*content);
        }
    }
    // In front of the picture is a header with the camera's time. Its last fixed byte says how
    // much more of it follows.
    constexpr std::array<std::uint8_t, 3> kHeaderStart = {0, 0, 1};
    constexpr std::size_t kFixedHeader = 9;
    if (!unit.empty() || video.size() < kFixedHeader || !std::ranges::starts_with(video, kHeaderStart)) {
        return std::nullopt;
    }
    const std::size_t header = kFixedHeader + video[kFixedHeader - 1];
    if (header > video.size()) {
        return std::nullopt;
    }
    video.erase(video.begin(), video.begin() + static_cast<std::ptrdiff_t>(header));
    return video;
}

}  // namespace xiaobots::powerray
