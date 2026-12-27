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
    const unsigned id = (packet[1] & 0x1fU) << 8U | packet[2];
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

}  // namespace xiaobots::powerray
