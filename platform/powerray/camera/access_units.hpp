#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray {

/// Cuts the compressed video from FFmpeg into whole pictures, so that a recording can start
/// and stop between two of them. The video is an MPEG transport stream: packets of the same
/// size, with two small tables before every picture.
class AccessUnits {
public:
    static constexpr std::size_t kPacket = 188;

    /// Takes the next bytes, which may end anywhere, and returns the pictures that are
    /// complete now. That is only known when the next one begins, so the last picture of a
    /// connection never comes out: it may have been cut off.
    ///
    /// `now` is when the bytes arrived. Throws std::runtime_error if this is not the stream
    /// that FFmpeg was asked for.
    std::vector<VideoStream> Add(std::span<const std::uint8_t> bytes, Time now);

private:
    using Packet = std::array<std::uint8_t, kPacket>;

    std::optional<VideoStream> AddPacket(std::span<const std::uint8_t> packet, Time now);

    Bytes unfinished_packet_;
    std::optional<Packet> program_table_;
    std::optional<Packet> stream_table_;
    VideoUnit unit_;
    Time unit_at_{};
};

/// The compressed picture in the bytes of a VideoUnit, without the transport stream around it:
/// H.264 with start codes ("Annex B"), as video viewers want it. Returns nullopt if the bytes
/// are damaged.
std::optional<Bytes> H264Picture(std::span<const std::uint8_t> unit);

}  // namespace xiaobots::powerray
