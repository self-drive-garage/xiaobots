#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "platform/powerray/messages/camera.hpp"

namespace xiaobots::powerray {

/// Reads the decoded pictures from FFmpeg, which come one after the other in the PPM format:
/// three short lines of text and then the colors. Each picture says how large it is, so the
/// camera may change that at any time.
class PictureReader {
public:
    /// Takes the next bytes, which may end anywhere, and returns the pictures that are
    /// complete now, marked with the time `now` and without a number. Throws
    /// std::runtime_error if these are not such pictures.
    std::vector<VideoFrame> Add(std::span<const std::uint8_t> bytes, Time now);

private:
    void AddLine();

    std::array<std::string, 3> header_;
    std::size_t line_ = 0;  // 3 when the header is complete
    VideoFrame frame_;
    std::size_t size_ = 0;
};

}  // namespace xiaobots::powerray
