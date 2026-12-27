#include "platform/powerray/camera/picture_reader.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace xiaobots::powerray {
namespace {

constexpr int kLargestWidth = 8192;
constexpr int kLargestHeight = 4320;
constexpr std::size_t kLongestLine = 32;

}  // namespace

std::vector<VideoFrame> PictureReader::Add(std::span<const std::uint8_t> bytes, Time now) {
    std::vector<VideoFrame> complete;
    while (!bytes.empty()) {
        if (line_ < header_.size()) {
            const char next = static_cast<char>(bytes.front());
            bytes = bytes.subspan(1);
            std::string& line = header_.at(line_);
            if (next == '\n') {
                AddLine();
            } else if (line.size() == kLongestLine) {
                throw std::runtime_error("Invalid preview frame header");
            } else {
                line += next;
            }
            continue;
        }
        const std::span<const std::uint8_t> colors = bytes.first(std::min(bytes.size(), size_ - frame_.rgb.size()));
        frame_.rgb.append_range(colors);
        bytes = bytes.subspan(colors.size());
        if (frame_.rgb.size() == size_) {
            frame_.at = now;
            complete.push_back(std::exchange(frame_, {}));
            header_ = {};
            line_ = 0;
        }
    }
    return complete;
}

void PictureReader::AddLine() {
    ++line_;
    if (line_ < header_.size()) {
        return;
    }
    if (header_[0] != "P6") {
        throw std::runtime_error("Invalid preview frame header");
    }
    std::istringstream size(header_[1]);
    std::string rest;
    const bool read = static_cast<bool>(size >> frame_.width >> frame_.height) && !(size >> rest);
    if (!read || frame_.width < 1 || frame_.width > kLargestWidth || frame_.height < 1 ||
        frame_.height > kLargestHeight) {
        throw std::runtime_error("Invalid preview dimensions");
    }
    if (header_[2] != "255") {
        throw std::runtime_error("Invalid RGB sample depth");
    }
    size_ = static_cast<std::size_t>(frame_.width) * static_cast<std::size_t>(frame_.height) * 3;
    frame_.rgb.reserve(size_);
}

}  // namespace xiaobots::powerray
