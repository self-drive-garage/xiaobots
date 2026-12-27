#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {

/// The program FFmpeg, which does all the work on video. It runs next to this app and is
/// stopped when this object goes away.
class Ffmpeg {
public:
    /// What the arguments can send their results to, as "pipe:1" and "pipe:3".
    static constexpr int kVideo = 1;
    static constexpr int kPictures = 3;

    /// Throws std::runtime_error if FFmpeg is not installed.
    explicit Ffmpeg(const std::vector<std::string>& arguments);

    struct Chunk {
        int output = kVideo;
        std::span<const std::uint8_t> bytes;  // only until the next Read
    };
    /// The next bytes from either output. Returns nullopt if nothing comes within `wait` or
    /// if FFmpeg has ended.
    std::optional<Chunk> Read(std::chrono::milliseconds wait);

    /// True when FFmpeg is done and everything it wrote has been read.
    bool ended();
    /// What went wrong, or nullopt if it did everything it was asked to do.
    std::optional<std::string> Failure();

    /// Messages about damaged or lost pictures since the last call. They do not mean that
    /// FFmpeg gave up.
    std::vector<std::string> TakeWarnings() { return std::exchange(warnings_, {}); }

private:
    void AddMessages(std::string_view text);

    system::Subprocess process_;
    std::vector<std::uint8_t> buffer_;
    std::string unfinished_message_;
    std::string last_message_;
    std::vector<std::string> warnings_;
};

/// Splits at spaces, so that a command can be written the way it is typed in a terminal.
std::vector<std::string> Words(std::string_view text);

/// The arguments that send decoded pictures to Ffmpeg::kPictures.
inline constexpr std::string_view kPictureOutput =
    "-map 0:v:0 -c:v ppm -pix_fmt rgb24 -threads:v 1 -fps_mode passthrough -flush_packets 1 -f image2pipe pipe:3";

/// The arguments for a camera. `input` says what to read, and `codec` how to get H.264 video
/// from it. The video goes to Ffmpeg::kVideo the way AccessUnits expects it, and the decoded
/// pictures go to Ffmpeg::kPictures.
std::vector<std::string> CameraArguments(std::string_view input, std::string_view codec);

}  // namespace xiaobots::powerray
