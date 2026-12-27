#include "platform/powerray/camera/ffmpeg.hpp"

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <format>
#include <ranges>
#include <system_error>

namespace xiaobots::powerray {
namespace {

using SystemClock = std::chrono::steady_clock;

constexpr int kMessages = 2;
constexpr std::array kOutputs = {Ffmpeg::kVideo, kMessages, Ffmpeg::kPictures};
constexpr std::size_t kBufferSize = std::size_t{64} * 1024;  // as much as a pipe can hold

constexpr std::size_t kLongestWarning = 240;
constexpr std::size_t kLongestFailure = 180;

/// What FFmpeg says when a picture arrived damaged.
constexpr std::array<std::string_view, 7> kDamage = {
    "RTP: missed",
    "corrupt",
    "concealing",
    "error while decoding",
    "Invalid NAL",
    "decode_slice_header error",
    "non monotonically increasing",
};

std::vector<std::string> Command(const std::vector<std::string>& arguments) {
    std::vector<std::string> command = Words("ffmpeg -nostdin -hide_banner -nostats -loglevel warning");
    command.append_range(arguments);
    return command;
}

}  // namespace

std::vector<std::string> Words(std::string_view text) {
    std::vector<std::string> words;
    for (const auto word : std::views::split(text, ' ')) {
        words.emplace_back(std::string_view(word));
    }
    return words;
}

std::vector<std::string> CameraArguments(std::string_view input, std::string_view codec) {
    // The packet numbers are the ones that AccessUnits looks for.
    return Words(std::format("-copyts -filter_threads 1 {} -map 0:v:0 {} "
                             "-mpegts_copyts 1 -muxdelay 0 -muxpreload 0 -mpegts_start_pid 256 "
                             "-mpegts_pmt_start_pid 4096 -mpegts_flags pat_pmt_at_frames -flush_packets 1 "
                             "-f mpegts pipe:1 {}",
                             input, codec, kPictureOutput));
}

Ffmpeg::Ffmpeg(const std::vector<std::string>& arguments)
    : process_(Command(arguments), {kOutputs.begin(), kOutputs.end()}), buffer_(kBufferSize) {}

std::optional<Ffmpeg::Chunk> Ffmpeg::Read(std::chrono::milliseconds wait) {
    const SystemClock::time_point deadline = SystemClock::now() + wait;
    while (!ended()) {
        std::array<pollfd, kOutputs.size()> wanted{};
        std::ranges::transform(kOutputs, wanted.begin(), [&](int output) {
            return pollfd{.fd = process_.output(output).get(), .events = POLLIN, .revents = 0};  // -1 is skipped
        });
        const bool closed = std::ranges::all_of(wanted, [](const pollfd& output) { return output.fd < 0; });
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - SystemClock::now());
        // Once it has closed all outputs, it ends any moment.
        ::poll(wanted.data(), wanted.size(), closed ? 1 : std::max(0, static_cast<int>(left.count())));

        for (std::size_t i = 0; i < wanted.size(); ++i) {
            if (wanted.at(i).revents == 0) {
                continue;
            }
            const int output = kOutputs.at(i);
            const ssize_t count = ::read(wanted.at(i).fd, buffer_.data(), buffer_.size());
            if (count == 0) {
                process_.output(output).Close();
            } else if (count < 0) {
                if (errno != EAGAIN && errno != EINTR) {
                    throw std::system_error(errno, std::generic_category(), "Reading from FFmpeg");
                }
            } else if (output == kMessages) {
                AddMessages({reinterpret_cast<const char*>(buffer_.data()), static_cast<std::size_t>(count)});
            } else {
                return Chunk{.output = output, .bytes = std::span(buffer_).first(static_cast<std::size_t>(count))};
            }
        }
        if (SystemClock::now() >= deadline) {
            break;
        }
    }
    return std::nullopt;
}

bool Ffmpeg::ended() {
    return std::ranges::all_of(kOutputs, [&](int output) { return !process_.output(output); }) &&
           process_.ExitCode().has_value();
}

std::optional<std::string> Ffmpeg::Failure() {
    const std::optional<int> code = process_.ExitCode();
    if (!code || code == 0) {
        return std::nullopt;
    }
    return last_message_.empty() ? std::format("FFmpeg exited ({})", *code) : last_message_;
}

void Ffmpeg::AddMessages(std::string_view text) {
    unfinished_message_ += text;
    for (std::size_t end = 0; (end = unfinished_message_.find('\n')) != std::string::npos;) {
        const std::string message = unfinished_message_.substr(0, end);
        unfinished_message_.erase(0, end + 1);
        if (std::ranges::any_of(kDamage, [&](std::string_view damage) { return message.contains(damage); })) {
            warnings_.push_back(message.substr(0, kLongestWarning));
        }
        last_message_ = message.substr(0, kLongestFailure);
    }
}

}  // namespace xiaobots::powerray
