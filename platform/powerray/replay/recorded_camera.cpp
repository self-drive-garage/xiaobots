#include "platform/powerray/replay/recorded_camera.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "platform/powerray/recording/media_clock.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"
#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr std::chrono::milliseconds kLongestWait = 10s;

/// Decodes a file twice in the same way: once into pictures, and once into a list with the
/// camera's own time of every picture. Damaged pictures can be missing, but never in only
/// one of the two.
std::vector<std::string> Arguments(const std::filesystem::path& file) {
    std::vector<std::string> arguments = Words("-copyts -f mpegts -i");
    arguments.push_back("file:" + file.string());
    arguments.append_range(
        Words("-map 0:v:0 -c:v rawvideo -fps_mode passthrough -enc_time_base 1:90000 -flush_packets 1 "
              "-f framecrc pipe:1"));
    arguments.append_range(Words(kPictureOutput));
    return arguments;
}

}  // namespace

RecordedCamera::RecordedCamera(runtime::Setup& setup)
    : stream_output_(setup.ports, "stream"),
      frame_(setup.ports, "frame"),
      status_(setup.ports, "status"),
      info_(setup.ports, "info"),
      folder_(system::UserPath(setup.settings.Require<std::string>("recording"))) {}

void RecordedCamera::Start(Time) {
    const RecordedDive dive(folder_);
    info_.Publish({.simulated = dive.simulated(), .address = "recording", .transport = "recording", .interface = {}});
    SetStatus({"Connecting"});
    RowReader rows(dive.FileFor("video_clock"));
    while (const auto row = rows.Next()) {
        const std::string name = row->at("file");
        if (files_.empty() || files_.back().name != name) {
            files_.push_back({.name = name, .arrivals = {}, .last = {}});
        }
        Arrival arrival{.at = dive.ReplayTime(row->at("host_us")), .camera_time = {}};
        if (const auto time = row->find("pts_90khz"); time != row->end() && time->is_number()) {
            arrival.camera_time = time->get<std::uint64_t>();
        }
        files_.back().arrivals.push_back(arrival);
    }
    for (const nlohmann::json& interruption : dive.manifest().at("video_interruptions")) {
        const std::string reason = interruption.at("reason");
        interruptions_.emplace(interruption.at("after_file"),
                               Moment{.at = dive.ReplayTime(interruption.at("detected_host_us")),
                                      .what = CameraStatus{"Reconnecting · " + reason}});
    }
    next_ = ReadNext();
    if (stream_output_.connected()) {
        stream_.emplace(dive);
    }
}

std::optional<Time> RecordedCamera::NextWake() const {
    std::optional<Time> wake;
    if (stream_ && stream_->next()) {
        wake = stream_->next()->at;
    }
    if (next_) {
        wake = wake ? std::min(*wake, next_->at) : next_->at;
    }
    return wake;
}

void RecordedCamera::Step(Time now) {
    while (stream_ && stream_->next() && stream_->next()->at <= now) {
        stream_output_.Publish(*stream_->next());
        stream_->Advance();
    }
    while (next_ && next_->at <= now) {
        if (auto* frame = std::get_if<VideoFrame>(&next_->what)) {
            frame_.Publish(std::move(*frame));
            SetStatus({"Live"});
        } else {
            SetStatus(std::get<CameraStatus>(next_->what));
        }
        next_ = ReadNext();
    }
}

void RecordedCamera::Stop(Time) { ffmpeg_.reset(); }

std::optional<RecordedCamera::Moment> RecordedCamera::ReadNext() {
    while (!files_.empty()) {
        File& file = files_.front();
        if (!ffmpeg_) {
            ffmpeg_.emplace(Arguments(folder_ / file.name));
        }
        if (auto frame = ReadPicture(file)) {
            const Time at = frame->at;
            return Moment{.at = at, .what = std::move(*frame)};
        }
        auto interruption = interruptions_.extract(file.name);
        ffmpeg_.reset();
        files_.pop_front();
        if (interruption) {
            return std::move(interruption.mapped());
        }
    }
    return std::nullopt;
}

std::optional<VideoFrame> RecordedCamera::ReadPicture(File& file) {
    while (waiting_frames_.empty() || waiting_times_.empty()) {
        if (const auto chunk = ffmpeg_->Read(kLongestWait)) {
            if (chunk->output == Ffmpeg::kVideo) {
                AddTimes(chunk->bytes);
            } else {
                waiting_frames_.append_range(pictures_.Add(chunk->bytes, {}) | std::views::as_rvalue);
            }
        } else if (!ffmpeg_->ended()) {
            throw std::runtime_error("FFmpeg does not finish reading " + file.name);
        } else if (const auto failure = ffmpeg_->Failure()) {
            throw std::runtime_error("Cannot play " + file.name + ": " + *failure);
        } else {
            waiting_frames_.clear();
            waiting_times_.clear();
            return std::nullopt;
        }
    }
    VideoFrame frame = std::move(waiting_frames_.front());
    waiting_frames_.pop_front();
    const std::uint64_t camera_time = waiting_times_.front();
    waiting_times_.pop_front();

    // Pictures that could not be decoded are in the list of arrivals but do not come out, so
    // go on to the arrival with the same camera time. If there is none, the next one is it.
    const auto same = std::ranges::find(file.arrivals, camera_time, &Arrival::camera_time);
    if (same != file.arrivals.end()) {
        file.arrivals.erase(file.arrivals.begin(), same);
    }
    if (!file.arrivals.empty()) {
        file.last = file.arrivals.front();
        file.arrivals.pop_front();
    }
    frame.at = file.last ? file.last->at : Time{};
    frame.id = ++frames_;
    return frame;
}

void RecordedCamera::AddTimes(std::span<const std::uint8_t> text) {
    unfinished_line_.append(text.begin(), text.end());
    for (std::size_t end = 0; (end = unfinished_line_.find('\n')) != std::string::npos;) {
        std::string line = unfinished_line_.substr(0, end);
        unfinished_line_.erase(0, end + 1);
        // stream, decoding time, showing time, duration, size, checksum
        std::ranges::replace(line, ',', ' ');
        std::istringstream words(line);
        std::int64_t stream = 0;
        std::int64_t decode = 0;
        std::int64_t show = 0;
        if (words >> stream >> decode >> show) {  // Lines that start with # are comments.
            waiting_times_.push_back(static_cast<std::uint64_t>(show) % kMediaClockRange);
        }
    }
}

void RecordedCamera::SetStatus(const CameraStatus& status) {
    if (std::exchange(status_text_, status.text) != status.text) {
        status_.Publish(status);
    }
}

}  // namespace xiaobots::powerray
