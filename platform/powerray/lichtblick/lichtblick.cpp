#include "platform/powerray/lichtblick/lichtblick.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <format>
#include <utility>
#include <variant>
#include <vector>

#include "platform/powerray/replay/recorded_dive.hpp"
#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::MessagePtr;
using runtime::Need;

/// How often to look for viewers, and to try again if the port was taken.
constexpr Time kCheckPeriod = 1s;

/// Longer than the recorder needs to begin a dive, and than most cameras need between two key
/// pictures.
constexpr std::uint64_t kRecentNs = std::chrono::nanoseconds(10s).count();

// How much can wait while the disk is busy.
constexpr std::size_t kCapacity = 4096;
constexpr std::size_t kVideoCapacity = 256;

std::filesystem::path PathIn(runtime::Settings& settings, const std::string& name) {
    const std::string text = settings.Get<std::string>(name, "");
    return text.empty() ? std::filesystem::path() : system::UserPath(text);
}

}  // namespace

Lichtblick::Lichtblick(runtime::Setup& setup)
    : video_(setup.ports, "video", kVideoCapacity),
      records_(setup.ports, "records", kCapacity),
      events_(setup.ports, "events", kCapacity),
      helm_(setup.ports, "helm", kCapacity),
      heading_(setup.ports, "heading", kCapacity, Need::Optional),
      proposal_(setup.ports, "proposal", kCapacity, Need::Optional),
      recorder_(setup.ports, "recorder", Need::Optional),
      state_(setup.ports, "state"),
      port_(setup.settings.Find<std::uint16_t>("port")),
      recording_(PathIn(setup.settings, "recording")),
      file_path_(PathIn(setup.settings, "file")),
      clock_(setup.clock),
      stop_(setup.stop) {}

void Lichtblick::Start(Time now) {
    runtime::UtcTime start = clock_.UtcAt(Time::zero());
    if (!recording_.empty()) {
        const RecordedDive dive(recording_);
        start = dive.start_utc();
        end_ = dive.end();
    }
    topics_.emplace(start);
    if (!file_path_.empty()) {
        file_.emplace(file_path_);
    }
    OpenLiveView();
    PublishState();
    next_check_ = now + kCheckPeriod;
}

void Lichtblick::Step(Time now) {
    // Ask the recorder first. Then everything until the end of a dive gets into its file.
    const auto recorder = recorder_.Get();
    HandleWaiting();
    if (recorder) {
        FollowRecorder(*recorder);
    }
    if (now >= next_check_) {
        OpenLiveView();
        next_check_ = now + kCheckPeriod;
    }
    PublishState();
    if (!file_path_.empty() && end_ && now >= *end_) {
        stop_.request_stop();
    }
}

void Lichtblick::Stop(Time) {
    const auto recorder = recorder_.Get();
    HandleWaiting();
    if (recorder) {
        FollowRecorder(*recorder);
    }
    CloseFile();
    live_.reset();
}

void Lichtblick::HandleWaiting() {
    using Message = std::variant<MessagePtr<VideoStream>, MessagePtr<TelemetryRecord>, MessagePtr<Event>,
                                 MessagePtr<HelmState>, MessagePtr<HeadingEstimate>, MessagePtr<MotionProposal>>;
    std::vector<std::pair<Time, Message>> waiting;
    const auto take = [&](auto& queue) {
        while (auto message = queue.Pop()) {
            const Time at = message->at;
            waiting.emplace_back(at, std::move(message));
        }
    };
    take(video_);
    take(records_);
    take(events_);
    take(helm_);
    take(heading_);
    take(proposal_);
    std::ranges::stable_sort(waiting, {}, &std::pair<Time, Message>::first);

    if (video_.TakeDropped() > 0) {
        topics_->SkipToKeyPicture();
    }
    for (const auto& [at, message] : waiting) {
        std::visit([&](const auto& what) { topics_->Add(*what); }, message);
    }

    std::vector<TopicMessage> messages = topics_->Take();
    if (live_) {
        Show([&] { live_->Send(messages); });
    }
    for (TopicMessage& message : messages) {
        if (file_) {
            Save([&] { file_->Write(message); });
        }
        recent_.push_back(std::move(message));
    }
    while (!recent_.empty() && recent_.front().utc_ns + kRecentNs < recent_.back().utc_ns) {
        recent_.pop_front();
    }
}

void Lichtblick::FollowRecorder(const RecorderState& recorder) {
    const std::filesystem::path dive = recorder.active ? recorder.active->directory : std::filesystem::path();
    if (dive == dive_) {
        return;
    }
    CloseFile();
    dive_ = dive;
    if (!recorder.active) {
        return;
    }
    file_error_.clear();
    Save([&] {
        file_.emplace(dive / (dive.filename().string() + ".mcap"));
        // Begin with the last picture before the dive that can be shown on its own.
        const std::uint64_t start = topics_->UtcNanoseconds(recorder.active->start);
        const auto in_dive =
            std::ranges::find_if(recent_, [&](const TopicMessage& message) { return message.utc_ns >= start; });
        const auto first = std::ranges::find_last_if(recent_.begin(), in_dive, &TopicMessage::key_picture).begin();
        std::for_each(first, recent_.end(), [&](const TopicMessage& message) { file_->Write(message); });
    });
}

void Lichtblick::CloseFile() {
    if (file_) {
        Save([&] { file_->Close(); });
        file_.reset();
    }
}

template <class Action>
void Lichtblick::Save(Action action) {
    try {
        action();
    } catch (const std::exception& error) {
        file_.reset();
        file_error_ = error.what();
        if (!file_path_.empty()) {
            throw;
        }
    }
}

template <class Action>
void Lichtblick::Show(Action action) {
    try {
        action();
    } catch (const std::exception& error) {
        live_.reset();
        live_error_ = error.what();
    }
}

void Lichtblick::OpenLiveView() {
    if (port_ && !live_) {
        Show([&] {
            live_.emplace(*port_);
            live_error_.clear();
        });
    }
}

void Lichtblick::PublishState() {
    LichtblickState state;
    if (live_) {
        state.address = std::format("ws://localhost:{}", live_->port());
        state.viewers = live_->viewers();
    }
    state.error = live_error_ + (live_error_.empty() || file_error_.empty() ? "" : " · ") + file_error_;
    if (state != published_) {
        published_ = state;
        state_.Publish(std::move(state));
    }
}

}  // namespace xiaobots::powerray
