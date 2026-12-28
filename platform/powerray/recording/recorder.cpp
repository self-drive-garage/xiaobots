#include "platform/powerray/recording/recorder.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using runtime::MessagePtr;

/// A recording also contains what led up to it.
constexpr std::size_t kHistoryEvents = 256;
constexpr Time kPublishPeriod = 100ms;

// How much can wait while the disk is busy.
constexpr std::size_t kEventCapacity = 4096;
constexpr std::size_t kRecordCapacity = 4096;
constexpr std::size_t kVideoCapacity = 256;
constexpr std::size_t kCommandCapacity = 64;

std::optional<std::uint64_t> FreeBytes(std::filesystem::path folder) {
    std::error_code error;
    while (folder.has_relative_path() && !std::filesystem::exists(folder, error)) {
        folder = folder.parent_path();  // It is only created for the first recording.
    }
    const std::filesystem::space_info disk = std::filesystem::space(folder, error);
    return error ? std::nullopt : std::optional<std::uint64_t>(disk.available);
}

}  // namespace

Recorder::Recorder(runtime::Setup& setup)
    : events_(setup.ports, "events", kEventCapacity),
      records_(setup.ports, "records", kRecordCapacity),
      video_(setup.ports, "video", kVideoCapacity),
      commands_(setup.ports, "commands", kCommandCapacity, runtime::Need::Optional),
      camera_info_(setup.ports, "camera_info"),
      rover_info_(setup.ports, "rover_info"),
      state_(setup.ports, "state"),
      new_events_(setup.ports, "events"),
      clock_(setup.clock),
      dag_(setup.dag) {
    view_.folder = system::UserPath(setup.settings.Require<std::string>("folder"));
}

std::optional<Time> Recorder::NextWake() const { return session_ ? std::optional(next_publish_) : std::nullopt; }

void Recorder::Step(Time now) {
    HandleWaiting();
    if (view_changed_ || now >= next_publish_) {
        PublishState(now);
    }
}

void Recorder::Stop(Time) {
    HandleWaiting();
    FinishDive(clock_.Now(), "app_closed");
    PublishState(clock_.Now());
}

void Recorder::HandleWaiting() {
    using Message = std::variant<MessagePtr<Event>, MessagePtr<TelemetryRecord>, MessagePtr<VideoStream>,
                                 MessagePtr<RecorderCommand>>;
    std::vector<std::pair<Time, Message>> waiting;
    const auto take = [&](auto& queue) {
        while (auto message = queue.Pop()) {
            const Time at = message->at;
            waiting.emplace_back(at, std::move(message));
        }
        return queue.TakeDropped();
    };
    // An event is sent before the data it is about, so take the events last to have them all.
    const std::uint64_t lost_video = take(video_);
    const std::uint64_t lost_records = take(records_);
    const std::uint64_t lost_events = take(events_);
    take(commands_);
    std::ranges::stable_sort(waiting, {}, [](const auto& item) { return std::pair(item.first, item.second.index()); });

    if (session_ && lost_events > 0) {
        Announce({waiting.empty() ? clock_.Now() : waiting.front().first, ControlLogOverflow{lost_events}});
    }
    if (session_ && lost_video + lost_records > 0) {
        session_->AddError(std::format("The disk was too slow: {} pictures and {} rover messages were lost", lost_video,
                                       lost_records));
    }
    for (const auto& [at, message] : waiting) {
        std::visit([&](const auto& what) { Handle(*what); }, message);
    }
}

void Recorder::Announce(const Event& event) {
    new_events_.Publish(event);
    Handle(event);
}

void Recorder::Handle(const Event& event) {
    if (session_) {
        Save("Could not save the controls", [&](Session& session) { session.AddEvent(event); });
    } else {
        history_.push_back(event);
        if (history_.size() > kHistoryEvents) {
            history_.pop_front();
        }
    }
    // Without a connection the rover cannot report that its motors are locked. The operator
    // still wanted to end the dive.
    if (const auto* rejected = std::get_if<MotorRequestRejected>(&event.what); rejected && rejected->locked) {
        FinishDive(event.at, "lock_pressed");
    }
}

void Recorder::Handle(const TelemetryRecord& record) {
    bool started_here = false;
    bool locked_here = false;
    for (const TelemetrySample& sample : record.samples) {
        if (!sample.motors_unlocked || motors_unlocked_ == sample.motors_unlocked) {
            continue;  // The board repeats this all the time, also on a new connection.
        }
        locked_here |= motors_unlocked_ == true;
        motors_unlocked_ = sample.motors_unlocked;
        started_here |= *motors_unlocked_ && StartDive(record.at, "board_unlock");
    }
    Save("Could not save the rover's messages", [&](Session& session) {
        if (record.at < session.start()) {
            return;
        }
        if (started_here) {
            for (const TelemetryRecord::Read& read : record.unfinished) {
                session.AddTelemetry(read.at, record.connection, read.bytes, {});
            }
        }
        session.AddTelemetry(record.at, record.connection, record.bytes, record.samples);
    });
    if (locked_here) {
        FinishDive(record.at, "board_lock");
    }
}

void Recorder::Handle(const VideoStream& video) {
    if (const auto* unit = std::get_if<VideoUnit>(&video.what)) {
        Save("Could not save the video", [&](Session& session) { session.AddVideo(video.at, *unit); });
    } else if (const auto* interrupted = std::get_if<VideoInterrupted>(&video.what)) {
        Save("Could not save the gap in the video",
             [&](Session& session) { session.InterruptVideo(video.at, interrupted->reason); });
    }
}

void Recorder::Handle(const RecorderCommand& command) {
    view_changed_ = true;
    if (std::holds_alternative<StartRecording>(command.what)) {
        StartDive(command.at, "manual");
    } else if (std::holds_alternative<StopRecording>(command.what)) {
        FinishDive(command.at, "manual");
    } else if (const auto* mark = std::get_if<AddMark>(&command.what)) {
        // A click on an outdated picture must not mark the next dive.
        if (session_ && session_->start() == mark->dive_start) {
            Announce({command.at, CollectionMark{mark->kind}});
        }
    } else if (const auto* chosen = std::get_if<SetRecordingFolder>(&command.what)) {
        view_.folder = chosen->folder;
    } else if (const auto* written = std::get_if<SetDiveNotes>(&command.what)) {
        view_.notes = written->notes;
    }
}

bool Recorder::StartDive(Time at, const std::string& reason) {
    if (session_) {
        return false;
    }
    view_changed_ = true;
    view_.error.clear();
    const auto info = [](const runtime::Latest<SourceInfo>& input) {
        const auto message = input.Get();
        return message ? *message : SourceInfo{};
    };
    try {
        session_.emplace(view_.folder, Session::Description{.start = at,
                                                            .start_utc = clock_.UtcAt(at),
                                                            .notes = view_.notes,
                                                            .camera = info(camera_info_),
                                                            .rover = info(rover_info_),
                                                            .dag = dag_,
                                                            .events_before_start = kHistoryEvents});
    } catch (const std::exception& error) {
        view_.error = std::format("The recording could not start: {}", error.what());
        return false;
    }
    history_.push_back({at, RecordingPath{.directory = session_->folder().string(), .reason = reason}});
    new_events_.Publish(history_.back());
    history_.push_back({at, RecordingStarted{reason}});
    new_events_.Publish(history_.back());
    Save("Could not save the controls", [&](Session& session) {
        for (const Event& event : std::exchange(history_, {})) {
            session.AddEvent(event);
        }
    });
    return session_.has_value();
}

void Recorder::FinishDive(Time requested, const std::string& reason, const std::optional<std::string>& error) {
    // A stop that was meant for the dive before can arrive late.
    if (!session_ || session_->start() > requested) {
        return;
    }
    view_changed_ = true;
    const Time end = clock_.Now();
    if (error) {
        session_->AddError(*error);
    }
    RecorderState::Saved result{.directory = session_->folder()};
    const Event stopped{end,
                        RecordingStopped{.reason = reason, .requested_host_us = requested.count(), .error = error}};
    new_events_.Publish(stopped);
    try {
        session_->AddEvent(stopped);
    } catch (const std::exception& failure) {
        session_->AddError(std::format("Could not save the controls: {}", failure.what()));
    }
    try {
        result = session_->Finish(end);
    } catch (const std::exception& failure) {
        result.problems = {std::format("Saving failed: {}", failure.what())};
    }
    view_.last = std::move(result);
    session_.reset();
}

template <class Write>
void Recorder::Save(std::string_view failure, Write write) {
    if (!session_) {
        return;
    }
    try {
        write(*session_);
    } catch (const std::exception& error) {
        const std::string problem = std::format("{}: {}", failure, error.what());
        FinishDive(clock_.Now(), "write_error", problem);
        view_.error = "The recording has stopped. " + problem;
    }
}

void Recorder::PublishState(Time now) {
    view_.free_bytes = FreeBytes(view_.folder);
    view_.active.reset();
    if (session_) {
        view_.active = session_->View(now);
    }
    state_.Publish(view_);
    view_changed_ = false;
    next_publish_ = now + kPublishPeriod;
}

}  // namespace xiaobots::powerray
