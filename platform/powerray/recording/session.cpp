#include "platform/powerray/recording/session.hpp"

#include <chrono>
#include <cstddef>
#include <exception>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>

#include "platform/powerray/recording/files.hpp"
#include "platform/powerray/recording/media_clock.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using namespace std::chrono_literals;

constexpr Time kFlushPeriod = 1s;

std::filesystem::path NewFolder(const std::filesystem::path& root, const std::string& name) {
    if (!root.is_absolute()) {
        throw std::invalid_argument("Choose an absolute recording folder");
    }
    std::filesystem::create_directories(root);
    std::filesystem::path folder = root / name;
    for (int suffix = 1; !std::filesystem::create_directory(folder); ++suffix) {
        folder = root / std::format("{}-{}", name, suffix);
    }
    return folder;
}

std::string Trimmed(std::string_view text) {
    constexpr std::string_view kSpace = " \t\r\n";
    const std::size_t first = text.find_first_not_of(kSpace);
    return first == std::string_view::npos ? std::string()
                                           : std::string(text.substr(first, text.find_last_not_of(kSpace) - first + 1));
}

std::string Times(std::uint64_t count) { return count == 1 ? "once" : std::format("{} times", count); }

/// What a training pipeline may rely on.
json Collection(const DiveNotes& notes, const std::string& id) {
    const std::string group = Trimmed(notes.group);
    json collection = {
        {"schema", "xiaobots.powerray.collection.v1"},
        {"capture_id", id},
        {"dive_group", group.empty() ? id : group},
        {"site", Trimmed(notes.site)},
        {"notes", Trimmed(notes.notes)},
        {"camera", "stock_forward"},
        {"belly_camera", false},
        {"action", "stick_written"},
        {"axes", {"forward", "turn_right", "up"}},
        {"wire_fields", {"z", "y", "x"}},
        {"scale", 1000},
        {"action_semantics", "successful laptop socket writes; delivery, speed and position unverified"},
        {"speed_gear",
         "candidate-windows.jsonl has the gear that the rover reported. The same action moves it at another speed in "
         "each gear."},
        {"depth", "depth_m of LOCAL_POSITION_NED in telemetry-samples.jsonl"},
        {"command_source",
         "see stick_written.command_source in control-events.jsonl: pilot, neutral or the name of the policy"},
        {"markers", "collection_mark in control-events.jsonl, operator bookmarks only"},
        {"index", "candidate-windows.jsonl"},
        {"clock", "host_us"},
        {"alignment", "unverified"},
    };
    collection.update(Coverage::Rules());
    return collection;
}

json InitialManifest(const Session::Description& dive, const std::string& id) {
    const auto text_or_null = [](const std::string& text) { return text.empty() ? json() : json(text); };
    return {
        {"schema", "xiaobots.powerray.monitor.v1"},
        {"status", "recording"},
        {"app_version", kAppVersion},
        {"mode", dive.camera.simulated || dive.rover.simulated ? "simulation" : "live"},
        {"dag", dive.dag},
        {"collection", Collection(dive.notes, id)},
        {"start_unix_us", dive.start_utc.time_since_epoch().count()},
        {"start_host_us", dive.start.count()},
        {"host_clock", "monotonic microseconds since app start"},
        {"interface", text_or_null(dive.rover.interface)},
        {"camera", dive.camera.address},
        {"video_transport", dive.camera.transport},
        {"video", "forward.ts"},
        {"video_clock", "video-chunks.jsonl"},
        {"video_segments", json::array()},
        {"video_interruptions", json::array()},
        {"video_timing", "PTS/DTS in MPEG-TS; chunk host time is FFmpeg output arrival"},
        {"telemetry_endpoint", text_or_null(dive.rover.address)},
        {"wire", "telemetry.bin"},
        {"wire_clock", "telemetry-chunks.jsonl"},
        {"samples", "telemetry-samples.jsonl"},
        {"camera_imu_alignment", "unverified"},
        {"control_events", "control-events.jsonl"},
        {"control_event_clock",
         "host_us uses the same monotonic app clock as telemetry and video chunks. Events before start_host_us precede "
         "recording."},
        {"control_prehistory_max_events", dive.events_before_start},
    };
}

}  // namespace

Session::Files::Files(const std::filesystem::path& folder)
    : video_index(folder / "video-chunks.jsonl"),
      telemetry(folder / "telemetry.bin"),
      telemetry_index(folder / "telemetry-chunks.jsonl"),
      samples(folder / "telemetry-samples.jsonl"),
      events(folder / "control-events.jsonl"),
      windows(folder / "candidate-windows.jsonl") {}

Session::Session(const std::filesystem::path& root, const Description& dive)
    : folder_(NewFolder(root, FileStamp(dive.start_utc))),
      start_(dive.start),
      manifest_(InitialManifest(dive, folder_.filename().string())),
      last_flush_(dive.start) {
    try {
        SaveManifest();
        files_.emplace(folder_);
    } catch (const std::exception& error) {
        manifest_["status"] = "failed";
        manifest_["error"] = error.what();
        try {
            SaveManifest();
        } catch (const std::exception&) {
            // The first error is the one to report.
        }
        throw;
    }
}

void Session::AddVideo(Time at, const VideoUnit& unit) {
    const bool new_file = !video_;
    if (at < start_ || (new_file && !unit.key)) {
        return;
    }
    if (new_file) {
        const std::size_t number = video_files_.size() + 1;
        const std::string name = number == 1 ? "forward.ts" : std::format("forward-{:03}.ts", number);
        video_.emplace(folder_ / name);
        video_files_.push_back({.name = name, .first = at, .last = at});
        if (!interruptions_.empty()) {
            interruptions_.back().resumed = at;
        }
    }
    VideoFile& file = video_files_.back();
    const std::optional<std::uint64_t> time = PresentationTime(unit.bytes);
    video_->Write(unit.bytes);
    WriteRow(files_->video_index, {{"host_us", at.count()},
                                   {"file", file.name},
                                   {"offset", file.bytes},
                                   {"length", unit.bytes.size()},
                                   {"pts_90khz", time},
                                   {"keyframe", unit.key}});
    file.last = at;
    file.bytes += unit.bytes.size();
    video_bytes_ += unit.bytes.size();
    coverage_.AddVideo(at, time, new_file);
    if (new_file) {
        SaveManifest();
    }
    SaveProgress(at);
}

void Session::InterruptVideo(Time at, const std::string& reason) {
    if (!video_) {
        return;
    }
    video_->Sync();
    video_.reset();
    files_->video_index.Flush();
    interruptions_.push_back({.reason = reason,
                              .after_file = video_files_.back().name,
                              .last_frame = video_files_.back().last,
                              .detected = at});
    SaveManifest();
}

void Session::AddTelemetry(Time at, std::uint64_t connection, std::span<const std::uint8_t> bytes,
                           std::span<const TelemetrySample> samples) {
    const std::optional<std::uint64_t> last = std::exchange(last_connection_, connection);
    reconnects_ += last && last != connection ? 1 : 0;
    files_->telemetry.Write(bytes);
    WriteRow(
        files_->telemetry_index,
        {{"host_us", at.count()}, {"connection", connection}, {"offset", telemetry_bytes_}, {"length", bytes.size()}});
    telemetry_bytes_ += bytes.size();
    for (const TelemetrySample& sample : samples) {
        WriteRow(files_->samples, sample.row);
        ++message_counts_[sample.type];
        if (sample.fresh_imu_us) {
            coverage_.AddImu(at, connection, *sample.fresh_imu_us);
        }
        if (sample.speed_gear) {
            coverage_.AddSpeedGear(*sample.speed_gear);
        }
    }
    SaveProgress(at);
}

void Session::AddEvent(const Event& event) {
    WriteRow(files_->events, ToJson(event));
    ++event_rows_;
    if (const auto* overflow = std::get_if<ControlLogOverflow>(&event.what)) {
        events_dropped_ += overflow->dropped;
        coverage_.AddEvent(event);
        return;
    }
    if (event.at < start_) {
        return;
    }
    coverage_.AddEvent(event);
    // A connection can also fail for good, so that there is no second one to count.
    const auto* failed = std::get_if<TelemetryConnectionError>(&event.what);
    if (failed != nullptr && last_connection_ == failed->connection) {
        ++disconnects_;
    }
}

std::vector<system::OutputFile*> Session::OpenFiles() {
    std::vector<system::OutputFile*> files = {&files_->video_index, &files_->telemetry, &files_->telemetry_index,
                                              &files_->samples,     &files_->events,    &files_->windows};
    if (video_) {
        files.push_back(&*video_);
    }
    return files;
}

void Session::SaveProgress(Time now) {
    if (!video_files_.empty()) {
        if (const auto window = coverage_.NextWindow(video_files_.back().name, manifest_["mode"] == "simulation")) {
            WriteRow(files_->windows, *window);
        }
    }
    if (now - last_flush_ >= kFlushPeriod) {
        for (system::OutputFile* file : OpenFiles()) {
            file->Flush();
        }
        last_flush_ = now;
    }
}

void Session::SaveManifest() {
    json files = json::array();
    for (const VideoFile& file : video_files_) {
        files.push_back({{"file", file.name},
                         {"start_host_us", file.first.count()},
                         {"end_host_us", file.last.count()},
                         {"bytes", file.bytes}});
    }
    json interruptions = json::array();
    for (const Interruption& interruption : interruptions_) {
        interruptions.push_back(
            {{"level", "warning"},
             {"reason", interruption.reason},
             {"after_file", interruption.after_file},
             {"last_frame_host_us", interruption.last_frame.count()},
             {"detected_host_us", interruption.detected.count()},
             {"resumed_host_us", interruption.resumed ? json(interruption.resumed->count()) : json()}});
    }
    manifest_["video_segments"] = std::move(files);
    manifest_["video_interruptions"] = std::move(interruptions);
    system::ReplaceFile(folder_ / "capture.json", ToText(manifest_, 2) + "\n");
}

RecorderState::Saved Session::Finish(Time end) {
    for (system::OutputFile* file : OpenFiles()) {
        try {
            file->Sync();
        } catch (const std::exception& error) {
            AddError(error.what());
        }
    }
    std::vector<std::string> problems = Problems();
    manifest_["status"] = problems.empty() ? "complete" : "partial";
    manifest_["end_host_us"] = end.count();
    manifest_["collection"].update(coverage_.Summary());
    manifest_["video_bytes"] = video_bytes_;
    manifest_["wire_bytes"] = telemetry_bytes_;
    manifest_["message_counts"] = message_counts_;
    manifest_["telemetry_reconnects"] = reconnects_;
    manifest_["telemetry_disconnects"] = disconnects_;
    manifest_["control_event_rows"] = event_rows_;
    manifest_["control_events_dropped"] = events_dropped_;
    manifest_["errors"] = errors_;
    SaveManifest();
    return {.directory = folder_,
            .duration = end - start_,
            .coverage = coverage_.View(end),
            .problems = std::move(problems)};
}

std::vector<std::string> Session::Problems() const {
    std::vector<std::string> problems = errors_;
    if (video_bytes_ == 0) {
        problems.emplace_back("There is no video");
    } else if (!interruptions_.empty()) {
        problems.push_back(std::format("The video stopped {}", Times(interruptions_.size())));
    }
    if (ImuMessages() == 0) {
        problems.emplace_back("There is no motion data");
    }
    if (const std::uint64_t lost = reconnects_ + disconnects_; lost > 0) {
        problems.push_back(std::format("The connection to the rover broke {}", Times(lost)));
    }
    if (events_dropped_ > 0) {
        problems.push_back(std::format("{} log entries were lost", events_dropped_));
    }
    return problems;
}

std::uint64_t Session::ImuMessages() const {
    const auto found = message_counts_.find("HIGHRES_IMU");
    return found == message_counts_.end() ? 0 : found->second;
}

RecorderState::Active Session::View(Time now) const {
    return {.start = start_,
            .directory = folder_,
            .video_bytes = video_bytes_,
            .imu_messages = ImuMessages(),
            .coverage = coverage_.View(now)};
}

}  // namespace xiaobots::powerray
