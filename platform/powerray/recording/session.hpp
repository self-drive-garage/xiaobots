#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/recording/coverage.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/system/output_file.hpp"

namespace xiaobots::powerray {

/// One recording on disk: a folder with the original bytes of the video and of the rover's
/// messages, and tables that say when each piece arrived. The README describes the files.
///
/// Every function throws if something could not be saved. If the app dies, capture.json
/// still says "recording", so an unfinished dive cannot be mistaken for a complete one.
class Session {
public:
    struct Description {
        Time start{};
        runtime::UtcTime start_utc;
        DiveNotes notes;
        SourceInfo camera;
        SourceInfo rover;
        nlohmann::json dag;  // what was running
        std::size_t events_before_start = 0;
    };

    /// Creates a new folder inside `root`, which must be an absolute path.
    Session(const std::filesystem::path& root, const Description& dive);

    /// Every video file starts with a picture that can be decoded on its own, so pictures
    /// before the first of those are skipped.
    void AddVideo(Time at, const VideoUnit& unit);
    /// The camera stopped. The video goes on in a new file when it is back.
    void InterruptVideo(Time at, const std::string& reason);
    void AddTelemetry(Time at, std::uint64_t connection, std::span<const std::uint8_t> bytes,
                      std::span<const TelemetrySample> samples);
    void AddEvent(const Event& event);
    /// Notes that something is missing, so the recording will not count as complete.
    void AddError(std::string error) { errors_.push_back(std::move(error)); }

    /// Saves everything and returns the result for the operator.
    RecorderState::Saved Finish(Time end);

    const std::filesystem::path& folder() const { return folder_; }
    Time start() const { return start_; }
    RecorderState::Active View(Time now) const;

private:
    struct Files {
        explicit Files(const std::filesystem::path& folder);

        system::OutputFile video_index;
        system::OutputFile telemetry;
        system::OutputFile telemetry_index;
        system::OutputFile samples;
        system::OutputFile events;
        system::OutputFile windows;
    };
    struct VideoFile {
        std::string name;
        Time first{};
        Time last{};
        std::uint64_t bytes = 0;
    };
    struct Interruption {
        std::string reason;
        std::string after_file;
        Time last_frame{};
        Time detected{};
        std::optional<Time> resumed;
    };

    std::uint64_t ImuMessages() const;
    /// What is missing, in words for the operator.
    std::vector<std::string> Problems() const;
    std::vector<system::OutputFile*> OpenFiles();
    void SaveProgress(Time now);
    void SaveManifest();

    std::filesystem::path folder_;
    Time start_;
    nlohmann::json manifest_;
    std::optional<Files> files_;
    std::optional<system::OutputFile> video_;  // open while the camera is delivering
    std::vector<VideoFile> video_files_;
    std::vector<Interruption> interruptions_;
    Time last_flush_;
    Coverage coverage_;

    std::uint64_t video_bytes_ = 0;
    std::uint64_t telemetry_bytes_ = 0;
    std::map<std::string, std::uint64_t> message_counts_;
    std::optional<std::uint64_t> last_connection_;
    std::uint64_t reconnects_ = 0;
    std::uint64_t disconnects_ = 0;
    std::uint64_t event_rows_ = 0;
    std::uint64_t events_dropped_ = 0;
    std::vector<std::string> errors_;
};

}  // namespace xiaobots::powerray
