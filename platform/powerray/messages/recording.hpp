#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "platform/powerray/messages/rover.hpp"

namespace xiaobots::powerray {

/// What the operator writes down about a dive.
struct DiveNotes {
    std::string site;
    std::string group;
    std::string notes;
};

struct StartRecording {};
struct StopRecording {};
/// A bookmark by the operator, such as "sync" or "issue".
struct AddMark {
    Time dive_start{};  // the dive that was on the screen
    std::string kind;
};
struct SetRecordingFolder {
    std::filesystem::path folder;
};
struct SetDiveNotes {
    DiveNotes notes;
};

struct RecorderCommand {
    Time at{};
    std::variant<StartRecording, StopRecording, AddMark, SetRecordingFolder, SetDiveNotes> what;
};

/// How usable the current recording is for training.
struct CoverageView {
    std::uint64_t windows = 0;
    std::uint64_t active_windows = 0;
    std::uint64_t marks = 0;
    std::uint64_t syncs = 0;
    Time forward{};
    Time left{};
    Time right{};
    std::uint64_t alerts = 0;
    std::string alert_detail;
    std::string waiting;  // why no window is counted right now, or empty
    Time continuous{};    // how long all streams have been good together
};

struct RecorderState {
    struct Active {
        Time start{};
        std::filesystem::path directory;
        std::uint64_t video_bytes = 0;
        std::uint64_t imu_messages = 0;
        CoverageView coverage;
    };
    struct Saved {
        std::filesystem::path directory;
        Time duration{};
        CoverageView coverage;
        /// What is missing, in words for the operator. Empty when the recording is complete.
        std::vector<std::string> problems;
    };

    std::filesystem::path folder;
    std::optional<std::uint64_t> free_bytes;  // on the disk with that folder
    DiveNotes notes;
    std::optional<Active> active;
    std::optional<Saved> last;
    std::string error;
};

/// Why the unlock journal cannot be written, or empty.
struct JournalState {
    std::string error;
};

}  // namespace xiaobots::powerray
