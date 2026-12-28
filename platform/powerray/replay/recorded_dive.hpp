#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"
#include "robotics/runtime/clock.hpp"

namespace xiaobots::powerray {

/// Reads a .jsonl file one row at a time.
class RowReader {
public:
    explicit RowReader(const std::filesystem::path& file);

    /// The next row, or nullopt at the end. A last row that was cut off, because the app
    /// died while writing it, also counts as the end.
    std::optional<nlohmann::json> Next();

private:
    std::string name_;
    std::ifstream stream_;
    std::size_t line_ = 0;
};

/// The folder of one recording, to play it back.
class RecordedDive {
public:
    /// Throws std::runtime_error if there is no recording in `folder`.
    explicit RecordedDive(std::filesystem::path folder);

    const nlohmann::json& manifest() const { return manifest_; }
    bool simulated() const;
    /// The manifest names every file: "wire", "wire_clock", "video_clock", ...
    std::filesystem::path FileFor(const std::string& key) const;
    std::filesystem::path folder() const { return folder_; }

    /// When something with a "host_us" happens in the replay. The replay starts with the
    /// recording; whatever was recorded from before that happens right at the start.
    runtime::Time ReplayTime(const nlohmann::json& host_us) const;
    /// When the recording ends in the replay.
    runtime::Time end() const;

    /// The calendar time at which the recording started.
    runtime::UtcTime start_utc() const;

private:
    std::filesystem::path folder_;
    nlohmann::json manifest_;
    runtime::Time start_{};
};

}  // namespace xiaobots::powerray
