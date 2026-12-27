#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <utility>

#include "platform/powerray/cockpit/background_job.hpp"
#include "platform/powerray/cockpit/checks.hpp"
#include "platform/powerray/cockpit/recording_panel.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// The line at the top: which mode this is, what the dive needs, and where the data comes from.
class Toolbar {
public:
    explicit Toolbar(std::string title) : title_(std::move(title)) {}

    void Draw(const View& view, const Outbox& out, RecordingPanel& recording, Checks& checks, bool asking);

private:
    struct FreeSpace {
        std::filesystem::path folder;
        std::optional<std::uintmax_t> bytes;
    };
    void DrawFreeSpace(const std::filesystem::path& folder, Time now);

    std::string title_;
    BackgroundJob<FreeSpace> looking_;  // A sleeping or distant disk can take a while.
    FreeSpace free_;
    Time next_look_{};
};

}  // namespace xiaobots::powerray
