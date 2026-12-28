#pragma once

#include <filesystem>
#include <string>

#include "imgui/imgui.h"
#include "platform/powerray/cockpit/background_job.hpp"
#include "platform/powerray/cockpit/dialogs.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Between two dives: how the last one was recorded, and what to look at before the next.
class DiveCard {
public:
    /// In the corner at the bottom right of an area. It is not there during a dive.
    void Draw(const View& view, Dialogs& dialogs, ImVec2 bottom_right);

private:
    void DrawLastDive(const View& view, Dialogs& dialogs);

    BackgroundJob<std::string> opening_;  // shows a recording in the Finder
    std::string problem_;                 // why that did not work
    std::filesystem::path hidden_;        // the operator has seen the result of this recording
};

}  // namespace xiaobots::powerray
