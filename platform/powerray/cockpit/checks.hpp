#pragma once

#include <filesystem>
#include <string>

#include "platform/powerray/cockpit/background_job.hpp"
#include "platform/powerray/cockpit/view.hpp"

namespace xiaobots::powerray {

/// Buttons for checks that take some seconds, and a small window with the result. Only one
/// check runs at a time.
class Checks {
public:
    /// Can this Mac talk to the rover and to the internet?
    void DrawNetworkButton();
    /// Is this recording complete?
    void DrawCaptureButton(const std::filesystem::path& dive, bool simulated);
    void DrawReport(const View& view);

private:
    void Start(const char* title, BackgroundJob<std::string>::Work work);

    BackgroundJob<std::string> job_;
    const char* title_ = "";
    std::string text_;
    bool open_ = false;
};

}  // namespace xiaobots::powerray
