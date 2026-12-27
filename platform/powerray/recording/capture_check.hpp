#pragma once

#include <filesystem>
#include <stop_token>
#include <string>

namespace xiaobots::powerray {

/// Runs check_capture.py on a finished recording and returns its report, for the operator.
/// The first line is the result. It takes some seconds, so never call it from a lane.
std::string CheckCapture(const std::filesystem::path& dive, bool simulated, std::stop_token stop = {});

}  // namespace xiaobots::powerray
