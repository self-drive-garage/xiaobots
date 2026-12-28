#pragma once

#include <filesystem>
#include <string>

namespace xiaobots::system {

/// Resolves a path that a person wrote: "~" is the home folder, and a relative path starts
/// where the command was typed, also under `bazel run`, which starts programs elsewhere.
std::filesystem::path UserPath(const std::string& text);

}  // namespace xiaobots::system
