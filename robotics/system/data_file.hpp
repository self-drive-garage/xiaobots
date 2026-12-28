#pragma once

#include <filesystem>
#include <string>

namespace xiaobots::system {

/// Finds a file that a Bazel target lists under "data", by its path in this repository, such
/// as "platform/powerray/dags/collect.jsonc". Throws std::runtime_error if it is missing.
std::filesystem::path DataFile(const std::string& path);

}  // namespace xiaobots::system
