#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace xiaobots::powerray {

/// The names of all modes. Every DAG file in the folder dags is one.
std::vector<std::string> ModeNames();

/// The DAG file of a mode. `mode` can also be the path of a .jsonc file somewhere else.
/// Throws std::invalid_argument if there is no such mode.
std::filesystem::path ModeFile(const std::string& mode);

}  // namespace xiaobots::powerray
