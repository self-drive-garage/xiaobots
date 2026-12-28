#pragma once

#include <string>

#include "nlohmann/json.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/system/output_file.hpp"

// What every file of the recording format has in common.

namespace xiaobots::powerray {

inline constexpr const char* kAppVersion = "1.2.0";

/// A name that sorts by time, such as "2026-12-06_15-38-20.123456Z".
std::string FileStamp(runtime::UtcTime time);

/// Appends one line to a .jsonl file.
void WriteRow(system::OutputFile& file, const nlohmann::json& row);

/// The text of `value`. The rover sometimes sends text with damaged characters. They are
/// replaced instead of making the whole row fail.
std::string ToText(const nlohmann::json& value, int indent = -1);

}  // namespace xiaobots::powerray
