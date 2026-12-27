#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"

namespace xiaobots::powerray::testing {

inline std::vector<nlohmann::json> ReadRows(const std::filesystem::path& file) {
    std::vector<nlohmann::json> rows;
    RowReader reader(file);
    while (const auto row = reader.Next()) {
        rows.push_back(*row);
    }
    return rows;
}

/// One field of every row.
template <class T>
std::vector<T> Column(const std::vector<nlohmann::json>& rows, const std::string& name) {
    std::vector<T> values;
    for (const nlohmann::json& row : rows) {
        values.push_back(row.at(name).get<T>());
    }
    return values;
}

inline nlohmann::json ReadManifest(const std::filesystem::path& dive) { return RecordedDive(dive).manifest(); }

}  // namespace xiaobots::powerray::testing
