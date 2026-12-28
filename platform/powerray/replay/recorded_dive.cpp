#include "platform/powerray/replay/recorded_dive.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <utility>

namespace xiaobots::powerray {

using nlohmann::json;
using runtime::Time;

RowReader::RowReader(const std::filesystem::path& file) : name_(file.filename().string()), stream_(file) {
    if (!stream_) {
        throw std::runtime_error("Cannot read " + file.string());
    }
}

std::optional<json> RowReader::Next() {
    std::string text;
    if (!std::getline(stream_, text)) {
        return std::nullopt;
    }
    ++line_;
    json row = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (row.is_object()) {
        return row;
    }
    if (stream_.eof()) {
        return std::nullopt;
    }
    throw std::runtime_error(std::format("{}, line {}: damaged", name_, line_));
}

RecordedDive::RecordedDive(std::filesystem::path folder) : folder_(std::move(folder)) {
    const std::filesystem::path file = folder_ / "capture.json";
    std::ifstream stream(file);
    if (!stream) {
        throw std::runtime_error("There is no recording in " + folder_.string());
    }
    try {
        manifest_ = json::parse(stream);
        start_ = Time(manifest_.at("start_host_us").get<Time::rep>());
    } catch (const json::exception& error) {
        throw std::runtime_error(std::format("{}: {}", file.string(), error.what()));
    }
}

bool RecordedDive::simulated() const { return manifest_.value("mode", "live") != "live"; }

std::filesystem::path RecordedDive::FileFor(const std::string& key) const {
    return folder_ / manifest_.at(key).get<std::string>();
}

Time RecordedDive::ReplayTime(const json& host_us) const {
    return std::max(Time(host_us.get<Time::rep>()) - start_, Time::zero());
}

Time RecordedDive::end() const {
    if (const auto end = manifest_.find("end_host_us"); end != manifest_.end()) {
        return ReplayTime(*end);
    }
    // The app died during the dive. Look for the last thing that it saved.
    Time last{};
    for (const char* file : {"video_clock", "wire_clock", "control_events"}) {
        RowReader rows(FileFor(file));
        while (const auto row = rows.Next()) {
            last = std::max(last, ReplayTime(row->at("host_us")));
        }
    }
    return last;
}

runtime::UtcTime RecordedDive::start_utc() const {
    return runtime::UtcTime(Time(manifest_.at("start_unix_us").get<Time::rep>()));
}

}  // namespace xiaobots::powerray
