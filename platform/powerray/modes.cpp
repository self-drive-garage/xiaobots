#include "platform/powerray/modes.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "robotics/system/data_file.hpp"
#include "robotics/system/user_path.hpp"

namespace xiaobots::powerray {
namespace {

constexpr const char* kExtension = ".jsonc";

std::filesystem::path ModeFolder() { return system::DataFile("platform/powerray/dags/collect.jsonc").parent_path(); }

}  // namespace

std::vector<std::string> ModeNames() {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(ModeFolder())) {
        if (entry.path().extension() == kExtension) {
            names.push_back(entry.path().stem().string());
        }
    }
    std::ranges::sort(names);
    return names;
}

std::filesystem::path ModeFile(const std::string& mode) {
    if (mode.ends_with(kExtension)) {
        return system::UserPath(mode);
    }
    if (!std::ranges::contains(ModeNames(), mode)) {
        throw std::invalid_argument(std::format("There is no mode '{}'. --help lists them.", mode));
    }
    return ModeFolder() / (mode + kExtension);
}

}  // namespace xiaobots::powerray
