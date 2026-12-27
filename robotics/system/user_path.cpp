#include "robotics/system/user_path.hpp"

#include <cstdlib>

namespace xiaobots::system {

std::filesystem::path UserPath(const std::string& text) {
    if (text == "~" || text.starts_with("~/")) {
        if (const char* home = std::getenv("HOME")) {
            const std::filesystem::path folder = home;
            return text.size() > 2 ? folder / text.substr(2) : folder;
        }
    }
    const char* typed_in = std::getenv("BUILD_WORKING_DIRECTORY");
    const std::filesystem::path start = typed_in != nullptr ? typed_in : std::filesystem::current_path();
    return (start / text).lexically_normal();
}

}  // namespace xiaobots::system
