#include "platform/powerray/recording/capture_check.hpp"

#include <chrono>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

#include "robotics/system/data_file.hpp"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {

std::string CheckCapture(const std::filesystem::path& dive, bool simulated, std::stop_token stop) {
    // Decoding a long dive takes a while.
    constexpr std::chrono::minutes kTimeLimit{30};
    try {
        std::vector<std::string> command = {system::DataFile("platform/powerray/recording/check_capture").string(),
                                            dive.string()};
        if (simulated) {
            command.emplace_back("--allow-demo");
        }
        const system::ProgramResult result = system::RunProgram(command, kTimeLimit, std::move(stop));
        return std::format("{}\n{}{}", result.exit_code == 0 ? "Storage verified" : "Review required", result.output,
                           result.errors);
    } catch (const std::runtime_error& error) {
        return std::format("Could not start the local capture check · {}", error.what());
    }
}

}  // namespace xiaobots::powerray
