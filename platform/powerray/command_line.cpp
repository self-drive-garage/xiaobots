#include "platform/powerray/command_line.hpp"

#include <cstddef>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "nlohmann/json.hpp"
#include "platform/powerray/modes.hpp"
#include "robotics/runtime/dag.hpp"

namespace xiaobots::powerray {
namespace {

constexpr std::string_view kDashes = "--";

std::string DescribeMode(const std::string& mode) {
    const nlohmann::json dag = runtime::ReadDag(ModeFile(mode));
    std::string text = std::format("{}{}\n    {}\n", mode, mode == CommandLine().mode ? " (default)" : "",
                                   dag.at("description").get<std::string>());
    for (const auto& [name, value] : dag.at("arguments").items()) {
        const std::string preset = value.is_null()     ? "needed"
                                   : value == ""       ? "optional"
                                   : value.is_string() ? "default " + value.get<std::string>()
                                                       : "default " + value.dump();
        text += std::format("    --{:<12}{}\n", name, preset);
    }
    return text;
}

}  // namespace

CommandLine ParseCommandLine(std::span<const char* const> words) {
    CommandLine line;
    std::optional<std::string> mode;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::string_view word = words[i];
        if (word == "--help" || word == "-h") {
            line.help = true;
        } else if (word == "--print-dag") {
            line.print_dag = true;
        } else if (word == "--check-network") {
            line.check_network = true;
        } else if (word.starts_with(kDashes)) {
            const std::string_view argument = word.substr(kDashes.size());
            const std::size_t equals = argument.find('=');
            const std::string name(argument.substr(0, equals));
            if (equals != std::string_view::npos) {
                line.arguments[name] = argument.substr(equals + 1);
            } else if (++i < words.size()) {
                line.arguments[name] = words[i];
            } else {
                throw std::invalid_argument(std::format("{} needs a value", word));
            }
        } else if (word.starts_with('-') || mode) {
            throw std::invalid_argument(std::format("'{}' is not expected here. Try --help.", word));
        } else {
            mode = word;
        }
    }
    line.mode = mode.value_or(line.mode);
    return line;
}

std::string HelpText() {
    std::string text = "The PowerRay app: drive the rover, record dives, let a policy steer, and replay.\n"
                       "\n"
                       "Usage: bazel run //platform/powerray -- [mode] [--name value]...\n"
                       "\n";
    for (const std::string& mode : ModeNames()) {
        text += DescribeMode(mode) + "\n";
    }
    return text + "The mode can also be a DAG file of your own, such as ~/test.jsonc.\n"
                  "\n"
                  "Instead of starting the app:\n"
                  "    --print-dag       shows the complete DAG of the mode\n"
                  "    --check-network   checks the way to the rover and to the internet\n"
                  "    --help            shows this text\n";
}

}  // namespace xiaobots::powerray
