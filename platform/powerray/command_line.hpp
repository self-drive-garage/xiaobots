#pragma once

#include <map>
#include <span>
#include <string>

namespace xiaobots::powerray {

/// What was typed after the name of the program.
struct CommandLine {
    std::string mode = "collect";                  // or the path of a DAG file
    std::map<std::string, std::string> arguments;  // for the DAG file
    bool help = false;
    bool print_dag = false;
    bool check_network = false;
};

/// Throws std::invalid_argument for something it cannot read. Whether the mode exists, and
/// knows these arguments, turns out when its DAG file is read.
CommandLine ParseCommandLine(std::span<const char* const> words);

/// The answer to --help. It is put together from the DAG files, so it is always complete.
std::string HelpText();

}  // namespace xiaobots::powerray
