#pragma once

#include <sys/types.h>

#include <chrono>
#include <map>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "robotics/system/file_descriptor.hpp"

namespace xiaobots::system {

/// The full path of a program. It also looks where Homebrew installs, because an app that
/// was not started from a terminal does not have the terminal's PATH. Throws
/// std::runtime_error if the program is not installed.
std::string FindProgram(const std::string& name);

/// Another program that runs next to this one. It is stopped when this object goes away. It
/// finds programs in the same places as FindProgram.
class Subprocess {
public:
    /// Starts `command`, the program followed by its arguments. `outputs` are the program's
    /// file descriptors that this app wants to read, usually 1 (output) and 2 (errors). The
    /// program gets no input, and Ctrl+C in the terminal reaches only this app.
    Subprocess(const std::vector<std::string>& command, const std::vector<int>& outputs);
    ~Subprocess();
    Subprocess(const Subprocess&) = delete;
    Subprocess& operator=(const Subprocess&) = delete;

    /// The end that we read. Reading never blocks: it fails with EAGAIN when nothing is there.
    FileDescriptor& output(int number) { return outputs_.at(number); }

    /// How the program ended, or nullopt while it runs. 0 means success, a negative number
    /// means that it was stopped by that signal.
    std::optional<int> ExitCode();
    void Kill();

private:
    pid_t process_ = -1;
    std::optional<int> exit_code_;
    std::map<int, FileDescriptor> outputs_;
};

struct ProgramResult {
    int exit_code = 0;
    std::string output;
    std::string errors;
};

/// Runs a program and waits for its end. Throws std::runtime_error if it is missing, takes
/// too long, or is ended early by `stop`.
ProgramResult RunProgram(const std::vector<std::string>& command,
                         std::chrono::milliseconds time_limit = std::chrono::seconds(10), std::stop_token stop = {});

/// Runs a short program and returns what it printed. Returns nullopt if it is missing,
/// fails, takes too long, or is ended early.
std::optional<std::string> ReadProgramOutput(const std::vector<std::string>& command, std::stop_token stop = {});

}  // namespace xiaobots::system
