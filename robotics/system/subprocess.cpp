#include "robotics/system/subprocess.hpp"

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

extern char** environ;  // NOLINT: the name is defined by POSIX.

namespace xiaobots::system {
namespace {

void Check(int error, const std::string& what) {
    if (error != 0) {
        throw std::system_error(error, std::generic_category(), what);
    }
}

struct Pipe {
    FileDescriptor read;
    FileDescriptor write;
};

/// A pipe that other programs do not inherit by accident. Its numbers are above 9, so they
/// can never collide with the numbers that the new program gets.
Pipe MakePipe() {
    std::array<int, 2> ends{};
    Check(::pipe(ends.data()) == 0 ? 0 : errno, "pipe");
    const FileDescriptor read(ends[0]);
    const FileDescriptor write(ends[1]);
    Pipe pipe{FileDescriptor(::fcntl(read.get(), F_DUPFD_CLOEXEC, 10)),
              FileDescriptor(::fcntl(write.get(), F_DUPFD_CLOEXEC, 10))};
    Check(pipe.read && pipe.write ? 0 : errno, "pipe");
    Check(::fcntl(pipe.read.get(), F_SETFL, O_NONBLOCK) == 0 ? 0 : errno, "pipe");
    return pipe;
}

std::string SearchPath() {
    const char* path = std::getenv("PATH");
    return std::string(path == nullptr ? "/usr/bin:/bin" : path) + ":/opt/homebrew/bin:/usr/local/bin";
}

/// This app's environment variables, but with the longer search path.
std::vector<std::string> ChildEnvironment() {
    std::vector<std::string> variables = {"PATH=" + SearchPath()};
    for (char** variable = environ; *variable != nullptr; ++variable) {
        if (!std::string_view(*variable).starts_with("PATH=")) {
            variables.emplace_back(*variable);
        }
    }
    return variables;
}

/// What posix_spawn wants: pointers, with a null at the end. It does not change the texts.
std::vector<char*> Pointers(const std::vector<std::string>& texts) {
    std::vector<char*> pointers;
    for (const std::string& text : texts) {
        pointers.push_back(const_cast<char*>(text.c_str()));
    }
    pointers.push_back(nullptr);
    return pointers;
}

/// The two C structures that describe how to start a program.
class SpawnSettings {
public:
    SpawnSettings() {
        Check(::posix_spawn_file_actions_init(&actions), "posix_spawn");
        Check(::posix_spawnattr_init(&attributes), "posix_spawn");

        // This app blocks SIGINT and SIGTERM to handle them in one place. The new program
        // must not inherit that, or it could never be asked to stop.
        sigset_t none;
        sigset_t all;
        sigemptyset(&none);
        sigfillset(&all);
        ::posix_spawnattr_setsigmask(&attributes, &none);
        ::posix_spawnattr_setsigdefault(&attributes, &all);
        ::posix_spawnattr_setpgroup(&attributes, 0);
        short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
        flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
        Check(::posix_spawnattr_setflags(&attributes, flags), "posix_spawn");
    }
    ~SpawnSettings() {
        ::posix_spawn_file_actions_destroy(&actions);
        ::posix_spawnattr_destroy(&attributes);
    }
    SpawnSettings(const SpawnSettings&) = delete;
    SpawnSettings& operator=(const SpawnSettings&) = delete;

    posix_spawn_file_actions_t actions{};
    posix_spawnattr_t attributes{};
};

}  // namespace

std::string FindProgram(const std::string& name) {
    const std::string folders = SearchPath();
    for (const auto part : std::views::split(folders, ':')) {
        const std::filesystem::path program = std::filesystem::path(std::string_view(part)) / name;
        if (program.is_absolute() && ::access(program.c_str(), X_OK) == 0 && !std::filesystem::is_directory(program)) {
            return program;
        }
    }
    throw std::runtime_error("The program '" + name + "' is not installed");
}

Subprocess::Subprocess(const std::vector<std::string>& command, const std::vector<int>& outputs) {
    std::string program = command.at(0);
    if (!program.starts_with('/')) {
        program = FindProgram(program);
    }
    SpawnSettings settings;
    ::posix_spawn_file_actions_addopen(&settings.actions, 0, "/dev/null", O_RDONLY, 0);
    std::vector<FileDescriptor> write_ends;
    for (const int number : {1, 2}) {
        if (!std::ranges::contains(outputs, number)) {
            ::posix_spawn_file_actions_addopen(&settings.actions, number, "/dev/null", O_WRONLY, 0);
        }
    }
    for (const int number : outputs) {
        Pipe pipe = MakePipe();
        Check(::posix_spawn_file_actions_adddup2(&settings.actions, pipe.write.get(), number), "posix_spawn");
        outputs_.emplace(number, std::move(pipe.read));
        write_ends.push_back(std::move(pipe.write));
    }
    const std::vector<std::string> environment = ChildEnvironment();
    Check(::posix_spawn(&process_, program.c_str(), &settings.actions, &settings.attributes, Pointers(command).data(),
                        Pointers(environment).data()),
          "Starting " + program);
}

Subprocess::~Subprocess() {
    if (!ExitCode()) {
        Kill();
        int status = 0;
        while (::waitpid(process_, &status, 0) == -1 && errno == EINTR) {
        }
    }
}

std::optional<int> Subprocess::ExitCode() {
    if (!exit_code_) {
        int status = 0;
        const pid_t ended = ::waitpid(process_, &status, WNOHANG);
        if (ended == process_) {
            exit_code_ = WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
        } else if (ended == -1 && errno != EINTR) {
            exit_code_ = -1;
        }
    }
    return exit_code_;
}

void Subprocess::Kill() {
    if (!ExitCode()) {
        ::kill(process_, SIGKILL);
    }
}

ProgramResult RunProgram(const std::vector<std::string>& command, std::chrono::milliseconds time_limit,
                         std::stop_token stop) {
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;
    constexpr std::array kOutputs = {1, 2};
    constexpr milliseconds kCheckStopPeriod(100);
    const Clock::time_point deadline = Clock::now() + time_limit;
    Subprocess program(command, {kOutputs.begin(), kOutputs.end()});
    ProgramResult result;
    std::array<char, 4096> buffer{};
    while (true) {
        std::array<pollfd, kOutputs.size()> readable{};
        std::ranges::transform(kOutputs, readable.begin(), [&](int output) {
            return pollfd{.fd = program.output(output).get(), .events = POLLIN, .revents = 0};  // -1 is skipped
        });
        const bool closed = std::ranges::all_of(readable, [](const pollfd& output) { return output.fd < 0; });
        if (closed) {
            if (const auto code = program.ExitCode()) {
                result.exit_code = *code;
                return result;
            }
        }
        const auto left = std::chrono::duration_cast<milliseconds>(deadline - Clock::now());
        if (left.count() <= 0) {
            throw std::runtime_error(command.at(0) + " took too long");
        }
        if (stop.stop_requested()) {
            throw std::runtime_error(command.at(0) + " was ended early");
        }
        // Once it has closed its outputs, it ends any moment.
        const milliseconds wait = closed ? milliseconds(1) : std::min(left, kCheckStopPeriod);
        ::poll(readable.data(), readable.size(), static_cast<int>(wait.count()));
        for (std::size_t i = 0; i < readable.size(); ++i) {
            if (readable.at(i).revents == 0) {
                continue;
            }
            const ssize_t count = ::read(readable.at(i).fd, buffer.data(), buffer.size());
            if (count > 0) {
                (i == 0 ? result.output : result.errors).append(buffer.data(), static_cast<std::size_t>(count));
            } else if (count == 0 || (errno != EINTR && errno != EAGAIN)) {
                program.output(kOutputs.at(i)).Close();
            }
        }
    }
}

std::optional<std::string> ReadProgramOutput(const std::vector<std::string>& command, std::stop_token stop) {
    try {
        const ProgramResult result = RunProgram(command, std::chrono::seconds(10), std::move(stop));
        return result.exit_code == 0 ? std::optional(result.output) : std::nullopt;
    } catch (const std::runtime_error&) {
        return std::nullopt;
    }
}

}  // namespace xiaobots::system
