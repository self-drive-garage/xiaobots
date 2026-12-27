#include "robotics/system/subprocess.hpp"

#include <poll.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <stdexcept>
#include <stop_token>
#include <string>

#include "gtest/gtest.h"

namespace xiaobots::system {
namespace {

using namespace std::chrono_literals;

std::string ReadToEnd(FileDescriptor& output) {
    std::string text;
    char byte = 0;
    while (true) {
        const ssize_t count = ::read(output.get(), &byte, 1);
        if (count == 1) {
            text.push_back(byte);
        } else if (count == -1 && errno == EAGAIN) {
            pollfd readable{.fd = output.get(), .events = POLLIN, .revents = 0};
            ::poll(&readable, 1, 1000);
        } else {
            return text;
        }
    }
}

int WaitForExit(Subprocess& program) {
    while (!program.ExitCode()) {
        ::poll(nullptr, 0, 1);
    }
    return *program.ExitCode();
}

TEST(SubprocessTest, KeepsEachOutputSeparate) {
    Subprocess program({"/bin/sh", "-c", "echo out; echo err >&2; echo extra >&3; exit 3"}, {1, 2, 3});
    EXPECT_EQ(ReadToEnd(program.output(3)), "extra\n");
    EXPECT_EQ(ReadToEnd(program.output(1)), "out\n");
    EXPECT_EQ(ReadToEnd(program.output(2)), "err\n");
    EXPECT_EQ(WaitForExit(program), 3);
}

TEST(SubprocessTest, StopsTheProgramWhenItIsNoLongerNeeded) {
    const auto start = std::chrono::steady_clock::now();
    {
        Subprocess program({"/bin/sleep", "30"}, {});
    }
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);

    Subprocess program({"/bin/sleep", "30"}, {});
    EXPECT_FALSE(program.ExitCode().has_value());
    program.Kill();
    EXPECT_EQ(WaitForExit(program), -SIGKILL);
}

TEST(SubprocessTest, DoesNotPassOnBlockedSignals) {
    sigset_t blocked;
    sigset_t before;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &blocked, &before);
    Subprocess program({"/bin/sh", "-c", "kill -TERM $$; echo survived"}, {1});
    pthread_sigmask(SIG_SETMASK, &before, nullptr);
    EXPECT_EQ(ReadToEnd(program.output(1)), "");
    EXPECT_EQ(WaitForExit(program), -SIGTERM);
}

TEST(SubprocessTest, SaysWhichProgramIsMissing) {
    EXPECT_THROW(FindProgram("no-such-program"), std::runtime_error);
    EXPECT_EQ(FindProgram("sh").back(), 'h');
}

TEST(RunProgramTest, ReturnsEverythingTheProgramSaid) {
    const ProgramResult result = RunProgram({"/bin/sh", "-c", "echo out; echo err >&2; exit 3"});
    EXPECT_EQ(result.exit_code, 3);
    EXPECT_EQ(result.output, "out\n");
    EXPECT_EQ(result.errors, "err\n");
    EXPECT_THROW(RunProgram({"/bin/sleep", "30"}, 50ms), std::runtime_error);
    EXPECT_THROW(RunProgram({"no-such-program"}), std::runtime_error);
}

TEST(RunProgramTest, EndsEarlyWhenAsked) {
    std::stop_source stop;
    stop.request_stop();
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(RunProgram({"/bin/sleep", "30"}, 30s, stop.get_token()), std::runtime_error);
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}

TEST(RunProgramTest, GivesTheProgramTheSameSearchPath) {
    const ProgramResult result = RunProgram({"/bin/sh", "-c", "echo $PATH"});
    EXPECT_NE(result.output.find("/opt/homebrew/bin"), std::string::npos) << result.output;
}

TEST(ReadProgramOutputTest, ReturnsTheTextOnlyOnSuccess) {
    EXPECT_EQ(ReadProgramOutput({"/bin/sh", "-c", "printf hello"}), "hello");
    EXPECT_EQ(ReadProgramOutput({"/bin/sh", "-c", "printf hello; exit 1"}), std::nullopt);
    EXPECT_EQ(ReadProgramOutput({"no-such-program"}), std::nullopt);
}

}  // namespace
}  // namespace xiaobots::system
