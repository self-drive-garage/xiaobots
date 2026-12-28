#include "robotics/runtime/stop_on_signal.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <thread>

#include "gtest/gtest.h"

namespace xiaobots::runtime {
namespace {

using namespace std::chrono_literals;

class StopOnSignalTest : public ::testing::Test {
protected:
    // A shell makes the programs that it starts in the background ignore Ctrl+C.
    StopOnSignalTest() { std::signal(SIGINT, SIG_DFL); }
};

TEST_F(StopOnSignalTest, TurnsASignalIntoAStop) {
    std::stop_source stop;
    const StopOnSignal handler(stop);
    kill(getpid(), SIGINT);
    for (int wait = 0; wait < 500 && !stop.stop_requested(); ++wait) {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_TRUE(stop.stop_requested());
}

TEST_F(StopOnSignalTest, EndsQuietlyWithoutASignal) {
    std::stop_source stop;
    {
        const StopOnSignal handler(stop);
    }
    EXPECT_FALSE(stop.stop_requested());
}

TEST_F(StopOnSignalTest, ASecondSignalEndsTheAppAtOnce) {
    const pid_t child = fork();
    if (child == 0) {
        std::stop_source stop;
        const StopOnSignal handler(stop);
        stop.request_stop();
        kill(getpid(), SIGINT);
        std::this_thread::sleep_for(5s);
        std::_Exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 128 + SIGINT);
}

}  // namespace
}  // namespace xiaobots::runtime
