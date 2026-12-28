#include "robotics/system/stay_awake.hpp"

#include <unistd.h>

#include <format>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::system {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

std::string WhatKeepsItAwake() {
    return RunProgram({"pmset", "-g", "assertions"}).output;
}

TEST(StayAwakeTest, KeepsTheDisplayOnForAsLongAsItLives) {
    const std::string reason = std::format("A test with the number {}", getpid());
    {
        const StayAwake awake(reason);
        EXPECT_THAT(WhatKeepsItAwake(), HasSubstr(std::format("PreventUserIdleDisplaySleep named: \"{}\"", reason)));
    }
    EXPECT_THAT(WhatKeepsItAwake(), Not(HasSubstr(reason)));
}

}  // namespace
}  // namespace xiaobots::system
