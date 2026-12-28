#include "robotics/system/user_path.hpp"

#include <cstdlib>
#include <filesystem>

#include "gtest/gtest.h"

namespace xiaobots::system {
namespace {

TEST(UserPathTest, KnowsTheHomeFolderAndWhereTheCommandWasTyped) {
    ::setenv("HOME", "/home/diver", 1);
    ::setenv("BUILD_WORKING_DIRECTORY", "/work/repo", 1);
    EXPECT_EQ(UserPath("~"), "/home/diver");
    EXPECT_EQ(UserPath("~/Movies/PowerRay"), "/home/diver/Movies/PowerRay");
    EXPECT_EQ(UserPath("/Volumes/dives"), "/Volumes/dives");
    EXPECT_EQ(UserPath("dives/one"), "/work/repo/dives/one");
    EXPECT_EQ(UserPath("../dives"), "/work/dives");

    ::unsetenv("BUILD_WORKING_DIRECTORY");
    EXPECT_EQ(UserPath("dives"), std::filesystem::current_path() / "dives");
}

}  // namespace
}  // namespace xiaobots::system
