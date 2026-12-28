#include "robotics/system/data_file.hpp"

#include <filesystem>
#include <stdexcept>

#include "gtest/gtest.h"

namespace xiaobots::system {
namespace {

TEST(DataFileTest, FindsWhatBazelPutNextToTheProgram) {
    const std::filesystem::path file = DataFile("robotics/system/data_file_test.cpp");
    EXPECT_GT(std::filesystem::file_size(file), 100U);
    EXPECT_THROW(DataFile("robotics/system/no_such_file"), std::runtime_error);
}

}  // namespace
}  // namespace xiaobots::system
