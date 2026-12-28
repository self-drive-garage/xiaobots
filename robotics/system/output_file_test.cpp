#include "robotics/system/output_file.hpp"

#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>

#include "gtest/gtest.h"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::system {
namespace {

using testing::NewFolder;
using testing::ReadFile;

TEST(OutputFileTest, WritesInOrderAndKeepsLargeFilesComplete) {
    const std::filesystem::path path = NewFolder() / "data";
    OutputFile file(path);
    std::string expected;
    for (int i = 0; i < 20'000; ++i) {
        const std::string text = std::to_string(i) + ",";
        file.Write(text);
        expected += text;
    }
    file.Flush();
    EXPECT_EQ(ReadFile(path), expected);
    file.Write("end");
    file.Sync();
    EXPECT_EQ(ReadFile(path), expected + "end");
}

TEST(OutputFileTest, NeverOverwritesAndNamesTheFileThatFailed) {
    const std::filesystem::path path = NewFolder() / "data";
    const OutputFile first(path);
    try {
        const OutputFile second(path);
        FAIL() << "opened twice";
    } catch (const std::system_error& error) {
        EXPECT_EQ(error.code(), std::errc::file_exists);
        EXPECT_TRUE(std::string(error.what()).starts_with("data"));
    }
}

TEST(ReplaceFileTest, LeavesOnlyTheNewText) {
    const std::filesystem::path folder = NewFolder();
    ReplaceFile(folder / "state.json", "old and longer");
    ReplaceFile(folder / "state.json", "new");
    EXPECT_EQ(ReadFile(folder / "state.json"), "new");
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(folder), {}), 1);
}

}  // namespace
}  // namespace xiaobots::system
