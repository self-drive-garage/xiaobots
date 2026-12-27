#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "robotics/system/data_file.hpp"
#include "robotics/system/subprocess.hpp"

// The finished program, as far as it can be tried without a screen.

namespace xiaobots::powerray {
namespace {

using ::testing::HasSubstr;

system::ProgramResult RunApp(std::vector<std::string> words) {
    words.insert(words.begin(), system::DataFile("platform/powerray/powerray").string());
    return system::RunProgram(words);
}

TEST(MainTest, FindsItsOwnFiles) {
    const system::ProgramResult help = RunApp({"--help"});
    EXPECT_EQ(help.exit_code, 0) << help.errors;
    EXPECT_THAT(help.output, HasSubstr("simulation"));

    const system::ProgramResult dag = RunApp({"simulation", "--print-dag", "--output", "/dives"});
    EXPECT_EQ(dag.exit_code, 0) << dag.errors;
    EXPECT_EQ(nlohmann::json::parse(dag.output)["nodes"]["recorder"]["config"]["folder"], "/dives");
}

TEST(MainTest, ExplainsWhatIsWrong) {
    const system::ProgramResult unknown = RunApp({"dance"});
    EXPECT_EQ(unknown.exit_code, 1);
    EXPECT_EQ(unknown.errors, "PowerRay: There is no mode 'dance'. --help lists them.\n");
    EXPECT_THAT(RunApp({"replay"}).errors, HasSubstr("--recording"));
    EXPECT_THAT(RunApp({"collect", "--depth", "3"}).errors, HasSubstr("--depth"));
}

}  // namespace
}  // namespace xiaobots::powerray
