#include "platform/powerray/command_line.hpp"

#include <stdexcept>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/modes.hpp"

namespace xiaobots::powerray {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

CommandLine Parse(const std::vector<const char*>& words) { return ParseCommandLine(words); }

TEST(CommandLineTest, CollectsDataUnlessToldOtherwise) {
    const CommandLine line = Parse({});
    EXPECT_EQ(line.mode, "collect");
    EXPECT_THAT(line.arguments, IsEmpty());
    EXPECT_FALSE(line.help || line.print_dag || line.check_network);
}

TEST(CommandLineTest, PassesEveryOtherFlagOnToTheDag) {
    const CommandLine line = Parse({"--speed=2", "replay", "--recording", "~/dive=1", "--print-dag"});
    EXPECT_EQ(line.mode, "replay");
    EXPECT_THAT(line.arguments, UnorderedElementsAre(Pair("speed", "2"), Pair("recording", "~/dive=1")));
    EXPECT_TRUE(line.print_dag);
    EXPECT_TRUE(Parse({"--check-network"}).check_network);
    EXPECT_TRUE(Parse({"-h"}).help);
}

TEST(CommandLineTest, RefusesWhatItCannotRead) {
    EXPECT_THROW(Parse({"--output"}), std::invalid_argument);
    EXPECT_THROW(Parse({"collect", "replay"}), std::invalid_argument);
    EXPECT_THROW(Parse({"-x"}), std::invalid_argument);
}

TEST(CommandLineTest, HelpListsEveryModeAndItsArguments) {
    const std::string help = HelpText();
    for (const std::string& mode : ModeNames()) {
        EXPECT_THAT(help, HasSubstr("\n" + mode));
    }
    EXPECT_THAT(help, HasSubstr("collect (default)"));
    EXPECT_THAT(help, HasSubstr("--recording   needed"));
    EXPECT_THAT(help, HasSubstr("--speed       default 1"));
    EXPECT_THAT(help, HasSubstr("--mcap        optional"));
    EXPECT_THAT(help, HasSubstr("--output      default ~/Movies/PowerRay"));
}

}  // namespace
}  // namespace xiaobots::powerray
