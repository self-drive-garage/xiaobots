#include "platform/powerray/lichtblick/mcap_file.hpp"

#include <sys/resource.h>

#include <chrono>
#include <csignal>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/lichtblick/testing_viewer.hpp"
#include "platform/powerray/lichtblick/topics.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

/// A heading every 100 ms, and the unlock intent before each full second.
std::vector<TopicMessage> SomeMessages(int count) {
    Topics topics(std::chrono::sys_days(2026y / 12 / 6));
    for (int i = 0; i < count; ++i) {
        const Time at = i * 100ms;
        if (i % 10 == 9) {
            topics.Add(Event{at, UnlockIntent{}});
        }
        topics.Add(HeadingEstimate{.at = at, .valid = true, .yaw_deg = static_cast<float>(i)});
    }
    return topics.Take();
}

/// Checks that the file contains `messages`, in this order.
void ExpectSame(const std::vector<testing::Saved>& saved, const std::vector<TopicMessage>& messages) {
    ASSERT_EQ(saved.size(), messages.size());
    float yaw = 0.0F;
    for (std::size_t i = 0; i < saved.size(); ++i) {
        EXPECT_EQ(saved[i].topic, messages[i].topic) << i;
        EXPECT_EQ(saved[i].type, messages[i].schema->name) << i;
        EXPECT_EQ(saved[i].utc_ns, messages[i].utc_ns) << i;
        if (saved[i].topic == "/heading") {
            EXPECT_EQ(saved[i].fields["yaw_deg"], yaw++) << i;
        }
    }
}

TEST(McapFileTest, OtherProgramsCanReadItWithoutThisOne) {
    const std::filesystem::path path = system::testing::NewFolder() / "dive.mcap";
    const std::vector<TopicMessage> messages = SomeMessages(100);
    McapFile file(path);
    for (const TopicMessage& message : messages) {
        file.Write(message);
    }
    file.Close();
    ExpectSame(testing::ReadMcap(path), messages);
}

TEST(McapFileTest, WithoutAnEndOnlyTheLastSecondIsMissing) {
    const std::filesystem::path folder = system::testing::NewFolder();
    std::vector<TopicMessage> messages = SomeMessages(50);
    McapFile file(folder / "dive.mcap");
    for (const TopicMessage& message : messages) {
        file.Write(message);
    }
    // This is what would be left if the app died now.
    std::filesystem::copy(folder / "dive.mcap", folder / "left.mcap");
    const std::vector<testing::Saved> saved = testing::ReadMcap(folder / "left.mcap", /*complete=*/false);
    ASSERT_FALSE(saved.empty());
    EXPECT_GE(saved.back().utc_ns + 1'000'000'000, messages.back().utc_ns);
    messages.resize(saved.size());
    ExpectSame(saved, messages);
}

TEST(McapFileTest, NeverOverwrites) {
    const std::filesystem::path path = system::testing::NewFolder() / "dive.mcap";
    McapFile(path).Close();
    EXPECT_THAT([&] { McapFile again(path); }, ThrowsMessage<std::runtime_error>(HasSubstr("dive.mcap: File exists")));
}

TEST(McapFileTest, SaysThatTheDiskIsFull) {
    const std::filesystem::path path = system::testing::NewFolder() / "dive.mcap";
    McapFile file(path);
    // No file of this test may get larger than this. For the app it is as if the disk was full.
    const auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
    rlimit old_limit{};
    ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &old_limit), 0);
    const rlimit limit{.rlim_cur = 100'000, .rlim_max = old_limit.rlim_max};
    ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &limit), 0);
    EXPECT_THAT(
        [&] {
            for (const TopicMessage& message : SomeMessages(10'000)) {
                file.Write(message);
            }
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("dive.mcap: File too large")));
    EXPECT_THROW(file.Close(), std::runtime_error);
    ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &old_limit), 0);
    std::signal(SIGXFSZ, old_handler);
}

}  // namespace
}  // namespace xiaobots::powerray
