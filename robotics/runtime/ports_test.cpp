#include "robotics/runtime/ports.hpp"

#include <string>
#include <thread>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace xiaobots::runtime {
namespace {

using namespace std::chrono_literals;

TEST(PortsTest, EveryReaderGetsTheSameMessageWithoutACopy) {
    PortTable ports;
    Output<std::string> output(ports, "out");
    Queue<std::string> queue(ports, "queue", 4);
    Latest<std::string> latest(ports, "latest");
    ASSERT_TRUE(output.Connect(queue));
    ASSERT_TRUE(output.Connect(latest));

    output.Publish("first");
    output.Publish("second");

    EXPECT_EQ(*latest.Get(), "second");
    EXPECT_EQ(*queue.Pop(), "first");
    EXPECT_EQ(queue.Pop().get(), latest.Get().get());
    EXPECT_EQ(queue.Pop(), nullptr);
}

TEST(PortsTest, AFullQueueDropsTheOldestAndCountsIt) {
    PortTable ports;
    Output<int> output(ports, "out");
    Queue<int> queue(ports, "queue", 2);
    ASSERT_TRUE(output.Connect(queue));

    for (int number = 1; number <= 5; ++number) {
        output.Publish(number);
    }

    EXPECT_EQ(queue.TakeDropped(), 3u);
    EXPECT_EQ(queue.TakeDropped(), 0u);
    EXPECT_EQ(*queue.Pop(), 4);
    EXPECT_EQ(*queue.Pop(), 5);
}

TEST(PortsTest, ADifferentMessageTypeCannotBeConnected) {
    PortTable ports;
    Output<int> output(ports, "out");
    Latest<double> input(ports, "in");
    EXPECT_FALSE(output.Connect(input));
    EXPECT_EQ(output.TypeName(), "int");
    EXPECT_EQ(input.TypeName(), "double");
}

TEST(PortsTest, FindsPortsByName) {
    PortTable ports;
    Output<int> output(ports, "out");
    Latest<int> input(ports, "in");
    EXPECT_EQ(ports.FindOutput("out"), &output);
    EXPECT_EQ(ports.FindInput("in"), &input);
    EXPECT_EQ(ports.FindInput("out"), nullptr);
}

TEST(WakerTest, SleepEndsOnAMessageAStopOrTheDeadline) {
    const auto far_away = std::chrono::steady_clock::now() + 1h;
    std::stop_source stop;

    Waker early;
    early.Wake();
    early.Sleep(stop.get_token(), far_away);  // A wake before the sleep is not lost.

    Waker message;
    std::jthread sender([&] { message.Wake(); });
    message.Sleep(stop.get_token(), far_away);

    Waker deadline;
    deadline.Sleep(stop.get_token(), std::chrono::steady_clock::now() + 1ms);

    std::jthread stopper([&] { stop.request_stop(); });
    Waker stopped;
    stopped.Sleep(stop.get_token(), std::nullopt);
    EXPECT_TRUE(stop.stop_requested());
}

}  // namespace
}  // namespace xiaobots::runtime
