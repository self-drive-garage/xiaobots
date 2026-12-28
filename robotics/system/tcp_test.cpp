#include "robotics/system/tcp.hpp"

#include <poll.h>
#include <sys/socket.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "gtest/gtest.h"

namespace xiaobots::system {
namespace {

using namespace std::chrono_literals;

#ifdef __APPLE__
constexpr const char* kLoopbackInterface = "lo0";
#else
constexpr const char* kLoopbackInterface = "lo";
#endif

TEST(EndpointTest, ReadsAnAddressAndAPort) {
    const Endpoint endpoint = Endpoint::Parse("192.168.1.12:20002");
    EXPECT_EQ(endpoint.address, "192.168.1.12");
    EXPECT_EQ(endpoint.port, 20002);
    EXPECT_EQ(endpoint.ToString(), "192.168.1.12:20002");
    for (const char* wrong : {"", "192.168.1.12", "192.168.1.12:", "192.168.1.12:0", "192.168.1.12:70000",
                              "192.168.1.12:20x", "rover:20002", "192.168.1:20002"}) {
        EXPECT_THROW(Endpoint::Parse(wrong), std::invalid_argument) << wrong;
    }
}

TEST(TcpTest, ConnectsThroughTheChosenInterface) {
    const Listener listener = ListenOnLoopback();
    const FileDescriptor client = StartConnecting({"127.0.0.1", listener.port}, kLoopbackInterface);
    ASSERT_TRUE(FinishConnecting(client, 2s));
    const FileDescriptor server = Accept(listener.socket, 2s);
    ASSERT_TRUE(server);
    EXPECT_FALSE(Accept(listener.socket, 0ms));

    SetTimeout(client, 2s);
    SetTimeout(server, 100ms);
    const std::vector<std::uint8_t> sent = {1, 2, 3};
    SendAll(client, sent);
    std::vector<std::uint8_t> received(10);
    ASSERT_EQ(Receive(server, received), 3u);
    received.resize(3);
    EXPECT_EQ(received, sent);

    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(Receive(server, received), std::nullopt);
    EXPECT_GE(std::chrono::steady_clock::now() - start, 90ms);
    ::shutdown(client.get(), SHUT_WR);
    EXPECT_EQ(Receive(server, received), 0u);
}

TEST(TcpTest, NeverFallsBackToAnotherInterface) {
    try {
        StartConnecting({"127.0.0.1", 9}, "no-such-wifi");
        FAIL() << "connected";
    } catch (const std::system_error& error) {
        EXPECT_EQ(error.code(), std::errc::no_such_device);
        EXPECT_NE(std::string(error.what()).find("no-such-wifi"), std::string::npos);
    }
}

TEST(TcpTest, ReportsARefusedConnectionAndABrokenOne) {
    std::uint16_t closed_port = 0;
    {
        const Listener listener = ListenOnLoopback();
        closed_port = listener.port;
    }
    EXPECT_THROW(FinishConnecting(StartConnecting({"127.0.0.1", closed_port}, ""), 2s), std::system_error);

    const Listener listener = ListenOnLoopback();
    const FileDescriptor client = StartConnecting({"127.0.0.1", listener.port}, "");
    ASSERT_TRUE(FinishConnecting(client, 2s));
    Accept(listener.socket, 2s).Close();
    const std::vector<std::uint8_t> bytes(1000);
    EXPECT_THROW(
        for (int i = 0; i < 100; ++i) {
            SendAll(client, bytes);
            ::poll(nullptr, 0, 1);
        },
        std::system_error);
}

}  // namespace
}  // namespace xiaobots::system
