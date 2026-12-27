#include "platform/powerray/net/relay.hpp"

#include <sys/socket.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <thread>

#include "gtest/gtest.h"
#include "robotics/system/file_descriptor.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

std::string ReadToEnd(const system::FileDescriptor& socket) {
    std::string text;
    std::array<std::uint8_t, 1024> buffer{};
    while (true) {
        const std::optional<std::size_t> count = system::Receive(socket, buffer);
        if (!count) {
            return text + " (too slow)";
        }
        if (*count == 0) {
            return text;
        }
        text.append(buffer.begin(), buffer.begin() + *count);
    }
}

void Send(const system::FileDescriptor& socket, const std::string& text) {
    system::SendAll(socket, std::span(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

TEST(RelayTest, PassesOnTheAnswerAfterTheRequestIsComplete) {
    const std::string request = "OPTIONS rtsp://test/live RTSP/1.0\r\nCSeq: 1\r\n\r\n";
    const std::string answer = "RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n" + std::string(500'000, 'v');
    const system::Listener camera = system::ListenOnLoopback();
    std::string received;
    std::jthread camera_thread([&] {
        const system::FileDescriptor socket = system::Accept(camera.socket, 3s);
        system::SetTimeout(socket, 3s);
        received = ReadToEnd(socket);
        Send(socket, answer);
    });

    const Relay relay({"127.0.0.1", camera.port}, "");
    const system::FileDescriptor client = system::StartConnecting({"127.0.0.1", relay.port()}, "");
    ASSERT_TRUE(system::FinishConnecting(client, 3s));
    system::SetTimeout(client, 4s);
    Send(client, request);
    ::shutdown(client.get(), SHUT_WR);
    EXPECT_EQ(ReadToEnd(client), answer);
    camera_thread.join();
    EXPECT_EQ(received, request);
}

TEST(RelayTest, ClosesTheConnectionWhenTheCameraCannotBeReached) {
    const Relay relay({"127.0.0.1", 9}, "no-such-wifi");
    const system::FileDescriptor client = system::StartConnecting({"127.0.0.1", relay.port()}, "");
    ASSERT_TRUE(system::FinishConnecting(client, 3s));
    system::SetTimeout(client, 4s);
    EXPECT_EQ(ReadToEnd(client), "");
}

}  // namespace
}  // namespace xiaobots::powerray
