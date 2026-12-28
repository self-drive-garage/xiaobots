#include "platform/powerray/rover/tcp_rover.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <system_error>
#include <variant>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/clock.hpp"
#include "robotics/runtime/component.hpp"
#include "robotics/runtime/ports.hpp"
#include "robotics/runtime/settings.hpp"
#include "robotics/system/file_descriptor.hpp"
#include "robotics/system/tcp.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

/// Plays the rover's end of the connection.
class TcpRoverTest : public ::testing::Test {
protected:
    TcpRoverTest() {
        rover.emplace(setup);
        ports.FindOutput("stream")->Connect(stream);
        ports.FindOutput("writer")->Connect(writers);
    }

    /// Steps the rover until it reports a What.
    template <class What>
    std::optional<What> Next() {
        for (const Time end = clock.Now() + 5s; clock.Now() < end;) {
            rover->Step(clock.Now());
            while (const auto message = stream.Pop()) {
                if (const auto* what = std::get_if<What>(&message->what)) {
                    return *what;
                }
            }
        }
        return std::nullopt;
    }
    system::FileDescriptor Accept() {
        system::FileDescriptor socket = system::Accept(board.socket, 3s);
        system::SetTimeout(socket, 3s);
        return socket;
    }

    const system::Listener board = system::ListenOnLoopback();
    const runtime::SteadyClock clock;
    const nlohmann::json dag;
    runtime::PortTable ports;
    runtime::PortTable test_ports;
    runtime::Settings settings{"rover", {{"address", std::format("127.0.0.1:{}", board.port)}, {"interface", ""}}};
    runtime::Setup setup{ports, settings, clock, {}, dag};
    runtime::Queue<RoverStream> stream{test_ports, "stream", 1000};
    runtime::Queue<RoverWriter> writers{test_ports, "writer", 1000};
    std::optional<TcpRover> rover;
};

TEST_F(TcpRoverTest, ReadsWritesAndConnectsAgainAfterALoss) {
    ASSERT_EQ(Next<RoverConnected>()->connection, 1u);
    system::FileDescriptor socket = Accept();
    const Bytes from_board = {1, 2, 3};
    system::SendAll(socket, from_board);
    ASSERT_EQ(Next<RoverBytes>()->bytes, from_board);

    const auto writer = writers.Pop();
    EXPECT_EQ(writer->connection, 1u);
    const Bytes from_laptop = {4, 5};
    writer->link->Write(from_laptop);
    std::array<std::uint8_t, 10> buffer{};
    ASSERT_EQ(system::Receive(socket, buffer), 2u);
    EXPECT_EQ(Bytes(buffer.begin(), buffer.begin() + 2), from_laptop);

    socket.Close();
    EXPECT_EQ(Next<RoverLost>()->reason, "The rover closed the connection");
    ASSERT_EQ(Next<RoverConnected>()->connection, 2u);
    socket = Accept();
    // Whoever still holds the old connection cannot reach the new one.
    EXPECT_THROW(while (true) { writer->link->Write(from_laptop); }, std::system_error);
    system::SetTimeout(socket, 50ms);
    EXPECT_EQ(system::Receive(socket, buffer), std::nullopt);
}

TEST_F(TcpRoverTest, AFailedWriteEndsTheConnectionForTheReaderToo) {
    ASSERT_TRUE(Next<RoverConnected>());
    const system::FileDescriptor socket = Accept();
    writers.Pop()->link->Close();
    EXPECT_EQ(Next<RoverLost>()->reason, "Sending to the rover failed");
    EXPECT_EQ(Next<RoverConnected>()->connection, 2u);
}

// Without power it cannot say goodbye.
TEST_F(TcpRoverTest, GivesUpARoverThatIsSilentForTenSeconds) {
    runtime::ManualClock manual{1s};
    runtime::PortTable other_ports;
    runtime::Setup other{other_ports, settings, manual, {}, dag};
    rover.emplace(other);
    other_ports.FindOutput("stream")->Connect(stream);
    const auto next = [&](Time later) {
        manual.Advance(later);
        rover->Step(manual.Now());
        const auto message = stream.Pop();
        return message ? message->what : decltype(message->what)(RoverLost{"nothing happened"});
    };
    ASSERT_EQ(std::get<RoverConnected>(next(0s)).connection, 1u);
    system::FileDescriptor socket = Accept();
    system::SendAll(socket, Bytes{1});
    ASSERT_TRUE(std::holds_alternative<RoverBytes>(next(9s)));
    EXPECT_EQ(std::get<RoverLost>(next(9s)).reason, "nothing happened");
    EXPECT_EQ(std::get<RoverLost>(next(1s)).reason, "The rover has been silent for too long");
    std::array<std::uint8_t, 10> buffer{};
    EXPECT_EQ(system::Receive(socket, buffer), 0u) << "the rover hears that the old connection is over";
    EXPECT_EQ(std::get<RoverConnected>(next(1s)).connection, 2u);
}

TEST_F(TcpRoverTest, KeepsTryingWhenTheNetworkAdapterIsMissing) {
    runtime::Settings wrong("rover", {{"interface", "no-such-wifi"}});
    runtime::PortTable other_ports;
    runtime::Setup other{other_ports, wrong, clock, {}, dag};
    rover.emplace(other);
    other_ports.FindOutput("stream")->Connect(stream);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const auto lost = Next<RoverLost>();
        ASSERT_TRUE(lost);
        EXPECT_NE(lost->reason.find("no-such-wifi"), std::string::npos);
    }
}

}  // namespace
}  // namespace xiaobots::powerray
