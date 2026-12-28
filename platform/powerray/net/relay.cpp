#include "platform/powerray/net/relay.hpp"

#include <poll.h>
#include <sys/socket.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <list>
#include <print>
#include <span>
#include <stop_token>
#include <system_error>
#include <utility>
#include <vector>

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using SystemClock = std::chrono::steady_clock;

constexpr std::chrono::milliseconds kPollTime = 100ms;
constexpr std::chrono::milliseconds kConnectTimeout = 3s;

/// Copies bytes one way. It reads more only after everything was passed on.
class Direction {
public:
    Direction(const system::FileDescriptor& from, const system::FileDescriptor& to) : from_(from), to_(to) {}

    bool done() const { return done_; }
    pollfd Wanted() const {
        // A finished direction waits for nothing. poll() skips negative numbers.
        if (done_) {
            return {.fd = -1, .events = 0, .revents = 0};
        }
        return waiting_.empty() ? pollfd{.fd = from_.get(), .events = POLLIN, .revents = 0}
                                : pollfd{.fd = to_.get(), .events = POLLOUT, .revents = 0};
    }

    /// Throws std::system_error when either side failed.
    void Move() {
        if (!waiting_.empty()) {
            waiting_ = waiting_.subspan(system::SendSome(to_, waiting_));
        } else if (const auto count = system::Receive(from_, buffer_)) {
            waiting_ = std::span(buffer_).first(*count);
            if (*count == 0) {
                // One side has said everything. The answer may still be on its way.
                ::shutdown(to_.get(), SHUT_WR);
                done_ = true;
            }
        }
    }

private:
    const system::FileDescriptor& from_;
    const system::FileDescriptor& to_;
    std::array<std::uint8_t, 32 * 1024> buffer_{};
    std::span<std::uint8_t> waiting_;
    bool done_ = false;
};

}  // namespace

/// One connection from FFmpeg and the matching one to the camera.
class Relay::Bridge {
public:
    Bridge(system::FileDescriptor client, const system::Endpoint& target, const std::string& interface)
        : client_(std::move(client)), camera_(system::StartConnecting(target, interface)) {}

    bool done() const { return up_.done() && down_.done(); }

    std::array<pollfd, 2> Wanted() const {
        if (!connected_) {
            return {pollfd{.fd = camera_.get(), .events = POLLOUT, .revents = 0},
                    pollfd{.fd = -1, .events = 0, .revents = 0}};
        }
        return {up_.Wanted(), down_.Wanted()};
    }

    void Handle(bool up_ready, bool down_ready) {
        if (!connected_) {
            if (up_ready) {
                connected_ = system::FinishConnecting(camera_, 0ms);
            } else if (SystemClock::now() - started_ > kConnectTimeout) {
                throw std::system_error(ETIMEDOUT, std::generic_category(), "Camera connection");
            }
            return;
        }
        if (up_ready) {
            up_.Move();
        }
        if (down_ready) {
            down_.Move();
        }
    }

private:
    system::FileDescriptor client_;
    system::FileDescriptor camera_;
    SystemClock::time_point started_ = SystemClock::now();
    bool connected_ = false;
    Direction up_{client_, camera_};
    Direction down_{camera_, client_};
};

Relay::Relay(system::Endpoint target, std::string interface)
    : target_(std::move(target)),
      interface_(std::move(interface)),
      listener_(system::ListenOnLoopback()),
      thread_([this](const std::stop_token& stop) { Run(stop); }) {}

void Relay::Run(const std::stop_token& stop) {
    std::list<Bridge> bridges;
    while (!stop.stop_requested()) {
        std::vector<pollfd> wanted = {{.fd = listener_.socket.get(), .events = POLLIN, .revents = 0}};
        for (const Bridge& bridge : bridges) {
            wanted.append_range(bridge.Wanted());
        }
        ::poll(wanted.data(), static_cast<nfds_t>(wanted.size()), static_cast<int>(kPollTime.count()));

        std::size_t index = 1;
        for (auto bridge = bridges.begin(); bridge != bridges.end();) {
            bool failed = false;
            try {
                bridge->Handle(wanted[index].revents != 0, wanted[index + 1].revents != 0);
            } catch (const std::system_error& error) {
                std::println(stderr, "PowerRay camera relay: {}", error.what());
                failed = true;
            }
            index += 2;
            bridge = failed || bridge->done() ? bridges.erase(bridge) : std::next(bridge);
        }
        if (wanted[0].revents != 0) {
            try {
                if (system::FileDescriptor client = system::Accept(listener_.socket, 0ms)) {
                    bridges.emplace_back(std::move(client), target_, interface_);
                }
            } catch (const std::system_error& error) {
                std::println(stderr, "PowerRay camera relay: {}", error.what());
            }
        }
    }
}

}  // namespace xiaobots::powerray
