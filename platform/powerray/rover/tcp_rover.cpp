#include "platform/powerray/rover/tcp_rover.hpp"

#include <sys/socket.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "platform/powerray/net/wifi.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;

constexpr const char* kRoverAddress = "192.168.1.12:20002";
constexpr auto kLongestWait = 100ms;  // for one read, write or look at a new connection
constexpr Time kConnectTimeout = 3s;
constexpr Time kRetryPause = 1s;
/// A rover that is switched off does not close the connection. It is only silent, and in the
/// dives so far that never lasted longer than 1.3 seconds.
constexpr Time kLongestSilence = 10s;

}  // namespace

/// Both the reader and the helm hold on to the connection. It is closed after the last one
/// lets go, so neither can ever use a socket number that belongs to something else.
class TcpRover::Link final : public RoverLink {
public:
    explicit Link(system::FileDescriptor socket) : socket_(std::move(socket)) {
        system::SetTimeout(socket_, kLongestWait);
    }

    void Write(std::span<const std::uint8_t> bytes) override { system::SendAll(socket_, bytes); }

    void Close() override {
        closed_by_writer_ = true;
        ::shutdown(socket_.get(), SHUT_RDWR);  // The reader notices this at once.
    }

    const system::FileDescriptor& socket() const { return socket_; }
    bool closed_by_writer() const { return closed_by_writer_; }

private:
    system::FileDescriptor socket_;
    std::atomic<bool> closed_by_writer_ = false;
};

TcpRover::TcpRover(runtime::Setup& setup)
    : stream_(setup.ports, "stream"),
      writer_(setup.ports, "writer", runtime::Readers::OnlyOne),
      info_(setup.ports, "info"),
      clock_(setup.clock),
      endpoint_(system::Endpoint::Parse(setup.settings.Get<std::string>("address", kRoverAddress))),
      interface_(setup.settings.Get<std::string>("interface", "auto")) {}

TcpRover::~TcpRover() = default;

std::optional<Time> TcpRover::NextWake() const {
    const bool busy = link_ != nullptr || connecting_;
    return busy ? Time{} : next_attempt_;
}

void TcpRover::Step(Time now) {
    if (now < NextWake()) {
        return;
    }
    try {
        if (link_ == nullptr) {
            Connect(now);
        } else {
            Read();
        }
    } catch (const std::runtime_error& error) {
        Lose(error.what());
    }
}

void TcpRover::Connect(Time now) {
    if (!connecting_) {
        interface_ = ResolveInterface(interface_);
        info_.Publish(SourceInfo{
            .simulated = false, .address = endpoint_.ToString(), .transport = "tcp", .interface = interface_});
        connecting_ = system::StartConnecting(endpoint_, interface_);
        deadline_ = now + kConnectTimeout;
    }
    if (system::FinishConnecting(connecting_, kLongestWait)) {
        link_ = std::make_shared<Link>(std::exchange(connecting_, {}));
        ++connections_;
        last_heard_ = clock_.Now();
        stream_.Publish({clock_.Now(), RoverConnected{.connection = connections_, .simulated = false}});
        writer_.Publish(RoverWriter{.connection = connections_, .link = link_});
    } else if (clock_.Now() >= deadline_) {
        throw std::system_error(ETIMEDOUT, std::generic_category(), "Connecting to " + endpoint_.ToString());
    }
}

void TcpRover::Read() {
    std::array<std::uint8_t, 16'384> buffer;  // NOLINT: filled below.
    const std::optional<std::size_t> count = system::Receive(link_->socket(), buffer);
    if (!count) {
        if (clock_.Now() - last_heard_ >= kLongestSilence) {
            throw std::runtime_error("The rover has been silent for too long");
        }
        return;
    }
    last_heard_ = clock_.Now();
    if (*count == 0) {
        throw std::runtime_error(link_->closed_by_writer() ? "Sending to the rover failed"
                                                           : "The rover closed the connection");
    }
    stream_.Publish({clock_.Now(), RoverBytes{Bytes(buffer.begin(), buffer.begin() + *count)}});
}

void TcpRover::Lose(const std::string& reason) {
    connecting_.Close();
    if (link_ != nullptr) {
        link_->Close();  // The helm may hold on to it until there is a new one.
        link_.reset();
    }
    next_attempt_ = clock_.Now() + kRetryPause;
    stream_.Publish({clock_.Now(), RoverLost{reason}});
}

}  // namespace xiaobots::powerray
