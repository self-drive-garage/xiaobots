#include "robotics/system/tcp.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>

#include <cerrno>
#include <charconv>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace xiaobots::system {
namespace {

[[noreturn]] void ThrowErrno(const std::string& what) { throw std::system_error(errno, std::generic_category(), what); }

/// True when the last call failed only because there was nothing to do yet.
bool WouldWait() { return errno == EAGAIN || errno == EWOULDBLOCK; }

sockaddr_in ToSocketAddress(const Endpoint& endpoint) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(endpoint.port);
    if (::inet_pton(AF_INET, endpoint.address.c_str(), &address.sin_addr) != 1) {
        throw std::invalid_argument("'" + endpoint.address + "' is not an IPv4 address");
    }
    return address;
}

void SetOption(const FileDescriptor& socket, int level, int option, int value) {
    if (::setsockopt(socket.get(), level, option, &value, sizeof(value)) != 0) {
        ThrowErrno("setsockopt");
    }
}

/// Settings that every socket in this file has.
void Prepare(const FileDescriptor& socket) {
    if (!socket) {
        ThrowErrno("socket");
    }
    ::fcntl(socket.get(), F_SETFD, FD_CLOEXEC);
    ::fcntl(socket.get(), F_SETFL, O_NONBLOCK);
#ifdef SO_NOSIGPIPE
    SetOption(socket, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
}

void UseInterface(const FileDescriptor& socket, const std::string& interface) {
    const unsigned index = ::if_nametoindex(interface.c_str());
    if (index == 0) {
        throw std::system_error(ENODEV, std::generic_category(), "Network interface " + interface);
    }
#if defined(__APPLE__)
    SetOption(socket, IPPROTO_IP, IP_BOUND_IF, static_cast<int>(index));
#elif defined(__linux__)
    if (::setsockopt(socket.get(), SOL_SOCKET, SO_BINDTODEVICE, interface.c_str(),
                     static_cast<socklen_t>(interface.size())) != 0) {
        ThrowErrno("Network interface " + interface);
    }
#endif
}

}  // namespace

Endpoint Endpoint::Parse(const std::string& text) {
    const std::size_t colon = text.rfind(':');
    if (colon == std::string::npos) {
        throw std::invalid_argument("'" + text + "' needs an address and a port, such as 192.168.1.12:20002");
    }
    Endpoint endpoint{.address = text.substr(0, colon), .port = 0};
    const char* const end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data() + colon + 1, end, endpoint.port);
    if (error != std::errc{} || last != end || endpoint.port == 0) {
        throw std::invalid_argument("'" + text + "' has no valid port");
    }
    ToSocketAddress(endpoint);
    return endpoint;
}

std::string Endpoint::ToString() const { return address + ":" + std::to_string(port); }

FileDescriptor StartConnecting(const Endpoint& endpoint, const std::string& interface) {
    const sockaddr_in address = ToSocketAddress(endpoint);
    FileDescriptor socket(::socket(AF_INET, SOCK_STREAM, 0));
    Prepare(socket);
    if (!interface.empty()) {
        UseInterface(socket, interface);
    }
    SetOption(socket, IPPROTO_TCP, TCP_NODELAY, 1);
    if (::connect(socket.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 &&
        errno != EINPROGRESS && errno != EINTR) {
        ThrowErrno("Connecting to " + endpoint.ToString());
    }
    return socket;
}

bool FinishConnecting(const FileDescriptor& connecting, std::chrono::milliseconds wait) {
    pollfd writable{.fd = connecting.get(), .events = POLLOUT, .revents = 0};
    if (::poll(&writable, 1, static_cast<int>(wait.count())) <= 0) {
        return false;
    }
    int error = 0;
    socklen_t size = sizeof(error);
    ::getsockopt(connecting.get(), SOL_SOCKET, SO_ERROR, &error, &size);
    if (error != 0) {
        throw std::system_error(error, std::generic_category(), "Connecting");
    }
    return true;
}

void SetTimeout(const FileDescriptor& socket, std::chrono::milliseconds limit) {
    ::fcntl(socket.get(), F_SETFL, 0);  // A timeout needs a socket that can wait.
    timeval time{};
    time.tv_sec = static_cast<decltype(time.tv_sec)>(limit.count() / 1000);
    time.tv_usec = static_cast<decltype(time.tv_usec)>(limit.count() % 1000 * 1000);
    for (const int option : {SO_RCVTIMEO, SO_SNDTIMEO}) {
        if (::setsockopt(socket.get(), SOL_SOCKET, option, &time, sizeof(time)) != 0) {
            ThrowErrno("setsockopt");
        }
    }
}

void SendAll(const FileDescriptor& socket, std::span<const std::uint8_t> bytes) {
    while (!bytes.empty()) {
        const std::size_t count = SendSome(socket, bytes);
        if (count == 0) {
            throw std::system_error(ETIMEDOUT, std::generic_category(), "Sending");
        }
        bytes = bytes.subspan(count);
    }
}

std::size_t SendSome(const FileDescriptor& socket, std::span<const std::uint8_t> bytes) {
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;  // Prepare() has already switched off SIGPIPE.
#endif
    ssize_t count = 0;
    do {
        count = ::send(socket.get(), bytes.data(), bytes.size(), kFlags);
    } while (count == -1 && errno == EINTR);
    if (count == -1 && !WouldWait()) {
        ThrowErrno("Sending");
    }
    return count == -1 ? 0 : static_cast<std::size_t>(count);
}

std::optional<std::size_t> Receive(const FileDescriptor& socket, std::span<std::uint8_t> buffer) {
    ssize_t count = 0;
    do {
        count = ::recv(socket.get(), buffer.data(), buffer.size(), 0);
    } while (count == -1 && errno == EINTR);
    if (count == -1 && !WouldWait()) {
        ThrowErrno("Receiving");
    }
    return count == -1 ? std::nullopt : std::optional(static_cast<std::size_t>(count));
}

Listener ListenOnLoopback() {
    FileDescriptor socket(::socket(AF_INET, SOCK_STREAM, 0));
    Prepare(socket);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t size = sizeof(address);
    if (::bind(socket.get(), reinterpret_cast<const sockaddr*>(&address), size) != 0 ||
        ::listen(socket.get(), 8) != 0 ||
        ::getsockname(socket.get(), reinterpret_cast<sockaddr*>(&address), &size) != 0) {
        ThrowErrno("Opening a local port");
    }
    return {.socket = std::move(socket), .port = ntohs(address.sin_port)};
}

FileDescriptor Accept(const FileDescriptor& listener, std::chrono::milliseconds wait) {
    pollfd waiting{.fd = listener.get(), .events = POLLIN, .revents = 0};
    if (::poll(&waiting, 1, static_cast<int>(wait.count())) <= 0) {
        return {};
    }
    FileDescriptor socket(::accept(listener.get(), nullptr, nullptr));
    if (socket) {
        Prepare(socket);
        SetOption(socket, IPPROTO_TCP, TCP_NODELAY, 1);
    }
    return socket;
}

}  // namespace xiaobots::system
