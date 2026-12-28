#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "robotics/system/file_descriptor.hpp"

namespace xiaobots::system {

/// An IPv4 address and port, such as "192.168.1.12:20002".
struct Endpoint {
    std::string address;
    std::uint16_t port = 0;

    /// Throws std::invalid_argument if the text is not an address and a port.
    static Endpoint Parse(const std::string& text);
    std::string ToString() const;
};

/// Starts to connect, without waiting. With an interface name, such as "en0", the connection
/// uses that network adapter even if the computer's normal route is another one. That way a
/// robot's Wi-Fi and an internet connection work side by side.
///
/// Throws std::system_error, also when the interface does not exist.
FileDescriptor StartConnecting(const Endpoint& endpoint, const std::string& interface);

/// Waits up to `wait`. Returns true once connected and false if it needs more time. Throws
/// std::system_error when connecting failed.
bool FinishConnecting(const FileDescriptor& connecting, std::chrono::milliseconds wait);

/// Makes reads and writes wait at most `limit`.
void SetTimeout(const FileDescriptor& socket, std::chrono::milliseconds limit);

/// Sends everything or throws std::system_error.
void SendAll(const FileDescriptor& socket, std::span<const std::uint8_t> bytes);

/// Sends as much as fits right now and returns how much that was. Throws std::system_error
/// when the connection is broken.
std::size_t SendSome(const FileDescriptor& socket, std::span<const std::uint8_t> bytes);

/// Fills the start of `buffer` with what has arrived and returns how much that was: 0 at the
/// end of the connection, nullopt when nothing is there yet. Throws std::system_error when
/// the connection is broken.
std::optional<std::size_t> Receive(const FileDescriptor& socket, std::span<std::uint8_t> buffer);

/// A socket on this computer that programs on this computer can connect to.
struct Listener {
    FileDescriptor socket;
    std::uint16_t port = 0;
};
Listener ListenOnLoopback();

/// Waits up to `wait` for the next connection. Returns an empty descriptor if none came.
FileDescriptor Accept(const FileDescriptor& listener, std::chrono::milliseconds wait);

}  // namespace xiaobots::system
