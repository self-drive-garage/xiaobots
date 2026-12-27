#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace xiaobots::powerray {

/// The name of this computer's Wi-Fi adapter, such as "en0".
std::optional<std::string> FindWifiInterface();

/// Resolves the setting of a DAG file: "auto" is the Wi-Fi adapter, an empty text lets the
/// computer choose, and anything else is the name of an adapter. Throws std::runtime_error
/// if there is no Wi-Fi adapter.
std::string ResolveInterface(const std::string& setting);

/// Finds the Wi-Fi adapter in the output of `networksetup -listallhardwareports`.
std::optional<std::string> WifiFromHardwarePorts(std::string_view ports);

}  // namespace xiaobots::powerray
