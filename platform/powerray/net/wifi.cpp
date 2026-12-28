#include "platform/powerray/net/wifi.hpp"

#include <filesystem>
#include <fstream>
#include <ranges>
#include <stdexcept>
#include <system_error>

#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {

std::optional<std::string> WifiFromHardwarePorts(std::string_view ports) {
    constexpr std::string_view kDevice = "Device: ";
    bool wifi = false;
    for (const auto part : std::views::split(ports, '\n')) {
        const std::string_view line(part);
        if (line.starts_with("Hardware Port: ")) {
            wifi = line == "Hardware Port: Wi-Fi" || line == "Hardware Port: AirPort";
        } else if (wifi && line.starts_with(kDevice)) {
            return std::string(line.substr(kDevice.size()));
        }
    }
    return std::nullopt;
}

std::optional<std::string> FindWifiInterface() {
#if defined(__APPLE__)
    return system::ReadProgramOutput({"/usr/sbin/networksetup", "-listallhardwareports"})
        .and_then([](const std::string& ports) { return WifiFromHardwarePorts(ports); });
#else
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator("/sys/class/net", error)) {
        std::string state;
        std::ifstream(entry.path() / "operstate") >> state;
        if (state == "up" && std::filesystem::is_directory(entry.path() / "wireless", error)) {
            return entry.path().filename().string();
        }
    }
    return std::nullopt;
#endif
}

std::string ResolveInterface(const std::string& setting) {
    if (setting != "auto") {
        return setting;
    }
    const std::optional<std::string> wifi = FindWifiInterface();
    if (!wifi) {
        throw std::runtime_error("Wi-Fi interface unavailable. Enable Wi-Fi or use --interface DEVICE.");
    }
    return *wifi;
}

}  // namespace xiaobots::powerray
