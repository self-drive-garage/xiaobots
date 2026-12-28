#include "platform/powerray/net/network_check.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <ranges>
#include <sstream>
#include <string_view>
#include <utility>
#include <vector>

#include "platform/powerray/net/wifi.hpp"
#include "robotics/system/subprocess.hpp"

namespace xiaobots::powerray {
namespace {

std::string_view Trim(std::string_view text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

std::vector<std::string> TrimmedLines(std::string_view text) {
    std::vector<std::string> lines;
    for (const auto part : std::views::split(text, '\n')) {
        lines.emplace_back(Trim(std::string_view(part)));
    }
    return lines;
}

/// An entry in macOS's list of network services, which is in the order of preference.
struct Service {
    std::string port;  // the kind of hardware, which the user cannot rename
    std::string interface;
    bool enabled = true;
};

std::vector<Service> ParseServices(std::string_view text) {
    constexpr std::string_view kStart = "(Hardware Port: ";
    constexpr std::string_view kDevice = ", Device: ";
    std::vector<Service> services;
    std::string previous;
    for (const std::string& line : TrimmedLines(text)) {
        const std::size_t device = line.rfind(kDevice);
        if (line.starts_with(kStart) && line.ends_with(')') && device != std::string::npos) {
            services.push_back(
                {.port = line.substr(kStart.size(), device - kStart.size()),
                 .interface = line.substr(device + kDevice.size(), line.size() - device - kDevice.size() - 1),
                 .enabled = !previous.contains('*')});
        }
        previous = line;
    }
    return services;
}

#if defined(__APPLE__)

/// The adapter's own IPv4 address, if it is one that other devices can reach.
std::optional<std::string> AddressOf(const std::string& interface) {
    const auto text = system::ReadProgramOutput({"/usr/sbin/ipconfig", "getifaddr", interface});
    const std::string address(Trim(text.value_or("")));
    const bool usable =
        !address.empty() && !address.starts_with("169.254.") && !address.starts_with("127.") && address != "0.0.0.0";
    return usable ? std::optional(address) : std::nullopt;
}

std::optional<std::string> InterfaceTowards(const std::string& destination) {
    constexpr std::string_view kInterface = "interface:";
    const auto text = system::ReadProgramOutput({"/sbin/route", "-n", "get", destination});
    for (const std::string& line : TrimmedLines(text.value_or(""))) {
        if (line.starts_with(kInterface)) {
            return std::string(Trim(std::string_view(line).substr(kInterface.size())));
        }
    }
    return std::nullopt;
}

struct TestPage {
    std::string own_address;
    std::string server_address;
};

/// Loads the small page that Apple devices use to test an internet connection.
std::optional<TestPage> LoadTestPage(std::stop_token stop) {
    const auto text = system::ReadProgramOutput(
        {"/usr/bin/curl", "-q", "-4fsS", "--connect-timeout", "3", "--max-time", "6", "--max-filesize", "4096",
         "--write-out", "\n%{http_code} %{local_ip} %{remote_ip}", "https://www.apple.com/library/test/success.html"},
        std::move(stop));
    const std::size_t last_line = text ? text->rfind('\n') : std::string::npos;
    if (last_line == std::string::npos || !std::string_view(*text).substr(0, last_line).contains(">Success<")) {
        return std::nullopt;
    }
    std::istringstream words(text->substr(last_line + 1));
    std::string status;
    TestPage page;
    words >> status >> page.own_address >> page.server_address;
    return status == "200" && !page.server_address.empty() ? std::optional(page) : std::nullopt;
}

#endif

}  // namespace

std::string DescribeNetwork(const NetworkFacts& facts) {
    const auto is_tunnel = [](const std::optional<std::string>& interface) {
        return interface && interface->starts_with("utun");
    };
    const bool tunnel = is_tunnel(facts.public_interface) || is_tunnel(facts.https_interface);
    std::string summary = std::format("Rover interface {} · {}\nApple HTTPS {} · IPv4 route {}{}", facts.wifi,
                                      facts.address(facts.wifi) ? "IPv4 assigned" : "join PRA_Station Wi-Fi",
                                      facts.https_source ? "passed" : "failed",
                                      facts.public_interface.value_or("unknown"), tunnel ? " · tunnel active" : "");
    if (!facts.services) {
        return summary + "\nCannot read macOS network services. USB unverified.";
    }
    const std::vector<Service> services = ParseServices(*facts.services);
    const auto phone = std::ranges::find(services, "iPhone USB", &Service::port);
    const auto wifi = std::ranges::find(services, facts.wifi, &Service::interface);
    if (phone == services.end()) {
        return summary +
               "\niPhone USB missing. Enable Personal Hotspot, connect a data cable and trust this Mac. Check System "
               "Settings → Network.";
    }
    if (!phone->enabled) {
        return summary + "\nActivate iPhone USB in System Settings → Network.";
    }
    if (wifi < phone) {
        summary += "\nNetwork → Set Service Order → move iPhone USB above Wi-Fi.";
    }
    const std::optional<std::string> address = facts.address(phone->interface);
    if (!address) {
        return std::format("{}\niPhone USB ({}) has no usable IPv4. Check Personal Hotspot and cable.", summary,
                           phone->interface);
    }
    const char* result = "USB internet unverified. Check other active connections.";
    if (tunnel) {
        result = "Cannot confirm the USB path through the tunnel.";
    } else if (facts.public_interface == phone->interface && facts.https_interface == phone->interface &&
               facts.https_source == address) {
        result = "HTTPS via iPhone USB verified.";
    } else if (facts.public_interface == facts.wifi) {
        result = "Public traffic prefers Wi-Fi. Check service order.";
    }
    return std::format("{}\niPhone USB ({}) · {}", summary, phone->interface, result);
}

std::string CheckNetwork([[maybe_unused]] std::stop_token stop) {
#if defined(__APPLE__)
    const std::optional<TestPage> page = LoadTestPage(std::move(stop));
    return DescribeNetwork({
        .wifi = FindWifiInterface().value_or("unavailable"),
        .services = system::ReadProgramOutput({"/usr/sbin/networksetup", "-listnetworkserviceorder"}),
        .public_interface = InterfaceTowards("1.1.1.1"),
        .https_interface = page ? InterfaceTowards(page->server_address) : std::nullopt,
        .https_source = page.transform([](const TestPage& loaded) { return loaded.own_address; }),
        .address = AddressOf,
    });
#else
    return "The iPhone USB network check requires macOS.";
#endif
}

}  // namespace xiaobots::powerray
