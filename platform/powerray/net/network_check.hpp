#pragma once

#include <functional>
#include <optional>
#include <stop_token>
#include <string>

namespace xiaobots::powerray {

/// Checks that the Mac can talk to the rover by Wi-Fi and to the internet through an iPhone
/// on USB at the same time. It only looks: no setting is changed and the rover gets no
/// extra connection. It takes a few seconds, so never call it from a lane.
std::string CheckNetwork(std::stop_token stop = {});

/// What the check found out, separate from the text about it so that it can be tested.
struct NetworkFacts {
    std::string wifi;                             // the Wi-Fi adapter
    std::optional<std::string> services;          // networksetup -listnetworkserviceorder
    std::optional<std::string> public_interface;  // where internet traffic goes
    std::optional<std::string> https_interface;   // where the test page's address leads
    std::optional<std::string> https_source;      // our own address in the test connection
    std::function<std::optional<std::string>(const std::string& interface)> address;
};
std::string DescribeNetwork(const NetworkFacts& facts);

}  // namespace xiaobots::powerray
