#include "platform/powerray/net/network_check.hpp"

#include <optional>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "platform/powerray/net/wifi.hpp"

namespace xiaobots::powerray {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

const std::string kLan = "(1) USB adapter\n(Hardware Port: USB 10/100/1000 LAN, Device: en7)\n";
const std::string kWifi = "(2) Station\n(Hardware Port: Wi-Fi, Device: en0)\n";
const std::string kPhone = "(3) Renamed\n(Hardware Port: iPhone USB, Device: en8)\n";
const std::string kPhoneAddress = "172.20.10.2";

TEST(NetworkCheckTest, ConfirmsTheUsbConnectionOnlyWhenEverythingAgrees) {
    struct Case {
        std::string public_interface;
        std::string https_interface;
        std::optional<std::string> source;
        bool verified;
    };
    for (const Case& c : {Case{"en8", "en8", kPhoneAddress, true}, Case{"en8", "en8", std::nullopt, false},
                          Case{"en8", "en8", "127.0.0.1", false}, Case{"utun5", "en8", kPhoneAddress, false},
                          Case{"en8", "utun5", kPhoneAddress, false}, Case{"en0", "en8", kPhoneAddress, false}}) {
        const std::string text = DescribeNetwork({.wifi = "en0",
                                                  .services = kPhone + kWifi,
                                                  .public_interface = c.public_interface,
                                                  .https_interface = c.https_interface,
                                                  .https_source = c.source,
                                                  .address = [](const std::string&) { return kPhoneAddress; }});
        EXPECT_EQ(text.contains("USB verified."), c.verified) << text;
        EXPECT_THAT(text, Not(HasSubstr("move iPhone")));
    }
}

TEST(NetworkCheckTest, FindsAMissingDisabledOrLessPreferredPhone) {
    const auto describe = [](const std::optional<std::string>& services) {
        return DescribeNetwork({.wifi = "en0",
                                .services = services,
                                .public_interface = "en7",
                                .https_interface = std::nullopt,
                                .https_source = std::nullopt,
                                .address = [](const std::string&) { return std::nullopt; }});
    };
    EXPECT_THAT(describe(kLan + kWifi), HasSubstr("USB missing"));
    const std::string wrong_order = describe(kWifi + kPhone);
    EXPECT_THAT(wrong_order, HasSubstr("above Wi-Fi"));
    EXPECT_THAT(wrong_order, HasSubstr("no usable IPv4"));
    EXPECT_THAT(wrong_order, HasSubstr("join PRA_Station Wi-Fi"));
    EXPECT_THAT(describe("(*) Renamed\n(Hardware Port: iPhone USB, Device: en8)\n"), HasSubstr("Activate iPhone"));
    EXPECT_THAT(describe(std::nullopt), HasSubstr("Cannot read macOS network services"));
}

TEST(WifiTest, FindsTheAdapterByItsHardware) {
    const std::string ports = "\nHardware Port: Ethernet Adapter (en4)\nDevice: en4\nEthernet Address: aa\n"
                              "\nHardware Port: Wi-Fi\nDevice: en1\nEthernet Address: bb\n"
                              "\nHardware Port: Thunderbolt Bridge\nDevice: bridge0\n";
    EXPECT_EQ(WifiFromHardwarePorts(ports), "en1");
    EXPECT_EQ(WifiFromHardwarePorts("Hardware Port: Ethernet\nDevice: en4\n"), std::nullopt);
    EXPECT_EQ(ResolveInterface("en9"), "en9");
    EXPECT_EQ(ResolveInterface(""), "");
}

}  // namespace
}  // namespace xiaobots::powerray
