#include "robotics/runtime/settings.hpp"

#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace xiaobots::runtime {
namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

TEST(SettingsTest, ReadsValuesAndDefaults) {
    Settings settings("rover", {{"port", 20002}, {"name", "test"}});
    EXPECT_EQ(settings.Get<int>("port", 1), 20002);
    EXPECT_EQ(settings.Require<std::string>("name"), "test");
    EXPECT_EQ(settings.Get<double>("speed", 0.5), 0.5);
    EXPECT_NO_THROW(settings.RejectUnknown());
}

TEST(SettingsTest, ErrorsNameTheNodeAndTheSetting) {
    Settings settings("rover", {{"port", "not a number"}, {"prot", 1}});
    EXPECT_THAT([&] { settings.Get<int>("port", 1); },
                ThrowsMessage<std::invalid_argument>(HasSubstr("node 'rover', setting 'port'")));
    EXPECT_THAT([&] { settings.Require<int>("host"); },
                ThrowsMessage<std::invalid_argument>("node 'rover' needs the setting 'host'"));
    EXPECT_THAT([&] { settings.RejectUnknown(); },
                ThrowsMessage<std::invalid_argument>("node 'rover' has an unknown setting 'prot'"));
    EXPECT_THROW(Settings("rover", nlohmann::json::array()), std::invalid_argument);
}

}  // namespace
}  // namespace xiaobots::runtime
