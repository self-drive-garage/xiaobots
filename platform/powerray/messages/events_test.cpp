#include "platform/powerray/messages/events.hpp"

#include "gtest/gtest.h"

namespace xiaobots::powerray {
namespace {

TEST(EventsTest, RowsKeepTheNamesOfTheRecordingFormat) {
    const Event motor{Time(20), MotorRequested{.generation = 3, .locked = true}};
    EXPECT_EQ(ToJson(motor),
              (nlohmann::json{{"event", "motor_requested"}, {"generation", 3}, {"host_us", 20}, {"locked", true}}));

    const Event stick{Time(30), StickWritten{.generation = 1,
                                             .pilot_session = 2,
                                             .motion_enabled = true,
                                             .sequence = 9,
                                             .command_source = "pilot",
                                             .wire_axes = {.x = 1, .y = -2, .z = 3},
                                             .frame = {254, 11}}};
    EXPECT_EQ(ToJson(stick), nlohmann::json::parse(R"({
        "event": "stick_written", "host_us": 30, "generation": 1, "pilot_session": 2, "motion_enabled": true,
        "sequence": 9, "heading_hold_enabled": false, "heading_limit_percent": null, "heading_error_deg": null,
        "command_source": "pilot", "wire_axes": {"x": 1, "y": -2, "z": 3, "r": 0}, "frame": [254, 11]
    })"));
}

TEST(EventsTest, MissingValuesAreWrittenAsNull) {
    const Event stopped{Time(5), RecordingStopped{.reason = "manual", .requested_host_us = 4}};
    EXPECT_TRUE(ToJson(stopped)["error"].is_null());
    EXPECT_EQ(Name(stopped), "recording_stopped");
}

}  // namespace
}  // namespace xiaobots::powerray
