#include "platform/powerray/messages/events.hpp"

#include <cstddef>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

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

/// Every kind of event, with its default values.
template <std::size_t... kIndex>
std::vector<Event> OneOfEach(std::index_sequence<kIndex...>) {
    using What = decltype(Event::what);
    return {Event{.at = Time(kIndex), .what = std::variant_alternative_t<kIndex, What>{}}...};
}

TEST(EventsTest, EveryRowCanBeReadBack) {
    std::vector<Event> events = OneOfEach(std::make_index_sequence<std::variant_size_v<decltype(Event::what)>>());
    events.push_back({Time(1), StickWritten{.generation = 1,
                                            .pilot_session = 2,
                                            .motion_enabled = true,
                                            .sequence = 9,
                                            .heading_hold_enabled = true,
                                            .heading_limit_percent = 50,
                                            .heading_error_deg = -1.5F,
                                            .command_source = "heading_hold",
                                            .wire_axes = {.x = 1, .y = -2, .z = 3},
                                            .frame = {254, 11}}});
    events.push_back({Time(2), RecordingStopped{.reason = "write_error", .requested_host_us = 4, .error = "full"}});
    events.push_back({Time(3), BoardStatus{.connection = 1, .generation = 2, .text = "OUT OF WATER", .severity = 2}});
    for (const Event& event : events) {
        const nlohmann::json row = ToJson(event);
        const std::optional<Event> read = EventFromJson(row);
        ASSERT_TRUE(read) << row;
        EXPECT_EQ(read->what.index(), event.what.index()) << row;
        EXPECT_EQ(ToJson(*read), row);
    }
}

TEST(EventsTest, RowsFromOtherVersionsAreNoProblem) {
    EXPECT_FALSE(EventFromJson({{"event", "dance"}, {"host_us", 1}}));
    const auto event = EventFromJson({{"event", "motor_written"}, {"host_us", 1}, {"locked", true}, {"new", 1}});
    ASSERT_TRUE(event);
    EXPECT_TRUE(std::get<MotorWritten>(event->what).locked);
    EXPECT_EQ(std::get<MotorWritten>(event->what).generation, 0U);

    // Before version 1.2.0, only keys could steer.
    const auto keys = EventFromJson({{"event", "pilot_input"}, {"host_us", 1}, {"forward", 1}, {"up", -1}});
    ASSERT_TRUE(keys);
    EXPECT_EQ(std::get<PilotInputChanged>(keys->what).forward, 1.0);
    EXPECT_EQ(std::get<PilotInputChanged>(keys->what).up, -1.0);
}

}  // namespace
}  // namespace xiaobots::powerray
