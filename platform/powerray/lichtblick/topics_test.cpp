#include "platform/powerray/lichtblick/topics.hpp"

#include <chrono>
#include <cstddef>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/camera/testing_video.hpp"
#include "platform/powerray/lichtblick/testing_viewer.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/little_endian.hpp"
#include "platform/powerray/rover/mavlink.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "platform/powerray/rover/testing_frames.hpp"
#include "robotics/system/data_file.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using mavlink::Id;
using nlohmann::json;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::UnorderedElementsAreArray;

constexpr runtime::UtcTime kStart = std::chrono::sys_days(2026y / 12 / 6) + 15h;

/// Reads a message with the description that comes with it.
testing::MessageReader ReaderOf(const TopicMessage& message) {
    const std::string_view description(reinterpret_cast<const char*>(message.schema->data), message.schema->data_len);
    return testing::MessageReader(message.schema->name, description);
}

json Fields(const TopicMessage& message) { return ReaderOf(message).Fields(message.data); }

std::vector<std::pair<std::string, json>> TakeAll(Topics& topics) {
    std::vector<std::pair<std::string, json>> all;
    for (const TopicMessage& message : topics.Take()) {
        all.emplace_back(message.topic, Fields(message));
    }
    return all;
}

TEST(TopicsTest, VideoCanBeDecodedFromItsFirstPictureOn) {
    Topics topics(kStart);
    topics.Add(testing::Picture(1s, false));
    topics.Add(testing::Picture(2s, true));
    topics.Add(testing::Picture(3s, false));
    topics.Add(VideoStream{.at = 4s, .what = VideoInterrupted{"out of reach"}});
    topics.Add(testing::Picture(5s, false));
    topics.Add(testing::Picture(6s, true));
    topics.SkipToKeyPicture();
    topics.Add(testing::Picture(7s, false));
    topics.Add(testing::Picture(8s, true));
    topics.Add(VideoStream{.at = 9s, .what = VideoUnit{.key = false, .bytes = {1, 2, 3}}});
    topics.Add(testing::Picture(10s, false));

    std::vector<std::pair<std::string, bool>> pictures;
    for (const TopicMessage& message : topics.Take()) {
        EXPECT_EQ(message.topic, "/camera");
        EXPECT_EQ(message.schema->name, "foxglove.CompressedVideo");
        const json fields = Fields(message);
        EXPECT_EQ(fields["format"], "h264");
        pictures.emplace_back(fields["timestamp"], message.key_picture);
    }
    EXPECT_THAT(pictures, ElementsAre(Pair("2026-12-06T15:00:02Z", true), Pair("2026-12-06T15:00:03Z", false),
                                      Pair("2026-12-06T15:00:06Z", true), Pair("2026-12-06T15:00:08Z", true)));
}

TEST(TopicsTest, PicturesThatArriveTogetherHaveDifferentTimes) {
    Topics topics(kStart);
    topics.Add(testing::Picture(0s, true));
    topics.Add(testing::Picture(0s, false));
    topics.Add(testing::Picture(0s, false));
    topics.Add(testing::Picture(40ms, false));
    std::vector<std::string> times;
    for (const TopicMessage& message : topics.Take()) {
        times.push_back(Fields(message)["timestamp"]);
        EXPECT_EQ(message.utc_ns, topics.UtcNanoseconds(times.size() < 4 ? Time(times.size() - 1) : 40ms));
    }
    EXPECT_THAT(times, ElementsAre("2026-12-06T15:00:00Z", "2026-12-06T15:00:00.000001Z", "2026-12-06T15:00:00.000002Z",
                                   "2026-12-06T15:00:00.040Z"));
}

TEST(TopicsTest, LichtblickLearnsThatThePicturesAreInOrder) {
    Topics topics(kStart);
    topics.Add(testing::Picture(1s, true));
    // The end of the header when it says that, as in picture_order_test.cpp.
    EXPECT_THAT(topics.Take().at(0).data, HasSubstr("\xc3\xb4\x10\x08\x54"));
}

Bytes Payload(const std::vector<float>& numbers, Bytes payload) {
    for (const float number : numbers) {
        AppendLittleEndian(payload, number);
    }
    return payload;
}

TEST(TopicsTest, TelemetryHasUnitsAndSaysWhatIsUnknown) {
    using testing::BoardFrame;
    constexpr float kNone = std::numeric_limits<float>::quiet_NaN();
    Bytes motor(40);
    motor[32] = 0xdc;  // 1500 rpm
    motor[33] = 0x05;
    motor[38] = 2;
    Bytes bytes = testing::Imu(5'000'000, 0.5F);
    bytes.append_range(BoardFrame(Id::Attitude, Payload({std::numbers::pi_v<float>, kNone, -0.5F, 0, 0, 0}, Bytes(4))));
    bytes.append_range(BoardFrame(Id::LocalPositionNed, Payload({1, 2, 3, 0.1F, 0.2F, 0.3F}, Bytes(4))));
    bytes.append_range(BoardFrame(Id::Altitude, Payload({0, 0, 0, 0, 101.5F, 0}, Bytes(8))));
    bytes.append_range(BoardFrame(Id::EscInfo, motor));
    bytes.append_range(testing::Sticks({100, -200, 1000, 0}));
    bytes.append_range(testing::Sticks({500, 0, 0, 0}, 0, 2, mavlink::kLaptop));

    TelemetryDecoder decoder;
    decoder.Connected(1);
    Topics topics(kStart);
    topics.Add(decoder.Decode(bytes, 1500ms));
    std::map<std::string, json> found;
    for (const TopicMessage& message : topics.Take()) {
        EXPECT_EQ(message.utc_ns, topics.UtcNanoseconds(1500ms));
        EXPECT_TRUE(found.emplace(message.topic, Fields(message)).second) << message.topic << " came twice";
    }
    ASSERT_EQ(found.size(), 6U);
    EXPECT_EQ(found["/rover/imu"]["source_time_us"], "5000000");
    EXPECT_EQ(found["/rover/imu"]["angular_velocity_rad_s"], (json{{"x", 0.0}, {"y", 0.0}, {"z", 0.5}}));
    EXPECT_EQ(found["/rover/imu"]["temperature_c"], 24.0);
    EXPECT_EQ(found["/rover/attitude"]["roll_deg"], 180.0);
    EXPECT_EQ(found["/rover/attitude"]["pitch_deg"], "NaN");
    EXPECT_NEAR(found["/rover/attitude"]["yaw_deg"].get<double>(), -28.65, 0.01);
    EXPECT_EQ(found["/rover/position"]["ned_position_m"], (json{{"x", 1.0}, {"y", 2.0}, {"z", 3.0}}));
    EXPECT_EQ(found["/rover/pressure"]["absolute_pressure_kpa_candidate"], 101.5);
    EXPECT_EQ(found["/rover/motor_2"]["rpm"], 1500);
    EXPECT_EQ(found["/sticks/echoed"],
              (json{{"forward_percent", 100.0}, {"right_percent", -20.0}, {"up_percent", 10.0}}));
}

TEST(TopicsTest, EventsAreALogWithLevels) {
    Topics topics(kStart);
    topics.Add(Event{250ms, UnlockIntent{.generation = 1}});
    topics.Add(Event{1s, MotorRequested{.generation = 1, .locked = false}});
    topics.Add(Event{1s, StickWritten{}});
    topics.Add(Event{1s, RecordingPath{.directory = "/Users/someone/Movies/PowerRay", .reason = "record_pressed"}});
    topics.Add(Event{2s, BoardStatus{.text = "NOT INTO WATER", .severity = 2}});
    topics.Add(Event{2s, BoardStatus{.text = "low battery", .severity = 4}});
    topics.Add(Event{2s, BoardStatus{.text = "hello", .severity = 6}});
    topics.Add(Event{3s, TelemetryConnectionError{.connection = 1, .generation = 1, .error = "timed out"}});
    topics.Add(Event{4s, RecordingStopped{.reason = "write_error", .requested_host_us = 4, .error = "disk full"}});

    std::vector<std::string> lines;
    for (const auto& [topic, log] : TakeAll(topics)) {
        EXPECT_EQ(topic, "/log");
        lines.push_back(log["level"].get<std::string>() + " " + log["name"].get<std::string>() + " | " +
                        log["message"].get<std::string>());
    }
    EXPECT_THAT(lines, ElementsAre("INFO unlock_intent | unlock_intent", "INFO motor_requested | locked: false",
                                   "ERROR board_status | severity: 2, text: NOT INTO WATER",
                                   "WARNING board_status | severity: 4, text: low battery",
                                   "INFO board_status | severity: 6, text: hello",
                                   "ERROR telemetry_connection_error | error: timed out",
                                   "ERROR recording_stopped | error: disk full, reason: write_error, "
                                   "requested_host_us: 4"));
}

TEST(TopicsTest, TheHelmComesWithEveryChangeAndOnceASecond) {
    Topics topics(kStart);
    HelmState helm{.motors = {.label = "Unlocked"}, .enabled = true, .strength_percent = 25};
    std::vector<std::pair<std::string, int>> times;
    for (helm.at = 0ms; helm.at < 2500ms; helm.at += 25ms) {
        helm.light.on = helm.at >= 300ms;
        if (helm.at == 100ms || helm.at == 200ms) {
            helm.sent = StickReport{.at = helm.at, .axes = {0, 250, -500, 0}};
        }
        topics.Add(helm);
        for (const TopicMessage& message : topics.Take()) {
            times.emplace_back(message.topic, std::chrono::duration_cast<std::chrono::milliseconds>(helm.at).count());
            if (message.topic == "/sticks/sent") {
                EXPECT_EQ(Fields(message),
                          (json{{"forward_percent", -50.0}, {"right_percent", 25.0}, {"up_percent", 0.0}}));
            } else {
                EXPECT_EQ(Fields(message), (json{{"motors", "Unlocked"},
                                                 {"pilot_enabled", true},
                                                 {"policy_enabled", false},
                                                 {"stick_strength_percent", 25},
                                                 {"light_on", helm.light.on}}));
            }
        }
    }
    EXPECT_THAT(times, ElementsAre(Pair("/helm", 0), Pair("/sticks/sent", 100), Pair("/sticks/sent", 200),
                                   Pair("/helm", 300), Pair("/helm", 1300), Pair("/helm", 2300)));
}

TEST(TopicsTest, AnUnknownHeadingLeavesAGap) {
    Topics topics(kStart);
    topics.Add(HeadingEstimate{.at = 1s, .calibrated = true, .valid = true, .yaw_deg = 12.5F, .rate_deg_s = -3.0F});
    topics.Add(HeadingEstimate{.at = 2s, .calibrated = true, .valid = false, .yaw_deg = 12.5F, .rate_deg_s = -3.0F});
    topics.Add(MotionProposal{.at = 3s,
                              .engagement = 1,
                              .ready = true,
                              .motion = {.right = -150},
                              .error_deg = {},
                              .source = "heading_hold",
                              .status = "Acquiring"});
    EXPECT_THAT(
        TakeAll(topics),
        ElementsAre(Pair("/heading", json{{"yaw_deg", 12.5}, {"rate_deg_s", -3.0}}),
                    Pair("/heading", json{{"yaw_deg", "NaN"}, {"rate_deg_s", "NaN"}}),
                    Pair("/policy",
                         json{{"name", "heading_hold"},
                              {"status", "Acquiring"},
                              {"ready", true},
                              {"engaged", true},
                              {"sticks", json{{"forward_percent", 0.0}, {"right_percent", -15.0}, {"up_percent", 0.0}}},
                              {"error_deg", "NaN"}})));
    EXPECT_THAT(topics.Take(), IsEmpty());
}

TEST(TopicsTest, TheLayoutForLichtblickOnlyShowsWhatExists) {
    using testing::BoardFrame;
    Bytes bytes = testing::Imu(1, 0);
    bytes.append_range(BoardFrame(Id::Attitude, Bytes(28)));
    bytes.append_range(BoardFrame(Id::Altitude, Bytes(32)));
    for (std::uint8_t motor = 0; motor < 3; ++motor) {
        Bytes info(40);
        info[38] = motor;
        bytes.append_range(BoardFrame(Id::EscInfo, info));
    }
    bytes.append_range(testing::Sticks({}));
    TelemetryDecoder decoder;
    decoder.Connected(1);
    Topics topics(kStart);
    topics.Add(decoder.Decode(bytes, 1s));
    topics.Add(testing::Picture(1s, true));
    topics.Add(Event{1s, UnlockIntent{}});
    topics.Add(HelmState{.sent = StickReport{}});
    topics.Add(HeadingEstimate{});
    topics.Add(MotionProposal{});
    std::map<std::string, testing::MessageReader> readers;
    for (const TopicMessage& message : topics.Take()) {
        readers.emplace(message.topic, ReaderOf(message));
    }

    std::ifstream file(system::DataFile("platform/powerray/lichtblick/powerray.json"));
    const json layout = json::parse(file);
    std::vector<std::string> panels;
    for (const auto& [name, panel] : layout["configById"].items()) {
        panels.push_back(name);
        for (const json& line : panel.value("paths", json::array())) {
            const std::string path = line["value"];
            const std::size_t dot = path.find('.');
            const auto reader = readers.find(path.substr(0, dot));
            EXPECT_TRUE(reader != readers.end() && reader->second.HasField(path.substr(dot + 1))) << path;
        }
    }
    EXPECT_TRUE(readers.contains(layout["configById"]["Image!camera"]["imageMode"]["imageTopic"]));
    EXPECT_TRUE(readers.contains(layout["configById"]["RosOut!log"]["topicToRender"]));

    // Every panel has its place.
    std::vector<std::string> placed;
    for (const auto& [where, name] : layout.flatten().items()) {
        if (where.ends_with("/first") || where.ends_with("/second")) {
            placed.push_back(name);
        }
    }
    EXPECT_THAT(placed, UnorderedElementsAreArray(panels));
}

}  // namespace
}  // namespace xiaobots::powerray
