#include "platform/powerray/recording/session.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/recording/testing_rows.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using system::testing::ReadFile;
using testing::ReadManifest;
using testing::ReadRows;
using namespace std::chrono_literals;

VideoUnit Unit(std::string_view text, bool key) { return {.key = key, .bytes = Bytes(text.begin(), text.end())}; }

Session::Description Dive() {
    return {.start = 10us,
            .start_utc = runtime::UtcTime(1'700'000'000'123'456us),
            .notes = {.site = " reef A ", .group = "", .notes = ""},
            .camera = {.simulated = false, .address = "rtsp://camera", .transport = "udp", .interface = "en0"},
            .rover = {.simulated = false, .address = "192.168.1.12:20002", .transport = "tcp", .interface = "en0"},
            .dag = {{"nodes", {{"helm", {}}}}},
            .events_before_start = 256};
}

void AddImu(Session& session, Time at, std::uint64_t connection = 1) {
    const std::vector<TelemetrySample> samples = {{.type = "HIGHRES_IMU", .row = {{"type", "HIGHRES_IMU"}}}};
    session.AddTelemetry(at, connection, Bytes{1, 2, 3}, samples);
}

TEST(SessionTest, KeepsRecordingWithoutTheCameraAndGoesOnInANewFile) {
    Session session(system::testing::NewFolder(), Dive());
    session.AddVideo(9us, Unit("early", true));
    session.AddVideo(10us, Unit("not decodable", false));
    session.InterruptVideo(15us, "still connecting");
    session.AddVideo(20us, Unit("key1", true));
    session.AddVideo(22us, Unit("tail", false));
    session.InterruptVideo(40us, "camera disconnected");
    session.InterruptVideo(41us, "still disconnected");
    AddImu(session, 45us);
    session.AddEvent({46us, PilotReleased{}});
    session.AddVideo(50us, Unit("not decodable", false));
    EXPECT_FALSE(std::filesystem::exists(session.folder() / "forward-002.ts"));
    session.AddVideo(55us, Unit("key2", true));
    session.AddVideo(59us, Unit("end", false));
    const RecorderState::Saved result = session.Finish(60us);
    EXPECT_EQ(result.duration, 50us);
    EXPECT_EQ(result.problems, std::vector<std::string>{"The video stopped once"});

    const std::filesystem::path& folder = session.folder();
    EXPECT_EQ(ReadFile(folder / "forward.ts"), "key1tail");
    EXPECT_EQ(ReadFile(folder / "forward-002.ts"), "key2end");
    EXPECT_EQ(ReadFile(folder / "telemetry.bin"), "\1\2\3");
    const json manifest = ReadManifest(folder);
    EXPECT_EQ(manifest["status"], "partial");
    EXPECT_EQ(manifest["video_bytes"], 15);
    EXPECT_EQ(manifest["wire_bytes"], 3);
    EXPECT_EQ(manifest["message_counts"], (json{{"HIGHRES_IMU", 1}}));
    EXPECT_EQ(manifest["video_segments"], json::parse(R"([
        {"file": "forward.ts", "start_host_us": 20, "end_host_us": 22, "bytes": 8},
        {"file": "forward-002.ts", "start_host_us": 55, "end_host_us": 59, "bytes": 7}
    ])"));
    EXPECT_EQ(manifest["video_interruptions"], json::parse(R"([
        {"level": "warning", "reason": "camera disconnected", "after_file": "forward.ts",
         "last_frame_host_us": 22, "detected_host_us": 40, "resumed_host_us": 55}
    ])"));
    const std::vector<json> pictures = ReadRows(folder / "video-chunks.jsonl");
    ASSERT_EQ(pictures.size(), 4u);
    EXPECT_EQ(pictures[2], json::parse(R"({"file": "forward-002.ts", "host_us": 55, "offset": 0, "length": 4,
                                           "pts_90khz": null, "keyframe": true})"));
    EXPECT_EQ(ReadRows(folder / "control-events.jsonl").size(), 1u);
}

TEST(SessionTest, SaysWhatWasRecordedAndWhere) {
    Session session(system::testing::NewFolder(), Dive());
    EXPECT_EQ(session.Finish(20us).problems,
              (std::vector<std::string>{"There is no video", "There is no motion data"}));
    const json manifest = ReadManifest(session.folder());
    EXPECT_EQ(manifest["schema"], "xiaobots.powerray.monitor.v1");
    EXPECT_EQ(manifest["mode"], "live");
    EXPECT_EQ(manifest["start_unix_us"], 1'700'000'000'123'456);
    EXPECT_EQ(manifest["start_host_us"], 10);
    EXPECT_EQ(manifest["end_host_us"], 20);
    EXPECT_EQ(manifest["camera"], "rtsp://camera");
    EXPECT_EQ(manifest["telemetry_endpoint"], "192.168.1.12:20002");
    EXPECT_EQ(manifest["dag"], Dive().dag);
    EXPECT_EQ(manifest["message_counts"], json::object());
    const json& collection = manifest["collection"];
    EXPECT_EQ(collection["capture_id"], "2023-11-14_22-13-20.123456Z");
    EXPECT_EQ(collection["dive_group"], "2023-11-14_22-13-20.123456Z");
    EXPECT_EQ(collection["site"], "reef A");
    EXPECT_EQ(collection["history_us"], 2'000'000);
    EXPECT_EQ(collection["candidate_windows"], 0);
}

TEST(SessionTest, TwoRecordingsInTheSameMomentGetTheirOwnFolders) {
    const std::filesystem::path root = system::testing::NewFolder() / "not" / "there yet";
    const Session first(root, Dive());
    const Session second(root, Dive());
    EXPECT_EQ(first.folder().filename(), "2023-11-14_22-13-20.123456Z");
    EXPECT_EQ(second.folder().filename(), "2023-11-14_22-13-20.123456Z-1");
    // The app could have died here: nobody may take this for a finished dive.
    EXPECT_EQ(ReadManifest(first.folder())["status"], "recording");
}

TEST(SessionTest, OnlyALossOfItsOwnConnectionMakesADivePartial) {
    for (const bool lost : {false, true}) {
        Session session(system::testing::NewFolder(), Dive());
        session.AddVideo(15us, Unit("key", true));
        AddImu(session, 20us, 2);
        session.AddEvent({9us, TelemetryConnectionError{.connection = 2}});
        session.AddEvent({25us, TelemetryConnectionError{.connection = 1}});
        if (lost) {
            session.AddEvent({30us, TelemetryConnectionError{.connection = 2}});
        }
        session.Finish(35us);
        const json manifest = ReadManifest(session.folder());
        EXPECT_EQ(manifest["telemetry_reconnects"], 0);
        EXPECT_EQ(manifest["telemetry_disconnects"], lost ? 1 : 0);
        EXPECT_EQ(manifest["status"], lost ? "partial" : "complete");
    }
}

TEST(SessionTest, LostEventsAndErrorsMakeADivePartial) {
    for (const bool event : {false, true}) {
        Session session(system::testing::NewFolder(), Dive());
        session.AddVideo(15us, Unit("key", true));
        AddImu(session, 20us);
        if (event) {
            session.AddEvent({9us, ControlLogOverflow{4}});
        } else {
            session.AddError("disk was too slow");
        }
        EXPECT_EQ(session.Finish(35us).problems,
                  std::vector<std::string>{event ? "4 log entries were lost" : "disk was too slow"});
        const json manifest = ReadManifest(session.folder());
        EXPECT_EQ(manifest["status"], "partial");
        EXPECT_EQ(manifest["control_events_dropped"], event ? 4 : 0);
        EXPECT_EQ(manifest["errors"], event ? json::array() : json({"disk was too slow"}));
    }
}

TEST(SessionTest, SurvivesTextThatIsNotValid) {
    Session session(system::testing::NewFolder(), Dive());
    session.AddEvent({11us, BoardStatus{.text = "BAD \xff TEXT"}});
    session.Finish(20us);
    EXPECT_EQ(ReadRows(session.folder() / "control-events.jsonl").at(0)["text"], "BAD \uFFFD TEXT");
}

TEST(SessionTest, ReachesTheDiskAtLeastEverySecond) {
    Session session(system::testing::NewFolder(), Dive());
    AddImu(session, 100ms);
    EXPECT_EQ(ReadFile(session.folder() / "telemetry.bin"), "");
    AddImu(session, 1100ms);
    EXPECT_EQ(ReadFile(session.folder() / "telemetry.bin").size(), 6u);
}

}  // namespace
}  // namespace xiaobots::powerray
