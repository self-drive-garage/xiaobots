#include "platform/powerray/recording/recorder.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/recording/testing_rows.hpp"
#include "platform/powerray/rover/telemetry_decoder.hpp"
#include "platform/powerray/rover/testing_frames.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using system::testing::ReadFile;
using testing::Column;
using testing::ReadManifest;
using testing::ReadRows;
using namespace std::chrono_literals;

class RecorderTest : public ::testing::Test {
protected:
    RecorderTest() {
        decoder.Connected(1);
        camera_info.Publish({.simulated = false, .address = "rtsp://camera", .transport = "udp", .interface = "en0"});
        rover_info.Publish({.simulated = false, .address = "rover", .transport = "tcp", .interface = "en0"});
        bench.Start();
        Wait(1s);
    }

    void Wait(Time duration) { bench.RunFor(duration); }
    Time Now() { return bench.clock().Now(); }

    void Log(decltype(Event::what) what) {
        events.Publish({Now(), std::move(what)});
        bench.Step();
    }
    void Command(decltype(RecorderCommand::what) what) {
        commands.Publish({Now(), std::move(what)});
        bench.Step();
    }
    void AddVideo() {
        video.Publish({Now(), VideoUnit{.key = true, .bytes = {1, 2, 3}}});
        bench.Step();
    }
    /// The same order as in the telemetry component: first the events, then the bytes.
    void FromRover(const Bytes& bytes) {
        TelemetryRecord record = decoder.Decode(bytes, Now());
        for (const TelemetrySample& sample : record.samples) {
            if (sample.motors_locked) {
                events.Publish({Now(), BoardMotorStatus{.generation = 1, .locked = *sample.motors_locked}});
            }
        }
        records.Publish(std::move(record));
        bench.Step();
    }

    const RecorderState& State() {
        while (const auto state = states.Pop()) {
            last_state = *state;
        }
        return last_state;
    }
    /// What the recorder has told the rest of the app since the last call.
    std::vector<std::string> TakeAnnounced() {
        std::vector<std::string> names;
        while (const auto event = new_events.Pop()) {
            names.emplace_back(Name(*event));
        }
        return names;
    }
    std::size_t RecordingCount() {
        return static_cast<std::size_t>(std::distance(std::filesystem::directory_iterator(folder), {}));
    }

    const std::filesystem::path folder = system::testing::NewFolder();
    runtime::testing::Bench<Recorder> bench{{{"folder", folder.string()}}};
    runtime::Output<Event>& events = bench.Sender<Event>("events");
    runtime::Output<TelemetryRecord>& records = bench.Sender<TelemetryRecord>("records");
    runtime::Output<VideoStream>& video = bench.Sender<VideoStream>("video");
    runtime::Output<RecorderCommand>& commands = bench.Sender<RecorderCommand>("commands");
    runtime::Output<SourceInfo>& camera_info = bench.Sender<SourceInfo>("camera_info");
    runtime::Output<SourceInfo>& rover_info = bench.Sender<SourceInfo>("rover_info");
    runtime::Queue<RecorderState>& states = bench.Receiver<RecorderState>("state");
    runtime::Queue<Event>& new_events = bench.Receiver<Event>("events");

    TelemetryDecoder decoder;
    RecorderState last_state;
};

TEST_F(RecorderTest, RecordsFromTheUnlockButtonToTheLock) {
    EXPECT_EQ(State().folder, folder);
    EXPECT_FALSE(State().active);

    const Time pressed = Now();
    Log(UnlockIntent{.generation = 1});
    ASSERT_TRUE(State().active);
    EXPECT_EQ(State().active->start, pressed);
    EXPECT_EQ(std::get<RecordingPath>(new_events.Pop()->what).directory, State().active->directory);
    EXPECT_EQ(TakeAnnounced(), std::vector<std::string>{"recording_started"});

    Wait(100ms);
    Log(MotorRequested{.generation = 1, .locked = false});
    AddVideo();
    FromRover(testing::StatusText("ARM BOOT"));
    FromRover(testing::Imu(100'000));
    Wait(1s);
    EXPECT_EQ(State().active->video_bytes, 3u);
    EXPECT_EQ(State().active->imu_messages, 1u);

    Log(MotorRequested{.generation = 1, .locked = true});
    ASSERT_FALSE(State().active);
    ASSERT_TRUE(State().last);
    EXPECT_TRUE(State().last->detail.starts_with("complete")) << State().last->detail;
    // The rover confirms late. That is not a new dive.
    FromRover(testing::StatusText("ARM BOOT"));
    FromRover(testing::StatusText("MANUAL CONTROL LOST"));
    EXPECT_EQ(RecordingCount(), 1u);

    const std::vector<json> rows = ReadRows(State().last->directory / "control-events.jsonl");
    EXPECT_EQ(Column<std::string>(rows, "event"),
              (std::vector<std::string>{"unlock_intent", "recording_path", "recording_started", "motor_requested",
                                        "board_motor_status", "motor_requested", "recording_stopped"}));
    EXPECT_EQ(rows.back()["reason"], "lock_pressed");
    EXPECT_EQ(TakeAnnounced(), std::vector<std::string>{"recording_stopped"});
}

TEST_F(RecorderTest, AnUnlockWithTheHandsetStartsARecordingWithAllOfItsBytes) {
    const Bytes lost = testing::StatusText("MANUAL CONTROL LOST");
    const Bytes arm = testing::StatusText("ARM BOOT");
    const auto part = [&](std::size_t from, std::size_t to) {
        return Bytes(arm.begin() + static_cast<std::ptrdiff_t>(from), arm.begin() + static_cast<std::ptrdiff_t>(to));
    };
    Bytes first_read = lost;
    first_read.append_range(part(0, 4));

    std::vector<std::uint64_t> times;
    const auto read = [&](const Bytes& bytes) {
        times.push_back(static_cast<std::uint64_t>(Now().count()));
        FromRover(bytes);
        EXPECT_EQ(State().active.has_value(), times.size() == 3);
        Wait(20ms);
    };
    read(first_read);
    read(part(4, 17));
    read(part(17, arm.size()));

    Command(StopRecording{});
    const std::filesystem::path dive = State().last->directory;
    EXPECT_EQ(ReadFile(dive / "telemetry.bin"), std::string(arm.begin(), arm.end()));
    const std::vector<json> chunks = ReadRows(dive / "telemetry-chunks.jsonl");
    EXPECT_EQ(Column<std::uint64_t>(chunks, "host_us"), times);
    EXPECT_EQ(Column<std::size_t>(chunks, "length"), (std::vector<std::size_t>{4, 13, arm.size() - 17}));
    const std::vector<json> samples = ReadRows(dive / "telemetry-samples.jsonl");
    ASSERT_EQ(samples.size(), 1u);
    EXPECT_EQ(samples[0]["text"], "ARM BOOT");
    EXPECT_EQ(ReadManifest(dive)["start_host_us"], times.back());
}

TEST_F(RecorderTest, AStopIsFinalUntilTheNextUnlock) {
    FromRover(testing::StatusText("ARM BOOT"));
    ASSERT_TRUE(State().active);
    Wait(1s);
    Command(StopRecording{});
    Wait(1s);
    FromRover(testing::StatusText("ARM BOOT"));  // The rover repeats itself.
    EXPECT_FALSE(State().active);

    Log(MotorRequested{.generation = 1, .locked = false});
    EXPECT_FALSE(State().active);  // A policy or a script asked. Wait for the rover's answer.
    Wait(100ms);
    FromRover(testing::StatusText("ARM BOOT"));
    EXPECT_TRUE(State().active);
}

TEST_F(RecorderTest, ALateStopDoesNotEndTheNextDive) {
    Command(StartRecording{});
    const Time old = Now();
    Wait(100ms);
    Command(StopRecording{});
    Wait(100ms);
    Command(StartRecording{});
    const std::filesystem::path next = State().active->directory;
    events.Publish({old, MotorRequested{.generation = 1, .locked = true}});
    bench.Step();
    ASSERT_TRUE(State().active);
    EXPECT_EQ(State().active->directory, next);
}

TEST_F(RecorderTest, ALockThatWasRefusedStillEndsTheDive) {
    Command(StartRecording{});
    Wait(100ms);
    Log(MotorRequestRejected{.locked = true});
    EXPECT_FALSE(State().active);
}

TEST_F(RecorderTest, KeepsTheLast256EventsFromBeforeTheDiveOnce) {
    for (int i = 0; i <= 256; ++i) {
        Wait(1ms);
        Log(StickStrengthSet{i});
    }
    Command(StartRecording{});
    Command(StopRecording{});
    std::vector<json> rows = ReadRows(State().last->directory / "control-events.jsonl");
    // The start itself takes one place.
    ASSERT_EQ(rows.size(), 256u + 3u);
    EXPECT_EQ(rows[0]["percent"], 1);
    EXPECT_EQ(rows[255]["percent"], 256);

    Log(StickStrengthSet{25});
    Command(StartRecording{});
    Command(StopRecording{});
    rows = ReadRows(State().last->directory / "control-events.jsonl");
    EXPECT_EQ(rows[0]["percent"], 25);
}

TEST_F(RecorderTest, SaysHowManyEventsWereLost) {
    Command(StartRecording{});
    Wait(1ms);
    for (int i = 0; i < 4096 + 3; ++i) {
        events.Publish({Now(), StickStrengthSet{i}});
    }
    bench.Step();
    Command(StopRecording{});
    const std::vector<json> rows = ReadRows(State().last->directory / "control-events.jsonl");
    const json& overflow = rows.at(2);
    EXPECT_EQ(overflow["event"], "control_log_overflow");
    EXPECT_EQ(overflow["dropped"], 3);
    EXPECT_EQ(rows.at(3)["percent"], 3);
    EXPECT_EQ(ReadManifest(State().last->directory)["control_events_dropped"], 3);
}

TEST_F(RecorderTest, MarksOnlyTheDiveOnTheScreen) {
    Command(StartRecording{});
    const Time start = State().active->start;
    Wait(1s);
    TakeAnnounced();
    Command(AddMark{.dive_start = start, .kind = "sync"});
    Command(AddMark{.dive_start = start - 1us, .kind = "issue"});
    EXPECT_EQ(State().active->coverage.marks, 1u);
    EXPECT_EQ(State().active->coverage.syncs, 1u);
    EXPECT_EQ(TakeAnnounced(), std::vector<std::string>{"collection_mark"});
}

TEST_F(RecorderTest, UsesTheChosenFolderAndNotes) {
    const std::filesystem::path other = folder / "other";
    Command(SetRecordingFolder{other});
    Command(SetDiveNotes{{.site = "reef", .group = "morning", .notes = ""}});
    EXPECT_EQ(State().notes.site, "reef");
    Command(StartRecording{});
    EXPECT_EQ(State().active->directory.parent_path(), other);
    EXPECT_EQ(ReadManifest(State().active->directory)["collection"]["dive_group"], "morning");
}

TEST_F(RecorderTest, LabelsADiveAsSimulatedIfAnySourceIs) {
    camera_info.Publish({.simulated = true, .address = "test pattern", .transport = "generated", .interface = {}});
    Command(StartRecording{});
    EXPECT_EQ(ReadManifest(State().active->directory)["mode"], "simulation");
}

TEST_F(RecorderTest, ReportsAFolderItCannotUseAndTriesAgainLater) {
    Command(SetRecordingFolder{"dives"});
    Log(UnlockIntent{.generation = 1});
    EXPECT_FALSE(State().active);
    EXPECT_EQ(State().error, "Could not start recording · Choose an absolute recording folder");
    Command(SetRecordingFolder{folder});
    Command(StartRecording{});
    EXPECT_TRUE(State().active);
    EXPECT_EQ(State().error, "");
}

TEST_F(RecorderTest, EndsTheDiveWhenTheDiskFails) {
    Command(StartRecording{});
    std::filesystem::remove_all(State().active->directory);
    AddVideo();
    EXPECT_FALSE(State().active);
    EXPECT_TRUE(State().last->detail.starts_with("Save failed")) << State().last->detail;
    EXPECT_TRUE(State().last->needs_review);
}

TEST_F(RecorderTest, SavesWhatIsStillWaitingWhenTheAppCloses) {
    Command(StartRecording{});
    Wait(100ms);
    video.Publish({Now(), VideoUnit{.key = true, .bytes = {1, 2, 3}}});
    events.Publish({Now(), PilotReleased{}});
    bench.component().Stop(Now());
    const std::filesystem::path dive = State().last->directory;
    EXPECT_EQ(ReadManifest(dive)["video_bytes"], 3);
    const std::vector<json> rows = ReadRows(dive / "control-events.jsonl");
    EXPECT_EQ(rows.at(rows.size() - 2)["event"], "pilot_released");
    EXPECT_EQ(rows.back()["reason"], "app_closed");
}

}  // namespace
}  // namespace xiaobots::powerray
