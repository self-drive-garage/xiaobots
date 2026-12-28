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
            if (sample.motors_unlocked) {
                events.Publish({Now(), BoardMotorStatus{.generation = 1, .locked = !*sample.motors_unlocked}});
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

TEST_F(RecorderTest, RecordsWhileTheMotorsAreUnlocked) {
    EXPECT_EQ(State().folder, folder);
    EXPECT_GT(State().free_bytes.value(), 0u);
    FromRover(testing::PvStatus(false));
    Log(UnlockIntent{.generation = 1});
    Log(MotorRequested{.generation = 1, .locked = false});
    EXPECT_FALSE(State().active) << "the rover may still refuse";

    Wait(100ms);
    const Time unlocked = Now();
    FromRover(testing::PvStatus(true));
    ASSERT_TRUE(State().active);
    EXPECT_EQ(State().active->start, unlocked);
    EXPECT_EQ(std::get<RecordingPath>(new_events.Pop()->what).directory, State().active->directory);
    EXPECT_EQ(TakeAnnounced(), std::vector<std::string>{"recording_started"});
    AddVideo();
    FromRover(testing::Imu(100'000));
    Wait(1s);
    EXPECT_EQ(State().active->video_bytes, 3u);
    EXPECT_EQ(State().active->imu_messages, 1u);

    Log(MotorRequested{.generation = 1, .locked = true});
    EXPECT_TRUE(State().active) << "the motors are still on";
    Wait(100ms);
    FromRover(testing::PvStatus(false));
    ASSERT_FALSE(State().active);
    ASSERT_TRUE(State().last);
    EXPECT_EQ(State().last->problems, std::vector<std::string>());
    EXPECT_EQ(State().last->duration, 1100ms);
    EXPECT_EQ(RecordingCount(), 1u);

    const std::vector<json> rows = ReadRows(State().last->directory / "control-events.jsonl");
    EXPECT_EQ(Column<std::string>(rows, "event"),
              (std::vector<std::string>{"board_motor_status", "unlock_intent", "motor_requested", "board_motor_status",
                                        "recording_path", "recording_started", "motor_requested", "board_motor_status",
                                        "recording_stopped"}));
    EXPECT_EQ(rows[5]["reason"], "board_unlock");
    EXPECT_EQ(rows.back()["reason"], "board_lock");
    EXPECT_EQ(TakeAnnounced(), std::vector<std::string>{"recording_stopped"});
    // The report that ended the recording is still in it.
    EXPECT_EQ(ReadRows(State().last->directory / "telemetry-samples.jsonl").back()["motors_unlocked"], false);
}

TEST_F(RecorderTest, KeepsAllBytesOfTheMessageThatStartsARecording) {
    const Bytes before = testing::Heartbeat();
    const Bytes unlock = testing::PvStatus(true);
    const auto part = [&](std::size_t from, std::size_t to) {
        return Bytes(unlock.begin() + static_cast<std::ptrdiff_t>(from),
                     unlock.begin() + static_cast<std::ptrdiff_t>(to));
    };
    Bytes first_read = before;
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
    read(part(17, unlock.size()));

    Command(StopRecording{});
    const std::filesystem::path dive = State().last->directory;
    EXPECT_EQ(ReadFile(dive / "telemetry.bin"), std::string(unlock.begin(), unlock.end()));
    const std::vector<json> chunks = ReadRows(dive / "telemetry-chunks.jsonl");
    EXPECT_EQ(Column<std::uint64_t>(chunks, "host_us"), times);
    EXPECT_EQ(Column<std::size_t>(chunks, "length"), (std::vector<std::size_t>{4, 13, unlock.size() - 17}));
    const std::vector<json> samples = ReadRows(dive / "telemetry-samples.jsonl");
    ASSERT_EQ(samples.size(), 1u);
    EXPECT_EQ(samples[0]["motors_unlocked"], true);
    EXPECT_EQ(ReadManifest(dive)["start_host_us"], times.back());
}

TEST_F(RecorderTest, AStopIsFinalUntilTheNextUnlock) {
    FromRover(testing::PvStatus(true));
    ASSERT_TRUE(State().active);
    Wait(1s);
    Command(StopRecording{});
    Wait(1s);
    FromRover(testing::PvStatus(true));  // The rover repeats itself, also after a reconnect.
    decoder.Connected(2);
    FromRover(testing::PvStatus(true));
    EXPECT_FALSE(State().active);

    Wait(100ms);
    FromRover(testing::PvStatus(false));
    FromRover(testing::PvStatus(true));
    EXPECT_TRUE(State().active);
}

TEST_F(RecorderTest, GoesOnWhenTheConnectionBreaksAndEndsWhenItComesBackLocked) {
    FromRover(testing::PvStatus(true));
    const std::filesystem::path dive = State().active->directory;
    decoder.Connected(2);
    FromRover(testing::PvStatus(true));
    ASSERT_TRUE(State().active);
    EXPECT_EQ(State().active->directory, dive);
    Wait(1s);
    decoder.Connected(3);
    FromRover(testing::PvStatus(false));
    EXPECT_FALSE(State().active);
}

TEST_F(RecorderTest, TheFirstReportOfALockedRoverEndsNothing) {
    Command(StartRecording{});
    FromRover(testing::PvStatus(false));
    EXPECT_TRUE(State().active) << "someone wants to film the way into the water";
}

TEST_F(RecorderTest, ALateStopDoesNotEndTheNextDive) {
    Command(StartRecording{});
    const Time old = Now();
    Wait(100ms);
    Command(StopRecording{});
    Wait(100ms);
    Command(StartRecording{});
    const std::filesystem::path next = State().active->directory;
    events.Publish({old, MotorRequestRejected{.locked = true}});
    bench.Step();
    ASSERT_TRUE(State().active);
    EXPECT_EQ(State().active->directory, next);
}

TEST_F(RecorderTest, ALockThatCouldNotBeSentStillEndsTheDive) {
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
    FromRover(testing::PvStatus(true));
    EXPECT_FALSE(State().active);
    EXPECT_EQ(State().error, "The recording could not start: Choose an absolute recording folder");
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
    ASSERT_EQ(State().last->problems.size(), 1u);
    EXPECT_TRUE(State().last->problems[0].starts_with("Saving failed")) << State().last->problems[0];
    EXPECT_TRUE(State().error.starts_with("The recording has stopped. Could not save the video: ")) << State().error;
    Command(StartRecording{});
    EXPECT_TRUE(State().active);
    EXPECT_EQ(State().error, "");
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
