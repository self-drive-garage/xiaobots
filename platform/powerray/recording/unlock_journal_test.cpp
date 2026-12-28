#include "platform/powerray/recording/unlock_journal.hpp"

#include <chrono>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/recording/testing_rows.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using nlohmann::json;
using testing::Column;
using namespace std::chrono_literals;
using Names = std::vector<std::string>;

class UnlockJournalTest : public ::testing::Test {
protected:
    void Log(decltype(Event::what) what) {
        bench.clock().Advance(1ms);
        events.Publish({bench.clock().Now(), std::move(what)});
        bench.Step();
    }
    void Choose(const std::filesystem::path& folder) {
        commands.Publish({bench.clock().Now(), SetRecordingFolder{folder}});
        bench.Step();
    }
    /// The rows of the only journal in `folder`.
    static std::vector<json> Read(const std::filesystem::path& folder) {
        const std::filesystem::directory_iterator files(folder);
        const std::filesystem::path journal = files->path();
        EXPECT_EQ(std::distance(files, {}), 1);
        EXPECT_TRUE(journal.filename().string().starts_with("unlock-"));
        return testing::ReadRows(journal);
    }

    const std::filesystem::path root = system::testing::NewFolder();
    runtime::testing::Bench<UnlockJournal> bench{{{"folder", (root / "one").string()}}};
    runtime::Output<Event>& events = bench.Sender<Event>("events");
    runtime::Output<RecorderCommand>& commands = bench.Sender<RecorderCommand>("commands");
    runtime::Queue<JournalState>& states = bench.Receiver<JournalState>("state");
};

TEST_F(UnlockJournalTest, WritesNothingUntilSomeoneTriesToUnlock) {
    Log(TelemetryConnected{.connection = 1});
    Log(StickWritten{});
    Log(MotorRequested{.locked = true});
    EXPECT_FALSE(std::filesystem::exists(root / "one"));

    Log(MotorRequestRejected{.locked = false, .reason = "no link"});
    const std::vector<json> rows = Read(root / "one");
    EXPECT_EQ(Column<std::string>(rows, "event"),
              (Names{"journal_opened", "telemetry_connected", "motor_requested", "motor_request_rejected"}));
    EXPECT_EQ(rows[3]["host_us"], 4000);
    EXPECT_EQ(rows[3]["unix_us_at_log"], 4000);
    EXPECT_EQ(rows[3]["reason"], "no link");
}

TEST_F(UnlockJournalTest, FollowsTheChosenFolderFromTheNextAttempt) {
    Log(UnlockIntent{});
    Choose(root / "two");
    Log(BoardStatus{.text = "NOT INTO WATER"});  // The answer to the attempt before.
    Log(UnlockIntent{});
    Choose(root / "one");
    Log(UnlockIntent{});
    EXPECT_EQ(Column<std::string>(Read(root / "one"), "event"),
              (Names{"journal_opened", "unlock_intent", "board_status", "unlock_intent"}));
    EXPECT_EQ(Column<std::string>(Read(root / "two"), "event"), (Names{"journal_opened", "unlock_intent"}));
}

TEST_F(UnlockJournalTest, TellsHowAnAttemptEnded) {
    Log(MotorRequested{.locked = false});
    Log(MotorWritten{.locked = false});
    Log(BoardStatus{.text = "NOT INTO WATER"});
    Log(MotorRequestFailed{.locked = false, .reason = "not in the water"});
    Log(PilotReleased{.reason = "not_unlocked"});
    EXPECT_EQ(Column<std::string>(Read(root / "one"), "event"),
              (Names{"journal_opened", "motor_requested", "motor_written", "board_status", "motor_request_failed",
                     "pilot_released"}));
}

TEST_F(UnlockJournalTest, KeepsTheLast32RowsFromBeforeTheFirstAttempt) {
    for (int i = 0; i < 40; ++i) {
        Log(BoardStatus{.severity = i});
    }
    Log(UnlockIntent{});
    const std::vector<json> rows = Read(root / "one");
    ASSERT_EQ(rows.size(), 1u + 32u + 1u);
    EXPECT_EQ(rows[1]["severity"], 8);
}

TEST_F(UnlockJournalTest, SaysHowManyEventsWereLost) {
    Log(UnlockIntent{});
    for (int i = 0; i < 1024 + 5; ++i) {
        events.Publish({bench.clock().Now(), StickWritten{}});
    }
    bench.Step();
    EXPECT_EQ(Read(root / "one").back(), (json{{"event", "journal_overflow"}, {"dropped", 5}}));
}

TEST_F(UnlockJournalTest, ReportsAFolderItCannotUse) {
    Choose("relative");
    Log(UnlockIntent{});
    EXPECT_NE(states.Pop()->error.find("choose an absolute folder"), std::string::npos);
}

}  // namespace
}  // namespace xiaobots::powerray
