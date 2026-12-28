#include "platform/powerray/lichtblick/lichtblick.hpp"

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "platform/powerray/camera/testing_video.hpp"
#include "platform/powerray/lichtblick/testing_viewer.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/recording/session.hpp"
#include "robotics/runtime/testing/bench.hpp"
#include "robotics/system/testing/files.hpp"

namespace xiaobots::powerray {
namespace {

using namespace std::chrono_literals;
using ::testing::ElementsAre;
using ::testing::ThrowsMessage;

/// The component, with a camera that sends 10 pictures per second. Every fifth is a key picture.
struct App {
    explicit App(nlohmann::json config = nlohmann::json::object()) : bench(std::move(config)) {}

    void FilmUntil(Time end) {
        for (; next_picture < end; next_picture += 100ms) {
            bench.clock().AdvanceTo(next_picture);
            video.Publish(testing::Picture(next_picture, pictures++ % 5 == 0));
            bench.Step();
        }
    }
    void Record(const std::filesystem::path& dive, Time start) {
        recorder.Publish(RecorderState{.active = RecorderState::Active{.start = start, .directory = dive}});
    }
    void StopRecording() { recorder.Publish(RecorderState{}); }

    std::string Error() {
        for (LichtblickState& state : runtime::testing::TakeAll(states)) {
            error = std::move(state.error);
        }
        return error;
    }

    runtime::testing::Bench<Lichtblick> bench;
    runtime::Output<VideoStream>& video = bench.Sender<VideoStream>("video");
    runtime::Output<Event>& events = bench.Sender<Event>("events");
    runtime::Output<RecorderState>& recorder = bench.Sender<RecorderState>("recorder");
    runtime::Queue<LichtblickState>& states = bench.Receiver<LichtblickState>("state");
    Time next_picture{};
    int pictures = 0;
    std::string error;
};

/// When the pictures in a file were taken. The bench's calendar begins with its clock.
std::vector<double> PictureSeconds(const std::filesystem::path& file) {
    std::vector<double> seconds;
    for (const testing::Saved& picture : testing::Only(testing::ReadMcap(file), "/camera")) {
        seconds.push_back(static_cast<double>(picture.utc_ns) / 1e9);
    }
    return seconds;
}

/// A folder for a dive, as the recorder makes it.
std::filesystem::path NewDive(const std::string& name) {
    const std::filesystem::path folder = system::testing::NewFolder() / name;
    std::filesystem::create_directory(folder);
    return folder;
}

TEST(LichtblickTest, SavesEachDiveInItsFolder) {
    const std::filesystem::path first = NewDive("first");
    const std::filesystem::path second = first.parent_path() / "second";
    std::filesystem::create_directory(second);

    App app;
    app.bench.Start();
    app.FilmUntil(2300ms);
    // The recorder needs a moment to say that a dive has begun.
    app.events.Publish({1800ms, UnlockIntent{}});
    app.Record(first, 1800ms);
    app.FilmUntil(3s);
    app.StopRecording();
    app.FilmUntil(5s);
    app.Record(second, 5s);
    app.FilmUntil(6s);
    app.bench.component().Stop(6s);
    EXPECT_EQ(app.Error(), "");

    // The first picture is the last key picture before the dive, and none is missing.
    EXPECT_THAT(PictureSeconds(first / "first.mcap"),
                ElementsAre(1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0));
    EXPECT_THAT(PictureSeconds(second / "second.mcap"),
                ElementsAre(4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9));
    const std::vector<testing::Saved> log = testing::Only(testing::ReadMcap(first / "first.mcap"), "/log");
    ASSERT_EQ(log.size(), 1U);
    EXPECT_EQ(log[0].utc_ns, 1'800'000'000U);
    EXPECT_TRUE(testing::Only(testing::ReadMcap(second / "second.mcap"), "/log").empty());
}

TEST(LichtblickTest, AProblemWithTheFileIsOnlyShown) {
    const std::filesystem::path dive = NewDive("dive");
    App app;
    app.bench.Start();
    app.Record(dive / "missing", 0s);
    app.FilmUntil(1s);
    EXPECT_EQ(app.Error(), "missing.mcap: No such file or directory");
    app.StopRecording();
    app.FilmUntil(2s);
    // The operator can still read it after the dive.
    EXPECT_EQ(app.Error(), "missing.mcap: No such file or directory");

    app.Record(dive, 2s);
    app.FilmUntil(3s);
    EXPECT_EQ(app.Error(), "");
    app.bench.component().Stop(3s);
    EXPECT_EQ(PictureSeconds(dive / "dive.mcap").back(), 2.9);
}

TEST(LichtblickTest, GoesOnWithAKeyPictureAfterItWasTooSlow) {
    const std::filesystem::path dive = NewDive("dive");
    App app;
    app.bench.Start();
    app.Record(dive, 0s);
    app.FilmUntil(700ms);
    for (int i = 0; i < 1000; ++i) {
        app.video.Publish(testing::Picture(700ms, false));
    }
    app.FilmUntil(1200ms);
    app.bench.component().Stop(1200ms);
    EXPECT_THAT(PictureSeconds(dive / "dive.mcap"), ElementsAre(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 1.1));
}

TEST(LichtblickTest, SavesAReplayWithTheTimeOfTheDive) {
    const std::filesystem::path folder = system::testing::NewFolder();
    // The dive began at 3 seconds on the app's clock.
    Session session(folder, {.start = 3s, .start_utc = std::chrono::sys_days(2026y / 12 / 6) + 15h});
    session.Finish(5s);
    const std::filesystem::path file = folder / "replay.mcap";
    App app({{"recording", session.folder().string()}, {"file", file.string()}});
    app.bench.Start();
    app.FilmUntil(2s);
    EXPECT_FALSE(app.bench.stop().stop_requested());
    app.FilmUntil(2100ms);
    EXPECT_TRUE(app.bench.stop().stop_requested());
    app.bench.component().Stop(2100ms);

    const std::vector<testing::Saved> pictures = testing::ReadMcap(file);
    ASSERT_EQ(pictures.size(), 21U);
    EXPECT_EQ(pictures.front().fields["timestamp"], "2026-12-06T15:00:00Z");
    EXPECT_EQ(pictures.back().fields["timestamp"], "2026-12-06T15:00:02Z");
}

TEST(LichtblickTest, AReplayThatCannotBeSavedDoesNotEvenStart) {
    const std::filesystem::path file = system::testing::NewFolder() / "replay.mcap";
    App first({{"file", file.string()}});
    first.bench.Start();
    first.bench.component().Stop(0s);
    App second({{"file", file.string()}});
    EXPECT_THAT([&] { second.bench.Start(); }, ThrowsMessage<std::runtime_error>("replay.mcap: File exists"));
}

}  // namespace
}  // namespace xiaobots::powerray
