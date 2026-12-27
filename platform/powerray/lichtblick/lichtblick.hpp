#pragma once

#include <cstdint>
#include <deque>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>

#include "platform/powerray/lichtblick/live_view.hpp"
#include "platform/powerray/lichtblick/mcap_file.hpp"
#include "platform/powerray/lichtblick/topics.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Shows everything live in Lichtblick, and saves every dive as one MCAP file, which Lichtblick
/// and other programs can open later. The recorder's files stay the complete record. This one
/// is only the part of it that is good to look at.
///
/// It only listens. If its port is taken or the disk is full, it says so and all else goes on.
///
/// Settings:
///   "port"       where viewers on this computer connect. 0 takes any free port. Without it
///                there is no live view.
///   "recording"  in a replay, the folder of the recording. It gives the date and the time.
///   "file"       in a replay, the MCAP file to save it in. The app then ends with the dive.
class Lichtblick final : public runtime::Component {
public:
    explicit Lichtblick(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override { return next_check_; }

private:
    /// Passes on everything that has arrived, in the order in which it happened.
    void HandleWaiting();
    /// Begins and completes files together with the recorder.
    void FollowRecorder(const RecorderState& recorder);
    void CloseFile();
    /// Runs `action`, which writes to the file, and gives the file up if that fails.
    template <class Action>
    void Save(Action action);
    /// Runs `action` for the live view, and closes the live view if that fails.
    template <class Action>
    void Show(Action action);
    void OpenLiveView();
    void PublishState();

    runtime::Queue<VideoStream> video_;
    runtime::Queue<TelemetryRecord> records_;
    runtime::Queue<Event> events_;
    runtime::Queue<HelmState> helm_;
    runtime::Queue<HeadingEstimate> heading_;
    runtime::Queue<MotionProposal> proposal_;
    runtime::Latest<RecorderState> recorder_;
    runtime::Output<LichtblickState> state_;

    const std::optional<std::uint16_t> port_;
    const std::filesystem::path recording_;
    const std::filesystem::path file_path_;
    const runtime::Clock& clock_;
    std::stop_source stop_;

    std::optional<Topics> topics_;
    std::deque<TopicMessage> recent_;  // A dive begins before the recorder says so.
    std::optional<LiveView> live_;
    std::string live_error_;
    std::optional<McapFile> file_;
    std::string file_error_;
    std::filesystem::path dive_;  // the folder that the open file belongs to
    std::optional<Time> end_;
    std::optional<LichtblickState> published_;
    Time next_check_{};
};

}  // namespace xiaobots::powerray
