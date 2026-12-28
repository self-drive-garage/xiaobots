#pragma once

#include <deque>
#include <optional>
#include <string>
#include <string_view>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "platform/powerray/recording/recording_gate.hpp"
#include "platform/powerray/recording/session.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Saves dives, so that no dive is lost because someone forgot to press a button: it starts
/// when the operator goes to unlock the motors, or when the rover reports that they were
/// unlocked with the handset, and it stops when they are locked. The operator can also start
/// and stop it at any time.
///
/// Setting: "folder", where the recordings go.
class Recorder final : public runtime::Component {
public:
    explicit Recorder(runtime::Setup& setup);

    void Start(Time now) override { PublishState(now); }
    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override;

private:
    /// Handles everything that has arrived, in the order in which it happened.
    void HandleWaiting();
    void Handle(const Event& event);
    /// The same for something that the recorder did itself, which others hear of too.
    void Announce(const Event& event);
    void Handle(const TelemetryRecord& record);
    void Handle(const VideoStream& video);
    void Handle(const RecorderCommand& command);

    /// Returns false if a dive is being recorded already, or if it could not start.
    bool StartDive(Time at, const std::string& reason);
    void FinishDive(Time requested, const std::string& reason, const std::optional<std::string>& error = {});
    /// Runs `write` on the current recording, if there is one, and ends it if that fails.
    template <class Write>
    void Save(std::string_view failure, Write write);
    void PublishState(Time now);

    runtime::Queue<Event> events_;
    runtime::Queue<TelemetryRecord> records_;
    runtime::Queue<VideoStream> video_;
    runtime::Queue<RecorderCommand> commands_;
    runtime::Latest<SourceInfo> camera_info_;
    runtime::Latest<SourceInfo> rover_info_;
    runtime::Output<RecorderState> state_;
    runtime::Output<Event> new_events_;

    const runtime::Clock& clock_;
    const nlohmann::json dag_;

    std::optional<Session> session_;
    std::deque<Event> history_;  // the last events before a recording
    RecordingGate gate_;
    RecorderState view_;
    bool view_changed_ = false;
    Time next_publish_{};
};

}  // namespace xiaobots::powerray
