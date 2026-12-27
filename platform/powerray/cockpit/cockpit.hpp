#pragma once

#include <memory>
#include <optional>
#include <stop_token>
#include <string>

#include "platform/powerray/cockpit/checks.hpp"
#include "platform/powerray/cockpit/motor_panel.hpp"
#include "platform/powerray/cockpit/pilot_panel.hpp"
#include "platform/powerray/cockpit/recording_panel.hpp"
#include "platform/powerray/cockpit/toolbar.hpp"
#include "platform/powerray/cockpit/view.hpp"
#include "platform/powerray/cockpit/window.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// The operator's window. It shows the newest messages and turns clicks and keys into
/// commands; it decides nothing itself. Closing it ends the app.
///
/// Every mode uses the same window. It shows only what the mode has: without a recorder there
/// is nothing about recordings, and in a replay, where nobody listens to commands, there are
/// no controls.
///
/// Setting: "title", the name of the mode.
class Cockpit final : public runtime::Component {
public:
    Cockpit(runtime::Setup& setup, OpenWindow open_window);

    void Start(Time now) override;
    void Step(Time now) override;
    void Stop(Time now) override;
    std::optional<Time> NextWake() const override { return next_frame_; }

private:
    View CollectView(Time now, const Window::Input& input) const;
    void Draw(const View& view);

    runtime::Latest<VideoFrame> picture_;
    runtime::Latest<CameraStatus> camera_;
    runtime::Latest<SourceInfo> camera_info_;
    runtime::Latest<SourceInfo> rover_info_;
    runtime::Latest<RoverState> rover_;
    runtime::Latest<HelmState> helm_;
    runtime::Latest<RecorderState> recorder_;
    runtime::Latest<JournalState> journal_;
    runtime::Latest<MotionProposal> proposal_;
    runtime::Latest<LichtblickState> lichtblick_;
    Outbox out_;

    const std::string title_;
    OpenWindow open_window_;
    std::stop_source stop_;

    std::unique_ptr<Window> window_;
    runtime::MessagePtr<VideoFrame> uploaded_;
    ImTextureID texture_ = 0;
    Time next_frame_{};

    Toolbar toolbar_;
    Checks checks_;
    RecordingPanel recording_;
    MotorPanel motors_;
    PilotPanel pilot_;
};

}  // namespace xiaobots::powerray
