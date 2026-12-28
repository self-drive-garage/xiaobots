#pragma once

#include <memory>
#include <optional>
#include <stop_token>
#include <string>

#include "platform/powerray/cockpit/assessment.hpp"
#include "platform/powerray/cockpit/controls.hpp"
#include "platform/powerray/cockpit/dialogs.hpp"
#include "platform/powerray/cockpit/dive_card.hpp"
#include "platform/powerray/cockpit/marks.hpp"
#include "platform/powerray/cockpit/outbox.hpp"
#include "platform/powerray/cockpit/top_bar.hpp"
#include "platform/powerray/cockpit/view.hpp"
#include "platform/powerray/cockpit/window.hpp"
#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// The operator's window. It shows the newest messages, and turns clicks, keys and what a game
/// controller does into commands; it decides nothing itself. Closing it ends the app.
///
/// The camera's picture fills it, because that is what a pilot looks at. A strip above the
/// picture says what is going on, a bar below it has everything that is needed to drive, and
/// the rest is in a panel that is closed at first.
///
/// Every mode uses the same window. It shows only what the mode has: without a recorder there
/// is nothing about recordings, and in a replay, where nobody listens to commands, it shows
/// what the operator did.
///
/// Settings: "title", the name of the mode, and "drive_stick", the stick of a controller that
/// drives forward and back: "left" or "right".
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

    Appearance appearance_;
    Alerts alerts_;
    Dialogs dialogs_;
    Controls controls_;
    DiveCard dive_card_;
    Marks marks_;
};

}  // namespace xiaobots::powerray
