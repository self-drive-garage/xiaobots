#pragma once

#include <algorithm>
#include <chrono>
#include <deque>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>
#include <variant>

#include "platform/powerray/messages/camera.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/messages/lichtblick.hpp"
#include "platform/powerray/messages/recording.hpp"
#include "platform/powerray/messages/rover.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray::testing {

/// Takes the place of the cockpit in tests: an operator who does the same every time. It
/// has the cockpit's ports, so the DAG files work with it as they are.
class ScriptedOperator final : public runtime::Component {
public:
    /// From now on these controls are held. {} means that everything is let go.
    using HoldControls = Axes;
    struct EndRun {};
    struct Action {
        Time at{};
        std::variant<HelmCommand, decltype(RecorderCommand::what), UnlockIntent, HoldControls, EndRun> what;
    };
    using Script = std::deque<Action>;

    ScriptedOperator(runtime::Setup& setup, Script script)
        : frame_(setup.ports, "camera_frame", runtime::Need::Optional),
          camera_status_(setup.ports, "camera_status", runtime::Need::Optional),
          camera_info_(setup.ports, "camera_info", runtime::Need::Optional),
          rover_info_(setup.ports, "rover_info", runtime::Need::Optional),
          rover_(setup.ports, "rover", runtime::Need::Optional),
          helm_(setup.ports, "helm", runtime::Need::Optional),
          proposal_(setup.ports, "proposal", runtime::Need::Optional),
          recorder_(setup.ports, "recorder", runtime::Need::Optional),
          journal_(setup.ports, "journal", runtime::Need::Optional),
          lichtblick_(setup.ports, "lichtblick", runtime::Need::Optional),
          commands_(setup.ports, "commands"),
          recording_(setup.ports, "recording"),
          events_(setup.ports, "events"),
          stop_(setup.stop),
          script_(std::move(script)) {
        setup.settings.Get<std::string>("title", "");
        setup.settings.Get<std::string>("drive_stick", "left");
    }

    void Step(Time now) override {
        while (!script_.empty() && script_.front().at <= now) {
            std::visit([&](const auto& what) { Do(what, now); }, script_.front().what);
            script_.pop_front();
        }
        if (held_ && now >= next_input_) {
            commands_.Publish(PilotInput{.at = now, .generation = 1, .axes = *held_, .all_released = *held_ == Axes{}});
            next_input_ = now + std::chrono::milliseconds(25);
        }
    }

    std::optional<Time> NextWake() const override {
        if (script_.empty()) {
            return held_ ? std::optional(next_input_) : std::nullopt;
        }
        return held_ ? std::min(next_input_, script_.front().at) : script_.front().at;
    }

private:
    void Do(const HelmCommand& command, Time) { commands_.Publish(command); }
    void Do(decltype(RecorderCommand::what) command, Time now) {
        if (auto* mark = std::get_if<AddMark>(&command)) {
            mark->dive_start = recorder_.Get()->active.value().start;  // the dive on the screen
        }
        recording_.Publish({now, std::move(command)});
    }
    void Do(const UnlockIntent& intent, Time now) { events_.Publish({now, intent}); }
    void Do(const HoldControls& axes, Time) { held_ = axes; }
    void Do(const EndRun&, Time) { stop_.request_stop(); }

    runtime::Latest<VideoFrame> frame_;
    runtime::Latest<CameraStatus> camera_status_;
    runtime::Latest<SourceInfo> camera_info_;
    runtime::Latest<SourceInfo> rover_info_;
    runtime::Latest<RoverState> rover_;
    runtime::Latest<HelmState> helm_;
    runtime::Latest<MotionProposal> proposal_;
    runtime::Latest<RecorderState> recorder_;
    runtime::Latest<JournalState> journal_;
    runtime::Latest<LichtblickState> lichtblick_;
    runtime::Output<HelmCommand> commands_;
    runtime::Output<RecorderCommand> recording_;
    runtime::Output<Event> events_;

    std::stop_source stop_;
    Script script_;
    std::optional<Axes> held_;
    Time next_input_{};
};

}  // namespace xiaobots::powerray::testing
