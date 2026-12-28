#pragma once

#include <filesystem>
#include <optional>

#include "nlohmann/json.hpp"
#include "platform/powerray/messages/control.hpp"
#include "platform/powerray/messages/events.hpp"
#include "platform/powerray/replay/recorded_dive.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Takes the place of the helm in a replay: it reports again what the operator and the helm
/// did during the dive. A policy in the same DAG meets the same situations as on the dive,
/// but nothing it proposes goes anywhere.
///
/// Its "events" are the complete log of the dive, and not only what came from the helm.
///
/// Setting: "recording", the folder of one recording.
class RecordedHelm final : public runtime::Component {
public:
    explicit RecordedHelm(runtime::Setup& setup);

    void Start(Time now) override;
    void Step(Time now) override;
    std::optional<Time> NextWake() const override;

private:
    void Apply(const Event& event);
    std::optional<Time> NextEvent() const;

    runtime::Output<HelmState> state_output_;
    runtime::Output<Event> events_output_;

    const std::filesystem::path folder_;
    std::optional<RecordedDive> dive_;
    std::optional<RowReader> events_;
    std::optional<nlohmann::json> next_;
    HelmState state_;
    Time asked_motors_{};  // when the rover was last asked to lock or unlock them
};

}  // namespace xiaobots::powerray
