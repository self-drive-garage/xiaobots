#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "platform/powerray/messages/control.hpp"
#include "robotics/runtime/component.hpp"

namespace xiaobots::powerray {

/// Turns the rover back to the heading it had at the first update.
///
/// It gives up, and stays off until it is started again, when the rover is 30 degrees away
/// or when it pushes hard for three seconds without getting closer.
class HeadingHold {
public:
    /// Without a usable heading it does not turn. It remembers its target for two seconds,
    /// because the rover's reports sometimes come late.
    void Update(const std::optional<HeadingEstimate>& heading, Time now, int limit_percent);

    std::int16_t turn() const { return turn_; }  // thousandths of full stick, positive to the right
    std::optional<float> error_deg() const { return error_; }
    bool gave_up() const { return gave_up_; }

private:
    std::optional<HeadingEstimate> target_;
    std::optional<Time> lost_since_;  // no usable heading
    std::optional<Time> at_limit_since_;
    std::optional<std::pair<Time, float>> best_error_;  // while pushing hard
    std::optional<float> error_;
    std::int16_t turn_ = 0;
    bool gave_up_ = false;
};

/// The first policy: it keeps the heading while the operator lets go of the controls.
///
/// A trained model takes the same place in the DAG. It may read any other output, such as
/// camera frames, and publishes the same proposals.
class HeadingHoldPolicy final : public runtime::Component {
public:
    explicit HeadingHoldPolicy(runtime::Setup& setup);

    void Step(Time now) override;
    std::optional<Time> NextWake() const override { return next_step_; }

private:
    runtime::Latest<HeadingEstimate> heading_;
    runtime::Latest<HelmState> helm_;
    runtime::Output<MotionProposal> proposal_;

    HeadingHold hold_;
    std::uint64_t engagement_ = 0;
    std::optional<MotionProposal> published_;
    Time next_step_{};
};

}  // namespace xiaobots::powerray
